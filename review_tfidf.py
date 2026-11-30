"""Evaluate a content-only recommender from training review text."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from baseline import NUM_ITEMS, TOP_K, load_data
from content_hybrid import TITLE_WORD, normalize_rows, user_profiles
from lightgcn import fingerprint, load_split, pairs_array, recall_at_20, save_json


def review_features(path, train, field="text"):
    documents = [Counter() for _ in range(NUM_ITEMS)]
    included_reviews = excluded_reviews = 0
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            review = json.loads(line)
            user, item = int(review["user_id"]), int(review["item_id"])
            if item not in train[user]:
                excluded_reviews += 1
                continue
            included_reviews += 1
            text = (review.get(field) or "").casefold()
            documents[item].update(word for word in TITLE_WORD.findall(text) if len(word) >= 2)
    return document_features(documents), included_reviews, excluded_reviews


def document_features(documents):
    document_frequency = Counter()
    for document in documents:
        document_frequency.update(document.keys())
    vocabulary = {word: i for i, word in enumerate(
        word for word, count in document_frequency.items() if 3 <= count <= 0.8 * NUM_ITEMS
    )}
    idf = np.empty(len(vocabulary), dtype=np.float32)
    for word, column in vocabulary.items():
        idf[column] = np.log((1 + NUM_ITEMS) / (1 + document_frequency[word])) + 1
    columns = []
    counts = []
    indptr = [0]
    for document in documents:
        for word, count in document.items():
            if word in vocabulary:
                columns.append(vocabulary[word])
                counts.append(count)
        indptr.append(len(columns))
    weights = np.log(np.asarray(counts, dtype=np.float32)) + 1
    weights *= idf[columns]
    features = csr_matrix((weights, columns, indptr), shape=(NUM_ITEMS, len(vocabulary)))
    return normalize_rows(features)


@torch.inference_mode()
def recommend(features, pairs, train, users):
    profiles = user_profiles(features, pairs, None, None)
    free_memory, _ = torch.cuda.mem_get_info()
    dense_bytes = features.shape[0] * features.shape[1] * np.dtype(np.float32).itemsize
    candidates = features.T.tocsr()
    gpu_items = None
    if dense_bytes < free_memory * 0.75:
        gpu_items = torch.from_numpy(features.toarray()).to("cuda")
    predictions = []
    for start in range(0, len(users), 512):
        batch = users[start:start + 512]
        if gpu_items is None:
            scores = torch.from_numpy((profiles[batch] @ candidates).toarray()).to("cuda")
        else:
            scores = torch.from_numpy(profiles[batch].toarray()).to("cuda") @ gpu_items.T
        rows, columns = [], []
        for row, user in enumerate(batch):
            rows.extend([row] * len(train[user]))
            columns.extend(train[user])
        scores[torch.tensor(rows, device=scores.device), torch.tensor(columns, device=scores.device)] = -torch.inf
        values, items = scores.topk(TOP_K, dim=1)
        if not torch.isfinite(values).all().item():
            raise ValueError("At least 20 finite unseen candidates are required")
        predictions.extend(items.cpu().tolist())
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "validation-file", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    start = time.perf_counter()
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    pairs = pairs_array(train)
    users = sorted(user for user, labels in validation.items() if labels)
    features, included, excluded = review_features(args.data_dir / "train_reviews.jsonl", train)
    if included != len(pairs) or excluded != sum(map(len, validation.values())):
        raise ValueError("Review counts do not match the selected split")
    prepared = time.perf_counter()
    print(f"Prepared {features.shape[1]} review features in {prepared - start:.2f}s", flush=True)
    predictions = recommend(features, pairs, train, users)
    metrics = {
        "model": "review_tfidf", "split_hash": fingerprint(pairs_array(validation)),
        "data_hash": fingerprint(pairs_array(data)), "training_reviews": included,
        "excluded_validation_reviews": excluded, "vocabulary_size": features.shape[1],
        "items_with_review_features": int((features.getnnz(axis=1) > 0).sum()),
        "prepare_seconds": prepared - start, "prediction_seconds": time.perf_counter() - prepared,
        **recall_at_20(users, predictions, validation),
    }
    args.output_dir.mkdir(parents=True)
    save_json(args.output_dir / "metrics.json", metrics)
    np.savez_compressed(args.output_dir / "top20.npz", users=np.asarray(users, dtype=np.int32),
                        item_ids=np.asarray(predictions, dtype=np.int32))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
