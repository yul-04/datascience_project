"""Train a Top-200 reranker on an inner split and evaluate on its outer split."""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data
from content_hybrid import item_cf_matrices, item_profiles, predict_hybrid, user_profiles
from lightgcn import LightGCN, build_graph, fingerprint, load_split, pairs_array, recall_at_20, save_json

TOP_CANDIDATES = 200
FEATURE_NAMES = (
    "lightgcn_z", "content_z", "item_cf_z", "hybrid_rank", "item_log_support", "user_log_history",
)


def candidate_rows(train, targets, checkpoint_path, expected_split, data_hash, features, training):
    pairs = pairs_array(train)
    device = torch.device("cuda")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if (checkpoint["model"] != "lightgcn" or config.get("item_bias", False)
            or checkpoint["split_hash"] != expected_split or checkpoint["data_hash"] != data_hash
            or checkpoint["epoch"] != 80):
        raise ValueError("A matching 80-epoch bias-free checkpoint is required")
    model = LightGCN(NUM_USERS, NUM_ITEMS, config["embedding_dim"], config["layers"],
                     build_graph(pairs, NUM_USERS, NUM_ITEMS, device)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    users = sorted(user for user, labels in targets.items() if labels)
    profiles = user_profiles(features, pairs, None, None)
    item_support = np.log1p(np.bincount(pairs[:, 1], minlength=NUM_ITEMS)).astype(np.float32)
    candidate_rank = np.arange(1, TOP_CANDIDATES + 1, dtype=np.float32)
    feature_batches, label_batches = [], []

    def collect(batch, ids, scores):
        labels = np.asarray(
            [[int(item in targets[user]) for item in row] for user, row in zip(batch, ids, strict=True)],
            dtype=np.int8,
        )
        keep = labels.any(axis=1) if training else slice(None)
        history = np.log1p([len(train[user]) for user in batch]).astype(np.float32)
        feature_batches.append(np.stack((
            *scores, np.broadcast_to(candidate_rank, ids.shape),
            item_support[ids], np.broadcast_to(history[:, None], ids.shape),
        ), axis=-1)[keep])
        label_batches.append(labels[keep])

    candidates = predict_hybrid(
        model, features, profiles, train, users, (0.15,), 1024,
        item_cf=item_cf_matrices(pairs), top_k=TOP_CANDIDATES, candidate_features=collect,
    )[0.15]
    return users, np.asarray(candidates, dtype=np.int32), np.concatenate(feature_batches), np.concatenate(label_batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "outer-validation", "outer-checkpoint", "run-dir", "coverage-metrics"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if (args.run_dir / "metrics.json").exists():
        parser.error("Run already has metrics")
    torch.set_num_threads(4)
    data, _, _ = load_data(args.data_dir)
    outer_train, outer = load_split(data, args.outer_validation, 42, 0.1)
    inner_train, inner = load_split(outer_train, args.run_dir / "inner_validation.csv", 123, 0.1)
    combined = {user: outer[user] | inner[user] for user in outer}
    data_hash = fingerprint(pairs_array(data))
    outer_hash = fingerprint(pairs_array(outer))
    combined_hash = fingerprint(pairs_array(combined))
    features, _ = item_profiles(args.data_dir / "item_meta.jsonl")
    start = time.perf_counter()
    _, _, training_features, training_labels = candidate_rows(
        inner_train, inner, args.run_dir / "candidate_model" / "best.pt", combined_hash,
        data_hash, features, training=True,
    )
    groups = len(training_labels)
    positives = int(training_labels.sum())
    if not groups:
        raise ValueError("No inner candidate groups have a positive label")
    dataset = lgb.Dataset(
        training_features.reshape(-1, len(FEATURE_NAMES)), label=training_labels.ravel(),
        group=np.full(groups, TOP_CANDIDATES, dtype=np.int32), feature_name=list(FEATURE_NAMES),
    )
    ranker = lgb.train({
        "objective": "lambdarank", "lambdarank_truncation_level": 23, "learning_rate": 0.05,
        "num_leaves": 15, "min_data_in_leaf": 100, "num_threads": 8, "verbosity": -1,
        "seed": 42, "deterministic": True, "force_col_wise": True,
    }, dataset, num_boost_round=120)
    fit_seconds = time.perf_counter() - start
    ranker.save_model(str(args.run_dir / "ranker.txt"))
    del dataset, training_features, training_labels
    users, candidates, evaluation_features, _ = candidate_rows(
        outer_train, outer, args.outer_checkpoint, outer_hash, data_hash, features, training=False,
    )
    baseline = recall_at_20(users, candidates[:, :TOP_K], outer)
    coverage = json.loads(args.coverage_metrics.read_text(encoding="utf-8"))
    if coverage["split_hash"] != outer_hash or coverage["baseline"] != baseline:
        raise ValueError(f"Candidate baseline differs from coverage experiment: {baseline}")
    scores = ranker.predict(evaluation_features.reshape(-1, len(FEATURE_NAMES))).reshape(candidates.shape)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :TOP_K]
    reranked = recall_at_20(users, np.take_along_axis(candidates, order, axis=1), outer)
    save_json(args.run_dir / "metrics.json", {
        "model": "lambdarank", "lightgbm_version": lgb.__version__, "split_hash": outer_hash,
        "data_hash": data_hash, "inner_split_seed": 123, "candidate_k": TOP_CANDIDATES,
        "training_groups": groups, "training_candidate_positives": positives,
        "features": FEATURE_NAMES, "boosting_rounds": ranker.current_iteration(),
        "fit_seconds_including_candidates": fit_seconds, "baseline": baseline, "reranked": reranked,
    })
    print({"baseline": baseline, "reranked": reranked, "training_groups": groups}, flush=True)


if __name__ == "__main__":
    main()
