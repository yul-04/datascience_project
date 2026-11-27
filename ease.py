"""Evaluate standalone EASE on an existing Top-20 validation split."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data
from lightgcn import fingerprint, load_split, pairs_array, positive_int, recall_at_20, save_json


def fit(cpu_gram, regularization):
    gram = cpu_gram.to("cuda")
    gram.diagonal().add_(regularization)
    factor = torch.linalg.cholesky(gram)
    del gram
    weights = torch.cholesky_inverse(factor)
    del factor
    diagonal = weights.diagonal().clone()
    if not (torch.isfinite(diagonal) & (diagonal > 0)).all().item():
        raise ValueError("Invalid inverse diagonal")
    weights.div_(-diagonal)
    weights.diagonal().zero_()
    return weights


def recommend(interactions, weights, users, batch_size):
    recommendations = []
    for start in range(0, len(users), batch_size):
        batch = torch.from_numpy(interactions[users[start:start + batch_size]].toarray()).to(weights.device)
        scores = batch @ weights
        scores.masked_fill_(batch.bool(), -torch.inf)
        values, items = scores.topk(TOP_K, dim=1)
        if not torch.isfinite(values).all().item():
            raise ValueError("EASE requires at least 20 finite unseen scores per user")
        recommendations.extend(items.cpu().tolist())
    return recommendations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--regularization", type=positive_int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--batch-size", type=positive_int, default=1024)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")

    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    pairs = pairs_array(train)
    users = sorted(user for user, items in validation.items() if items)
    interactions = csr_matrix(
        (np.ones(len(pairs), dtype=np.float32), (pairs[:, 0], pairs[:, 1])),
        shape=(NUM_USERS, NUM_ITEMS),
    )
    torch.cuda.reset_peak_memory_stats()
    gram = torch.from_numpy((interactions.T @ interactions).toarray())
    results = []
    for regularization in dict.fromkeys(args.regularization):
        start = time.perf_counter()
        weights = fit(gram, regularization)
        torch.cuda.synchronize()
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predictions = recommend(interactions, weights, users, args.batch_size)
        del weights
        result = {
            "lambda": regularization,
            **recall_at_20(users, predictions, validation),
            "fit_seconds": fit_seconds,
            "validation_seconds": time.perf_counter() - start,
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    args.output_dir.mkdir(parents=True)
    save_json(args.output_dir / "metrics.json", {
        "model": "ease",
        "data_hash": fingerprint(pairs_array(data)),
        "split_hash": fingerprint(pairs_array(validation)),
        "training_pairs": len(pairs),
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "best": max(results, key=lambda result: result["recall_at_20"]),
        "results": results,
    })


if __name__ == "__main__":
    main()
