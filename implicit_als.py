"""Evaluate confidence-weighted implicit matrix factorization on a fixed split."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from baseline import NUM_ITEMS, NUM_USERS, load_data
from lightgcn import fingerprint, load_split, pairs_array, positive_int, predict, recall_at_20, save_json


class Factors:
    item_bias = None

    def __init__(self, users, items):
        self.users = users
        self.items = items

    def eval(self):
        pass

    def __call__(self):
        return self.users, self.items


def initialize_factors(device, seed=42):
    torch.manual_seed(seed)
    return Factors(
        torch.empty((NUM_USERS, 64), device=device),
        torch.randn((NUM_ITEMS, 64), device=device) * 0.01,
    )


def history_batches(matrix, device, batch_size=256, max_links=16384):
    lengths = np.diff(matrix.indptr)
    order = np.argsort(lengths, kind="stable")[::-1].copy()
    batches = []
    start = 0
    while start < len(order):
        width = int(lengths[order[start]])
        size = min(batch_size, max(1, max_links // max(width, 1)))
        ids = order[start:start + size]
        neighbors = np.full((len(ids), width), -1, dtype=np.int64)
        for row, entity in enumerate(ids):
            history = matrix.indices[matrix.indptr[entity]:matrix.indptr[entity + 1]]
            neighbors[row, :len(history)] = history
        batches.append((torch.as_tensor(ids, device=device), torch.as_tensor(neighbors, device=device)))
        start += len(ids)
    return batches


def update_factors(fixed, output, batches, confidence, regularization):
    base = fixed.T @ fixed
    base.diagonal().add_(regularization)
    for ids, neighbors in batches:
        vectors = fixed[neighbors.clamp_min(0)]
        vectors.masked_fill_(neighbors.unsqueeze(-1) < 0, 0)
        # Unobserved entries have confidence 1 and preference 0.
        system = torch.baddbmm(base, vectors.transpose(1, 2), vectors, alpha=confidence - 1)
        rhs = vectors.sum(dim=1).unsqueeze(-1).mul_(confidence)
        output[ids] = torch.linalg.solve_ex(system, rhs).result.squeeze(-1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--confidence", type=positive_int)
    parser.add_argument("--regularization", type=float)
    args = parser.parse_args()
    if (args.confidence is None) != (args.regularization is None):
        parser.error("--confidence and --regularization must be provided together")
    if args.regularization is not None and (
        not math.isfinite(args.regularization) or args.regularization <= 0
    ):
        parser.error("--regularization must be finite and positive")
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
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    user_batches = history_batches(interactions, device)
    item_batches = history_batches(interactions.T.tocsr(), device)
    args.output_dir.mkdir(parents=True)
    metrics = {
        "model": "implicit_als", "gpu": torch.cuda.get_device_name(),
        "data_hash": fingerprint(pairs_array(data)), "split_hash": fingerprint(pairs_array(validation)),
        "training_pairs": len(pairs), "factors": 64, "seed": 42,
        "epochs_requested": args.epochs, "results": [],
    }
    settings = ((10, 0.1), (10, 1.0), (40, 0.1), (40, 1.0))
    if args.confidence is not None:
        settings = ((args.confidence, args.regularization),)
    for confidence, regularization in settings:
        model = initialize_factors(device)
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            update_factors(model.items, model.users, user_batches, confidence, regularization)
            update_factors(model.users, model.items, item_batches, confidence, regularization)
            torch.cuda.synchronize()
            train_seconds = time.perf_counter() - start
            if epoch % 5 != 0 and epoch != args.epochs:
                continue
            if not torch.isfinite(model.users).all().item() or not torch.isfinite(model.items).all().item():
                raise ValueError("Nonfinite factors")
            start = time.perf_counter()
            predictions = predict(model, users, train, 1024)
            result = {
                "observed_confidence": confidence, "regularization": regularization, "epoch": epoch,
                **recall_at_20(users, predictions, validation),
                "train_seconds": train_seconds, "validation_seconds": time.perf_counter() - start,
            }
            metrics["results"].append(result)
            metrics["best"] = max(metrics["results"], key=lambda row: row["recall_at_20"])
            metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            save_json(args.output_dir / "metrics.json", metrics)
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
