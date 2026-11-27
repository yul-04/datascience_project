"""Measure the ranking headroom of the current hybrid's candidate lists."""

import argparse
from pathlib import Path

import numpy as np
import torch

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data
from content_hybrid import item_cf_matrices, item_profiles, predict_hybrid, user_profiles
from lightgcn import LightGCN, build_graph, fingerprint, load_split, pairs_array, recall_at_20, save_json


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "validation-file", "checkpoint", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    pairs = pairs_array(train)
    split_hash = fingerprint(pairs_array(validation))
    data_hash = fingerprint(pairs_array(data))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if (checkpoint["model"] != "lightgcn" or config.get("item_bias", False)
            or checkpoint["split_hash"] != split_hash or checkpoint["data_hash"] != data_hash):
        raise ValueError("A matching bias-free LightGCN validation checkpoint is required")
    model = LightGCN(NUM_USERS, NUM_ITEMS, config["embedding_dim"], config["layers"],
                     build_graph(pairs, NUM_USERS, NUM_ITEMS, device)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    features, _ = item_profiles(args.data_dir / "item_meta.jsonl")
    profiles = user_profiles(features, pairs, None, None)
    users = sorted(user for user, targets in validation.items() if targets)
    item_cf = item_cf_matrices(pairs)
    top20 = predict_hybrid(model, features, profiles, train, users, (0.15,), 1024,
                           item_cf=item_cf)[0.15]
    candidates = predict_hybrid(model, features, profiles, train, users, (0.15,), 1024,
                                item_cf=item_cf, top_k=200)[0.15]
    baseline = recall_at_20(users, top20, validation)
    target_count = sum(len(validation[user]) for user in users)
    results = []
    for k in (100, 200):
        hits = [len(validation[user].intersection(items[:k])) for user, items in zip(users, candidates, strict=True)]
        oracle_hits = sum(min(TOP_K, count) for count in hits)
        results.append({
            "candidate_k": k, "candidate_hits": sum(hits),
            "target_coverage": sum(hits) / target_count,
            "users_with_positive_candidate": sum(count > 0 for count in hits),
            "oracle_hits_at_20": oracle_hits,
            "oracle_recall_at_20": oracle_hits / baseline["validation_denominator"],
        })
    args.output_dir.mkdir(parents=True)
    np.savez(args.output_dir / "candidates.npz", users=np.asarray(users, dtype=np.int32),
             item_ids=np.asarray(candidates, dtype=np.int32))
    save_json(args.output_dir / "metrics.json", {
        "split_hash": split_hash, "data_hash": data_hash, "validation_users": len(users),
        "validation_targets": target_count, "baseline": baseline, "results": results,
    })


if __name__ == "__main__":
    main()
