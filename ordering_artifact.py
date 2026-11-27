"""Evaluate a review-order neighborhood against shuffled user positions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data, write_csv
from content_hybrid import binary_interactions, item_cf_matrices, item_profiles, predict_hybrid, user_profiles
from lightgcn import LightGCN, build_graph, fingerprint, load_split, pairs_array, recall_at_20, save_json
from mult_vae import MultVAE


def review_user_order(path, data, train):
    seen = set()
    ordered = {}
    rows = 0
    with path.open(encoding="utf-8-sig") as reviews:
        for line in reviews:
            review = json.loads(line)
            user, item = int(review["user_id"]), int(review["item_id"])
            if user not in data or item not in data[user]:
                raise ValueError(f"Review pair ({user}, {item}) is absent from train.csv")
            rows += 1
            seen.add((user, item))
            if item in train[user]:
                ordered.setdefault(user, None)
    if len(seen) != sum(map(len, data.values())) or rows != len(seen):
        raise ValueError("Review and train pairs do not have a one-to-one correspondence")
    if len(ordered) != len(train):
        raise ValueError("Some users have no training review position")
    return np.asarray(list(ordered)), rows


def neighbor_scores(order, interactions, radius, taste_boosts=()):
    positions = np.full(NUM_USERS, -1, dtype=np.int64)
    positions[order] = np.arange(len(order))
    offsets = np.r_[np.arange(-radius, 0), np.arange(1, radius + 1)]
    neighbors = positions[order, None] + offsets
    valid = (neighbors >= 0) & (neighbors < len(order))
    neighbor_users = order[neighbors[valid]]
    degree = np.diff(interactions.indptr)
    distance = np.broadcast_to(np.abs(offsets), neighbors.shape)[valid]
    weights = (1 / np.sqrt(distance * degree[neighbor_users])).astype(np.float32)
    source_users = np.broadcast_to(order[:, None], neighbors.shape)[valid]

    def score(edge_weights):
        neighborhood = csr_matrix(
            (edge_weights, (source_users, neighbor_users)), shape=(NUM_USERS, NUM_USERS),
        )
        return (neighborhood @ interactions).tocsr()

    if not taste_boosts:
        return score(weights)
    cosine = np.zeros(len(weights), dtype=np.float32)
    for start in range(0, len(weights), 16384):
        part = slice(start, start + 16384)
        left, right = source_users[part], neighbor_users[part]
        overlap = interactions[left].multiply(interactions[right]).sum(axis=1).A1
        cosine[part] = overlap / np.sqrt(degree[left] * degree[right])
    return {
        boost: score(weights * (1 + boost * cosine))
        for boost in taste_boosts
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "checkpoint", "vae-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation-file", type=Path)
    mode.add_argument("--submit", action="store_true")
    parser.add_argument("--baseline-metrics", type=Path)
    parser.add_argument("--fine-grid", action="store_true",
                        help="Compare radii 8–32 and blend weights 2.5–10% in validation")
    parser.add_argument("--taste-grid", action="store_true",
                        help="Compare shared-item cosine boosts with radius 16")
    parser.add_argument("--review-blend", action="store_true",
                        help="Validate review TF-IDF on top of the existing ordering blend")
    args = parser.parse_args()
    if args.validation_file and args.baseline_metrics is None:
        parser.error("--baseline-metrics is required for validation")
    if args.fine_grid and args.submit:
        parser.error("--fine-grid requires validation")
    if args.taste_grid and (args.submit or args.fine_grid):
        parser.error("--taste-grid requires validation without --fine-grid")
    if args.review_blend and (args.submit or args.fine_grid or args.taste_grid):
        parser.error("--review-blend requires standard validation mode")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    data, test_users, _ = load_data(args.data_dir)
    train, validation = (load_split(data, args.validation_file, 42, 0.1)
                         if args.validation_file else (data, {}))
    pairs = pairs_array(train)
    split_hash = fingerprint(pairs_array(validation)) if args.validation_file else None
    data_hash = fingerprint(pairs_array(data))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    vae_metrics = json.loads((args.vae_dir / "metrics.json").read_text(encoding="utf-8"))
    if any(r["split_hash"] != split_hash or r["data_hash"] != data_hash
           for r in (checkpoint, vae_metrics)):
        raise ValueError("Checkpoints do not match the selected data split")
    if checkpoint["model"] != "lightgcn" or config.get("item_bias", False):
        raise ValueError("A bias-free LightGCN checkpoint is required")
    lightgcn = LightGCN(NUM_USERS, NUM_ITEMS, config["embedding_dim"], config["layers"],
                        build_graph(pairs, NUM_USERS, NUM_ITEMS, device)).to(device)
    lightgcn.load_state_dict(checkpoint["state_dict"])
    lightgcn.eval()
    vae = MultVAE().to(device)
    vae_file = "final.pt" if args.submit else "best.pt"
    vae.load_state_dict(torch.load(args.vae_dir / vae_file, map_location="cpu", weights_only=True))
    vae.eval()
    features, _ = item_profiles(args.data_dir / "item_meta.jsonl")
    profiles = user_profiles(features, pairs, None, None)
    interactions = binary_interactions(pairs)
    order, review_rows = review_user_order(args.data_dir / "train_reviews.jsonl", data, train)
    if args.submit:
        source = "original_16"
        selected = (source, 0.05)
        predictions = predict_hybrid(
            lightgcn, features, profiles, train, test_users, (selected,), 1024,
            item_cf=item_cf_matrices(pairs), mult_vae=vae,
            ordering_scores={source: neighbor_scores(order, interactions, 16)},
        )[selected]
        rows = []
        for user, items in zip(test_users, predictions, strict=True):
            if len(items) != TOP_K or len(set(items)) != TOP_K or set(items) & train[user]:
                raise ValueError(f"Invalid Top-20 recommendations for user {user}")
            rows.append((user, " ".join(map(str, items))))
        args.output_dir.mkdir(parents=True)
        submission = args.output_dir / "submission.csv"
        temporary = submission.with_suffix(".csv.tmp")
        write_csv(temporary, ("user_id", "item_id"), rows)
        temporary.replace(submission)
        save_json(args.output_dir / "metrics.json", {
            "data_hash": data_hash, "split_hash": split_hash,
            "review_rows": review_rows, "ordered_users": len(order),
            "ordering_weight": selected[1], "ordering_radius": 16,
            "base_mult_vae_weight": 0.025, "lightgcn_epoch": checkpoint["epoch"],
            "mult_vae_epoch": vae_metrics["results"][-1]["epoch"], "submission_users": len(rows),
        })
        print(f"Submission saved to {submission}", flush=True)
        return
    baseline = json.loads(args.baseline_metrics.read_text(encoding="utf-8"))
    if baseline["split_hash"] != split_hash or baseline["data_hash"] != data_hash:
        raise ValueError("Baseline metrics do not match the validation data")
    if args.review_blend:
        from review_tfidf import review_features

        review_items, included, excluded = review_features(args.data_dir / "train_reviews.jsonl", train)
        if included != len(pairs) or excluded != sum(map(len, validation.values())):
            raise ValueError("Review counts do not match the selected split")
        review_users = user_profiles(review_items, pairs, None, None)
        review_dense = torch.from_numpy(review_items.toarray()).to(device)
        users = sorted(user for user, items in validation.items() if items)
        predictions = predict_hybrid(
            lightgcn, features, profiles, train, users, (0.0, 0.025, 0.05, 0.075, 0.10, 1.0), 1024,
            item_cf=item_cf_matrices(pairs), mult_vae=vae,
            ordering_scores={"original_16": neighbor_scores(order, interactions, 16)},
            review_vectors=(review_users, review_dense),
        )
        expected = next(r for r in baseline["results"] if r["order"] == "original_16" and r["weight"] == 0.05)
        control = recall_at_20(users, predictions[0.0], validation)
        if control["recall_at_20"] != expected["recall_at_20"]:
            raise ValueError("The zero-weight control did not reproduce the ordering baseline")
        results = [
            {"review_weight": weight, **recall_at_20(users, items, validation)}
            for weight, items in predictions.items()
        ]
        args.output_dir.mkdir(parents=True)
        save_json(args.output_dir / "metrics.json", {
            "split_hash": split_hash, "data_hash": data_hash, "training_reviews": included,
            "excluded_validation_reviews": excluded, "results": results,
        })
        for result in results:
            print(json.dumps(result), flush=True)
        return
    if args.taste_grid:
        boosts = neighbor_scores(order, interactions, 16, taste_boosts=(0, 4, 12, 32))
        sources = {"original_16": boosts.pop(0)}
        sources.update({f"taste_16_{boost}": scores for boost, scores in boosts.items()})
        weights = (0.05, 0.075, 0.10)
    else:
        radii = (8, 16, 24, 32) if args.fine_grid else (4, 16, 64)
        weights = (0.025, 0.05, 0.075, 0.10) if args.fine_grid else (0.05, 0.15, 0.30, 1.0)
        sources = {f"original_{radius}": neighbor_scores(order, interactions, radius) for radius in radii}
        if not args.fine_grid:
            shuffled = np.random.default_rng(42).permutation(order)
            sources["shuffled_16"] = neighbor_scores(shuffled, interactions, 16)
    candidates = [("original_16", 0.0)]
    candidates.extend((source, weight) for source in sources for weight in weights)
    users = sorted(user for user, items in validation.items() if items)
    predictions = predict_hybrid(
        lightgcn, features, profiles, train, users, candidates, 1024,
        item_cf=item_cf_matrices(pairs), mult_vae=vae, ordering_scores=sources,
    )
    control = predictions[candidates[0]]
    results = []
    for (source, weight), items in predictions.items():
        gained, lost = 0, 0
        for user, before, after in zip(users, control, items, strict=True):
            base_hits = validation[user].intersection(before)
            new_hits = validation[user].intersection(after)
            gained += len(new_hits - base_hits)
            lost += len(base_hits - new_hits)
        results.append({
            "order": source, "weight": weight, **recall_at_20(users, items, validation),
            "gained_hits": gained, "lost_hits": lost,
        })
    expected = next(row for row in baseline["results"] if row["mult_vae_weight"] == 0.025)
    if results[0]["recall_at_20"] != expected["recall_at_20"]:
        raise ValueError(f"Control does not reproduce the existing ensemble: {results[0]}")
    args.output_dir.mkdir(parents=True)
    save_json(args.output_dir / "metrics.json", {
        "data_hash": data_hash, "split_hash": split_hash, "review_rows": review_rows,
        "ordered_users": len(order), "shuffle_seed": None if args.fine_grid or args.taste_grid else 42,
        "base_mult_vae_weight": 0.025, "results": results,
    })
    for result in results:
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
