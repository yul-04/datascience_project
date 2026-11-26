"""Evaluate title/category TF-IDF blended with a LightGCN validation checkpoint."""

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data, write_csv
from lightgcn import LightGCN, build_graph, fingerprint, load_split, pairs_array
from lightgcn import positive_int, recall_at_20, save_json

CONTENT_WEIGHTS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0)
ITEM_CF_WEIGHTS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 1.0)
ITEM_CF_SHRINKAGE = 10
MILLISECONDS_PER_DAY = 86_400_000
TITLE_WORD = re.compile(r"[^\W_]+")


def normalize_rows(matrix):
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    scales = np.divide(1, norms, out=np.zeros_like(norms), where=norms > 0)
    return matrix.multiply(scales[:, None]).tocsr()


def item_profiles(path):
    vocabulary = {}
    seen_ids = set()
    rows, columns, counts = [], [], []
    with path.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            item_id = item["item_id"]
            if not 0 <= item_id < NUM_ITEMS or item_id in seen_ids:
                raise ValueError(f"Invalid or duplicate metadata item_id: {item_id}")
            seen_ids.add(item_id)
            title = (item.get("title") or "").casefold()
            terms = Counter(f"title:{word}" for word in TITLE_WORD.findall(title))
            path_parts = []
            for category in item.get("categories") or []:
                path_parts.append(category.strip().casefold())
                terms["category:" + " > ".join(path_parts)] = 1
            for term, count in terms.items():
                rows.append(item_id)
                columns.append(vocabulary.setdefault(term, len(vocabulary)))
                counts.append(count)
    matrix = csr_matrix(
        (np.asarray(counts, dtype=np.float32), (rows, columns)),
        shape=(NUM_ITEMS, len(vocabulary)),
    )
    df = np.bincount(np.asarray(columns, dtype=np.int64), minlength=len(vocabulary))
    idf = (np.log((1 + NUM_ITEMS) / (1 + df)) + 1).astype(np.float32)
    return normalize_rows(matrix.multiply(idf)), len(seen_ids)


def standardize_unseen(scores, mask, unseen_counts):
    scores.masked_fill_(mask, 0)
    mean = scores.sum(dim=1, keepdim=True) / unseen_counts
    scores.sub_(mean).masked_fill_(mask, 0)
    scale = (scores.square().sum(dim=1, keepdim=True) / unseen_counts).sqrt()
    return scores.div_(scale.clamp_min(1e-8))


def training_ages(path, train, pairs):
    timestamps = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            user, item = int(row["user_id"]), int(row["item_id"])
            if item in train[user]:
                key = (user, item)
                timestamp = int(row["timestamp"])
                timestamps[key] = max(timestamps.get(key, timestamp), timestamp)
    times = np.fromiter((timestamps[(u, i)] for u, i in pairs), dtype=np.int64, count=len(pairs))
    latest = np.full(NUM_USERS, np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(latest, pairs[:, 0], times)
    return (latest[pairs[:, 0]] - times) / MILLISECONDS_PER_DAY


def user_profiles(item_features, pairs, ages, half_life):
    interaction_weights = (
        np.exp2(-ages / half_life).astype(np.float32) if half_life is not None
        else np.ones(len(pairs), dtype=np.float32)
    )
    interactions = csr_matrix(
        (interaction_weights, (pairs[:, 0], pairs[:, 1])),
        shape=(NUM_USERS, NUM_ITEMS),
    )
    return normalize_rows(interactions @ item_features)


def item_cf_matrices(pairs):
    interactions = csr_matrix(
        (np.ones(len(pairs), dtype=np.float32), (pairs[:, 0], pairs[:, 1])),
        shape=(NUM_USERS, NUM_ITEMS),
    )
    similarity = (interactions.T @ interactions).tocsr()
    support = similarity.diagonal()
    similarity.setdiag(0)
    similarity.eliminate_zeros()
    for item in range(NUM_ITEMS):
        start, end = similarity.indptr[item:item + 2]
        counts = similarity.data[start:end]
        neighbors = similarity.indices[start:end]
        counts *= counts / (
            np.sqrt(support[item] * support[neighbors]) * (counts + ITEM_CF_SHRINKAGE)
        )
    return interactions, similarity


def analyze_item_cf(output_dir, users, predictions, train, validation, pairs):
    history_groups = {}
    popularity_groups = {}
    support = np.bincount(pairs[:, 1], minlength=NUM_ITEMS)
    rows = []
    for user, base, blended in zip(users, predictions[0.0], predictions[0.20], strict=True):
        targets = validation[user]
        base_hits = targets.intersection(base)
        blended_hits = targets.intersection(blended)
        gained = blended_hits - base_hits
        lost = base_hits - blended_hits
        rows.append((user, " ".join(map(str, base)), " ".join(map(str, blended)),
                     " ".join(map(str, sorted(gained))), " ".join(map(str, sorted(lost)))))

        history_size = len(train[user])
        history_label = "1–9" if history_size < 10 else "10–19" if history_size < 20 else "20–39" if history_size < 40 else "40+"
        group = history_groups.setdefault(history_label, Counter())
        group.update(users=1, targets=len(targets), recall_denominator=min(TOP_K, len(targets)),
                     base_hits=len(base_hits), blended_hits=len(blended_hits),
                     gained=len(gained), lost=len(lost))
        for item in targets:
            count = support[item]
            label = "0–4" if count < 5 else "5–19" if count < 20 else "20–99" if count < 100 else "100+"
            popularity_groups.setdefault(label, Counter()).update(
                targets=1, base_hits=int(item in base_hits), blended_hits=int(item in blended_hits),
                gained=int(item in gained), lost=int(item in lost),
            )

    write_csv(output_dir / "predictions.csv",
              ("user_id", "base_top20", "item_cf_20_top20", "gained_items", "lost_items"), rows)
    total = sum(history_groups.values(), Counter())
    if total["blended_hits"] - total["base_hits"] != total["gained"] - total["lost"]:
        raise ValueError("Item-item CF hit counts do not reconcile")
    save_json(output_dir / "analysis.json", {
        "total": total,
        "user_groups_by_training_history_size": history_groups,
        "item_groups_by_training_interaction_count": popularity_groups,
    })


@torch.no_grad()
def predict_hybrid(model, item_features, user_features, train, users, weights, batch_size,
                   item_bias_scale=1.0, item_cf=None, fixed_item_cf_weight=None):
    item_features_t = item_features.T.tocsr()
    if model is None:
        device = torch.device("cuda")
    else:
        user_vectors, item_vectors = model()
        device = user_vectors.device
    predictions = {weight: [] for weight in weights}
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        if model is not None:
            indices = torch.tensor(batch, device=device)
            collaborative = user_vectors[indices] @ item_vectors.T
            if model.item_bias is not None:
                collaborative.add_(model.item_bias, alpha=item_bias_scale)
        content = torch.from_numpy((user_features[batch] @ item_features_t).toarray()).to(device)
        mask = torch.zeros_like(content, dtype=torch.bool)
        rows, items = [], []
        for row, user in enumerate(batch):
            rows.extend([row] * len(train[user]))
            items.extend(train[user])
        mask[torch.tensor(rows, device=device), torch.tensor(items, device=device)] = True
        unseen_counts = (~mask).sum(dim=1, keepdim=True)
        if model is not None:
            collaborative_z = standardize_unseen(collaborative.clone(), mask, unseen_counts)
        content_z = standardize_unseen(content, mask, unseen_counts)
        if item_cf is not None:
            interactions, similarity = item_cf
            cf_scores = torch.from_numpy((interactions[batch] @ similarity).toarray()).to(device)
            cf_scores = standardize_unseen(cf_scores, mask, unseen_counts)
            if model is not None and fixed_item_cf_weight is None:
                hybrid = collaborative_z.lerp(content_z, 0.35)
        for weight in weights:
            # Use the original scores for the checkpoint-only control.
            if model is None:
                scores = content_z.lerp(cf_scores, weight)
            elif item_cf is not None:
                if fixed_item_cf_weight is None:
                    scores = hybrid.lerp(cf_scores, weight)
                else:
                    scores = collaborative_z.lerp(content_z, weight).lerp(cf_scores, fixed_item_cf_weight)
            else:
                scores = collaborative.clone() if weight == 0 else collaborative_z.lerp(content_z, weight)
            scores.masked_fill_(mask, -torch.inf)
            predictions[weight].extend(scores.topk(TOP_K, dim=1).indices.cpu().tolist())
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation-file", type=Path)
    mode.add_argument("--content-weight", type=float, help="Blend weight for full-data submission")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=positive_int, default=1024)
    parser.add_argument("--half-life-days", type=positive_int, nargs="+",
                        help="Recency half-lives for validation, or one half-life for submission")
    parser.add_argument("--item-bias-scales", type=float, nargs="+",
                        help="Compare item bias strengths at 35%% content weight in validation")
    parser.add_argument("--item-cf", action="store_true",
                        help="Evaluate item-item CF alone and blended with the existing hybrid")
    parser.add_argument("--analyze-item-cf", action="store_true",
                        help="Save per-user predictions and hit changes for the 20%% blend")
    parser.add_argument("--item-cf-weight", type=float,
                        help="Item-item CF blend weight for full-data submission")
    parser.add_argument("--tune-content-with-item-cf", action="store_true",
                        help="Compare content weights at a fixed 15%% item-item CF weight")
    parser.add_argument("--without-lightgcn", action="store_true",
                        help="Evaluate mixtures of content and item-item CF in validation")
    args = parser.parse_args()
    if args.without_lightgcn and (
        not args.validation_file or args.item_cf or args.half_life_days
        or args.item_bias_scales or args.tune_content_with_item_cf
    ):
        parser.error("--without-lightgcn requires standard validation mode")
    if args.content_weight is not None and not 0 <= args.content_weight <= 1:
        parser.error("--content-weight must be between 0 and 1")
    if not args.validation_file and args.half_life_days and len(args.half_life_days) != 1:
        parser.error("Submission requires a single half-life")
    if args.item_bias_scales is not None and (
        not args.validation_file or args.half_life_days
        or any(not np.isfinite(scale) or scale < 0 for scale in args.item_bias_scales)
    ):
        parser.error("--item-bias-scales requires validation without recency and finite nonnegative scales")
    if args.item_cf and (not args.validation_file or args.half_life_days or args.item_bias_scales):
        parser.error("--item-cf requires validation with uniform profile weights and no bias sweep")
    if args.analyze_item_cf and not args.item_cf:
        parser.error("--analyze-item-cf requires --item-cf")
    if args.tune_content_with_item_cf and (
        not args.validation_file or args.item_cf or args.half_life_days or args.item_bias_scales
    ):
        parser.error("--tune-content-with-item-cf requires the standard validation mode")
    if args.item_cf_weight is not None and (
        args.content_weight != 0.35 or args.half_life_days or not 0 <= args.item_cf_weight <= 1
    ):
        parser.error("--item-cf-weight requires submission with 35% content weight, no recency, and a weight from 0 to 1")

    start = time.perf_counter()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["model"] != "lightgcn":
        raise ValueError("A LightGCN checkpoint is required")
    if bool(checkpoint["split_hash"]) != bool(args.validation_file):
        raise ValueError("Use a validation checkpoint for evaluation or a full-data checkpoint for submission")
    interactions, test_users, _ = load_data(args.data_dir)
    if fingerprint(pairs_array(interactions)) != checkpoint["data_hash"]:
        raise ValueError("Data differs from the checkpoint")
    if args.validation_file:
        train, validation = load_split(interactions, args.validation_file, seed=42, fraction=0.1)
        if fingerprint(pairs_array(validation)) != checkpoint["split_hash"]:
            raise ValueError("Validation split differs from the checkpoint")
        users = sorted(user for user, items in validation.items() if items)
        weights = (0.0, 0.35) if args.half_life_days else CONTENT_WEIGHTS
    else:
        train, users, weights = interactions, test_users, (args.content_weight,)
    pairs = pairs_array(train)
    config = checkpoint["config"]
    if args.item_bias_scales is not None and not config.get("item_bias", False):
        parser.error("--item-bias-scales requires a checkpoint trained with item bias")
    model = None
    if not args.without_lightgcn:
        graph = build_graph(pairs, NUM_USERS, NUM_ITEMS, device)
        model = LightGCN(
            NUM_USERS, NUM_ITEMS, config["embedding_dim"], config["layers"], graph,
            item_bias=config.get("item_bias", False),
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
    features, metadata_items = item_profiles(args.data_dir / "item_meta.jsonl")
    half_lives = args.half_life_days or [None]
    if args.validation_file and args.half_life_days:
        half_lives = [None, *dict.fromkeys(half_lives)]
    ages = training_ages(args.data_dir / "train.csv", train, pairs) if args.half_life_days else None
    metrics = {
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": checkpoint["epoch"],
        "item_bias": config.get("item_bias", False),
        "split_hash": checkpoint["split_hash"], "data_hash": checkpoint["data_hash"],
        "metadata_items": metadata_items, "nonempty_item_profiles": int((features.getnnz(axis=1) > 0).sum()),
        "feature_count": features.shape[1],
    }
    if args.without_lightgcn:
        profiles = user_profiles(features, pairs, None, None)
        # Include the original CF-to-content ratio after dropping LightGCN.
        relative_cf_weight = 0.15 / (0.15 + 0.85 * 0.35)
        cf_weights = (0.0, 0.15, 0.25, relative_cf_weight, 0.5, 0.65, 0.8, 0.9, 1.0)
        predictions = predict_hybrid(
            None, features, profiles, train, users, cf_weights, args.batch_size,
            item_cf=item_cf_matrices(pairs),
        )
        results = [
            {"item_cf_weight": weight, **recall_at_20(users, predictions[weight], validation)}
            for weight in cf_weights
        ]
        metrics.update(lightgcn_used=False, item_cf_shrinkage=ITEM_CF_SHRINKAGE,
                       best=max(results, key=lambda row: row["recall_at_20"]), results=results)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for result in results:
            print(json.dumps(result), flush=True)
    elif args.tune_content_with_item_cf:
        profiles = user_profiles(features, pairs, None, None)
        content_weights = (0.0, 0.15, 0.25, 0.35, 0.45)
        predictions = predict_hybrid(
            model, features, profiles, train, users, content_weights, args.batch_size,
            item_cf=item_cf_matrices(pairs), fixed_item_cf_weight=0.15,
        )
        results = [
            {"content_weight_in_base": weight, **recall_at_20(users, predictions[weight], validation)}
            for weight in content_weights
        ]
        metrics.update(item_cf_weight=0.15, item_cf_shrinkage=ITEM_CF_SHRINKAGE,
                       best=max(results, key=lambda row: row["recall_at_20"]), results=results)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for result in results:
            print(json.dumps(result), flush=True)
    elif args.item_cf:
        profiles = user_profiles(features, pairs, None, None)
        predictions = predict_hybrid(
            model, features, profiles, train, users, ITEM_CF_WEIGHTS, args.batch_size,
            item_cf=item_cf_matrices(pairs),
        )
        results = [
            {"item_cf_weight": weight, **recall_at_20(users, predictions[weight], validation)}
            for weight in ITEM_CF_WEIGHTS
        ]
        metrics.update(
            base_content_weight=0.35, item_cf_shrinkage=ITEM_CF_SHRINKAGE,
            best=max(results, key=lambda row: row["recall_at_20"]), results=results,
        )
        args.output_dir.mkdir(parents=True, exist_ok=False)
        if args.analyze_item_cf:
            analyze_item_cf(args.output_dir, users, predictions, train, validation, pairs)
        for result in results:
            print(json.dumps(result), flush=True)
    elif args.item_bias_scales is not None:
        profiles = user_profiles(features, pairs, None, None)
        results = []
        for scale in dict.fromkeys((1.0, *args.item_bias_scales)):
            blend_weights = (0.0, 0.35) if scale == 1.0 else (0.35,)
            predictions = predict_hybrid(
                model, features, profiles, train, users, blend_weights, args.batch_size,
                item_bias_scale=scale,
            )
            if scale == 1.0 and recall_at_20(users, predictions[0.0], validation)["recall_at_20"] != checkpoint["recall_at_20"]:
                raise ValueError("Checkpoint-only control did not reproduce the original validation score")
            result = {
                "item_bias_scale": scale, "content_weight": 0.35,
                **recall_at_20(users, predictions[0.35], validation),
            }
            results.append(result)
            print(json.dumps(result), flush=True)
        metrics.update(best=max(results, key=lambda row: row["recall_at_20"]), results=results)
        args.output_dir.mkdir(parents=True, exist_ok=False)
    elif args.validation_file:
        results = []
        for half_life in half_lives:
            profiles = user_profiles(features, pairs, ages, half_life)
            blend_weights = (0.35,) if half_life else weights
            predictions = predict_hybrid(model, features, profiles, train, users, blend_weights, args.batch_size)
            for weight in blend_weights:
                result = {"content_weight": weight, **recall_at_20(users, predictions[weight], validation)}
                if args.half_life_days:
                    result["half_life_days"] = half_life
                results.append(result)
                print(json.dumps(result), flush=True)
        if results[0]["recall_at_20"] != checkpoint["recall_at_20"]:
            raise ValueError("Checkpoint-only control did not reproduce the original validation score")
        metrics.update(best=max(results, key=lambda row: row["recall_at_20"]), results=results)
        args.output_dir.mkdir(parents=True, exist_ok=False)
    else:
        half_life = half_lives[0]
        profiles = user_profiles(features, pairs, ages, half_life)
        prediction_weight = args.content_weight
        item_cf = None
        if args.item_cf_weight is not None:
            prediction_weight = args.item_cf_weight
            item_cf = item_cf_matrices(pairs)
            metrics.update(item_cf_weight=prediction_weight, item_cf_shrinkage=ITEM_CF_SHRINKAGE)
        predictions = predict_hybrid(
            model, features, profiles, train, users, (prediction_weight,), args.batch_size,
            item_cf=item_cf,
        )
        rows = []
        for user, items in zip(users, predictions[prediction_weight], strict=True):
            if len(items) != TOP_K or len(set(items)) != TOP_K or set(items) & train[user]:
                raise ValueError(f"Invalid Top-20 recommendations for user {user}")
            rows.append((user, " ".join(map(str, items))))
        args.output_dir.mkdir(parents=True, exist_ok=False)
        submission = args.output_dir / "submission.csv"
        temporary = submission.with_suffix(".csv.tmp")
        write_csv(temporary, ("user_id", "item_id"), rows)
        temporary.replace(submission)
        metrics.update(content_weight=args.content_weight, submission_users=len(rows))
        if half_life:
            metrics["half_life_days"] = half_life
        print(f"Submission saved to {submission}", flush=True)
    metrics["elapsed_seconds"] = time.perf_counter() - start
    save_json(args.output_dir / "metrics.json", metrics)


if __name__ == "__main__":
    main()
