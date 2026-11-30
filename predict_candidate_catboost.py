"""Score the full-data candidate union with the validated CatBoost fold models."""

import argparse
import csv
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker

from baseline import NUM_ITEMS, TOP_K, load_data, write_csv
from candidate_pool import CONTEXT_SCORE_NAMES, PURCHASE_SIMILARITY_NAMES
from lightgcn import fingerprint, pairs_array, save_json
from rank_candidate_union import FEATURES, SOURCE_NAMES, candidate_features
from ranker_context import JOINT_FEATURES, METADATA_FEATURES, PURCHASE_FEATURES, RankerContext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "pool-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--unchanged-pool-reference", type=Path)
    parser.add_argument("--main-category", action="store_true",
                        help="Use fold models trained with main_category_history_share")
    args = parser.parse_args()
    import json

    train, test_users, _ = load_data(args.data_dir)
    users = list(test_users)
    pairs = pairs_array(train)
    data_hash = fingerprint(pairs)
    for directory in (args.pool_dir, args.pool_dir / "context"):
        record = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if record["split_hash"] is not None or record["data_hash"] != data_hash:
            raise ValueError("A matching full-data candidate pool is required")
    with np.load(args.pool_dir / "candidates.npz") as saved:
        if not np.array_equal(saved["users"], users):
            raise ValueError("Unexpected full-data candidate users")
        arrays = {name: saved[name] for name in ("baseline", *SOURCE_NAMES)}
        if "ensemble_extra" in saved.files:
            arrays["extra_candidates"] = saved["ensemble_extra"]
    reference = None
    affected = None
    if args.unchanged_pool_reference:
        if "extra_candidates" not in arrays:
            raise ValueError("Selective ranking requires an expanded pool")
        with args.unchanged_pool_reference.open(encoding="utf-8-sig", newline="") as source:
            reference = [(int(row["user_id"]), list(map(int, row["item_id"].split())))
                         for row in csv.DictReader(source)]
        if [user for user, _ in reference] != users:
            raise ValueError("Reference submission users do not match")
        affected = np.asarray([
            bool(set(extra).difference(*sources))
            for extra, sources in zip(arrays["extra_candidates"],
                                      zip(*(arrays[name] for name in SOURCE_NAMES), strict=True), strict=True)
        ])
    score_names = (*SOURCE_NAMES, "ensemble")
    context_names = (*CONTEXT_SCORE_NAMES, *PURCHASE_SIMILARITY_NAMES)
    extra = (*score_names, *(f"{name}_gap" for name in score_names), *context_names)
    with np.load(args.pool_dir / "scores.npz") as saved:
        if not np.array_equal(saved["users"], users):
            raise ValueError("Unexpected full-data score users")
        scores = {name: saved[name] for name in ("items", *extra) if name not in context_names}
    with np.load(args.pool_dir / "context" / "scores.npz") as saved:
        if not np.array_equal(saved["users"], users) or not np.array_equal(saved["items"], scores["items"]):
            raise ValueError("Context scores are misaligned")
        scores.update({name: saved[name] for name in context_names})

    support = np.bincount(pairs[:, 1], minlength=NUM_ITEMS)
    context = RankerContext(args.data_dir, train, pairs, support)
    expected_features = (*FEATURES, *extra, *PURCHASE_FEATURES, *METADATA_FEATURES, *JOINT_FEATURES)
    if args.main_category:
        from additional_ranker_context import CatalogRankerContext

        context = CatalogRankerContext(context, args.data_dir, train, main_category_only=True)
        expected_features = (*expected_features, "main_category_history_share")
    models = [CatBoostRanker().load_model(str(path)) for path in args.models]
    if any(tuple(model.feature_names_) != expected_features for model in models):
        raise ValueError("CatBoost model features do not match the validated recipe")
    # Feature construction accepts labels for validation. At inference the groups have empty targets.
    items, features, _ = candidate_features(
        arrays, users, train, {user: set() for user in users}, support, scores, extra, context,
    )
    del scores
    rows = []
    for start in range(0, len(users), 256):
        stop = min(start + 256, len(users))
        batch = np.concatenate(features[start:stop])
        predictions = sum(model.predict(batch, thread_count=8) for model in models) / len(models)
        offset = 0
        for index in range(start, stop):
            end = offset + len(items[index])
            order = np.argsort(-predictions[offset:end], kind="stable")[:TOP_K]
            recommendations = (reference[index][1] if reference is not None and not affected[index]
                               else items[index][order])
            user = users[index]
            if len(set(recommendations)) != TOP_K or set(recommendations) & train[user]:
                raise ValueError(f"Invalid recommendations for user {user}")
            rows.append((user, " ".join(map(str, recommendations))))
            offset = end
    args.output_dir.mkdir(parents=True, exist_ok=False)
    submission = args.output_dir / "submission.csv"
    temporary = submission.with_suffix(".csv.tmp")
    write_csv(temporary, ("user_id", "item_id"), rows)
    temporary.replace(submission)
    save_json(args.output_dir / "metrics.json", {
        "data_hash": data_hash, "models": [str(path) for path in args.models], "combination": "mean_score",
        "features": expected_features, "submission_users": len(rows),
        **({"users_with_added_candidates": int(affected.sum())} if affected is not None else {}),
    })
    print(f"Submission saved to {submission}", flush=True)


if __name__ == "__main__":
    main()
