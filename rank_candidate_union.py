"""Cross-fit LambdaRank over the full union of independent candidates."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from baseline import NUM_ITEMS, TOP_K, load_data
from lightgcn import fingerprint, load_split, pairs_array, recall_at_20, save_json


SOURCE_NAMES = ("graph", "item_cf", "ease", "ordering")
FEATURES = ("graph_rank", "item_cf_rank", "ease_rank", "ordering_rank", "baseline_rank",
            "source_count", "rrf_score", "item_support", "user_history_count")


def candidate_features(arrays, users, train, validation, support):
    source_arrays = [arrays[name] for name in SOURCE_NAMES]
    baseline = arrays["baseline"]
    depth = baseline.shape[1]
    item_groups = []
    feature_groups = []
    label_groups = []
    for index, user in enumerate(users):
        sources = [source[index] for source in source_arrays]
        items = np.unique(np.concatenate(sources))
        ranks = np.full((len(items), len(sources) + 1), depth + 1, dtype=np.float32)
        for column, row in enumerate(sources):
            ranks[np.searchsorted(items, row), column] = np.arange(1, len(row) + 1)
        common, positions, prior_positions = np.intersect1d(items, baseline[index], return_indices=True)
        if len(common):
            ranks[positions, -1] = prior_positions + 1
        present = ranks[:, :len(sources)] <= depth
        features = np.column_stack((
            ranks, present.sum(axis=1), (present / (60 + ranks[:, :len(sources)])).sum(axis=1),
            support[items], np.full(len(items), len(train[user])),
        )).astype(np.float32)
        labels = np.isin(items, list(validation[user])).astype(np.int8)
        item_groups.append(items)
        feature_groups.append(features)
        label_groups.append(labels)
    return item_groups, feature_groups, label_groups


def crossfit(users, items, features, labels, output_dir):
    rng = np.random.default_rng(123)
    folds = rng.permutation(len(users)) % 2
    ranked = np.empty((len(users), TOP_K), dtype=np.int32)
    records = []
    positive = np.asarray([row.any() for row in labels])
    for fold in (0, 1):
        training = np.flatnonzero((folds != fold) & positive)
        held_out = np.flatnonzero(folds == fold)
        dataset = lgb.Dataset(
            np.concatenate([features[i] for i in training]),
            label=np.concatenate([labels[i] for i in training]),
            group=[len(items[i]) for i in training], feature_name=list(FEATURES),
        )
        model = lgb.train({
            "objective": "lambdarank", "lambdarank_truncation_level": 23, "learning_rate": 0.05,
            "num_leaves": 15, "min_data_in_leaf": 100, "num_threads": 8, "verbosity": -1,
            "seed": 42, "deterministic": True, "force_col_wise": True,
        }, dataset, num_boost_round=120)
        model.save_model(str(output_dir / f"ranker_fold{fold}.txt"))
        for start in range(0, len(held_out), 256):
            batch = held_out[start:start + 256]
            predictions = model.predict(np.concatenate([features[i] for i in batch]), num_threads=8)
            offset = 0
            for i in batch:
                end = offset + len(items[i])
                order = np.argsort(-predictions[offset:end], kind="stable")[:TOP_K]
                ranked[i] = items[i][order]
                offset = end
        records.append({"fold": fold, "training_users_with_positive_candidates": len(training),
                        "evaluation_users": len(held_out), "boosting_rounds": model.current_iteration()})
        print(json.dumps(records[-1]), flush=True)
    return ranked, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "validation-file", "candidate-dir", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    data_hash, split_hash = fingerprint(pairs_array(data)), fingerprint(pairs_array(validation))
    stored = json.loads((args.candidate_dir / "metrics.json").read_text(encoding="utf-8"))
    if stored["split_hash"] != split_hash or stored["data_hash"] != data_hash:
        raise ValueError("Candidate metrics do not match the requested split")
    users = sorted(user for user, items in validation.items() if items)
    support = np.bincount(pairs_array(train)[:, 1], minlength=NUM_ITEMS)
    with np.load(args.candidate_dir / "candidates.npz") as saved:
        if not np.array_equal(saved["users"], users):
            raise ValueError("Candidate users do not match the requested split")
        arrays = {name: saved[name] for name in ("baseline", "rrf", *SOURCE_NAMES)}
    items, features, labels = candidate_features(arrays, users, train, validation, support)
    if sum(row.sum() for row in labels) != stored["untruncated_union"]["hits"]:
        raise ValueError("Candidate union did not reproduce its recorded hits")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    ranked, folds = crossfit(users, items, features, labels, args.output_dir)
    baseline = arrays["baseline"][:, :TOP_K]
    results = {}
    for name, rows in (("baseline", baseline), ("rrf", arrays["rrf"][:, :TOP_K]), ("lambdarank", ranked)):
        gained = lost = 0
        for user, before, after in zip(users, baseline, rows, strict=True):
            old = validation[user].intersection(before)
            new = validation[user].intersection(after)
            gained += len(new - old)
            lost += len(old - new)
        results[name] = {**recall_at_20(users, rows, validation), "gained_hits": gained, "lost_hits": lost}
    np.savez_compressed(args.output_dir / "reranked.npz", users=np.asarray(users), item_ids=ranked)
    metrics = {"data_hash": data_hash, "split_hash": split_hash, "features": FEATURES, "fold_seed": 123,
               "folds": folds, "candidate_union": stored["untruncated_union"], "results": results}
    save_json(args.output_dir / "metrics.json", metrics)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
