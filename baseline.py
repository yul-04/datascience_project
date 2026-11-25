"""Evaluate popularity recommendations and create a Top-20 submission."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


TOP_K = 20
NUM_USERS = 36_043
NUM_ITEMS = 19_547


def read_ids(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} must contain columns {columns}")
        for line, row in enumerate(reader, start=2):
            try:
                values = tuple(int(row[column]) for column in columns)
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid ID in {path.name}, line {line}") from error
            for column, value in zip(columns, values):
                limit = NUM_USERS if column == "user_id" else NUM_ITEMS
                if not 0 <= value < limit:
                    raise ValueError(f"Invalid {column}={value} on line {line}")
            yield values


def split_interactions(interactions, fraction, seed):
    rng = random.Random(seed)
    train, validation = {}, {}
    for user in sorted(interactions):
        items = sorted(interactions[user])
        count = min(len(items) - 1, max(1, int(len(items) * fraction)))
        held_out = set(rng.sample(items, count))
        train[user] = set(items) - held_out
        validation[user] = held_out
    return train, validation


def popularity_ranking(interactions):
    counts = Counter(item for items in interactions.values() for item in items)
    return sorted(range(NUM_ITEMS), key=lambda item: (-counts[item], item))


def recommend(ranking, seen):
    recommendations = []
    for item in ranking:
        if item not in seen:
            recommendations.append(item)
            if len(recommendations) == TOP_K:
                return recommendations
    raise ValueError("Fewer than 20 unseen items are available")


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        writer.writerows(rows)


def load_data(data_dir):
    interactions = defaultdict(set)
    row_count = 0
    for user, item in read_ids(data_dir / "train.csv", ("user_id", "item_id")):
        interactions[user].add(item)
        row_count += 1
    if not interactions:
        raise ValueError("train.csv is empty")

    users = [user for (user,) in read_ids(data_dir / "test.csv", ("user_id",))]
    if not users or len(users) != len(set(users)):
        raise ValueError("test.csv must contain a nonempty list of unique users")
    if set(users) - interactions.keys():
        raise ValueError("Some test users have no training interactions")

    sample_path = data_dir / "sample_submission.csv"
    if sample_path.exists():
        sample_users = [user for (user,) in read_ids(sample_path, ("user_id",))]
        if len(sample_users) != len(users) or set(sample_users) != set(users):
            raise ValueError("sample_submission.csv and test.csv users do not match")
        with sample_path.open(encoding="utf-8-sig", newline="") as source:
            if csv.DictReader(source).fieldnames != ["user_id", "item_id"]:
                raise ValueError("Unexpected sample_submission.csv columns")

    return interactions, users, row_count


def run(args):
    interactions, users, row_count = load_data(args.data_dir)
    train, validation = split_interactions(interactions, args.val_fraction, args.seed)
    ranking = popularity_ranking(train)
    hits = 0
    denominator = 0
    for user, targets in validation.items():
        if targets:
            predictions = recommend(ranking, train[user])
            hits += len(set(predictions) & targets)
            denominator += min(TOP_K, len(targets))
    if not denominator:
        raise ValueError("No validation targets. At least one user needs two items")

    final_ranking = popularity_ranking(interactions)
    submission = []
    for user in users:
        items = recommend(final_ranking, interactions[user])
        if len(items) != TOP_K or len(set(items)) != TOP_K:
            raise ValueError(f"Expected 20 unique recommendations for user {user}")
        if set(items) & interactions[user]:
            raise ValueError(f"Seen item recommended for user {user}")
        submission.append((user, " ".join(map(str, items))))

    unique_pairs = sum(map(len, interactions.values()))
    metrics = {
        "model": "popularity",
        "seed": args.seed,
        "validation_fraction_requested": args.val_fraction,
        "train_rows": row_count,
        "unique_pairs": unique_pairs,
        "duplicate_pairs_removed": row_count - unique_pairs,
        "train_users": len(interactions),
        "observed_items": len(set().union(*interactions.values())),
        "validation_users": sum(bool(items) for items in validation.values()),
        "users_without_validation": sum(not items for items in validation.values()),
        "validation_pairs": sum(map(len, validation.values())),
        "validation_hits": hits,
        "validation_denominator": denominator,
        "recall_at_20": hits / denominator,
        "submission_users": len(submission),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "validation.csv",
        ("user_id", "item_id"),
        ((user, item) for user in sorted(validation) for item in sorted(validation[user])),
    )
    write_csv(args.output_dir / "submission.csv", ("user_id", "item_id"), submission)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print(f"Outputs saved to {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="External dataset folder")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/popularity"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    try:
        run(args)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
