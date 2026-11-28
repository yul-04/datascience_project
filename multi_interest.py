"""Compare pooled and category-specific user profiles at equal candidate budgets."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from baseline import NUM_ITEMS, load_data
from content_hybrid import item_cf_matrices, item_profiles, normalize_rows, standardize_unseen
from lightgcn import fingerprint, load_split, pairs_array, save_json


def item_categories(path):
    categories = ["unknown"] * NUM_ITEMS
    departments = {"clothing", "shoes", "jewelry", "watches", "accessories", "handbags & wallets"}
    with path.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            parts = [part.strip().casefold() for part in item.get("categories") or [] if part.strip()]
            categories[item["item_id"]] = next(
                (part for part in parts if part in departments),
                parts[2] if len(parts) > 2 else parts[-1] if parts else "unknown",
            )
    return categories


def split_profiles(interactions, users, categories):
    rows, columns, values, owners = [], [], [], []
    for user in users:
        start, end = interactions.indptr[user:user + 2]
        groups = defaultdict(list)
        for item, value in zip(interactions.indices[start:end], interactions.data[start:end], strict=True):
            groups[categories[item]].append((item, value))
        eligible = sorted(
            (key for key, items in groups.items() if key != "unknown" and len(items) >= 2),
            key=lambda key: (-len(groups[key]), key),
        )[:4]
        if len(eligible) < 2:
            continue
        for key in eligible:
            row = len(owners)
            owners.append(user)
            for item, value in groups[key]:
                rows.append(row)
                columns.append(item)
                values.append(value)
    profiles = csr_matrix((np.asarray(values, dtype=np.float32), (rows, columns)),
                          shape=(len(owners), NUM_ITEMS))
    return profiles, np.asarray(owners, dtype=np.int64)


@torch.inference_mode()
def evaluate(interactions, similarity, features, groups, owners, users, validation, device):
    projected_all = normalize_rows(interactions @ features)
    projected_groups = normalize_rows(groups @ features)
    features_t = features.T.tocsr()
    budgets = (20, 50, 100)
    weights = (0.0, 0.25, 0.50, 1.0)
    names = ("all", "short_history_1_5", "multi_profile", "other")
    targets = dict.fromkeys(names, 0)
    counts = {(weight, k, group): 0 for weight in weights for k in budgets for group in names}
    eligible_users = set(owners.tolist())

    def scores(history, text, mask):
        denominator = (~mask).sum(dim=1, keepdim=True)
        content = torch.from_numpy((text @ features_t).toarray()).to(device)
        cf = torch.from_numpy((history @ similarity).toarray()).to(device)
        return standardize_unseen(cf, mask, denominator).lerp(
            standardize_unseen(content, mask, denominator), 0.35,
        )

    for start in range(0, len(users), 128):
        batch = users[start:start + 128]
        history = interactions[batch]
        mask = torch.from_numpy(history.toarray()).to(device).bool()
        pooled = scores(history, projected_all[batch], mask)
        lo, hi = np.searchsorted(owners, (batch[0], batch[-1] + 1))
        best = pooled.clone()
        if hi > lo:
            local = torch.as_tensor(np.searchsorted(batch, owners[lo:hi]), device=device)
            group_mask = mask[local]
            profile_scores = scores(groups[lo:hi], projected_groups[lo:hi], group_mask)
            best.scatter_reduce_(0, local[:, None].expand_as(profile_scores), profile_scores,
                                 reduce="amax", include_self=False)

        cohort = []
        for user, degree in zip(batch, np.diff(history.indptr), strict=True):
            user_groups = ["all", "multi_profile" if user in eligible_users else "other"]
            if degree <= 5:
                user_groups.append("short_history_1_5")
            cohort.append(user_groups)
            for group in user_groups:
                targets[group] += len(validation[user])
        for weight in weights:
            blended = pooled.lerp(best, weight).masked_fill_(mask, -torch.inf)
            ranked = blended.topk(max(budgets), dim=1).indices.cpu().numpy()
            for user, user_groups, items in zip(batch, cohort, ranked, strict=True):
                for k in budgets:
                    hits = len(validation[user].intersection(items[:k]))
                    for group in user_groups:
                        counts[weight, k, group] += hits

    return {
        "users": len(users), "multi_profile_users": len(eligible_users), "profiles": len(owners),
        "targets_by_cohort": targets,
        "results": [
            {"weight": weight, "candidate_k": k, "cohort": cohort, "hits": hits,
             "coverage": hits / targets[cohort] if targets[cohort] else None,
             "added_hits": hits - counts[0.0, k, cohort]}
            for (weight, k, cohort), hits in counts.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "validation-file", "output-dir"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    users = sorted(user for user, items in validation.items() if items)
    pairs = pairs_array(train)
    interactions, similarity = item_cf_matrices(pairs, source_exponent=0.40)
    metadata = args.data_dir / "item_meta.jsonl"
    features, _ = item_profiles(metadata)
    groups, owners = split_profiles(interactions, users, item_categories(metadata))
    metrics = evaluate(interactions, similarity, features, groups, owners, users, validation, torch.device("cuda"))
    metrics.update(data_hash=fingerprint(pairs_array(data)), split_hash=fingerprint(pairs_array(validation)))
    args.output_dir.mkdir(parents=True)
    save_json(args.output_dir / "metrics.json", metrics)
    print(json.dumps({key: metrics[key] for key in ("users", "multi_profile_users", "profiles")}), flush=True)


if __name__ == "__main__":
    main()
