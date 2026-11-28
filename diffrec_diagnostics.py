"""Analyze changes near the Top-20 boundary on fixed validation data."""

from collections import Counter

from baseline import TOP_K
from lightgcn import recall_at_20


DIAGNOSTIC_DEPTH = 100


def candidate_union_coverage(users, validation, control, standalone, source="fism"):
    """Measure coverage gains from adding ranked candidates to the existing Top-50."""
    depths = (5, 10, 20)
    baseline_hits = 0
    targets = 0
    results = {depth: Counter(added_candidates=0, added_hits=0, users_with_added_hits=0)
               for depth in depths}
    for user, ranking, extra in zip(users, control, standalone, strict=True):
        pool = set(ranking[:50])
        actual = validation[user]
        targets += len(actual)
        baseline_hits += len(actual & pool)
        for depth, result in results.items():
            added = set(extra[:depth]) - pool
            hits = len(actual & added)
            result["added_candidates"] += len(added)
            result["added_hits"] += hits
            result["users_with_added_hits"] += bool(hits)
    return {
        "users": len(users), "validation_targets": targets, "baseline_depth": 50,
        "baseline_hits": baseline_hits, "baseline_coverage": baseline_hits / targets,
        "results": [
            {f"{source}_depth": depth, **result,
             "mean_added_candidates": result["added_candidates"] / len(users),
             "union_hits": baseline_hits + result["added_hits"],
             "union_coverage": (baseline_hits + result["added_hits"]) / targets}
            for depth, result in results.items()
        ],
    }


def rerank_protected(before, after, protected, depth):
    pool = before[protected:depth]
    allowed = set(pool)
    ordered = [item for item in after if item in allowed]
    ranked = set(ordered)
    ordered.extend(item for item in pool if item not in ranked)
    return before[:protected] + ordered[:TOP_K - protected]


def missed_hits_by_baseline_rank(users, validation, control, standalone):
    """Bucket standalone Top-20 hits missed by the baseline Top-20."""
    counts = dict.fromkeys(("21-30", "31-50", "51-100", "101+"), 0)
    for user, before, after in zip(users, control, standalone, strict=True):
        missed = (validation[user].intersection(after[:TOP_K])).difference(before[:TOP_K])
        ranks = {item: rank for rank, item in enumerate(before, 1)}
        for item in missed:
            rank = ranks.get(item, DIAGNOSTIC_DEPTH + 1)
            bucket = "21-30" if rank <= 30 else "31-50" if rank <= 50 else "51-100" if rank <= 100 else "101+"
            counts[bucket] += 1
    return counts


def evaluate_rankings(users, validation, control, replacement):
    baseline = [items[:TOP_K] for items in control]
    new = [items[:TOP_K] for items in replacement]
    bins = ("21-30", "31-50", "51-100", "101+")
    gained_ranks = dict.fromkeys(bins, 0)
    lost_ranks = dict.fromkeys(bins, 0)
    settings = [(protected, depth) for protected in (10, 15, 18) for depth in (30, 50)]
    reranked = {setting: [] for setting in settings}
    for user, before, after in zip(users, control, replacement, strict=True):
        actual = validation[user]
        old_hits, new_hits = actual.intersection(before[:TOP_K]), actual.intersection(after[:TOP_K])
        for hits, ranking, counts in (
            (new_hits - old_hits, before, gained_ranks),
            (old_hits - new_hits, after, lost_ranks),
        ):
            ranks = {item: rank for rank, item in enumerate(ranking, 1)}
            for item in hits:
                rank = ranks.get(item, DIAGNOSTIC_DEPTH + 1)
                bucket = next((label for upper, label in zip((30, 50, 100), bins) if rank <= upper), bins[-1])
                counts[bucket] += 1

        for protected, depth in settings:
            reranked[protected, depth].append(rerank_protected(before, after, protected, depth))

    def measure(items):
        changes = Counter(gained_hits=0, lost_hits=0)
        for user, before, after in zip(users, baseline, items, strict=True):
            old_hits = validation[user].intersection(before)
            new_hits = validation[user].intersection(after)
            changes["gained_hits"] += len(new_hits - old_hits)
            changes["lost_hits"] += len(old_hits - new_hits)
        return {**recall_at_20(users, items, validation), **changes}

    return {
        "baseline": recall_at_20(users, baseline, validation),
        "replacement": measure(new),
        "gained_hits_by_baseline_rank": gained_ranks,
        "lost_hits_by_replacement_rank": lost_ranks,
        "reranking": [
            {"protected_top": protected, "candidate_depth": depth, **measure(items)}
            for (protected, depth), items in reranked.items()
        ],
    }
