"""Build and compare fixed-budget retrieval pools from independent recommenders."""

from collections import defaultdict

import numpy as np
import torch

from content_hybrid import predict_hybrid
from ease import fit


DEPTH = 100
RRF_K = 60


def evaluate_pools(interactions, users, validation, expected_hits, output_dir,
                   model, features, profiles, train, **options):
    source_batches = defaultdict(list)
    observed_users = []

    def collect(batch, ranks):
        observed_users.extend(batch)
        for name, order in ranks.items():
            source_batches[name].append(order.astype(np.int32))

    weights = fit(torch.from_numpy((interactions.T @ interactions).toarray()), 500)
    baseline = np.asarray(predict_hybrid(
        model, features, profiles, train, users, (0.25,), 1024,
        joint_ease_weights=weights, retrieval_observer=collect, top_k=DEPTH, **options,
    )[0.25], dtype=np.int32)
    if observed_users != users:
        raise ValueError("Candidate source users are misaligned")
    if sum(len(validation[u].intersection(row[:20])) for u, row in zip(users, baseline, strict=True)) != expected_hits:
        raise ValueError("The original ensemble was not reproduced")
    sources = {name: np.concatenate(batches) for name, batches in source_batches.items()}
    arrays = np.stack(list(sources.values()), axis=1)
    round_robin = np.empty_like(baseline)
    rrf = np.empty_like(baseline)
    raw_hits = raw_size = 0
    for index, rows in enumerate(arrays):
        interleaved = dict.fromkeys(rows.T.ravel())
        round_robin[index] = list(interleaved)[:DEPTH]
        votes = defaultdict(float)
        for row in rows:
            for rank, item in enumerate(row, 1):
                votes[item] += 1 / (RRF_K + rank)
        rrf[index] = sorted(votes, key=lambda item: (-votes[item], item))[:DEPTH]
        raw_size += len(interleaved)
        raw_hits += len(validation[users[index]].intersection(interleaved))

    targets = sum(len(validation[u]) for u in users)
    baseline_hits = [validation[u].intersection(row) for u, row in zip(users, baseline, strict=True)]
    metrics = {}
    pools = {"baseline": baseline, **sources, "round_robin": round_robin, "rrf": rrf}
    for name, pool in pools.items():
        gained = lost = hits = 0
        for user, old_hits, row in zip(users, baseline_hits, pool, strict=True):
            current = validation[user].intersection(row)
            hits += len(current)
            gained += len(current - old_hits)
            lost += len(old_hits - current)
        metrics[name] = {"hits": hits, "coverage": hits / targets, "gained_hits": gained, "lost_hits": lost}
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output_dir / "candidates.npz", users=np.asarray(users), **pools)
    return {
        "candidate_budget": DEPTH, "sources": list(sources), "rrf_constant": RRF_K,
        "validation_targets": targets, "users": len(users), "ease_lambda": 500,
        "pools": metrics,
        "untruncated_union": {"mean_candidates": raw_size / len(users), "hits": raw_hits,
                              "coverage": raw_hits / targets},
    }
