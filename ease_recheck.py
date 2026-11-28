"""Evaluate EASE coverage and a protected reranker on fixed splits."""

import torch

from baseline import TOP_K
from content_hybrid import predict_hybrid
from diffrec_diagnostics import DIAGNOSTIC_DEPTH, missed_hits_by_baseline_rank, rerank_protected
from ease import fit, recommend
from lightgcn import recall_at_20


def evaluate_ease(interactions, users, validation, regularization, expected_hits,
                  model, features, profiles, train, **hybrid_options):
    torch.cuda.reset_peak_memory_stats()
    weights = fit(torch.from_numpy((interactions.T @ interactions).toarray()), regularization)
    standalone = recommend(interactions, weights, users, 1024)
    fractions = (0.025, 0.05, 0.10, 0.20)
    settings = ((0.0, 0.0), (0.10, 0.0), *((0.10, fraction) for fraction in fractions))
    rankings = predict_hybrid(
        model, features, profiles, train, users, settings, 1024,
        joint_ease_weights=weights, top_k=DIAGNOSTIC_DEPTH, **hybrid_options,
    )
    baseline = rankings[0.0, 0.0]
    baseline_metrics = recall_at_20(users, [items[:TOP_K] for items in baseline], validation)
    if baseline_metrics["validation_hits"] != expected_hits:
        raise ValueError("EASE recheck did not reproduce the original ensemble")

    results = []
    control_hits = None
    for (_, fraction), items in rankings.items():
        if fraction == 0.0 and items is baseline:
            continue
        reranked = [rerank_protected(old, new, 18, 30) for old, new in zip(baseline, items, strict=True)]
        hits = [validation[user].intersection(row) for user, row in zip(users, reranked, strict=True)]
        if fraction == 0.0:
            control_hits = hits
        gained = sum(len(new - old) for old, new in zip(control_hits, hits, strict=True))
        lost = sum(len(old - new) for old, new in zip(control_hits, hits, strict=True))
        results.append({"ease_weight_in_item_cf": fraction, **recall_at_20(users, reranked, validation),
                        "gained_hits": gained, "lost_hits": lost})
    return {
        "lambda": regularization, "protected_top": 18, "candidate_depth": 30,
        "fism_weight_before_ease": 0.10,
        "standalone": recall_at_20(users, standalone, validation),
        "standalone_missed_hits_by_baseline_rank": missed_hits_by_baseline_rank(
            users, validation, baseline, standalone,
        ),
        "original_ensemble": baseline_metrics, "results": results,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
