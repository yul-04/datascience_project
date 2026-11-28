"""Evaluate FISM candidate admission into the last recommendation slot."""

import numpy as np
import torch

from diffrec_diagnostics import rerank_protected
from lightgcn import recall_at_20


class CandidateScores:
    def __init__(self, users, standalone):
        self.standalone = dict(zip(users, standalone, strict=True))
        self.scores = {}

    def observe(self, users, scores, candidates):
        extra = torch.as_tensor([self.standalone[user] for user in users], device=scores.device)
        items = torch.cat((candidates[:, :30], extra), dim=1)
        values = scores.gather(1, items).cpu().numpy()
        for user, item_ids, row_scores in zip(users, items.cpu().numpy(), values, strict=True):
            self.scores[user] = dict(zip(item_ids, row_scores, strict=True))

    def evaluate(self, users, validation, original, blended):
        baseline = [rerank_protected(old, new, 18, 30) for old, new in zip(original, blended, strict=True)]
        baseline_metrics = recall_at_20(users, baseline, validation)
        results = []
        for depth in (10, 20):
            for bonus in (0.025, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20, 1.60):
                swapped = gained = lost = 0
                for user, previous, ranking in zip(users, baseline, original, strict=True):
                    excluded = set(ranking[:50])
                    incumbent = previous[-1]
                    scores = self.scores[user]
                    best_item, best_score = incumbent, scores[incumbent]
                    for rank, item in enumerate(self.standalone[user][:depth], 1):
                        if item in excluded:
                            continue
                        score = scores[item] + bonus / np.sqrt(rank)
                        if score > best_score:
                            best_item, best_score = item, score
                    if best_item != incumbent:
                        swapped += 1
                        gained += best_item in validation[user]
                        lost += incumbent in validation[user]
                hits = baseline_metrics["validation_hits"] + gained - lost
                results.append({
                    "fism_depth": depth, "rank_bonus": bonus, "swapped_users": swapped,
                    "gained_hits": gained, "lost_hits": lost, "validation_hits": hits,
                    "recall_at_20": hits / baseline_metrics["validation_denominator"],
                })
        return {"protected_top": 19, "outside_baseline_depth": 50, "baseline": baseline_metrics,
                "results": results}
