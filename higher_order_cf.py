"""Fit a reduced, signed higher-order ridge model on training interactions."""

import time

import numpy as np
import torch
from scipy.sparse import hstack, triu

from baseline import TOP_K


def fit_ridge(design, interactions, source_items, regularization, device):
    gram = torch.from_numpy((design.T @ design).toarray()).to(device)
    gram.diagonal().add_(regularization)
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    cross = torch.from_numpy((design.T @ interactions).toarray()).to(device)
    weights = inverse @ cross
    # Constrain the coefficient for each target's own single-item feature to zero.
    rows = torch.arange(len(source_items), device=device)
    targets = torch.as_tensor(source_items, device=device, dtype=torch.long)
    correction = weights[rows, targets] / inverse.diagonal()[rows]
    weights[:, targets] -= inverse[:, rows] * correction
    return weights


def fit_models(interactions, users, device, n_single=1024, n_pairs=1024, min_support=5, regularization=100):
    start = time.perf_counter()
    cooccurrence = triu(interactions.T @ interactions, k=1).tocoo()
    eligible = np.flatnonzero(cooccurrence.data >= min_support)
    order = np.lexsort((cooccurrence.col[eligible], cooccurrence.row[eligible], -cooccurrence.data[eligible]))
    chosen = eligible[order[:n_pairs]]
    left, right = cooccurrence.row[chosen], cooccurrence.col[chosen]
    if len(chosen) == 0:
        raise ValueError("No item pairs meet the minimum support")
    support = np.asarray(interactions.sum(axis=0)).ravel()
    source_items = np.argsort(-support, kind="stable")[:n_single]
    singles = interactions[:, source_items].tocsr()
    conjunctions = interactions[:, left].multiply(interactions[:, right])
    design = hstack((singles, conjunctions), format="csr")
    rankings = {}
    for name, features in (("single_item", singles), ("higher_order", design)):
        weights = fit_ridge(features, interactions, source_items, regularization, device)

        def score(batch):
            matrix = torch.from_numpy(features[batch].toarray()).to(device)
            return matrix @ weights

        predictions = []
        for start_batch in range(0, len(users), 1024):
            batch = users[start_batch:start_batch + 1024]
            scores = score(batch)
            seen = interactions[batch].tocoo()
            scores[seen.row, seen.col] = -torch.inf
            predictions.extend(scores.topk(TOP_K, dim=1).indices.cpu().tolist())
        rankings[name] = predictions
        if name == "single_item":
            del weights
    metadata = {
        "single_features": len(source_items), "pair_features": len(chosen),
        "selected_pair_min_support": int(cooccurrence.data[chosen].min()),
        "validation_users_with_pair_feature": int(np.count_nonzero(conjunctions.tocsr()[users].getnnz(axis=1))),
        "regularization": regularization, "fit_and_standalone_seconds": time.perf_counter() - start,
    }
    return score, rankings, metadata
