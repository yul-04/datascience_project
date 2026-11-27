"""Fit the nonnegative SLIM item coefficients with sparse Gram matrices."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix


def fit_slim(interactions, l1=1.0, l2=10.0, pilot_items=None):
    gram = (interactions.T @ interactions).astype(np.float64).tocsr()
    targets = np.arange(gram.shape[0])
    if pilot_items is not None:
        ordered = np.argsort(gram.diagonal(), kind="stable")
        targets = ordered[np.linspace(0, len(ordered) - 1, pilot_items, dtype=int)]
    rows, columns, values = [], [], []
    nonconverged = 0
    for target in targets:
        counts = gram.getrow(target)
        eligible = (counts.indices != target) & (counts.data > l1)
        # With nonnegative weights and Gram entries, screened coordinates cannot lower the objective.
        neighbors = counts.indices[eligible]
        if not len(neighbors):
            continue
        linear = counts.data[eligible] - l1
        local_gram = gram[neighbors][:, neighbors]

        def objective(weights):
            product = local_gram @ weights + l2 * weights
            return weights @ (0.5 * product - linear), product - linear

        result = minimize(
            objective, np.zeros(len(neighbors)), jac=True, method="L-BFGS-B",
            bounds=[(0, None)] * len(neighbors), options={"maxiter": 150, "gtol": 1e-5},
        )
        if not np.isfinite(result.x).all():
            raise ValueError(f"Nonfinite SLIM weights for item {target}")
        nonconverged += int(not result.success)
        nonzero = result.x > 0
        rows.extend(neighbors[nonzero])
        columns.extend([target] * int(nonzero.sum()))
        values.extend(result.x[nonzero])
    similarity = csr_matrix((np.asarray(values, dtype=np.float32), (rows, columns)), shape=gram.shape)
    return similarity, {"items_attempted": len(targets), "nonconverged_items": nonconverged,
                        "nonzero_weights": similarity.nnz, "l1": l1, "l2": l2}
