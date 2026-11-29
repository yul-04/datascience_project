"""Build and compare fixed-budget retrieval pools from independent recommenders."""

import json
from collections import defaultdict

import numpy as np
import torch

from content_hybrid import predict_hybrid
from ease import fit
from lightgcn import save_json


DEPTH = 100
RRF_K = 60
CONTEXT_SCORE_NAMES = ("tfidf_score", "review_lightfm_score", "e5_score")
PURCHASE_SIMILARITY_NAMES = ("all_history_cf", "verified_history_cf", "verified_history_cf_delta")


def generate_ranker_pool(output, data_hash, split_hash, embeddings, interactions, verified,
                         users, validation, model, features, profiles, train, expansion=None, **options):
    metrics = evaluate_pools(interactions, users, validation, None, output,
                             model, features, profiles, train, expansion=expansion, **options)
    metrics.update(data_hash=data_hash, split_hash=split_hash)
    save_json(output / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)
    extra = export_context_scores(output / "context", output, data_hash, split_hash, embeddings, interactions,
                                  verified, users, model, features, profiles, train, **options)
    save_json(output / "context" / "metrics.json", extra)
    print(json.dumps(extra), flush=True)


def export_context_scores(output_dir, fixed_dir, data_hash, split_hash, embeddings, interactions, verified,
                          users, model, features, profiles, train, **options):
    from product_text import load_semantic_profiles

    record = json.loads((fixed_dir / "metrics.json").read_text(encoding="utf-8"))
    if record["data_hash"] != data_hash or record["split_hash"] != split_hash:
        raise ValueError("Fixed candidates do not match the requested split")
    with np.load(fixed_dir / "scores.npz") as fixed:
        if not np.array_equal(fixed["users"], users):
            raise ValueError("Fixed candidate users do not match")
        items = fixed["items"]
    semantic = load_semantic_profiles(embeddings, interactions, next(model.parameters()).device,
                                      selected=("title_category",))
    purchased = interactions.copy()
    purchased.data *= verified
    purchased.eliminate_zeros()
    similarity = options["item_cf"][1]
    batches = defaultdict(list)
    offset = 0

    def collect(batch, scores):
        nonlocal offset
        ids = items[offset:offset + len(batch)]
        offset += len(batch)
        for name, matrix in scores.items():
            index = torch.as_tensor(ids, dtype=torch.long, device=matrix.device)
            batches[name].append(matrix.gather(1, index).cpu().numpy())
        for field, history in (("all_history_cf", interactions), ("verified_history_cf", purchased)):
            selected = history[batch]
            values = (selected @ similarity).tocsr()
            rows = np.arange(len(batch))[:, None]
            indexed = values[rows, ids]
            dense = indexed.toarray() if hasattr(indexed, "toarray") else np.asarray(indexed)
            score = dense / np.maximum(selected.getnnz(axis=1)[:, None], 1)
            batches[field].append(score.astype(np.float32))
        batches["verified_history_cf_delta"].append(batches["verified_history_cf"][-1] - batches["all_history_cf"][-1])

    predict_hybrid(model, features, profiles, train, users, (0.25,), 1024,
                   semantic_content=semantic, context_score_observer=collect, **options)
    if offset != len(users):
        raise ValueError("Incomplete context score export")
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output_dir / "scores.npz", users=np.asarray(users), items=items,
                        **{name: np.concatenate(parts) for name, parts in batches.items()})
    return {"data_hash": data_hash, "split_hash": split_hash, "users": len(users),
            "features": (*CONTEXT_SCORE_NAMES, *PURCHASE_SIMILARITY_NAMES)}


def evaluate_pools(interactions, users, validation, expected_hits, output_dir,
                   model, features, profiles, train, expansion=None, **options):
    source_batches = defaultdict(list)
    observed_users = []

    score_batches = defaultdict(list)
    candidate_batches = []
    fixed, extra, source_name = expansion if expansion is not None else (None, None, None)

    def collect(batch, ranks, scores):
        start = len(observed_users)
        stop = start + len(batch)
        observed_users.extend(batch)
        if fixed is not None:
            ranks = {name: fixed[name][start:stop] for name in ranks}
        for name, order in ranks.items():
            source_batches[name].append(order.astype(np.int32))
        rows = list(ranks.values())
        if extra is not None:
            rows.append(extra[start:stop])
        combined = np.concatenate(rows, axis=1)
        candidate_batches.append(combined.astype(np.int32))
        indices = torch.as_tensor(combined, device=weights.device, dtype=torch.long)
        for name, matrix in scores.items():
            values = matrix.gather(1, indices)
            leader = torch.as_tensor(ranks[name][:, :1], device=weights.device)
            gap = matrix.gather(1, leader) - values
            score_batches[name].append(values.cpu().numpy())
            score_batches[f"{name}_gap"].append(gap.cpu().numpy())

    def collect_baseline(batch, scores, ranks):
        indices = torch.as_tensor(candidate_batches[-1], device=scores.device, dtype=torch.long)
        values = scores.gather(1, indices)
        if fixed is not None:
            stop = len(observed_users)
            ranks = torch.as_tensor(fixed["baseline"][stop - len(batch):stop], device=scores.device,
                                    dtype=torch.long)
        score_batches["ensemble"].append(values.cpu().numpy())
        score_batches["ensemble_gap"].append((scores.gather(1, ranks[:, :1]) - values).cpu().numpy())

    weights = fit(torch.from_numpy((interactions.T @ interactions).toarray()), 500)
    baseline = np.asarray(predict_hybrid(
        model, features, profiles, train, users, (0.25,), 1024,
        joint_ease_weights=weights, retrieval_observer=collect,
        baseline_score_observer=collect_baseline, top_k=DEPTH, **options,
    )[0.25], dtype=np.int32)
    if observed_users != users:
        raise ValueError("Candidate source users are misaligned")
    if fixed is not None:
        baseline = fixed["baseline"]
    if expected_hits is not None and sum(
        len(validation[u].intersection(row[:20])) for u, row in zip(users, baseline, strict=True)
    ) != expected_hits:
        raise ValueError("The original ensemble was not reproduced")
    sources = {name: np.concatenate(batches) for name, batches in source_batches.items()}
    arrays = np.stack(list(sources.values()), axis=1)
    round_robin = np.empty_like(baseline)
    rrf = np.empty_like(baseline)
    raw_hits = raw_size = added_hits = added_size = 0
    for index, rows in enumerate(arrays):
        interleaved = dict.fromkeys(rows.T.ravel())
        round_robin[index] = list(interleaved)[:DEPTH]
        votes = defaultdict(float)
        for row in rows:
            for rank, item in enumerate(row, 1):
                votes[item] += 1 / (RRF_K + rank)
        rrf[index] = sorted(votes, key=lambda item: (-votes[item], item))[:DEPTH]
        raw_size += len(interleaved)
        raw_hits += len(validation.get(users[index], set()).intersection(interleaved))
        if extra is not None:
            added = set(extra[index]) - interleaved.keys()
            added_size += len(added)
            added_hits += len(validation.get(users[index], set()).intersection(added))

    targets = sum(len(validation.get(u, ())) for u in users)
    baseline_hits = [validation.get(u, set()).intersection(row) for u, row in zip(users, baseline, strict=True)]
    metrics = {}
    pools = {"baseline": baseline, **sources, "round_robin": round_robin, "rrf": rrf}
    for name, pool in pools.items():
        gained = lost = hits = 0
        for user, old_hits, row in zip(users, baseline_hits, pool, strict=True):
            current = validation.get(user, set()).intersection(row)
            hits += len(current)
            gained += len(current - old_hits)
            lost += len(old_hits - current)
        if targets:
            metrics[name] = {"hits": hits, "coverage": hits / targets, "gained_hits": gained, "lost_hits": lost}
    if extra is not None:
        pools[f"{source_name}_extra"] = extra
        metrics[f"{source_name}_expansion"] = {"added_hits": added_hits, "mean_added_candidates": added_size / len(users)}
        raw_hits += added_hits
        raw_size += added_size
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output_dir / "candidates.npz", users=np.asarray(users), **pools)
    np.savez_compressed(output_dir / "scores.npz", users=np.asarray(users),
                        items=np.concatenate(candidate_batches),
                        **{name: np.concatenate(parts) for name, parts in score_batches.items()})
    return {
        "candidate_budget": DEPTH, "sources": list(sources), "rrf_constant": RRF_K,
        "validation_targets": targets, "users": len(users), "ease_lambda": 500,
        "pools": metrics,
        "untruncated_union": {"mean_candidates": raw_size / len(users), "hits": raw_hits,
                              "coverage": raw_hits / targets if targets else None},
    }
