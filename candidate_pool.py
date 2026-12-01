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


def load_graph_expansion(fixed_dir, proposal_dir, policy, users, data_hash, split_hash):
    for directory in (fixed_dir, proposal_dir):
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if (metrics["data_hash"], metrics["split_hash"]) != (data_hash, split_hash):
            raise ValueError("Graph expansion inputs do not match the validation split")
    with np.load(fixed_dir / "candidates.npz") as stored:
        if not np.array_equal(stored["users"], users):
            raise ValueError("Fixed candidate users differ")
        fixed = {name: stored[name] for name in ("baseline", "graph", "item_cf", "ease", "ordering", "ensemble_extra")}
    with np.load(proposal_dir / "expanded_rankings.npz") as stored:
        if not np.array_equal(stored["users"], users):
            raise ValueError("Graph proposal users differ")
        proposals = stored[f"graph_{policy}"]
    extra = np.empty((len(users), 50), dtype=np.int32)
    for index, row in enumerate(proposals):
        existing = set().union(*(fixed[name][index] for name in fixed if name != "baseline"))
        new = [item for item in row if item not in existing][:50]
        if len(set(new)) != 50:
            raise ValueError("Expected exactly 50 distinct new graph candidates per user")
        extra[index] = new
    return fixed, extra, "graph_expansion"


def load_text_expansion(fixed_dir, proposal_dir, users, train, data_hash, split_hash):
    reference = json.loads((fixed_dir / "metrics.json").read_text())
    proposal = json.loads((proposal_dir / "metrics.json").read_text())
    if (reference["data_hash"], reference["split_hash"]) != (data_hash, split_hash):
        raise ValueError("Fixed candidate split differs")
    if (proposal.get("split_hash", reference["split_hash"]) != split_hash
            or proposal["training_catalog"] not in ("full", "in_batch_only")):
        raise ValueError("Expected supported text proposals for this split")
    with np.load(fixed_dir / "candidates.npz") as archive, np.load(proposal_dir / "candidates.npz") as candidates:
        if not np.array_equal(users, archive["users"]) or not np.array_equal(users, candidates["users"]):
            raise ValueError("Text proposal users differ")
        fixed = {name: archive[name] for name in ("baseline", "graph", "item_cf", "ease", "ordering", "ensemble_extra")}
        extra = candidates["two_tower"]
    budget = proposal.get("proposal_count", 10)
    if budget <= 0 or extra.shape != (len(users), budget):
        raise ValueError("Proposal shape does not match the configured budget")
    for index, (user, row) in enumerate(zip(users, extra, strict=True)):
        existing = set().union(*(fixed[name][index] for name in fixed if name != "baseline"))
        if len(set(row)) != budget or np.any(row < 0) or set(row) & (existing | train[user]):
            raise ValueError("Text proposal overlaps existing candidates or training history")
    return fixed, extra, "text_tower"


def evaluate_support_expansion(output, fixed_dir, data_hash, split_hash, interactions,
                               users, validation, support, model, features, profiles, train, **options):
    from collections import Counter

    from rank_candidate_union import SOURCE_NAMES

    record = json.loads((fixed_dir / "metrics.json").read_text(encoding="utf-8"))
    if (record["data_hash"], record["split_hash"]) != (data_hash, split_hash):
        raise ValueError("Reference candidates do not match this split")
    with np.load(fixed_dir / "candidates.npz") as stored:
        if not np.array_equal(stored["users"], users):
            raise ValueError("Reference users differ")
        fixed = {name: stored[name] for name in (*SOURCE_NAMES, "ensemble_extra")}
    eligible = (support >= 21) & (support <= 100)
    original = Counter()
    results = defaultdict(Counter)
    proposals = defaultdict(list)
    offset = 0
    weights = fit(torch.from_numpy((interactions.T @ interactions).toarray()), 500)
    eligible_ids = torch.from_numpy(eligible).to(weights.device)

    def collect(batch, ranks, scores):
        nonlocal offset
        if batch != users[offset:offset + len(batch)]:
            raise ValueError("Observed users differ from the reference")
        history = interactions[batch].tocoo()
        seen_rows = torch.as_tensor(history.row, device=weights.device, dtype=torch.long)
        seen_items = torch.as_tensor(history.col, device=weights.device, dtype=torch.long)
        for name, matrix in scores.items():
            targeted = matrix.masked_fill(~eligible_ids, -torch.inf)
            targeted[seen_rows, seen_items] = -torch.inf
            values, items = targeted.topk(300, dim=1)
            if not torch.isfinite(values).all().item():
                raise ValueError("Too few eligible unseen items")
            proposals[name, "deeper"].append(ranks[name].astype(np.int32))
            proposals[name, "support_21_100"].append(items.cpu().numpy().astype(np.int32))
        offset += len(batch)

    predict_hybrid(model, features, profiles, train, users, (0.25,), 1024,
                   joint_ease_weights=weights, retrieval_observer=collect, top_k=300, **options)
    if offset != len(users):
        raise ValueError("Incomplete retrieval")
    candidates = {key: np.concatenate(parts) for key, parts in proposals.items()}
    for i, user in enumerate(users):
        existing = set().union(*(rows[i] for rows in fixed.values()))
        truth = validation[user]
        mid = {item for item in truth if eligible[item]}
        reachable = truth & existing
        original["hits"] += len(reachable)
        original["mid_hits"] += len(mid & existing)
        original["mid_targets"] += len(mid)
        original["users_without_hits"] += int(not reachable)
        for (source, policy), rows in candidates.items():
            new = [item for item in rows[i] if item not in existing]
            for budget in (10, 25, 50):
                additions = new[:budget]
                hits = truth.intersection(additions)
                counts = results[f"{source}/{policy}/{budget}"]
                counts["added_candidates"] += len(additions)
                counts["added_hits"] += len(hits)
                counts["added_mid_hits"] += len(mid & hits)
                counts["users_with_first_hit"] += int(bool(hits) and not reachable)
    if original["hits"] != record["untruncated_union"]["hits"]:
        raise ValueError("Reference coverage did not reproduce")
    for counts in results.values():
        counts["mid_coverage"] = (original["mid_hits"] + counts["added_mid_hits"]) / original["mid_targets"]
        counts["mid_hits_per_10000_added"] = 10000 * counts["added_mid_hits"] / counts["added_candidates"]
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "expanded_rankings.npz", users=np.asarray(users),
                        **{f"{source}_{policy}": rows for (source, policy), rows in candidates.items()})
    result = {"data_hash": data_hash, "split_hash": split_hash, "reference": original, "results": results}
    save_json(output / "metrics.json", result)
    print(json.dumps({"reference": original, "top_results": sorted(
        results.items(), key=lambda entry: entry[1]["added_mid_hits"], reverse=True)[:6]}), flush=True)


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
            if "ensemble_extra" in fixed:
                rows.append(fixed["ensemble_extra"][start:stop])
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
        current_pool = set(interleaved)
        if fixed is not None and "ensemble_extra" in fixed:
            current_pool.update(fixed["ensemble_extra"][index])
        raw_size += len(current_pool)
        raw_hits += len(validation.get(users[index], set()).intersection(current_pool))
        if extra is not None:
            added = set(extra[index]) - current_pool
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
        if "ensemble_extra" in fixed:
            pools["ensemble_extra"] = fixed["ensemble_extra"]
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
