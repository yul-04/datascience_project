"""Encode product metadata and validate semantic content scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from baseline import NUM_ITEMS, TOP_K
from content_hybrid import predict_hybrid
from diffrec_diagnostics import DIAGNOSTIC_DEPTH, rerank_protected
from lightgcn import recall_at_20, save_json


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BGE_MODEL = "BAAI/bge-small-en-v1.5"
E5_MODEL = "intfloat/e5-small-v2"
VARIANTS = ("title_category", "title_category_description_features")
SEPARATE_FIELDS = {"title_category_description": "description", "title_category_features": "features"}


def field(value):
    if isinstance(value, str):
        return " ".join(value.split())
    return " ".join(field(part) for part in (value or ())).strip()


@torch.inference_mode()
def encode(metadata, output, separate_fields=False, model_name=MODEL):
    from transformers import AutoModel, AutoTokenizer

    output.mkdir(parents=True, exist_ok=False)
    cache = output.parent / "text_model_cache"
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache)
    model = AutoModel.from_pretrained(model_name, cache_dir=cache, use_safetensors=True).cuda().eval()
    if model_name in (BGE_MODEL, E5_MODEL):
        selected = ("title_category", "title_category_description")
    else:
        selected = tuple(SEPARATE_FIELDS) if separate_fields else VARIANTS
    texts = {name: [""] * NUM_ITEMS for name in selected}
    seen = set()
    count = {"description": 0, "features": 0, "either": 0}
    with metadata.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            item_id = item["item_id"]
            if not 0 <= item_id < NUM_ITEMS or item_id in seen:
                raise ValueError(f"Invalid or duplicate metadata item_id: {item_id}")
            seen.add(item_id)
            base = " ".join(filter(None, (field(item.get("title")), field(item.get("categories")))))
            description = field(item.get("description"))
            features = field(item.get("features"))
            count["description"] += bool(description)
            count["features"] += bool(features)
            count["either"] += bool(description or features)
            values = {
                VARIANTS[0]: base,
                VARIANTS[1]: " ".join(filter(None, (base, features, description))),
                "title_category_description": " ".join(filter(None, (base, description))),
                "title_category_features": " ".join(filter(None, (base, features))),
            }
            for name in selected:
                texts[name][item_id] = values[name]
    arrays = {}
    for name, rows in texts.items():
        vectors = np.zeros((NUM_ITEMS, model.config.hidden_size), dtype=np.float32)
        indices = [index for index, value in enumerate(rows) if value]
        for start in range(0, len(indices), 128):
            batch = indices[start:start + 128]
            prefix = "query: " if model_name == E5_MODEL else ""
            tokens = tokenizer([prefix + rows[item] for item in batch], padding=True, truncation=True,
                               max_length=256, return_tensors="pt").to("cuda")
            hidden = model(**tokens).last_hidden_state
            if model_name == BGE_MODEL:
                pooled = hidden[:, 0]
            else:
                mask = tokens.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors[batch] = F.normalize(pooled).cpu().numpy()
        arrays[name] = vectors
        print(f"Encoded {name}: {len(indices)} items", flush=True)
    np.savez(output / "embeddings.npz", **arrays)
    save_json(output / "metadata.json", {"model": model_name, "revision": model.config._commit_hash,
                                         "pooling": "cls" if model_name == BGE_MODEL else "mean",
                                         "prefix": "query: " if model_name == E5_MODEL else "",
                                         "items": len(seen), **count, "max_tokens": 256})


def load_semantic_profiles(embeddings, interactions, device, selected=None):
    variants = {}
    with np.load(embeddings / "embeddings.npz") as arrays:
        for name in arrays.files if selected is None else selected:
            if name not in (*VARIANTS, *SEPARATE_FIELDS):
                raise ValueError(f"Unknown product text variant: {name}")
            matrix = arrays[name]
            if matrix.shape[0] != NUM_ITEMS or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid embeddings for {name}")
            variants[name] = (
                F.normalize(torch.from_numpy(interactions @ matrix).to(device)),
                torch.from_numpy(matrix).to(device),
            )
    return variants


def evaluate_text(embeddings, interactions, users, validation, expected_hits,
                  model, features, profiles, train, prior_targets=None, ranking_export=None, **options):
    device = next(model.parameters()).device
    if prior_targets is not None:
        return compare_fixed_e5(embeddings, interactions, users, validation, prior_targets,
                                model, features, profiles, train, device, ranking_export=ranking_export, **options)
    variants = load_semantic_profiles(embeddings, interactions, device)
    standalone = {}
    for name in ("tfidf", *variants):
        ranked = []
        for start in range(0, len(users), 1024):
            batch = users[start:start + 1024]
            if name == "tfidf":
                scores = torch.from_numpy((profiles[batch] @ features.T).toarray()).to(device)
            else:
                user_vectors, item_vectors = variants[name]
                scores = user_vectors[batch] @ item_vectors.T
            seen = interactions[batch].tocoo()
            scores[seen.row, seen.col] = -torch.inf
            ranked.extend(scores.topk(TOP_K, dim=1).indices.cpu().tolist())
        standalone[name] = recall_at_20(users, ranked, validation)

    settings = (0.0, 0.10, *((0.10, variant, weight)
                            for variant in variants for weight in (0.05, 0.15, 0.30)))
    rankings = predict_hybrid(model, features, profiles, train, users, settings, 1024,
                              semantic_content=variants, top_k=DIAGNOSTIC_DEPTH, **options)
    first = rankings[0.0]
    original = recall_at_20(users, [items[:TOP_K] for items in first], validation)
    if original["validation_hits"] != expected_hits:
        raise ValueError("Product text experiment did not reproduce the original ensemble")
    control = [rerank_protected(old, new, 18, 30) for old, new in zip(first, rankings[0.10], strict=True)]
    control_hits = [validation[user].intersection(row) for user, row in zip(users, control, strict=True)]
    results = []
    for setting in settings[2:]:
        _, name, weight = setting
        ranked = [rerank_protected(old, new, 18, 30) for old, new in zip(first, rankings[setting], strict=True)]
        hits = [validation[user].intersection(row) for user, row in zip(users, ranked, strict=True)]
        results.append({
            "variant": name, "weight_in_content": weight, **recall_at_20(users, ranked, validation),
            "gained_hits": sum(len(new - old) for old, new in zip(control_hits, hits, strict=True)),
            "lost_hits": sum(len(old - new) for old, new in zip(control_hits, hits, strict=True)),
        })
    return {
        "encoder": json.loads((embeddings / "metadata.json").read_text(encoding="utf-8")),
        "standalone": standalone, "fism_control": recall_at_20(users, control, validation),
        "protected_top": 18, "candidate_depth": 30, "results": results,
    }


def compare_fixed_e5(embeddings, interactions, users, validation, prior_targets,
                     model, features, profiles, train, device, ranking_export=None, **options):
    encoder = json.loads((embeddings / "metadata.json").read_text(encoding="utf-8"))
    if encoder["model"] != E5_MODEL or encoder["max_tokens"] != 256 or encoder["prefix"] != "query: ":
        raise ValueError("The validated E5 encoder is required")
    variant = "title_category"
    variants = load_semantic_profiles(embeddings, interactions, device, selected=(variant,))
    setting = (0.10, variant, 0.05)
    ranks = predict_hybrid(
        model, features, profiles, train, users, (0.0, 0.10, setting), 1024,
        semantic_content=variants, top_k=DIAGNOSTIC_DEPTH, **options,
    )
    reranked = [
        [rerank_protected(old, new, 18, 30) for old, new in zip(ranks[0.0], ranks[key], strict=True)]
        for key in (0.10, setting)
    ]
    fixed, e5 = reranked
    if any(before[:18] != after[:18] for before, after in zip(fixed, e5, strict=True)):
        raise ValueError("E5 changes the protected prefix")
    if ranking_export is not None:
        ranking_export.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ranking_export, users=np.asarray(users), item_ids=np.asarray(e5, dtype=np.int32))

    def score(targets):
        gained = lost = 0
        for user, before, after in zip(users, fixed, e5, strict=True):
            old_hits = targets[user].intersection(before)
            new_hits = targets[user].intersection(after)
            gained += len(new_hits - old_hits)
            lost += len(old_hits - new_hits)
        return {
            "targets": sum(len(items) for items in targets.values()),
            "fism_control": recall_at_20(users, fixed, targets), "e5": recall_at_20(users, e5, targets),
            "gained_hits": gained, "lost_hits": lost,
        }

    unused = {user: validation[user] - prior_targets.get(user, set()) for user in users}
    return {
        "encoder": encoder, "variant": variant, "weight_in_content": 0.05,
        "protected_top": 18, "candidate_depth": 30,
        "changed_item_sets": sum(set(before) != set(after) for before, after in zip(fixed, e5, strict=True)),
        "all_targets": score(validation), "targets_absent_from_prior_validation": score(unused),
    }


def compare_transformer(embeddings, histories, checkpoint, interactions, users, validation,
                        model, features, profiles, train, **options):
    from masked_item_transformer import MaskedItemTransformer, batches

    device = next(model.parameters()).device
    variant = "title_category"
    semantic = load_semantic_profiles(embeddings, interactions, device, selected=(variant,))
    transformer = MaskedItemTransformer().to(device)
    transformer.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    transformer.eval()

    def score(batch):
        return torch.cat([transformer(sequence, positions)
                          for _, sequence, positions, _ in batches(histories, batch, None)], dim=0)

    control = (0.10, variant, 0.05)
    fractions = (0.05, 0.10, 0.20)
    settings = (0.0, control, *[(*control, fraction) for fraction in fractions])
    ranks = predict_hybrid(
        model, features, profiles, train, users, settings, 1024, semantic_content=semantic,
        transformer_score=score, top_k=DIAGNOSTIC_DEPTH, **options,
    )
    base = [rerank_protected(old, new, 18, 30) for old, new in zip(ranks[0.0], ranks[control], strict=True)]
    base_hits = [validation[user].intersection(row) for user, row in zip(users, base, strict=True)]
    results = []
    for fraction in fractions:
        reranked = [rerank_protected(old, new, 18, 30)
                    for old, new in zip(ranks[0.0], ranks[(*control, fraction)], strict=True)]
        hits = [validation[user].intersection(row) for user, row in zip(users, reranked, strict=True)]
        results.append({
            "transformer_weight_in_collaborative": fraction,
            **recall_at_20(users, reranked, validation),
            "gained_hits": sum(len(new - old) for old, new in zip(base_hits, hits, strict=True)),
            "lost_hits": sum(len(old - new) for old, new in zip(base_hits, hits, strict=True)),
            "changed_item_sets": sum(set(old) != set(new) for old, new in zip(base, reranked, strict=True)),
        })
    return {"variant": "chronological", "protected_top": 18, "candidate_depth": 30,
            "e5_weight_in_content": 0.05, "baseline": recall_at_20(users, base, validation), "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--separate-fields", action="store_true")
    parser.add_argument("--model", choices=(MODEL, BGE_MODEL, E5_MODEL), default=MODEL)
    args = parser.parse_args()
    encode(args.metadata, args.output_dir, args.separate_fields, args.model)
