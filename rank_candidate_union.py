"""Cross-fit LambdaRank over the full union of independent candidates."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from baseline import NUM_ITEMS, TOP_K, load_data
from lightgcn import fingerprint, load_split, pairs_array, recall_at_20, save_json


SOURCE_NAMES = ("graph", "item_cf", "ease", "ordering")
FEATURES = ("graph_rank", "item_cf_rank", "ease_rank", "ordering_rank", "baseline_rank",
            "source_count", "rrf_score", "item_support", "user_history_count")
GRAPH_EXPANSION_FEATURES = ("in_graph_expansion", "graph_expansion_rank")


def candidate_features(arrays, users, train, validation, support, scores, extra_features, context=None):
    source_arrays = [arrays[name] for name in SOURCE_NAMES]
    baseline = arrays["baseline"]
    depth = baseline.shape[1]
    item_groups = []
    feature_groups = []
    label_groups = []
    for index, user in enumerate(users):
        sources = [source[index] for source in source_arrays]
        pool = (*sources, arrays["extra_candidates"][index]) if "extra_candidates" in arrays else sources
        items = np.unique(np.concatenate(pool))
        ranks = np.full((len(items), len(sources) + 1), depth + 1, dtype=np.float32)
        for column, row in enumerate(sources):
            ranks[np.searchsorted(items, row), column] = np.arange(1, len(row) + 1)
        common, positions, prior_positions = np.intersect1d(items, baseline[index], return_indices=True)
        if len(common):
            ranks[positions, -1] = prior_positions + 1
        present = ranks[:, :len(sources)] <= depth
        features = np.column_stack((
            ranks, present.sum(axis=1), (present / (60 + ranks[:, :len(sources)])).sum(axis=1),
            support[items], np.full(len(items), len(train[user])),
        )).astype(np.float32)
        if "graph_expansion" in arrays:
            expanded = arrays["graph_expansion"][index]
            expansion_ranks = np.zeros(len(items), dtype=np.float32)
            expansion_ranks[np.searchsorted(items, expanded)] = np.arange(1, len(expanded) + 1)
            features = np.column_stack((features, expansion_ranks > 0, expansion_ranks))
        if scores is not None:
            scored_items, indices = np.unique(scores["items"][index], return_index=True)
            if not np.array_equal(scored_items, items):
                raise ValueError("Scored items differ from the fixed candidate union")
            features = np.column_stack((features, *(scores[name][index, indices] for name in extra_features)))
        if context is not None:
            features = np.column_stack((features, context.features(user, items)))
        labels = np.isin(items, list(validation[user])).astype(np.int8)
        item_groups.append(items)
        feature_groups.append(features)
        label_groups.append(labels)
    return item_groups, feature_groups, label_groups


def crossfit(users, items, features, labels, output_dir, feature_names, columns=slice(None),
             algorithm="lambdarank", ensemble_reference=None):
    rng = np.random.default_rng(123)
    folds = rng.permutation(len(users)) % 2
    ranked = np.empty((len(users), TOP_K), dtype=np.int32)
    records = []
    positive = np.asarray([row.any() for row in labels])
    if ensemble_reference is not None:
        with np.load(ensemble_reference / "reranked.npz") as archive:
            if not np.array_equal(users, archive["users"]):
                raise ValueError("Reference predictions use different users")
            reference_top20 = archive["item_ids"]
    for fold in (0, 1):
        training = np.flatnonzero((folds != fold) & positive)
        held_out = np.flatnonzero(folds == fold)
        x = np.concatenate([features[i][:, columns] for i in training])
        y = np.concatenate([labels[i] for i in training])
        sizes = [len(items[i]) for i in training]
        if algorithm == "catboost":
            from catboost import CatBoostRanker, Pool

            training_pool = Pool(x, y, group_id=np.repeat(np.arange(len(sizes)), sizes),
                                 feature_names=list(feature_names))
            models = []
            if ensemble_reference is not None:
                reference = CatBoostRanker().load_model(str(ensemble_reference / f"ranker_fold{fold}.cbm"))
                if reference.feature_names_ != list(feature_names) or reference.tree_count_ != 120:
                    raise ValueError("Reference model differs from ensemble recipe")
                models.append(reference)
            for seed in (43, 44) if ensemble_reference is not None else (42,):
                model = CatBoostRanker(
                    loss_function="YetiRank:mode=NDCG;top=20", iterations=120, depth=5,
                    learning_rate=0.05, random_seed=seed, thread_count=8, verbose=False,
                    allow_writing_files=False,
                )
                model.fit(training_pool)
                suffix = f"_seed{seed}" if ensemble_reference is not None else ""
                model.save_model(str(output_dir / f"ranker_fold{fold}{suffix}.cbm"))
                models.append(model)
                if ensemble_reference is not None:
                    print(f"fold {fold} model seed {seed} trained", flush=True)
            rounds = model.tree_count_
            del training_pool
        else:
            dataset = lgb.Dataset(x, label=y, group=sizes, feature_name=list(feature_names))
            model = lgb.train({
                "objective": "lambdarank", "lambdarank_truncation_level": 23, "learning_rate": 0.05,
                "num_leaves": 15, "min_data_in_leaf": 100, "num_threads": 8, "verbosity": -1,
                "seed": 42, "deterministic": True, "force_col_wise": True,
            }, dataset, num_boost_round=120)
            model.save_model(str(output_dir / f"ranker_fold{fold}.txt"))
            rounds = model.current_iteration()
        del x, y
        for start in range(0, len(held_out), 256):
            batch = held_out[start:start + 256]
            batch_features = np.concatenate([features[i][:, columns] for i in batch])
            if algorithm == "catboost":
                member_scores = [member.predict(batch_features, thread_count=8) for member in models]
                predictions = np.mean(member_scores, axis=0) if ensemble_reference is not None else member_scores[0]
            else:
                predictions = model.predict(batch_features, num_threads=8)
            offset = 0
            for i in batch:
                end = offset + len(items[i])
                if ensemble_reference is not None:
                    original = np.argsort(-member_scores[0][offset:end], kind="stable")[:TOP_K]
                    if not np.array_equal(items[i][original], reference_top20[i]):
                        raise ValueError("Saved reference model does not reproduce its Top-20")
                order = np.argsort(-predictions[offset:end], kind="stable")[:TOP_K]
                ranked[i] = items[i][order]
                offset = end
        records.append({"fold": fold, "training_users_with_positive_candidates": len(training),
                        "evaluation_users": len(held_out), "boosting_rounds": rounds})
        print(json.dumps(records[-1]), flush=True)
    return ranked, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "validation-file", "candidate-dir", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--score-dir", type=Path)
    parser.add_argument("--context-grid", action="store_true", help="Ablate purchases and product metadata")
    parser.add_argument("--algorithm", choices=("lambdarank", "catboost"), default="lambdarank")
    parser.add_argument("--extra-score-dir", type=Path)
    parser.add_argument("--fixed-catboost-recipe", action="store_true",
                        help="Fit only the selected CatBoost context recipe")
    parser.add_argument("--without-e5", action="store_true",
                        help="Drop the e5_score column from the fixed CatBoost recipe")
    parser.add_argument("--additional-field-grid", action="store_true",
                        help="Fit three fixed-recipe variants for newly tested input fields")
    parser.add_argument("--catalog-field-grid", nargs="?", const="all", choices=("all", "main_category"),
                        help="Fit separate catalog summary variants or only main_category")
    parser.add_argument("--catboost-ensemble-reference", type=Path,
                        help="Average saved seed-42 predictions with new seed-43 and seed-44 models")
    parser.add_argument("--graph-expansion-features", action="store_true",
                        help="Include source membership and rank for saved graph additions")
    parser.add_argument("--purchase-affinity-only", action="store_true",
                        help="Add purchase affinity to matched CatBoost without the extra content scores")
    extra_model = parser.add_mutually_exclusive_group()
    extra_model.add_argument("--fism-score-dir", type=Path)
    extra_model.add_argument("--diffrec-score-dir", type=Path)
    extra_model.add_argument("--vbpr-score-dir", type=Path)
    args = parser.parse_args()
    if args.context_grid and not args.score_dir:
        parser.error("--context-grid requires --score-dir")
    if args.algorithm == "catboost" and not args.context_grid:
        parser.error("This CatBoost experiment requires --context-grid for the matched input")
    if args.extra_score_dir and (not args.context_grid or not args.score_dir):
        parser.error("--extra-score-dir requires the base score and context features")
    if args.fixed_catboost_recipe and (not args.extra_score_dir or (
        args.algorithm != "catboost" and not args.graph_expansion_features
    )):
        parser.error("--fixed-catboost-recipe requires the full context features")
    if args.without_e5 and not args.fixed_catboost_recipe:
        parser.error("--without-e5 requires --fixed-catboost-recipe")
    if (args.additional_field_grid or args.catalog_field_grid) and (
        args.algorithm != "catboost" or not args.fixed_catboost_recipe or args.without_e5
        or args.catboost_ensemble_reference or (args.additional_field_grid and args.catalog_field_grid)
    ):
        parser.error("Field grids require the standard fixed CatBoost recipe and one grid at a time")
    if args.catboost_ensemble_reference and (args.algorithm != "catboost" or not args.fixed_catboost_recipe):
        parser.error("--catboost-ensemble-reference requires the fixed CatBoost recipe")
    if args.graph_expansion_features and not args.fixed_catboost_recipe:
        parser.error("--graph-expansion-features requires --fixed-catboost-recipe")
    if args.purchase_affinity_only and (
        args.algorithm != "catboost" or not args.extra_score_dir or args.fixed_catboost_recipe
    ):
        parser.error("--purchase-affinity-only requires the CatBoost context scores")
    model_scores = args.fism_score_dir or args.diffrec_score_dir or args.vbpr_score_dir
    extra_model_name = "fism" if args.fism_score_dir else "vbpr" if args.vbpr_score_dir else "diffrec"
    if model_scores and (not args.fixed_catboost_recipe or not args.extra_score_dir):
        parser.error("Additional model scores require the selected full CatBoost recipe")
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    data_hash, split_hash = fingerprint(pairs_array(data)), fingerprint(pairs_array(validation))
    stored = json.loads((args.candidate_dir / "metrics.json").read_text(encoding="utf-8"))
    if stored["split_hash"] != split_hash or stored["data_hash"] != data_hash:
        raise ValueError("Candidate metrics do not match the requested split")
    users = sorted(user for user, items in validation.items() if items)
    support = np.bincount(pairs_array(train)[:, 1], minlength=NUM_ITEMS)
    with np.load(args.candidate_dir / "candidates.npz") as saved:
        if not np.array_equal(saved["users"], users):
            raise ValueError("Candidate users do not match the requested split")
        arrays = {name: saved[name] for name in ("baseline", "rrf", *SOURCE_NAMES)}
        additional = []
        for name, enabled in (("fism", args.fism_score_dir), ("diffrec", args.diffrec_score_dir),
                              ("ensemble", True), ("vbpr", True), ("graph_expansion", True)):
            if f"{name}_extra" in saved.files:
                if not enabled:
                    raise ValueError(f"Expanded {name} candidates require matching scores")
                additional.append(saved[f"{name}_extra"])
        if additional:
            arrays["extra_candidates"] = np.concatenate(additional, axis=1)
        if args.graph_expansion_features:
            if "graph_expansion_extra" not in saved.files:
                raise ValueError("Graph expansion features require saved graph additions")
            arrays["graph_expansion"] = saved["graph_expansion_extra"]
    extra_features = ()
    scores = None
    if args.score_dir:
        scored_record = json.loads((args.score_dir / "metrics.json").read_text(encoding="utf-8"))
        if scored_record["split_hash"] != split_hash or scored_record["data_hash"] != data_hash:
            raise ValueError("Candidate scores do not match the requested split")
        score_names = (*SOURCE_NAMES, "ensemble")
        extra_features = (*score_names, *(f"{name}_gap" for name in score_names))
        with np.load(args.score_dir / "scores.npz") as saved:
            if not np.array_equal(saved["users"], users):
                raise ValueError("Scored users do not match the candidate users")
            scores = {name: saved[name] for name in ("items", *extra_features)}
    content_features = ()
    affinity_features = ()
    if args.extra_score_dir:
        from candidate_pool import CONTEXT_SCORE_NAMES, PURCHASE_SIMILARITY_NAMES

        content_features, affinity_features = CONTEXT_SCORE_NAMES, PURCHASE_SIMILARITY_NAMES
        record = json.loads((args.extra_score_dir / "metrics.json").read_text(encoding="utf-8"))
        if record["data_hash"] != data_hash or record["split_hash"] != split_hash:
            raise ValueError("Additional scores do not match the requested split")
        with np.load(args.extra_score_dir / "scores.npz") as saved:
            if not np.array_equal(saved["users"], users) or not np.array_equal(saved["items"], scores["items"]):
                raise ValueError("Additional scores must follow the original scored items")
            for name in (*content_features, *affinity_features):
                scores[name] = saved[name]
        extra_features = (*extra_features, *content_features, *affinity_features)
    if model_scores:
        model_features = (f"{extra_model_name}_score", f"{extra_model_name}_rank")
        if args.vbpr_score_dir:
            model_features = (*model_features, "image_similarity")
        record = json.loads((model_scores / "metrics.json").read_text(encoding="utf-8"))
        if record["data_hash"] != data_hash or record["split_hash"] != split_hash:
            raise ValueError("Additional model scores do not match the requested split")
        with np.load(model_scores / "scores.npz") as saved:
            if not np.array_equal(saved["users"], users) or not np.array_equal(saved["items"], scores["items"]):
                raise ValueError("Additional model scores are misaligned")
            scores.update({name: saved[name].astype(np.float32, copy=False) for name in model_features})
        extra_features = (*extra_features, *model_features)
    context = None
    feature_names = (*FEATURES, *extra_features)
    if args.graph_expansion_features:
        feature_names = (*FEATURES, *GRAPH_EXPANSION_FEATURES, *extra_features)
    settings = {"lambdarank": feature_names}
    if args.context_grid:
        from ranker_context import JOINT_FEATURES, METADATA_FEATURES, PURCHASE_FEATURES, RankerContext

        context = RankerContext(args.data_dir, train, pairs_array(train), support)
        settings = {
            "purchase": (*feature_names, *PURCHASE_FEATURES),
            "metadata": (*feature_names, *METADATA_FEATURES),
            "combined": (*feature_names, *PURCHASE_FEATURES, *METADATA_FEATURES, *JOINT_FEATURES),
        }
        feature_names = settings["combined"]
        if args.algorithm == "catboost":
            omitted = (*content_features, *affinity_features)
            matching = tuple(name for name in feature_names if name not in omitted)
            settings = {"catboost_matched": matching}
            if args.extra_score_dir:
                settings = {"catboost_content": (*matching, *content_features),
                            "catboost_content_purchase_affinity": feature_names}
            if args.purchase_affinity_only:
                settings = {"catboost_purchase_affinity": (*matching, *affinity_features)}
        if args.fixed_catboost_recipe:
            name = (f"{args.algorithm}_with_{extra_model_name}" if model_scores
                    else f"{args.algorithm}_content_purchase_affinity")
            if args.without_e5:
                name += "_without_e5"
            settings = {name: tuple(column for column in feature_names if column != "e5_score" or not args.without_e5)}
        if args.additional_field_grid or args.catalog_field_grid:
            from additional_ranker_context import FIELD_GROUPS, AdditionalRankerContext, CatalogRankerContext

            if args.catalog_field_grid:
                context = CatalogRankerContext(context, args.data_dir, train)
                groups = {column: (column,) for column in FIELD_GROUPS["catalog_summary"]}
                if args.catalog_field_grid == "main_category":
                    groups = {"main_category_history_share": groups["main_category_history_share"]}
            else:
                context = AdditionalRankerContext(context, args.data_dir, train, pairs_array(train))
                groups = FIELD_GROUPS
            settings = {name: (*feature_names, *columns) for name, columns in groups.items()}
            added_columns = FIELD_GROUPS["catalog_summary"] if args.catalog_field_grid else tuple(
                column for columns in groups.values() for column in columns)
            feature_names = (*feature_names, *added_columns)
    items, features, labels = candidate_features(arrays, users, train, validation, support, scores, extra_features, context)
    del scores
    if sum(row.sum() for row in labels) != stored["untruncated_union"]["hits"]:
        raise ValueError("Candidate union did not reproduce its recorded hits")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    baseline = arrays["baseline"][:, :TOP_K]
    ranked_outputs = {"baseline": baseline, "rrf": arrays["rrf"][:, :TOP_K]}
    folds = {}
    for name, selected in settings.items():
        model_dir = args.output_dir / name if args.context_grid else args.output_dir
        model_dir.mkdir(exist_ok=True)
        columns = [feature_names.index(column) for column in selected]
        ranked, folds[name] = crossfit(users, items, features, labels, model_dir, selected, columns, args.algorithm,
                                       args.catboost_ensemble_reference)
        ranked_outputs[name] = ranked
        np.savez_compressed(model_dir / "reranked.npz", users=np.asarray(users), item_ids=ranked)
    results = {}
    for name, rows in ranked_outputs.items():
        gained = lost = 0
        for user, before, after in zip(users, baseline, rows, strict=True):
            old = validation[user].intersection(before)
            new = validation[user].intersection(after)
            gained += len(new - old)
            lost += len(old - new)
        results[name] = {**recall_at_20(users, rows, validation), "gained_hits": gained, "lost_hits": lost}
    metrics = {"data_hash": data_hash, "split_hash": split_hash, "features": feature_names, "fold_seed": 123,
               "feature_sets": settings, "algorithm": args.algorithm,
               "folds": folds if args.context_grid else folds["lambdarank"],
               "candidate_union": stored["untruncated_union"], "results": results}
    if args.catboost_ensemble_reference:
        metrics["catboost_seeds"] = [42, 43, 44]
    save_json(args.output_dir / "metrics.json", metrics)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
