"""Evaluate a review-order neighborhood against shuffled user positions."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, vstack

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data, write_csv
from content_hybrid import binary_interactions, hits_by_item_support, item_cf_matrices, item_cf_similarity, item_profiles
from content_hybrid import predict_hybrid, user_profiles
from lightgcn import LightGCN, build_graph, fingerprint, load_split, pairs_array, positive_int, predict, recall_at_20, save_json
from mult_vae import MultVAE


def review_user_order(path, data, train):
    seen = set()
    ordered = {}
    rows = 0
    with path.open(encoding="utf-8-sig") as reviews:
        for line in reviews:
            review = json.loads(line)
            user, item = int(review["user_id"]), int(review["item_id"])
            if user not in data or item not in data[user]:
                raise ValueError(f"Review pair ({user}, {item}) is absent from train.csv")
            rows += 1
            seen.add((user, item))
            if item in train[user]:
                ordered.setdefault(user, None)
    if len(seen) != sum(map(len, data.values())) or rows != len(seen):
        raise ValueError("Review and train pairs do not have a one-to-one correspondence")
    if len(ordered) != len(train):
        raise ValueError("Some users have no training review position")
    return np.asarray(list(ordered)), rows


def neighbor_scores(order, interactions, radius, taste_boosts=()):
    positions = np.full(NUM_USERS, -1, dtype=np.int64)
    positions[order] = np.arange(len(order))
    offsets = np.r_[np.arange(-radius, 0), np.arange(1, radius + 1)]
    neighbors = positions[order, None] + offsets
    valid = (neighbors >= 0) & (neighbors < len(order))
    neighbor_users = order[neighbors[valid]]
    degree = np.diff(interactions.indptr)
    distance = np.broadcast_to(np.abs(offsets), neighbors.shape)[valid]
    weights = (1 / np.sqrt(distance * degree[neighbor_users])).astype(np.float32)
    source_users = np.broadcast_to(order[:, None], neighbors.shape)[valid]

    def score(edge_weights):
        neighborhood = csr_matrix(
            (edge_weights, (source_users, neighbor_users)), shape=(NUM_USERS, NUM_USERS),
        )
        return (neighborhood @ interactions).tocsr()

    if not taste_boosts:
        return score(weights)
    cosine = np.zeros(len(weights), dtype=np.float32)
    for start in range(0, len(weights), 16384):
        part = slice(start, start + 16384)
        left, right = source_users[part], neighbor_users[part]
        overlap = interactions[left].multiply(interactions[right]).sum(axis=1).A1
        cosine[part] = overlap / np.sqrt(degree[left] * degree[right])
    return {
        boost: score(weights * (1 + boost * cosine))
        for boost in taste_boosts
    }


def interaction_signals(data_dir, train, pairs):
    ratings, purchases = {}, {}
    with (data_dir / "train.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            user, item = int(row["user_id"]), int(row["item_id"])
            if item in train[user]:
                rating = float(row["rating"])
                if not np.isfinite(rating) or not 1 <= rating <= 5:
                    raise ValueError(f"Invalid rating for ({user}, {item})")
                ratings[user, item] = rating
    with (data_dir / "train_reviews.jsonl").open(encoding="utf-8-sig") as source:
        for line in source:
            row = json.loads(line)
            user, item = int(row["user_id"]), int(row["item_id"])
            if item in train[user]:
                verified = row["verified_purchase"]
                if not isinstance(verified, bool):
                    raise ValueError(f"Invalid purchase flag for ({user}, {item})")
                purchases[user, item] = verified
    rating = np.fromiter((ratings[u, i] for u, i in pairs), dtype=np.float32, count=len(pairs))
    verified = np.fromiter((purchases[u, i] for u, i in pairs), dtype=np.float32, count=len(pairs))
    return {"rating": (rating - 1) / 4, "verified_purchase": verified}, {
        "rating_counts": {str(value): int(count) for value, count in Counter(rating).items()},
        "verified_purchase_count": int(verified.sum()),
        "training_pairs": len(pairs),
    }


def local_cf(order, interactions, source_exponent, group_size=256, padding=128):
    scores = []
    for start in range(0, len(order), group_size):
        stop = min(start + group_size, len(order))
        neighborhood = order[max(0, start - padding):min(len(order), stop + padding)]
        similarity = item_cf_similarity(interactions[neighborhood], source_exponent)
        scores.append(interactions[order[start:stop]] @ similarity)
    return vstack(scores, format="csr")[np.argsort(order)]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "checkpoint", "vae-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation-file", type=Path)
    mode.add_argument("--submit", action="store_true")
    parser.add_argument("--baseline-metrics", type=Path)
    parser.add_argument("--recvae-dir", type=Path, help="Validate RecVAE in the existing Mult-VAE slot")
    parser.add_argument("--diffrec-dir", type=Path, help="Validate DiffRec in the existing Mult-VAE slot")
    parser.add_argument("--recvae-weight-grid", action="store_true", help="Sweep the RecVAE blend weight")
    parser.add_argument("--diffrec-weight-grid", action="store_true", help="Sweep the DiffRec blend weight")
    parser.add_argument("--diffrec-diagnostics", action="store_true", help="Analyze DiffRec rank changes and protected reranking")
    parser.add_argument("--higher-order-cf", action="store_true", help="Validate signed item-pair ridge CF")
    parser.add_argument("--fine-grid", action="store_true",
                        help="Compare radii 8–32 and blend weights 2.5–10% in validation")
    parser.add_argument("--taste-grid", action="store_true",
                        help="Compare shared-item cosine boosts with radius 16")
    parser.add_argument("--review-blend", action="store_true",
                        help="Validate review TF-IDF on top of the existing ordering blend")
    parser.add_argument("--review-lightfm-dir", type=Path,
                        help="Add review LightFM on top of the existing ordering blend")
    parser.add_argument("--review-lightfm-weight", type=float)
    parser.add_argument("--weighted-cf", action="store_true",
                        help="Compare rating and verified purchase weights in item-item CF")
    parser.add_argument("--ordering-cf-product", action="store_true",
                        help="Validate a product of positive ordering and item-item CF scores")
    parser.add_argument("--asymmetric-cf", action="store_true",
                        help="Compare source and candidate popularity normalization in item-item CF")
    parser.add_argument("--local-cf", action="store_true",
                        help="Compare review-order segments with shuffled segments in validation")
    parser.add_argument("--xsimgcl-dir", type=Path,
                        help="Validate XSimGCL in the current ensemble's LightGCN slot")
    parser.add_argument("--xsimgcl-mix", action="store_true",
                        help="Compare mixtures of LightGCN and XSimGCL inside the collaborative slot")
    parser.add_argument("--xsimgcl-weight", type=float,
                        help="XSimGCL fraction of the collaborative score for submission")
    parser.add_argument("--fism-dir", type=Path,
                        help="Validate FISM mixtures in the item-item CF slot")
    parser.add_argument("--fism-diagnostics", action="store_true", help="Analyze FISM coverage and protected reranking")
    parser.add_argument("--transformer-candidates", type=Path, help="Measure additional masked Transformer candidates")
    parser.add_argument("--independent-candidate-pools", action="store_true", help="Compare fixed-budget retrieval pools")
    parser.add_argument("--ranker-pool-embeddings", type=Path, help="Generate CatBoost candidates and feature scores together")
    parser.add_argument("--candidate-coverage-pool", type=Path,
                        help="Compare deeper and support-filtered retrieval against the saved validation pool")
    expansion_mode = parser.add_mutually_exclusive_group()
    expansion_mode.add_argument("--fism-pool-expansion", nargs=2, type=Path, metavar=("FIXED_POOL", "FISM_DIR"))
    expansion_mode.add_argument("--diffrec-pool-expansion", nargs=2, type=Path, metavar=("FIXED_POOL", "DIFFREC_DIR"))
    expansion_mode.add_argument("--ensemble-pool-expansion", type=Path, metavar="FIXED_POOL")
    expansion_mode.add_argument("--vbpr-pool-expansion", nargs=2, type=Path, metavar=("FIXED_POOL", "VBPR_DIR"))
    expansion_mode.add_argument("--graph-pool-expansion", nargs=3, metavar=("FIXED_POOL", "EXPANSION_DIR", "POLICY"))
    expansion_mode.add_argument("--text-pool-expansion", nargs=2, type=Path, metavar=("FIXED_POOL", "TOWER_DIR"))
    parser.add_argument("--candidate-context-scores", nargs=2, type=Path,
                        metavar=("FIXED_SCORES", "E5_EMBEDDINGS"), help="Export extra features for the fixed pool")
    parser.add_argument("--transformer-blend-dir", type=Path, help="Validate time-ordered Transformer with the E5 submission recipe")
    parser.add_argument("--fism-last-slot", action="store_true", help="Evaluate FISM candidates for the final slot")
    parser.add_argument("--ease-recheck", type=positive_int, help="Recheck EASE against the FISM reranker")
    parser.add_argument("--product-text-dir", type=Path, help="Product text embeddings for the FISM reranker")
    parser.add_argument("--product-text-holdout", type=Path, nargs=2,
                        metavar=("PRIOR_SPLIT_1", "PRIOR_SPLIT_2"), help="Compare the fixed E5 recipe once")
    parser.add_argument("--protected-reference", type=Path, help="Existing CSV whose top 18 recommendations are protected")
    parser.add_argument("--ease-submit", action="store_true", help="Submit the validated EASE 500 reranker")
    parser.add_argument("--cf-source-exponent", type=float, default=0.5,
                        help="Source-item normalization exponent for full-data submission")
    parser.add_argument("--verified-purchase-boost", type=float,
                        help="Add this weight to verified purchase interactions for submission")
    args = parser.parse_args()
    if args.text_pool_expansion and not args.ranker_pool_embeddings:
        parser.error("--text-pool-expansion requires ranker pool generation")
    if args.graph_pool_expansion and (
        not args.ranker_pool_embeddings or not args.validation_file
        or args.graph_pool_expansion[2] not in ("deeper", "support_21_100")
    ):
        parser.error("--graph-pool-expansion requires validation pool generation and a supported policy")
    if args.candidate_coverage_pool and (
        not args.validation_file or not args.xsimgcl_dir or args.xsimgcl_mix or args.ranker_pool_embeddings
    ):
        parser.error("--candidate-coverage-pool requires the fixed XSimGCL validation setup")
    if (args.fism_pool_expansion or args.diffrec_pool_expansion or args.vbpr_pool_expansion) and (
        not args.ranker_pool_embeddings or not args.validation_file
    ):
        parser.error("FISM, DiffRec and VBPR expansion require validation candidate generation")
    if args.ensemble_pool_expansion and not args.ranker_pool_embeddings:
        parser.error("Ensemble pool expansion requires candidate generation")
    if args.ranker_pool_embeddings and (
        not args.xsimgcl_dir or not args.review_lightfm_dir or args.fism_dir
        or args.xsimgcl_mix or args.independent_candidate_pools or args.candidate_context_scores
        or (args.submit and (args.xsimgcl_weight != 0.25 or args.cf_source_exponent != 0.40
                             or args.verified_purchase_boost != 0.5))
    ):
        parser.error("--ranker-pool-embeddings requires the fixed candidate source settings")
    if args.candidate_context_scores and (
        not args.validation_file or not args.xsimgcl_dir or args.xsimgcl_mix or args.fism_dir
        or args.independent_candidate_pools
    ):
        parser.error("--candidate-context-scores requires fixed XSimGCL validation")
    if args.independent_candidate_pools and (
        not args.validation_file or not args.xsimgcl_dir or args.xsimgcl_mix or args.fism_dir
        or args.higher_order_cf or args.recvae_dir or args.diffrec_dir
    ):
        parser.error("--independent-candidate-pools requires the fixed XSimGCL validation setup")
    if args.transformer_blend_dir and (not args.product_text_dir or not args.validation_file or args.product_text_holdout):
        parser.error("--transformer-blend-dir requires standard E5 validation")
    if args.transformer_candidates and (not args.fism_diagnostics or args.submit):
        parser.error("--transformer-candidates requires --fism-diagnostics in validation")
    if args.product_text_holdout and (not args.product_text_dir or not args.validation_file):
        parser.error("--product-text-holdout requires product text validation")
    if args.product_text_dir and (not args.fism_dir or args.fism_diagnostics or args.ease_recheck or args.ease_submit):
        parser.error("--product-text-dir requires FISM without a competing experiment")
    if bool(args.protected_reference) != bool(args.submit and args.product_text_dir):
        parser.error("Product text submission requires --protected-reference")
    if args.fism_last_slot and (not args.fism_diagnostics or args.submit):
        parser.error("--fism-last-slot requires --fism-diagnostics in validation")
    if args.ease_submit and (not args.submit or not args.fism_dir):
        parser.error("--ease-submit requires --submit and --fism-dir")
    if args.ease_recheck is not None and (not args.fism_dir or args.fism_diagnostics or args.submit):
        parser.error("--ease-recheck requires FISM validation")
    if args.fism_diagnostics and not args.fism_dir:
        parser.error("--fism-diagnostics requires --fism-dir")
    if args.diffrec_diagnostics and (not args.diffrec_dir or args.diffrec_weight_grid):
        parser.error("--diffrec-diagnostics requires --diffrec-dir without the weight grid")
    if args.higher_order_cf and (not args.validation_file or not args.xsimgcl_dir
                                 or args.xsimgcl_mix or args.fism_dir or args.recvae_dir):
        parser.error("--higher-order-cf requires the fixed XSimGCL validation ensemble")
    if args.recvae_weight_grid and not args.recvae_dir:
        parser.error("--recvae-weight-grid requires --recvae-dir")
    if args.diffrec_weight_grid and not args.diffrec_dir:
        parser.error("--diffrec-weight-grid requires --diffrec-dir")
    if (args.recvae_dir or args.diffrec_dir) and (
        not args.validation_file or not args.xsimgcl_dir or args.xsimgcl_mix
        or args.fism_dir or args.higher_order_cf or not args.review_lightfm_dir
        or (args.recvae_dir and args.diffrec_dir)
    ):
        parser.error("Choose one replacement model for the fixed XSimGCL and review LightFM validation ensemble")
    if args.fism_dir and (not args.xsimgcl_dir or args.xsimgcl_mix):
        parser.error("--fism-dir requires XSimGCL without --xsimgcl-mix")
    if args.fism_dir and args.submit and (
        args.fism_diagnostics or args.xsimgcl_weight != 0.25
        or args.verified_purchase_boost != 0.5 or args.cf_source_exponent != 0.40
    ):
        parser.error("FISM submission requires the fixed XSimGCL and weighted CF configuration")
    if args.xsimgcl_mix and not args.xsimgcl_dir:
        parser.error("--xsimgcl-mix requires --xsimgcl-dir")
    if args.xsimgcl_weight is not None and (
        not args.submit or not args.xsimgcl_dir or not 0 <= args.xsimgcl_weight <= 1
    ):
        parser.error("--xsimgcl-weight requires submission with an XSimGCL checkpoint")
    if not 0 <= args.cf_source_exponent <= 1 or (not args.submit and args.cf_source_exponent != 0.5):
        parser.error("--cf-source-exponent requires submission and a value from 0 to 1")
    if args.validation_file and args.baseline_metrics is None and not (
        args.product_text_holdout or args.ranker_pool_embeddings or args.candidate_coverage_pool
    ):
        parser.error("--baseline-metrics is required for validation")
    if args.fine_grid and args.submit:
        parser.error("--fine-grid requires validation")
    if args.taste_grid and (args.submit or args.fine_grid):
        parser.error("--taste-grid requires validation without --fine-grid")
    if args.review_blend and (args.submit or args.fine_grid or args.taste_grid):
        parser.error("--review-blend requires standard validation mode")
    if args.review_lightfm_dir and (args.fine_grid or args.taste_grid or args.review_blend):
        parser.error("--review-lightfm-dir cannot be combined with validation sweeps")
    if args.review_lightfm_weight is not None and (
        not args.submit or not args.review_lightfm_dir or not 0 <= args.review_lightfm_weight <= 1
    ):
        parser.error("--review-lightfm-weight requires --submit and --review-lightfm-dir")
    if args.submit and args.review_lightfm_dir and args.review_lightfm_weight is None:
        parser.error("Submission with review LightFM requires --review-lightfm-weight")
    if args.weighted_cf and (args.submit or not args.review_lightfm_dir):
        parser.error("--weighted-cf requires validation with --review-lightfm-dir")
    if args.ordering_cf_product and (args.submit or not args.review_lightfm_dir or args.weighted_cf):
        parser.error("--ordering-cf-product requires validation with review LightFM")
    if args.asymmetric_cf and (
        args.submit or not args.review_lightfm_dir or args.weighted_cf or args.ordering_cf_product
    ):
        parser.error("--asymmetric-cf requires validation with review LightFM")
    if args.local_cf and (
        args.submit or not args.review_lightfm_dir or args.weighted_cf
        or args.ordering_cf_product or args.asymmetric_cf
    ):
        parser.error("--local-cf requires validation with review LightFM")
    if args.xsimgcl_dir and (
        not args.review_lightfm_dir or args.weighted_cf or args.ordering_cf_product
        or args.asymmetric_cf or args.local_cf
    ):
        parser.error("--xsimgcl-dir requires review LightFM")
    if args.submit and args.xsimgcl_dir and (args.xsimgcl_weight is None or args.xsimgcl_mix):
        parser.error("XSimGCL submission requires --xsimgcl-weight")
    if args.xsimgcl_weight is not None and args.review_lightfm_weight != 0.10:
        parser.error("XSimGCL submission requires the established 10% review LightFM weight")
    if args.verified_purchase_boost is not None and (
        not args.submit or not args.review_lightfm_dir
        or not np.isfinite(args.verified_purchase_boost) or args.verified_purchase_boost < 0
    ):
        parser.error("--verified-purchase-boost requires submission with review LightFM and a finite nonnegative boost")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    data, test_users, _ = load_data(args.data_dir)
    train, validation = (load_split(data, args.validation_file, 42, 0.1)
                         if args.validation_file else (data, {}))
    pairs = pairs_array(train)
    split_hash = fingerprint(pairs_array(validation)) if args.validation_file else None
    data_hash = fingerprint(pairs_array(data))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    vae_metrics = json.loads((args.vae_dir / "metrics.json").read_text(encoding="utf-8"))
    if any(r["split_hash"] != split_hash or r["data_hash"] != data_hash
           for r in (checkpoint, vae_metrics)):
        raise ValueError("Checkpoints do not match the selected data split")
    if checkpoint["model"] != "lightgcn" or config.get("item_bias", False):
        raise ValueError("A bias-free LightGCN checkpoint is required")
    lightgcn = LightGCN(NUM_USERS, NUM_ITEMS, config["embedding_dim"], config["layers"],
                        build_graph(pairs, NUM_USERS, NUM_ITEMS, device)).to(device)
    lightgcn.load_state_dict(checkpoint["state_dict"])
    lightgcn.eval()
    vae = MultVAE().to(device)
    vae_file = "final.pt" if args.submit else "best.pt"
    vae.load_state_dict(torch.load(args.vae_dir / vae_file, map_location="cpu", weights_only=True))
    vae.eval()
    features, _ = item_profiles(args.data_dir / "item_meta.jsonl")
    profiles = user_profiles(features, pairs, None, None)
    interactions = binary_interactions(pairs)
    order, review_rows = review_user_order(args.data_dir / "train_reviews.jsonl", data, train)
    review_model = None
    review_metrics = {}
    if args.review_lightfm_dir:
        from lightfm_experiment import FeatureMF, metadata_with_reviews

        lightfm = json.loads((args.review_lightfm_dir / "metrics.json").read_text(encoding="utf-8"))
        if lightfm["split_hash"] != split_hash or lightfm["data_hash"] != data_hash:
            raise ValueError("Review LightFM checkpoint does not match the selected data")
        metadata, review_metrics = metadata_with_reviews(
            args.data_dir, train, features, len(pairs), sum(map(len, validation.values())),
        )
        review_model = FeatureMF(metadata, device).to(device)
        review_model.load_state_dict(torch.load(
            args.review_lightfm_dir / "final.pt", map_location="cpu", weights_only=True,
        ))
        review_model.eval()
        review_metrics.update(review_model="lightfm", lightfm_epoch=lightfm["results"][-1]["epoch"])
    if args.submit:
        source = "original_16"
        selected = args.review_lightfm_weight if review_model is not None else (source, 0.05)
        xsimgcl_model = None
        xsimgcl_metrics = {}
        if args.xsimgcl_dir:
            from xsimgcl import XSimGCL

            trained = json.loads((args.xsimgcl_dir / "metrics.json").read_text(encoding="utf-8"))
            if trained["model"] != "xsimgcl" or trained["split_hash"] is not None or trained["data_hash"] != data_hash:
                raise ValueError("A full-data XSimGCL checkpoint is required")
            xsimgcl_model = XSimGCL(lightgcn.graph).to(device)
            xsimgcl_model.load_state_dict(torch.load(
                args.xsimgcl_dir / "final.pt", map_location="cpu", weights_only=True,
            ))
            xsimgcl_model.eval()
            selected = args.xsimgcl_weight
            xsimgcl_metrics = {"xsimgcl_weight_in_collaborative": selected,
                               "xsimgcl_epoch": trained["history"][-1]["epoch"]}
        cf_weights = None
        purchase_metrics = {}
        if args.verified_purchase_boost is not None:
            signals, distribution = interaction_signals(args.data_dir, train, pairs)
            cf_weights = 1 + args.verified_purchase_boost * signals["verified_purchase"]
            purchase_metrics = {
                "verified_purchase_boost": args.verified_purchase_boost,
                "verified_purchase_count": distribution["verified_purchase_count"],
                "training_pairs": distribution["training_pairs"],
            }
        options = dict(
            item_cf=item_cf_matrices(pairs, cf_weights, source_exponent=args.cf_source_exponent), mult_vae=vae,
            ordering_scores={source: neighbor_scores(order, interactions, 16)},
            review_model=review_model,
            alternate_collaborative=xsimgcl_model,
        )
        if args.ranker_pool_embeddings:
            from candidate_pool import generate_ranker_pool

            expansion = None
            if args.text_pool_expansion:
                from candidate_pool import load_text_expansion

                expansion = load_text_expansion(*args.text_pool_expansion, list(test_users), train, data_hash, split_hash)
            if args.ensemble_pool_expansion:
                fixed_dir = args.ensemble_pool_expansion
                record = json.loads((fixed_dir / "metrics.json").read_text(encoding="utf-8"))
                if record["data_hash"] != data_hash or record["split_hash"] is not None:
                    raise ValueError("The reference must be a matching full-data pool")
                with np.load(fixed_dir / "candidates.npz") as stored:
                    if not np.array_equal(stored["users"], test_users):
                        raise ValueError("Reference pool user order differs")
                    fixed = {name: stored[name] for name in ("baseline", "graph", "item_cf", "ease", "ordering")}
                expansion = (fixed, fixed["baseline"][:, :TOP_K], "ensemble")
            generate_ranker_pool(
                args.output_dir, data_hash, split_hash, args.ranker_pool_embeddings, interactions,
                signals["verified_purchase"], list(test_users), validation, lightgcn, features, profiles, train,
                expansion=expansion,
                **options,
            )
            return
        fism_metrics = {}
        if args.fism_dir:
            from diffrec_diagnostics import DIAGNOSTIC_DEPTH, rerank_protected
            from fism import FISM

            trained = json.loads((args.fism_dir / "metrics.json").read_text(encoding="utf-8"))
            if trained["model"] != "fism_bpr" or trained["split_hash"] is not None or trained["data_hash"] != data_hash:
                raise ValueError("A matching full-data FISM checkpoint is required")
            fism = FISM(pairs, device).to(device)
            fism.load_state_dict(torch.load(args.fism_dir / "final.pt", map_location="cpu", weights_only=True))
            fism.eval()
            control, rerank = 0.0, 0.10
            if args.ease_submit:
                from ease import fit

                options["joint_ease_weights"] = fit(
                    torch.from_numpy((interactions.T @ interactions).toarray()), 500,
                )
                control, rerank = (0.0, 0.0), (0.10, 0.025)
            if args.product_text_dir:
                from product_text import E5_MODEL, load_semantic_profiles

                metadata = json.loads((args.product_text_dir / "metadata.json").read_text(encoding="utf-8"))
                if metadata["model"] != E5_MODEL or metadata["max_tokens"] != 256:
                    raise ValueError("The validated E5-small-v2 embeddings are required")
                variant = "title_category"
                options["semantic_content"] = load_semantic_profiles(
                    args.product_text_dir, interactions, device, selected=(variant,),
                )
                rerank = (0.10, variant, 0.05)
            ranks = predict_hybrid(
                lightgcn, features, profiles, train, test_users, (control, rerank), 1024,
                fism_model=fism, top_k=DIAGNOSTIC_DEPTH, **options,
            )
            predictions = [
                rerank_protected(before, after, 18, 30)
                for before, after in zip(ranks[control], ranks[rerank], strict=True)
            ]
            fism_metrics = {
                "fism_epoch": trained["history"][-1]["epoch"], "fism_weight_in_item_cf": 0.10,
                "protected_top": 18, "candidate_depth": 30,
            }
            if args.ease_submit:
                fism_metrics.update(ease_lambda=500, ease_weight_in_item_cf=0.025)
            if args.product_text_dir:
                fism_metrics.update(product_text_encoder=metadata, product_text_variant=variant,
                                    product_text_weight_in_content=0.05)
        else:
            predictions = predict_hybrid(
                lightgcn, features, profiles, train, test_users, (selected,), 1024, **options,
            )[selected]
        comparison = {}
        if args.protected_reference:
            with args.protected_reference.open(encoding="utf-8-sig", newline="") as file:
                reference = [(int(row["user_id"]), [int(item) for item in row["item_id"].split()])
                             for row in csv.DictReader(file)]
            if [user for user, _ in reference] != list(test_users):
                raise ValueError("The reference CSV user order does not match the submission")
            fallback = changed_rows = changed_sets = new_items = 0
            for index, (old, new) in enumerate(zip((items for _, items in reference), predictions, strict=True)):
                if len(old) != TOP_K:
                    raise ValueError("Invalid reference recommendation count")
                if old[:18] != new[:18]:
                    predictions[index] = new = old
                    fallback += 1
                changed_rows += old != new
                added = set(new) - set(old)
                changed_sets += bool(added)
                new_items += len(added)
            comparison = {"protected_prefix_fallback_users": fallback, "changed_rows": changed_rows,
                          "changed_item_sets": changed_sets, "new_items": new_items}
        rows = []
        for user, items in zip(test_users, predictions, strict=True):
            if len(items) != TOP_K or len(set(items)) != TOP_K or set(items) & train[user]:
                raise ValueError(f"Invalid Top-20 recommendations for user {user}")
            rows.append((user, " ".join(map(str, items))))
        args.output_dir.mkdir(parents=True)
        submission = args.output_dir / "submission.csv"
        temporary = submission.with_suffix(".csv.tmp")
        write_csv(temporary, ("user_id", "item_id"), rows)
        temporary.replace(submission)
        save_json(args.output_dir / "metrics.json", {
            "data_hash": data_hash, "split_hash": split_hash,
            "review_rows": review_rows, "ordered_users": len(order),
            "ordering_weight": 0.05, "ordering_radius": 16,
            "cf_source_exponent": args.cf_source_exponent,
            "base_mult_vae_weight": 0.025, "lightgcn_epoch": checkpoint["epoch"],
            "mult_vae_epoch": vae_metrics["results"][-1]["epoch"], "submission_users": len(rows),
            **review_metrics,
            **purchase_metrics,
            **xsimgcl_metrics,
            **fism_metrics,
            **comparison,
            **({"review_lightfm_weight": args.review_lightfm_weight} if review_model is not None else {}),
        })
        print(f"Submission saved to {submission}", flush=True)
        return
    baseline = (json.loads(args.baseline_metrics.read_text(encoding="utf-8"))
                if args.baseline_metrics else None)
    if baseline is not None and (baseline["split_hash"] != split_hash or baseline["data_hash"] != data_hash):
        raise ValueError("Baseline metrics do not match the validation data")
    if args.xsimgcl_dir:
        from xsimgcl import XSimGCL

        xmetrics = json.loads((args.xsimgcl_dir / "metrics.json").read_text(encoding="utf-8"))
        if xmetrics["split_hash"] != split_hash or xmetrics["data_hash"] != data_hash:
            raise ValueError("XSimGCL checkpoint does not match the validation data")
        model = XSimGCL(lightgcn.graph).to(device)
        model.load_state_dict(torch.load(args.xsimgcl_dir / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        signals, _ = interaction_signals(args.data_dir, train, pairs)
        users = sorted(user for user, items in validation.items() if items)
        support = np.bincount(pairs[:, 1], minlength=NUM_ITEMS)
        weighted_cf = item_cf_matrices(pairs, 1 + 0.5 * signals["verified_purchase"], source_exponent=0.40)
        sources = {"original_16": neighbor_scores(order, interactions, 16)}
        if args.candidate_coverage_pool:
            from candidate_pool import evaluate_support_expansion

            evaluate_support_expansion(
                args.output_dir, args.candidate_coverage_pool, data_hash, split_hash,
                interactions, users, validation, support, lightgcn, features, profiles, train,
                item_cf=weighted_cf, mult_vae=vae, ordering_scores=sources,
                review_model=review_model, alternate_collaborative=model,
            )
            return
        if args.ranker_pool_embeddings:
            from candidate_pool import generate_ranker_pool

            expansion = None
            if args.text_pool_expansion:
                from candidate_pool import load_text_expansion

                expansion = load_text_expansion(*args.text_pool_expansion, users, train, data_hash, split_hash)
            if args.graph_pool_expansion:
                from candidate_pool import load_graph_expansion

                fixed_dir, proposal_dir, policy = args.graph_pool_expansion
                expansion = load_graph_expansion(Path(fixed_dir), Path(proposal_dir), policy, users, data_hash, split_hash)
            if args.fism_pool_expansion or args.diffrec_pool_expansion or args.ensemble_pool_expansion or args.vbpr_pool_expansion:
                fixed_dir, model_dir = (args.fism_pool_expansion or args.diffrec_pool_expansion
                                        or args.vbpr_pool_expansion or (args.ensemble_pool_expansion, None))
                for directory in (fixed_dir, model_dir):
                    if directory is None:
                        continue
                    record = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                    if record["data_hash"] != data_hash or record["split_hash"] != split_hash:
                        raise ValueError("The fixed candidate pool or expansion checkpoint does not match")
                with np.load(fixed_dir / "candidates.npz") as stored:
                    if not np.array_equal(stored["users"], users):
                        raise ValueError("Fixed candidate pool users do not match")
                    fixed = {name: stored[name] for name in ("baseline", "graph", "item_cf", "ease", "ordering")}
                    if args.vbpr_pool_expansion:
                        fixed["ensemble_extra"] = stored["ensemble_extra"]
                if model_dir is not None and not args.vbpr_pool_expansion:
                    state = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
                if args.fism_pool_expansion:
                    from fism import FISM

                    source_name = "fism"
                    expansion_model = FISM(pairs, device).to(device)
                    expansion_model.load_state_dict(state)
                    extra = predict(expansion_model, users, train, 1024)
                elif args.diffrec_pool_expansion:
                    from diffrec import DiffRec
                    from mult_vae import recommend

                    source_name = "diffrec"
                    expansion_model = DiffRec().to(device)
                    expansion_model.load_state_dict(state)
                    extra = recommend(expansion_model, interactions, users, 512, device)
                elif args.vbpr_pool_expansion:
                    source_name = "vbpr"
                    with np.load(model_dir / "vbpr_candidates.npz") as stored:
                        if not np.array_equal(stored["users"], users):
                            raise ValueError("VBPR candidate users do not match")
                        extra = stored["item_ids"]
                else:
                    source_name = "ensemble"
                    extra = fixed["baseline"][:, :TOP_K]
                expansion = (fixed, np.asarray(extra, dtype=np.int32), source_name)
            generate_ranker_pool(
                args.output_dir, data_hash, split_hash, args.ranker_pool_embeddings, interactions,
                signals["verified_purchase"], users, validation, lightgcn, features, profiles, train,
                expansion=expansion,
                item_cf=weighted_cf, mult_vae=vae, ordering_scores=sources,
                review_model=review_model, alternate_collaborative=model,
            )
            return
        if args.candidate_context_scores:
            from candidate_pool import export_context_scores

            fixed, embeddings = args.candidate_context_scores
            metrics = export_context_scores(
                args.output_dir, fixed, data_hash, split_hash, embeddings, interactions,
                signals["verified_purchase"], users, lightgcn, features, profiles, train,
                item_cf=weighted_cf, mult_vae=vae, ordering_scores=sources,
                review_model=review_model, alternate_collaborative=model,
            )
            save_json(args.output_dir / "metrics.json", metrics)
            print(json.dumps(metrics), flush=True)
            return
        if args.independent_candidate_pools:
            from candidate_pool import evaluate_pools

            expected = next(row for row in baseline["results"] if row["xsimgcl_weight_in_collaborative"] == 0.25)
            metrics = evaluate_pools(
                interactions, users, validation, expected["validation_hits"], args.output_dir,
                lightgcn, features, profiles, train, item_cf=weighted_cf, mult_vae=vae,
                ordering_scores=sources, review_model=review_model, alternate_collaborative=model,
            )
            metrics.update(data_hash=data_hash, split_hash=split_hash)
            save_json(args.output_dir / "metrics.json", metrics)
            print(json.dumps(metrics), flush=True)
            return
        if args.higher_order_cf:
            from higher_order_cf import fit_models

            score, standalone, settings = fit_models(interactions, users, device)
            rankings = predict_hybrid(
                lightgcn, features, profiles, train, users, (0.0, 0.025, 0.05, 0.10, 0.20, 0.35), 1024,
                item_cf=weighted_cf, mult_vae=vae, ordering_scores=sources, review_model=review_model,
                alternate_collaborative=model, higher_order_score=score,
            )
            expected = next(row for row in baseline["results"] if row["xsimgcl_weight_in_collaborative"] == 0.25)
            if recall_at_20(users, rankings[0.0], validation)["validation_hits"] != expected["validation_hits"]:
                raise ValueError("The higher-order CF control did not reproduce the existing ensemble")
            control_hits = [validation[user].intersection(items)
                            for user, items in zip(users, rankings[0.0], strict=True)]
            results = []
            for weight, items in rankings.items():
                gained = lost = 0
                for user, before, after in zip(users, control_hits, items, strict=True):
                    hits = validation[user].intersection(after)
                    gained += len(hits - before)
                    lost += len(before - hits)
                results.append({
                    "weight_in_item_cf": weight, **recall_at_20(users, items, validation),
                    "gained_hits": gained, "lost_hits": lost,
                })
            metrics = {
                "data_hash": data_hash, "split_hash": split_hash, **settings,
                "standalone": {name: recall_at_20(users, items, validation)
                               for name, items in standalone.items()},
                "results": results,
            }
            args.output_dir.mkdir(parents=True)
            save_json(args.output_dir / "metrics.json", metrics)
            print(json.dumps(metrics), flush=True)
            return
        if args.recvae_dir or args.diffrec_dir:
            from mult_vae import recommend

            if args.diffrec_dir:
                from diffrec import DiffRec

                name, model_dir, replacement = "diffrec", args.diffrec_dir, DiffRec()
            else:
                from recvae import RecVAE

                name, model_dir, replacement = "recvae", args.recvae_dir, RecVAE()
            trained = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
            if trained["model"] != name or trained["split_hash"] != split_hash or trained["data_hash"] != data_hash:
                raise ValueError(f"{name} checkpoint does not match the selected validation data")
            replacement = replacement.to(device)
            replacement.load_state_dict(torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True))
            solo = recall_at_20(users, recommend(replacement, interactions, users, trained["batch_size"], device), validation)
            if solo != {key: trained["best"][key] for key in solo}:
                raise ValueError(f"The {name} checkpoint did not reproduce its standalone score")
            graph_weight = 0.25
            if args.diffrec_diagnostics:
                from diffrec_diagnostics import DIAGNOSTIC_DEPTH, evaluate_rankings

                ranks = [
                    predict_hybrid(
                        lightgcn, features, profiles, train, users, (graph_weight,), 1024,
                        item_cf=weighted_cf, mult_vae=vae_model, ordering_scores=sources,
                        review_model=review_model, alternate_collaborative=model, top_k=DIAGNOSTIC_DEPTH,
                    )[graph_weight]
                    for vae_model in (vae, replacement)
                ]
                metrics = evaluate_rankings(users, validation, *ranks)
                expected = next(r for r in baseline["results"] if r["xsimgcl_weight_in_collaborative"] == graph_weight)
                if metrics["baseline"]["validation_hits"] != expected["validation_hits"]:
                    raise ValueError("The diagnostic Top-20 did not reproduce the existing ensemble")
                metrics.update(data_hash=data_hash, split_hash=split_hash, diffrec_epoch=trained["best"]["epoch"],
                               vae_weight=0.025, diagnostic_depth=DIAGNOSTIC_DEPTH)
                args.output_dir.mkdir(parents=True)
                save_json(args.output_dir / "metrics.json", metrics)
                print(json.dumps(metrics), flush=True)
                return
            if args.recvae_weight_grid or args.diffrec_weight_grid:
                weights = (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.075, 0.10)
                hybrid_options = dict(item_cf=weighted_cf, ordering_scores=sources,
                                      review_model=review_model, alternate_collaborative=model)
                control_items = predict_hybrid(
                    lightgcn, features, profiles, train, users, (graph_weight,), 1024,
                    mult_vae=vae, **hybrid_options,
                )[graph_weight]
                control = recall_at_20(users, control_items, validation)
                expected = next(r for r in baseline["results"] if r["xsimgcl_weight_in_collaborative"] == graph_weight)
                if control["validation_hits"] != expected["validation_hits"]:
                    raise ValueError("The Mult-VAE control did not reproduce the current ensemble")
                rankings = predict_hybrid(
                    lightgcn, features, profiles, train, users,
                    tuple((graph_weight, weight) for weight in weights), 1024,
                    mult_vae=replacement, **hybrid_options,
                )
                results = []
                control_hits = [validation[u].intersection(items)
                                for u, items in zip(users, control_items, strict=True)]
                for (_, weight), items in rankings.items():
                    gained = lost = 0
                    for user, before, after in zip(users, control_hits, items, strict=True):
                        hits = validation[user].intersection(after)
                        gained += len(hits - before)
                        lost += len(before - hits)
                    results.append({f"{name}_weight": weight, **recall_at_20(users, items, validation),
                                    "gained_hits": gained, "lost_hits": lost})
                metrics = {"data_hash": data_hash, "split_hash": split_hash,
                           f"{name}_epoch": trained["best"]["epoch"], "mult_vae_ensemble": control,
                           f"{name}_standalone": solo, "results": results}
                args.output_dir.mkdir(parents=True)
                save_json(args.output_dir / "metrics.json", metrics)
                print(json.dumps(metrics), flush=True)
                return
            rankings = {
                model_name: predict_hybrid(
                    lightgcn, features, profiles, train, users, (graph_weight,), 1024,
                    item_cf=weighted_cf, mult_vae=vae_model, ordering_scores=sources,
                    review_model=review_model, alternate_collaborative=model,
                )[graph_weight]
                for model_name, vae_model in (("mult_vae", vae), (name, replacement))
            }
            control = recall_at_20(users, rankings["mult_vae"], validation)
            expected = next(r for r in baseline["results"] if r["xsimgcl_weight_in_collaborative"] == 0.25)
            if control["validation_hits"] != expected["validation_hits"]:
                raise ValueError("The Mult-VAE control did not reproduce the current ensemble")
            gained = lost = 0
            for user, before, after in zip(users, rankings["mult_vae"], rankings[name], strict=True):
                old_hits = validation[user].intersection(before)
                new_hits = validation[user].intersection(after)
                gained += len(new_hits - old_hits)
                lost += len(old_hits - new_hits)
            result = {
                "data_hash": data_hash, "split_hash": split_hash, "vae_weight": 0.025,
                f"{name}_epoch": trained["best"]["epoch"], f"{name}_standalone": solo,
                "mult_vae_ensemble": control,
                f"{name}_ensemble": recall_at_20(users, rankings[name], validation),
                "gained_hits": gained, "lost_hits": lost,
            }
            args.output_dir.mkdir(parents=True)
            save_json(args.output_dir / "metrics.json", result)
            print(json.dumps(result), flush=True)
            return
        if args.fism_dir:
            from fism import FISM

            trained = json.loads((args.fism_dir / "metrics.json").read_text(encoding="utf-8"))
            if trained["model"] != "fism_bpr" or trained["split_hash"] != split_hash or trained["data_hash"] != data_hash:
                raise ValueError("FISM checkpoint does not match the selected validation data")
            fism = FISM(pairs, device).to(device)
            fism.load_state_dict(torch.load(args.fism_dir / "best.pt", map_location="cpu", weights_only=True))
            if args.product_text_dir:
                from product_text import evaluate_text

                if args.transformer_blend_dir:
                    from masked_item_transformer import ordered_histories
                    from product_text import compare_transformer

                    directory = args.transformer_blend_dir
                    transformer = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                    if transformer["data_hash"] != data_hash or transformer["split_hash"] != split_hash:
                        raise ValueError("Transformer checkpoint does not match the validation split")
                    metrics = compare_transformer(
                        args.product_text_dir, ordered_histories(args.data_dir / "train.csv", train),
                        directory / "chronological.pt", interactions, users, validation,
                        lightgcn, features, profiles, train, item_cf=weighted_cf, mult_vae=vae,
                        ordering_scores=sources, review_model=review_model, alternate_collaborative=model,
                        fism_model=fism,
                    )
                    metrics.update(data_hash=data_hash, split_hash=split_hash, transformer_epochs=transformer["epochs"])
                    args.output_dir.mkdir(parents=True)
                    save_json(args.output_dir / "metrics.json", metrics)
                    print(json.dumps(metrics), flush=True)
                    return

                prior_targets = None
                expected_hits = None
                if args.product_text_holdout:
                    prior_targets = {}
                    for path in args.product_text_holdout:
                        _, old_validation = load_split(data, path, 42, 0.1)
                        for user, items in old_validation.items():
                            prior_targets.setdefault(user, set()).update(items)
                    epochs = (checkpoint["epoch"], vae_metrics["best"]["epoch"], xmetrics["best"]["epoch"],
                              lightfm["results"][-1]["epoch"], trained["best"]["epoch"])
                    if epochs != (80, 5, 40, 40, 25):
                        raise ValueError("Holdout checkpoints must use the fixed submission epochs")
                else:
                    expected_hits = next(r["validation_hits"] for r in baseline["results"]
                                         if r["xsimgcl_weight_in_collaborative"] == 0.25)
                metrics = evaluate_text(
                    args.product_text_dir, interactions, users, validation, expected_hits,
                    lightgcn, features, profiles, train, item_cf=weighted_cf, mult_vae=vae,
                    ordering_scores=sources, review_model=review_model, alternate_collaborative=model,
                    fism_model=fism, prior_targets=prior_targets,
                    ranking_export=args.output_dir / "recommendations.npz" if args.product_text_holdout else None,
                )
                if args.product_text_holdout:
                    metrics["fixed_epochs"] = dict(zip(
                        ("lightgcn", "mult_vae", "xsimgcl", "review_lightfm", "fism"), epochs, strict=True,
                    ))
                metrics.update(data_hash=data_hash, split_hash=split_hash)
                args.output_dir.mkdir(parents=True, exist_ok=bool(args.product_text_holdout))
                save_json(args.output_dir / "metrics.json", metrics)
                print(json.dumps(metrics), flush=True)
                return
            if args.ease_recheck is not None:
                from ease_recheck import evaluate_ease

                expected = next(r for r in baseline["results"] if r["xsimgcl_weight_in_collaborative"] == 0.25)
                metrics = evaluate_ease(
                    interactions, users, validation, args.ease_recheck, expected["validation_hits"],
                    lightgcn, features, profiles, train, item_cf=weighted_cf, mult_vae=vae,
                    ordering_scores=sources, review_model=review_model, alternate_collaborative=model,
                    fism_model=fism,
                )
                metrics.update(data_hash=data_hash, split_hash=split_hash)
                args.output_dir.mkdir(parents=True)
                save_json(args.output_dir / "metrics.json", metrics)
                print(json.dumps(metrics), flush=True)
                return
            solo = predict(fism, users, train, 1024)
            if args.fism_diagnostics:
                from diffrec_diagnostics import (
                    DIAGNOSTIC_DEPTH, candidate_union_coverage, evaluate_rankings, missed_hits_by_baseline_rank,
                )

                observer = None
                if args.fism_last_slot:
                    from fism_last_slot import CandidateScores

                    observer = CandidateScores(users, solo)
                ranks = predict_hybrid(
                    lightgcn, features, profiles, train, users, (0.0, 0.10), 1024,
                    item_cf=weighted_cf, mult_vae=vae, ordering_scores=sources, review_model=review_model,
                    alternate_collaborative=model, fism_model=fism, top_k=DIAGNOSTIC_DEPTH,
                    baseline_score_observer=observer.observe if observer is not None else None,
                )
                metrics = evaluate_rankings(users, validation, ranks[0.0], ranks[0.10])
                expected = next(r for r in baseline["results"] if r["xsimgcl_weight_in_collaborative"] == 0.25)
                standalone = recall_at_20(users, solo, validation)
                if (metrics["baseline"]["validation_hits"] != expected["validation_hits"]
                        or standalone["validation_hits"] != trained["best"]["validation_hits"]):
                    raise ValueError("The FISM diagnostic controls did not reproduce their recorded scores")
                metrics.update(
                    data_hash=data_hash, split_hash=split_hash, fism_epoch=trained["best"]["epoch"],
                    fism_weight_in_item_cf=0.10, diagnostic_depth=DIAGNOSTIC_DEPTH,
                    standalone=standalone,
                    candidate_union=candidate_union_coverage(users, validation, ranks[0.0], solo),
                    standalone_missed_hits_by_baseline_rank=missed_hits_by_baseline_rank(
                        users, validation, ranks[0.0], solo,
                    ),
                )
                if observer is not None:
                    metrics["last_slot"] = observer.evaluate(users, validation, ranks[0.0], ranks[0.10])
                if args.transformer_candidates:
                    directory = args.transformer_candidates
                    transformer = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                    if transformer["data_hash"] != data_hash or transformer["split_hash"] != split_hash:
                        raise ValueError("Transformer candidates do not match the validation split")
                    metrics["transformer_candidate_union"] = {}
                    for name in ("chronological", "shuffled"):
                        with np.load(directory / f"{name}_candidates.npz") as arrays:
                            if not np.array_equal(arrays["users"], users):
                                raise ValueError("Transformer candidate users do not match")
                            metrics["transformer_candidate_union"][name] = candidate_union_coverage(
                                users, validation, ranks[0.0], arrays["item_ids"], source="transformer",
                            )
                args.output_dir.mkdir(parents=True)
                save_json(args.output_dir / "metrics.json", metrics)
                print(json.dumps(metrics), flush=True)
                return
            predictions = predict_hybrid(
                lightgcn, features, profiles, train, users, (0.0, 0.10, 0.25, 0.50), 1024,
                item_cf=weighted_cf, mult_vae=vae, ordering_scores=sources, review_model=review_model,
                alternate_collaborative=model, fism_model=fism,
            )
            control = predictions[0.0]
            expected = next(r for r in baseline["results"] if r["xsimgcl_weight_in_collaborative"] == 0.25)
            solo_metrics = recall_at_20(users, solo, validation)
            if (recall_at_20(users, control, validation)["recall_at_20"] != expected["recall_at_20"]
                    or solo_metrics["recall_at_20"] != trained["best"]["recall_at_20"]):
                raise ValueError("The FISM or ensemble control did not reproduce its recorded score")
            results = []
            for weight, items in predictions.items():
                gained = lost = 0
                for user, before, after in zip(users, control, items, strict=True):
                    old_hits = validation[user].intersection(before)
                    new_hits = validation[user].intersection(after)
                    gained += len(new_hits - old_hits)
                    lost += len(old_hits - new_hits)
                results.append({
                    "fism_weight_in_item_cf": weight, **recall_at_20(users, items, validation),
                    "gained_hits": gained, "lost_hits": lost,
                    "item_support_groups": hits_by_item_support(users, items, validation, support),
                })
            solo_metrics["new_hits_vs_ensemble"] = sum(
                len(validation[user].intersection(items) - set(before))
                for user, before, items in zip(users, control, solo, strict=True)
            )
            args.output_dir.mkdir(parents=True)
            save_json(args.output_dir / "metrics.json", {
                "data_hash": data_hash, "split_hash": split_hash, "fism_epoch": trained["best"]["epoch"],
                "standalone": solo_metrics, "results": results,
            })
            print(json.dumps({"standalone": solo_metrics, "results": results}), flush=True)
            return
        expected = next(r for r in baseline["results"] if r["source_exponent"] == 0.40)
        if args.xsimgcl_mix:
            predictions = predict_hybrid(
                lightgcn, features, profiles, train, users, (0.0, 0.10, 0.25, 0.50, 0.75, 1.0), 1024,
                item_cf=weighted_cf, mult_vae=vae, ordering_scores=sources, review_model=review_model,
                alternate_collaborative=model,
            )
            results = [
                {"xsimgcl_weight_in_collaborative": weight, **recall_at_20(users, items, validation),
                 "item_support_groups": hits_by_item_support(users, items, validation, support)}
                for weight, items in predictions.items()
            ]
            if results[0]["recall_at_20"] != expected["recall_at_20"]:
                raise ValueError("The LightGCN control did not reproduce the current baseline")
            args.output_dir.mkdir(parents=True)
            save_json(args.output_dir / "metrics.json", {
                "split_hash": split_hash, "data_hash": data_hash, "xsimgcl_epoch": xmetrics["best"]["epoch"],
                "lightgcn_epoch": checkpoint["epoch"], "results": results,
            })
            for result in results:
                print(json.dumps(result), flush=True)
            return
        results = {}
        for name, collaborative in (("lightgcn", lightgcn), ("xsimgcl", model)):
            solo = predict(collaborative, users, train, 1024)
            blended = predict_hybrid(
                collaborative, features, profiles, train, users, (0.10,), 1024,
                item_cf=weighted_cf, mult_vae=vae, ordering_scores=sources, review_model=review_model,
            )[0.10]
            results[name] = {
                mode: {
                    **recall_at_20(users, items, validation),
                    "item_support_groups": hits_by_item_support(users, items, validation, support),
                }
                for mode, items in (("standalone", solo), ("ensemble", blended))
            }
        if (results["lightgcn"]["ensemble"]["recall_at_20"] != expected["recall_at_20"]
                or results["xsimgcl"]["standalone"]["recall_at_20"] != xmetrics["best"]["recall_at_20"]):
            raise ValueError("XSimGCL checkpoint or ensemble control did not reproduce its recorded score")
        args.output_dir.mkdir(parents=True)
        save_json(args.output_dir / "metrics.json", {
            "split_hash": split_hash, "data_hash": data_hash, "xsimgcl_epoch": xmetrics["best"]["epoch"],
            "lightgcn_epoch": checkpoint["epoch"], "results": results,
        })
        print(json.dumps(results), flush=True)
        return
    if args.local_cf:
        signals, _ = interaction_signals(args.data_dir, train, pairs)
        exponent = 0.40
        weighted = item_cf_matrices(pairs, 1 + 0.5 * signals["verified_purchase"], source_exponent=exponent)
        shuffled = np.random.default_rng(42).permutation(order)
        local = {name: local_cf(sequence, weighted[0], exponent)
                 for name, sequence in (("original", order), ("shuffled", shuffled))}
        users = sorted(user for user, items in validation.items() if items)
        candidates = [("original", 0.0)]
        candidates.extend((name, weight) for name in local for weight in (0.15, 0.30, 0.50))
        predictions = predict_hybrid(
            lightgcn, features, profiles, train, users, candidates, 1024,
            item_cf=weighted, mult_vae=vae, review_model=review_model, local_cf_scores=local,
            ordering_scores={"original_16": neighbor_scores(order, interactions, 16)},
        )
        results = [{"order": name, "local_cf_weight": weight, **recall_at_20(users, items, validation)}
                   for (name, weight), items in predictions.items()]
        expected = next(r for r in baseline["results"] if r["source_exponent"] == exponent)
        if results[0]["recall_at_20"] != expected["recall_at_20"]:
            raise ValueError("The global control did not reproduce the current baseline")
        args.output_dir.mkdir(parents=True)
        save_json(args.output_dir / "metrics.json", {
            "split_hash": split_hash, "data_hash": data_hash, "cf_source_exponent": exponent,
            "verified_purchase_boost": 0.5, "group_size": 256, "padding": 128,
            "shuffle_seed": 42, "results": results,
        })
        for result in results:
            print(json.dumps(result), flush=True)
        return
    if args.asymmetric_cf:
        signals, _ = interaction_signals(args.data_dir, train, pairs)
        cf_weights = 1 + 0.5 * signals["verified_purchase"]
        users = sorted(user for user, items in validation.items() if items)
        sources = {"original_16": neighbor_scores(order, interactions, 16)}
        expected = next(r for r in baseline["results"] if r["signal"] == "verified_purchase" and r["boost"] == 0.5)
        results = []
        for exponent in (0.50, 0.25, 0.40, 0.60, 0.75):
            predictions = predict_hybrid(
                lightgcn, features, profiles, train, users, (0.10,), 1024,
                item_cf=item_cf_matrices(pairs, cf_weights, source_exponent=exponent),
                mult_vae=vae, ordering_scores=sources, review_model=review_model,
            )[0.10]
            result = {"source_exponent": exponent, **recall_at_20(users, predictions, validation)}
            if exponent == 0.50 and result["recall_at_20"] != expected["recall_at_20"]:
                raise ValueError("The symmetric control did not reproduce the current baseline")
            results.append(result)
            print(json.dumps(result), flush=True)
        args.output_dir.mkdir(parents=True)
        save_json(args.output_dir / "metrics.json", {
            "split_hash": split_hash, "data_hash": data_hash, "verified_purchase_boost": 0.5,
            "review_lightfm_weight": 0.10, "results": results,
        })
        return
    if args.ordering_cf_product:
        signals, _ = interaction_signals(args.data_dir, train, pairs)
        users = sorted(user for user, items in validation.items() if items)
        predictions = predict_hybrid(
            lightgcn, features, profiles, train, users, (0.0, 0.01, 0.025, 0.05, 0.075, 0.10), 1024,
            item_cf=item_cf_matrices(pairs, 1 + 0.5 * signals["verified_purchase"]),
            mult_vae=vae, ordering_scores={"original_16": neighbor_scores(order, interactions, 16)},
            review_model=review_model, ordering_cf_product=True,
        )
        expected = next(r for r in baseline["results"] if r["signal"] == "verified_purchase" and r["boost"] == 0.5)
        control = predictions[0.0]
        if recall_at_20(users, control, validation)["recall_at_20"] != expected["recall_at_20"]:
            raise ValueError("The zero-weight control did not reproduce the current baseline")
        results = []
        for weight, items in predictions.items():
            gained = lost = 0
            for user, before, after in zip(users, control, items, strict=True):
                old_hits = validation[user].intersection(before)
                new_hits = validation[user].intersection(after)
                gained += len(new_hits - old_hits)
                lost += len(old_hits - new_hits)
            result = {
                "product_weight": weight, **recall_at_20(users, items, validation),
                "gained_hits": gained, "lost_hits": lost,
            }
            results.append(result)
            print(json.dumps(result), flush=True)
        args.output_dir.mkdir(parents=True)
        save_json(args.output_dir / "metrics.json", {
            "split_hash": split_hash, "data_hash": data_hash, "ordering_radius": 16,
            "verified_purchase_boost": 0.5, "review_lightfm_weight": 0.10, "results": results,
        })
        return
    if args.weighted_cf:
        signals, distribution = interaction_signals(args.data_dir, train, pairs)
        print(json.dumps(distribution), flush=True)
        users = sorted(user for user, items in validation.items() if items)
        sources = {"original_16": neighbor_scores(order, interactions, 16)}
        settings = [("uniform", 0.0, None)]
        settings.extend((name, boost, 1 + boost * signal)
                        for name, signal in signals.items() for boost in (0.25, 0.5))
        results = []
        for name, boost, weights in settings:
            predictions = predict_hybrid(
                lightgcn, features, profiles, train, users, (0.10,), 1024,
                item_cf=item_cf_matrices(pairs, weights), mult_vae=vae,
                ordering_scores=sources, review_model=review_model,
            )[0.10]
            result = {"signal": name, "boost": boost, **recall_at_20(users, predictions, validation)}
            results.append(result)
            print(json.dumps(result), flush=True)
        expected = next(r for r in baseline["results"] if r["review_weight"] == 0.10)
        if results[0]["recall_at_20"] != expected["recall_at_20"]:
            raise ValueError("The uniform control did not reproduce the review LightFM blend")
        args.output_dir.mkdir(parents=True)
        save_json(args.output_dir / "metrics.json", {
            "split_hash": split_hash, "data_hash": data_hash, "review_lightfm_weight": 0.10,
            "distribution": distribution, "results": results,
        })
        return
    if args.review_blend or args.review_lightfm_dir:
        review_vectors = None
        validation_count = sum(map(len, validation.values()))
        standalone_recall = None
        if args.review_lightfm_dir:
            final = lightfm["results"][-1]
            standalone_recall = final["recall_at_20"]
        else:
            from review_tfidf import review_features

            review_items, included, excluded = review_features(args.data_dir / "train_reviews.jsonl", train)
            if included != len(pairs) or excluded != validation_count:
                raise ValueError("Review counts do not match the selected split")
            review_users = user_profiles(review_items, pairs, None, None)
            review_vectors = (review_users, torch.from_numpy(review_items.toarray()).to(device))
            review_metrics = {"training_reviews": included, "excluded_validation_reviews": excluded}
        users = sorted(user for user, items in validation.items() if items)
        predictions = predict_hybrid(
            lightgcn, features, profiles, train, users, (0.0, 0.025, 0.05, 0.075, 0.10, 1.0), 1024,
            item_cf=item_cf_matrices(pairs), mult_vae=vae,
            ordering_scores={"original_16": neighbor_scores(order, interactions, 16)},
            review_vectors=review_vectors, review_model=review_model,
        )
        expected = next(r for r in baseline["results"] if r["order"] == "original_16" and r["weight"] == 0.05)
        control = recall_at_20(users, predictions[0.0], validation)
        if control["recall_at_20"] != expected["recall_at_20"]:
            raise ValueError("The zero-weight control did not reproduce the ordering baseline")
        results = [
            {"review_weight": weight, **recall_at_20(users, items, validation)}
            for weight, items in predictions.items()
        ]
        if standalone_recall is not None and results[-1]["recall_at_20"] != standalone_recall:
            raise ValueError("The standalone review LightFM control did not reproduce the checkpoint")
        args.output_dir.mkdir(parents=True)
        save_json(args.output_dir / "metrics.json", {
            "split_hash": split_hash, "data_hash": data_hash, **review_metrics, "results": results,
        })
        for result in results:
            print(json.dumps(result), flush=True)
        return
    if args.taste_grid:
        boosts = neighbor_scores(order, interactions, 16, taste_boosts=(0, 4, 12, 32))
        sources = {"original_16": boosts.pop(0)}
        sources.update({f"taste_16_{boost}": scores for boost, scores in boosts.items()})
        weights = (0.05, 0.075, 0.10)
    else:
        radii = (8, 16, 24, 32) if args.fine_grid else (4, 16, 64)
        weights = (0.025, 0.05, 0.075, 0.10) if args.fine_grid else (0.05, 0.15, 0.30, 1.0)
        sources = {f"original_{radius}": neighbor_scores(order, interactions, radius) for radius in radii}
        if not args.fine_grid:
            shuffled = np.random.default_rng(42).permutation(order)
            sources["shuffled_16"] = neighbor_scores(shuffled, interactions, 16)
    candidates = [("original_16", 0.0)]
    candidates.extend((source, weight) for source in sources for weight in weights)
    users = sorted(user for user, items in validation.items() if items)
    predictions = predict_hybrid(
        lightgcn, features, profiles, train, users, candidates, 1024,
        item_cf=item_cf_matrices(pairs), mult_vae=vae, ordering_scores=sources,
    )
    control = predictions[candidates[0]]
    results = []
    for (source, weight), items in predictions.items():
        gained, lost = 0, 0
        for user, before, after in zip(users, control, items, strict=True):
            base_hits = validation[user].intersection(before)
            new_hits = validation[user].intersection(after)
            gained += len(new_hits - base_hits)
            lost += len(base_hits - new_hits)
        results.append({
            "order": source, "weight": weight, **recall_at_20(users, items, validation),
            "gained_hits": gained, "lost_hits": lost,
        })
    expected = next(row for row in baseline["results"] if row["mult_vae_weight"] == 0.025)
    if results[0]["recall_at_20"] != expected["recall_at_20"]:
        raise ValueError(f"Control does not reproduce the existing ensemble: {results[0]}")
    args.output_dir.mkdir(parents=True)
    save_json(args.output_dir / "metrics.json", {
        "data_hash": data_hash, "split_hash": split_hash, "review_rows": review_rows,
        "ordered_users": len(order), "shuffle_seed": None if args.fine_grid or args.taste_grid else 42,
        "base_mult_vae_weight": 0.025, "results": results,
    })
    for result in results:
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
