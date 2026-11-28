"""Compare ID-only and metadata-aware LightFM-style BPR models."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, hstack
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, NUM_USERS, load_data
from content_hybrid import hits_by_item_support, item_cf_matrices, item_profiles, normalize_rows, predict_hybrid
from lightgcn import LightGCN, build_graph, fingerprint, load_split, pairs_array, predict, recall_at_20
from lightgcn import positive_int, sample_negatives, save_json


class FeatureMF(nn.Module):
    def __init__(self, metadata, device):
        super().__init__()
        self.users = nn.Embedding(NUM_USERS, 64)
        self.items = nn.Embedding(NUM_ITEMS, 65)
        nn.init.normal_(self.users.weight, std=0.1)
        nn.init.normal_(self.items.weight[:, :64], std=0.1)
        nn.init.zeros_(self.items.weight[:, 64])
        self.features = None
        if metadata is not None:
            width = int(np.diff(metadata.indptr).max())
            indices = np.zeros((NUM_ITEMS, width), dtype=np.int64)
            weights = np.zeros((NUM_ITEMS, width), dtype=np.float32)
            for item in range(NUM_ITEMS):
                start, end = metadata.indptr[item:item + 2]
                indices[item, :end - start] = metadata.indices[start:end]
                weights[item, :end - start] = metadata.data[start:end]
            self.feature_embeddings = nn.EmbeddingBag(metadata.shape[1], 65, mode="sum")
            nn.init.zeros_(self.feature_embeddings.weight)
            self.features = torch.from_numpy(indices).to(device)
            self.feature_weights = torch.from_numpy(weights).to(device)

    def item_vectors(self, ids):
        vectors = self.items(ids)
        if self.features is not None:
            shape = vectors.shape
            indices = ids.reshape(-1)
            vectors = vectors + self.feature_embeddings(
                self.features[indices], per_sample_weights=self.feature_weights[indices],
            ).reshape(shape)
        return vectors

    def forward(self):
        vectors = self.item_vectors(torch.arange(NUM_ITEMS, device=self.items.weight.device))
        self.item_bias = vectors[:, 64]
        return self.users.weight, vectors[:, :64]

    def loss(self, batch):
        users = self.users(batch[:, 0])
        items = self.item_vectors(batch[:, 1:])
        difference = items[:, 0] - items[:, 1]
        margin = (users * difference[:, :64]).sum(dim=1) + difference[:, 64]
        penalty = (users.square().sum() + items.square().sum()) / (2 * len(batch))
        return F.softplus(-margin).mean() + 0.0001 * penalty


def strongest_review_terms(features, limit):
    columns, weights, offsets = [], [], [0]
    for start, end in zip(features.indptr[:-1], features.indptr[1:], strict=True):
        order = np.argsort(-features.data[start:end], kind="stable")[:limit] + start
        columns.extend(features.indices[order])
        weights.extend(features.data[order])
        offsets.append(len(columns))
    return normalize_rows(csr_matrix((weights, columns, offsets), shape=features.shape))


def metadata_with_reviews(data_dir, train, metadata, training_count, validation_count):
    from review_tfidf import review_features

    reviews, included, excluded = review_features(data_dir / "train_reviews.jsonl", train)
    if included != training_count or excluded != validation_count:
        raise ValueError("Review counts do not match the selected split")
    limit = 64
    combined = hstack((metadata, strongest_review_terms(reviews, limit)), format="csr")
    return combined, {
        "training_reviews": included, "excluded_validation_reviews": excluded,
        "review_term_limit": limit, "review_vocabulary_size": reviews.shape[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation-file", type=Path)
    mode.add_argument("--full-train", action="store_true")
    parser.add_argument("--replace-content-checkpoint", type=Path)
    parser.add_argument("--review-features", action="store_true")
    parser.add_argument("--epochs", type=positive_int, default=80)
    parser.add_argument("--fixed-epochs", action="store_true", help="Evaluate only the final epoch")
    args = parser.parse_args()
    if args.full_train and not args.review_features:
        parser.error("--full-train requires --review-features")
    if args.review_features and args.replace_content_checkpoint:
        parser.error("--review-features is for standalone validation")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    data, _, _ = load_data(args.data_dir)
    train, validation = (load_split(data, args.validation_file, 42, 0.1)
                         if args.validation_file else (data, {}))
    pairs = pairs_array(train)
    users = sorted(user for user, targets in validation.items() if targets)
    known_keys = pairs[:, 0] * NUM_ITEMS + pairs[:, 1]
    support = np.bincount(pairs[:, 1], minlength=NUM_ITEMS)
    metadata, _ = item_profiles(args.data_dir / "item_meta.jsonl")
    args.output_dir.mkdir(parents=True)
    metrics = {
        "model": "lightfm_style_bpr", "factors": 64, "training_seed": 42,
        "data_hash": fingerprint(pairs_array(data)),
        "split_hash": fingerprint(pairs_array(validation)) if args.validation_file else None,
        "epochs_requested": args.epochs, "results": [], "best": {},
    }
    variants = (("id_only", None), ("id_and_metadata", metadata))
    if args.review_features:
        review_metadata, review_metrics = metadata_with_reviews(
            args.data_dir, train, metadata, len(pairs), sum(map(len, validation.values())),
        )
        variants = (("id_metadata_and_reviews", review_metadata),)
        metrics.update(review_metrics)
        print(f"Prepared {metrics['training_reviews']} training reviews", flush=True)
    elif args.replace_content_checkpoint:
        variants = (variants[1],)
    for name, features in variants:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        torch.cuda.reset_peak_memory_stats()
        model = FeatureMF(features, device).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        start = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            model.train()
            shuffled = pairs[rng.permutation(len(pairs))]
            negative = sample_negatives(shuffled[:, 0], known_keys, NUM_ITEMS, rng)
            triples = torch.from_numpy(np.column_stack((shuffled, negative))).to(device)
            for batch in triples.split(4096):
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(batch)
                loss.backward()
                optimizer.step()
            if args.full_train:
                if epoch % 5 == 0 or epoch == args.epochs:
                    value = loss.detach().item()
                    if not np.isfinite(value):
                        raise ValueError("Nonfinite training loss")
                    result = {"variant": name, "epoch": epoch, "last_batch_loss": value}
                    metrics["results"].append(result)
                    print(json.dumps(result), flush=True)
                continue
            if epoch != args.epochs and (args.fixed_epochs or epoch % 5):
                continue
            predictions = predict(model, users, train, 1024)
            result = {
                "variant": name, "epoch": epoch, **recall_at_20(users, predictions, validation),
                "item_support_groups": hits_by_item_support(users, predictions, validation, support),
            }
            metrics["results"].append(result)
            best = metrics["best"].get(name)
            if best is None or result["recall_at_20"] > best["recall_at_20"]:
                metrics["best"][name] = result
            metrics.setdefault("runtime", {})[name] = {
                "elapsed_seconds": time.perf_counter() - start,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
            save_json(args.output_dir / "metrics.json", metrics)
            print(json.dumps(result), flush=True)
        if args.review_features:
            torch.save(model.state_dict(), args.output_dir / "final.pt")
            save_json(args.output_dir / "metrics.json", metrics)
        if args.replace_content_checkpoint:
            checkpoint = torch.load(args.replace_content_checkpoint, map_location="cpu", weights_only=True)
            config = checkpoint["config"]
            if (checkpoint["model"] != "lightgcn" or config.get("item_bias", False)
                    or checkpoint["split_hash"] != metrics["split_hash"]
                    or checkpoint["data_hash"] != metrics["data_hash"]):
                raise ValueError("A matching bias-free LightGCN checkpoint is required")
            lightgcn = LightGCN(
                NUM_USERS, NUM_ITEMS, config["embedding_dim"], config["layers"],
                build_graph(pairs, NUM_USERS, NUM_ITEMS, device),
            ).to(device)
            lightgcn.load_state_dict(checkpoint["state_dict"])
            lightgcn.eval()
            prediction = predict_hybrid(
                lightgcn, None, None, train, users, (0.15,), 1024,
                item_cf=item_cf_matrices(pairs), content_model=model,
            )[0.15]
            metrics["replacement"] = {
                "lightfm_epoch": args.epochs, "lightgcn_epoch": checkpoint["epoch"],
                "lightfm_weight": 0.2975, "item_cf_weight": 0.15,
                **recall_at_20(users, prediction, validation),
            }
            save_json(args.output_dir / "metrics.json", metrics)
            print(json.dumps(metrics["replacement"]), flush=True)
        del model, optimizer


if __name__ == "__main__":
    main()
