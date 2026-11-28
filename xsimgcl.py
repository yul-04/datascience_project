"""Train XSimGCL on an existing recommendation validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, NUM_USERS, load_data
from content_hybrid import hits_by_item_support
from lightgcn import LightGCN, build_graph, epoch_record, fingerprint, load_split, pairs_array
from lightgcn import positive_int, predict, recall_at_20, save_json


class XSimGCL(LightGCN):
    def __init__(self, graph):
        super().__init__(NUM_USERS, NUM_ITEMS, 64, 3, graph)
        nn.init.xavier_uniform_(self.embedding.weight)

    def propagate(self, perturb):
        current = self.embedding.weight
        layers = []
        for _ in range(self.layers):
            current = torch.sparse.mm(self.graph, current)
            if perturb:
                noise = F.normalize(torch.rand_like(current), dim=1)
                current = current + 0.1 * current.sign() * noise
            layers.append(current)
        combined = (layers[0] + layers[1] + layers[2]) / self.layers
        return combined, layers[0]

    def forward(self):
        combined, _ = self.propagate(False)
        return combined[:NUM_USERS], combined[NUM_USERS:]

    def bpr_loss(self, users, positive, negative, regularization):
        combined, first = self.propagate(True)
        positive = positive + NUM_USERS
        negative = negative + NUM_USERS
        difference = (combined[users] * (combined[positive] - combined[negative])).sum(dim=1)
        raw = self.embedding(torch.stack((users, positive, negative)))
        penalty = raw.square().sum() / (2 * len(users))
        contrast = 0
        for ids in (users.unique(), positive.unique()):
            anchors = F.normalize(combined[ids], dim=1)
            targets = F.normalize(first[ids], dim=1)
            logits = (anchors @ targets.T) / 0.2
            contrast = contrast + F.cross_entropy(logits, torch.arange(len(ids), device=ids.device))
        return F.softplus(-difference).mean() + regularization * penalty + 0.2 * contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation-file", type=Path)
    mode.add_argument("--full-train", action="store_true")
    parser.add_argument("--epochs", type=positive_int, default=40)
    parser.add_argument("--fixed-epochs", action="store_true", help="Evaluate only the final epoch")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")
    data, _, _ = load_data(args.data_dir)
    train, validation = (load_split(data, args.validation_file, 42, 0.1)
                         if args.validation_file else (data, {}))
    pairs = pairs_array(train)
    known_keys = pairs[:, 0] * NUM_ITEMS + pairs[:, 1]
    support = np.bincount(pairs[:, 1], minlength=NUM_ITEMS)
    users = sorted(user for user, targets in validation.items() if targets)
    torch.cuda.reset_peak_memory_stats()
    model = XSimGCL(build_graph(pairs, NUM_USERS, NUM_ITEMS, device)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    config = {"batch_size": 4096, "regularization": 0.0001}
    metrics = {
        "model": "xsimgcl", "data_hash": fingerprint(pairs_array(data)),
        "split_hash": fingerprint(pairs_array(validation)) if args.validation_file else None,
        "epochs_requested": args.epochs,
        "seed": 42, "embedding_dim": 64, "layers": 3, "contrast_layer": 1,
        "epsilon": 0.1, "contrast_weight": 0.2, "temperature": 0.2, "history": [],
    }
    args.output_dir.mkdir(parents=True)
    for epoch in range(1, args.epochs + 1):
        result = epoch_record(model, optimizer, pairs, known_keys, rng, config, device, epoch)
        if args.validation_file and (epoch == args.epochs or (not args.fixed_epochs and (epoch == 1 or epoch % 5 == 0))):
            predictions = predict(model, users, train, 1024)
            result.update(recall_at_20(users, predictions, validation))
            if "best" not in metrics or result["recall_at_20"] > metrics["best"]["recall_at_20"]:
                metrics["best"] = {**result, "item_support_groups": hits_by_item_support(
                    users, predictions, validation, support,
                )}
                torch.save(model.state_dict(), args.output_dir / "best.pt")
            print(json.dumps(result), flush=True)
        elif args.full_train and (epoch == 1 or epoch % 5 == 0 or epoch == args.epochs):
            print(json.dumps(result), flush=True)
        metrics["history"].append(result)
        metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        save_json(args.output_dir / "metrics.json", metrics)
    if args.full_train:
        torch.save(model.state_dict(), args.output_dir / "final.pt")


if __name__ == "__main__":
    main()
