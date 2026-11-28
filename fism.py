"""Train FISM item-history factors with a BPR objective."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, NUM_USERS, load_data
from content_hybrid import hits_by_item_support
from lightgcn import epoch_record, fingerprint, load_split, pairs_array, positive_int
from lightgcn import predict, recall_at_20, save_json


class FISM(nn.Module):
    def __init__(self, pairs, device):
        super().__init__()
        self.source = nn.Embedding(NUM_ITEMS, 64)
        self.target = nn.Embedding(NUM_ITEMS, 64)
        self.item_bias = nn.Parameter(torch.zeros(NUM_ITEMS))
        nn.init.normal_(self.source.weight, std=0.1)
        nn.init.normal_(self.target.weight, std=0.1)
        indices = torch.from_numpy(pairs.T.copy()).to(device)
        self.register_buffer("history", torch.sparse_coo_tensor(
            indices, torch.ones(len(pairs), device=device), (NUM_USERS, NUM_ITEMS),
            is_coalesced=True,
        ), persistent=False)
        degrees = np.bincount(pairs[:, 0], minlength=NUM_USERS)
        self.register_buffer("degrees", torch.as_tensor(degrees, device=device), persistent=False)

    def forward(self):
        user = torch.sparse.mm(self.history, self.source.weight)
        return user / self.degrees.clamp_min(1).sqrt()[:, None], self.target.weight

    def bpr_loss(self, users, positive, negative, regularization):
        history_sum = torch.sparse.mm(self.history, self.source.weight)
        # Both sides of the comparison use the same context with the positive left out.
        context = history_sum[users] - self.source(positive)
        context = context / (self.degrees[users] - 1).clamp_min(1).sqrt()[:, None]
        positive_vector, negative_vector = self.target(positive), self.target(negative)
        margin = (context * (positive_vector - negative_vector)).sum(dim=1)
        margin = margin + self.item_bias[positive] - self.item_bias[negative]
        penalty = (context.square().sum() + positive_vector.square().sum()
                   + negative_vector.square().sum()) / (2 * len(users))
        return F.softplus(-margin).mean() + regularization * penalty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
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
    train, validation = (data, {}) if args.full_train else load_split(data, args.validation_file, 42, 0.1)
    pairs = pairs_array(train)
    known = pairs[:, 0] * NUM_ITEMS + pairs[:, 1]
    users = sorted(user for user, items in validation.items() if items)
    support = np.bincount(pairs[:, 1], minlength=NUM_ITEMS)
    torch.cuda.reset_peak_memory_stats()
    model = FISM(pairs, device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    config = {"batch_size": 4096, "regularization": 0.0001}
    metrics = {
        "model": "fism_bpr", "data_hash": fingerprint(pairs_array(data)),
        "split_hash": None if args.full_train else fingerprint(pairs_array(validation)), "embedding_dim": 64,
        "history_exponent": 0.5, "epochs_requested": args.epochs, "history": [],
    }
    args.output_dir.mkdir(parents=True)
    for epoch in range(1, args.epochs + 1):
        result = epoch_record(model, optimizer, pairs, known, rng, config, device, epoch)
        if args.full_train:
            print(json.dumps(result), flush=True)
        elif epoch == args.epochs or (not args.fixed_epochs and (epoch == 1 or epoch % 5 == 0)):
            prediction = predict(model, users, train, 1024)
            result.update(recall_at_20(users, prediction, validation))
            if "best" not in metrics or result["recall_at_20"] > metrics["best"]["recall_at_20"]:
                metrics["best"] = {**result, "item_support_groups": hits_by_item_support(
                    users, prediction, validation, support,
                )}
                torch.save(model.state_dict(), args.output_dir / "best.pt")
            print(json.dumps(result), flush=True)
        metrics["history"].append(result)
        metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        save_json(args.output_dir / "metrics.json", metrics)
    if args.full_train:
        torch.save(model.state_dict(), args.output_dir / "final.pt")


if __name__ == "__main__":
    main()
