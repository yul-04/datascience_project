"""Validate a multinomial variational autoencoder on a fixed Top-20 split."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, TOP_K, load_data
from content_hybrid import binary_interactions
from lightgcn import fingerprint, load_split, pairs_array, positive_int, recall_at_20, save_json


class MultVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(NUM_ITEMS, 600), nn.Tanh(), nn.Linear(600, 400))
        self.decoder = nn.Sequential(nn.Linear(200, 600), nn.Tanh(), nn.Linear(600, NUM_ITEMS))
        for layer in (*self.encoder, *self.decoder):
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, interactions):
        encoded = self.encoder(F.dropout(F.normalize(interactions), 0.5, training=self.training))
        mean, log_variance = encoded.chunk(2, dim=1)
        latent = mean
        if self.training:
            latent = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
        return self.decoder(latent), mean, log_variance


@torch.inference_mode()
def recommend(model, interactions, users, batch_size, device):
    model.eval()
    predictions = []
    for start in range(0, len(users), batch_size):
        batch = torch.from_numpy(interactions[users[start:start + batch_size]].toarray()).to(device)
        scores, _, _ = model(batch)
        scores.masked_fill_(batch.bool(), -torch.inf)
        values, items = scores.topk(TOP_K, dim=1)
        if not torch.isfinite(values).all().item():
            raise ValueError("Mult-VAE requires at least 20 finite unseen scores per user")
        predictions.extend(items.cpu().tolist())
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation-file", type=Path)
    mode.add_argument("--full-train", action="store_true")
    parser.add_argument("--baseline-candidates", type=Path)
    parser.add_argument("--epochs", type=positive_int, default=60)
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
    interactions = binary_interactions(pairs_array(train))
    training_users = np.flatnonzero(np.diff(interactions.indptr))
    users = sorted(user for user, targets in validation.items() if targets)
    baseline = None
    if args.baseline_candidates:
        with np.load(args.baseline_candidates) as arrays:
            if not np.array_equal(arrays["users"], users):
                raise ValueError("Baseline candidate users differ from validation users")
            baseline = arrays["item_ids"][:, :TOP_K].copy()

    torch.cuda.reset_peak_memory_stats()
    model = MultVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batch_size = 512
    step = 0
    anneal_steps = 10000
    kl_cap = 0.2
    metrics = {
        "model": "mult_vae", "data_hash": fingerprint(pairs_array(data)),
        "split_hash": fingerprint(pairs_array(validation)) if args.validation_file else None,
        "training_seed": 42,
        "encoder_hidden": 600, "latent_dim": 200, "batch_size": batch_size,
        "input_dropout": 0.5, "kl_cap": kl_cap, "kl_anneal_steps": anneal_steps,
        "epochs_requested": args.epochs, "results": [],
    }
    args.output_dir.mkdir(parents=True)
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        order = rng.permutation(training_users)
        loss_total = torch.zeros((), device=device)
        for offset in range(0, len(order), batch_size):
            batch = torch.from_numpy(interactions[order[offset:offset + batch_size]].toarray()).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, mean, log_variance = model(batch)
            reconstruction = -(F.log_softmax(logits, dim=1) * batch).sum(dim=1).mean()
            kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).sum(dim=1).mean()
            loss = reconstruction + min(kl_cap, step / anneal_steps) * kl
            loss.backward()
            optimizer.step()
            step += 1
            loss_total += loss.detach() * len(batch)
        average_loss = (loss_total / len(order)).item()
        train_seconds = time.perf_counter() - start
        if not np.isfinite(average_loss):
            raise ValueError("Nonfinite training loss")
        if args.full_train:
            result = {"epoch": epoch, "loss": average_loss, "train_seconds": train_seconds}
            metrics["results"].append(result)
            print(json.dumps(result), flush=True)
            continue
        if epoch != args.epochs and (args.fixed_epochs or (epoch % 5 and epoch != 1)):
            continue
        start = time.perf_counter()
        predictions = recommend(model, interactions, users, batch_size, device)
        result = {"epoch": epoch, "loss": average_loss, "train_seconds": train_seconds,
                  **recall_at_20(users, predictions, validation),
                  "validation_seconds": time.perf_counter() - start}
        metrics["results"].append(result)
        if "best" not in metrics or result["recall_at_20"] > metrics["best"]["recall_at_20"]:
            metrics["best"] = result
            torch.save(model.state_dict(), args.output_dir / "best.pt")
            if baseline is not None:
                gained = sum(len((validation[user] & set(predicted)) - set(previous))
                             for user, predicted, previous in zip(users, predictions, baseline, strict=True))
                metrics["best_new_hits_vs_baseline"] = gained
        metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        save_json(args.output_dir / "metrics.json", metrics)
        print(json.dumps(result), flush=True)
    if args.full_train:
        torch.save(model.state_dict(), args.output_dir / "final.pt")
        metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        save_json(args.output_dir / "metrics.json", metrics)


if __name__ == "__main__":
    main()
