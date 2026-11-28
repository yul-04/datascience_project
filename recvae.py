"""RecVAE encoder and composite prior for implicit feedback."""

import copy
import math
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, load_data
from content_hybrid import binary_interactions
from lightgcn import fingerprint, load_split, pairs_array, positive_int, recall_at_20, save_json
from mult_vae import recommend


class Encoder(nn.Module):
    def __init__(self, hidden=600, latent=200):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(size, hidden) for size in (NUM_ITEMS, *([hidden] * 4)))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden, eps=0.1) for _ in self.layers)
        self.mean = nn.Linear(hidden, latent)
        self.log_variance = nn.Linear(hidden, latent)

    def forward(self, history, dropout=0.0):
        hidden = F.dropout(F.normalize(history), p=dropout, training=self.training)
        residual = None
        for layer, norm in zip(self.layers, self.norms, strict=True):
            value = layer(hidden)
            hidden = norm(F.silu(value if residual is None else value + residual))
            residual = hidden if residual is None else residual + hidden
        return self.mean(hidden), self.log_variance(hidden)


def log_normal(latent, mean, log_variance):
    precision = torch.exp(-log_variance) if isinstance(log_variance, torch.Tensor) else math.exp(-log_variance)
    return -0.5 * (math.log(2 * math.pi) + log_variance + (latent - mean).square() * precision)


class RecVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.previous_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.decoder = nn.Linear(200, NUM_ITEMS)

    def forward(self, history):
        mean, log_variance = self.encoder(history)
        return self.decoder(mean), mean, log_variance

    def encoder_loss(self, history):
        mean, log_variance = self.encoder(history, dropout=0.5)
        latent = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
        old_mean, old_variance = self.previous_encoder(history)
        prior = torch.stack((
            math.log(0.15) + log_normal(latent, 0, 0.0),
            math.log(0.75) + log_normal(latent, old_mean, old_variance),
            math.log(0.10) + log_normal(latent, 0, 10.0),
        )).logsumexp(dim=0)
        kl = (log_normal(latent, mean, log_variance) - prior).sum(dim=1)
        return self.reconstruction(self.decoder(latent), history) + (0.005 * history.sum(dim=1) * kl).mean()

    @staticmethod
    def reconstruction(logits, history):
        return -(F.log_softmax(logits, dim=1) * history).sum(dim=1).mean()

    def train_epoch(self, batches, evaluate_loss):
        self.decoder.requires_grad_(False)
        for _ in range(3):
            encoder_loss = evaluate_loss(batches(), self.encoder_loss, self.encoder_optimizer)
        self.previous_encoder.load_state_dict(self.encoder.state_dict())
        self.decoder.requires_grad_(True)

        def decoder_loss(history):
            with torch.no_grad():
                mean, log_variance = self.encoder(history)
                latent = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
            return self.reconstruction(self.decoder(latent), history)

        reconstruction = evaluate_loss(batches(), decoder_loss, self.decoder_optimizer)
        return encoder_loss, reconstruction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "validation-file", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--epochs", type=positive_int, default=30)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    interactions = binary_interactions(pairs_array(train))
    training_users = np.flatnonzero(np.diff(interactions.indptr))
    users = sorted(user for user, targets in validation.items() if targets)
    batch_size = 512
    torch.cuda.reset_peak_memory_stats()
    model = RecVAE().to(device)
    model.encoder_optimizer = torch.optim.Adam(model.encoder.parameters(), lr=0.0005)
    model.decoder_optimizer = torch.optim.Adam(model.decoder.parameters(), lr=0.0005)
    metrics = {
        "model": "recvae", "data_hash": fingerprint(pairs_array(data)),
        "split_hash": fingerprint(pairs_array(validation)), "training_seed": 42,
        "epochs_requested": args.epochs, "batch_size": batch_size, "results": [],
        "hidden_dim": 600, "latent_dim": 200, "gamma": 0.005, "learning_rate": 0.0005,
        "encoder_passes": 3, "decoder_passes": 1, "input_dropout": 0.5,
    }

    def batches():
        order = rng.permutation(training_users)
        for offset in range(0, len(order), batch_size):
            yield torch.from_numpy(interactions[order[offset:offset + batch_size]].toarray()).to(device)

    def train_pass(data_batches, loss_fn, optimizer):
        total = torch.zeros((), device=device)
        for history in data_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(history)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(history)
        average = (total / len(training_users)).item()
        if not math.isfinite(average):
            raise ValueError("Nonfinite RecVAE training loss")
        return average

    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.perf_counter()
        encoder_loss, decoder_loss = model.train_epoch(batches, train_pass)
        result = {"epoch": epoch, "encoder_loss": encoder_loss, "decoder_loss": decoder_loss,
                  "train_seconds": time.perf_counter() - start}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            result.update(recall_at_20(users, recommend(model, interactions, users, batch_size, device), validation))
            if "best" not in metrics or result["recall_at_20"] > metrics["best"]["recall_at_20"]:
                metrics["best"] = result
                torch.save(model.state_dict(), args.output_dir / "best.pt")
        metrics["results"].append(result)
        metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        save_json(args.output_dir / "metrics.json", metrics)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
