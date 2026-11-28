"""Validate a lightweight full-item DiffRec model on a fixed split."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from baseline import NUM_ITEMS, load_data
from content_hybrid import binary_interactions
from lightgcn import fingerprint, load_split, pairs_array, positive_int, recall_at_20, save_json
from mult_vae import recommend


STEPS = 5
HIDDEN = 512
TIME_DIM = 16
NOISE_SCALE = 0.0001
NOISE_MIN = 0.0005
NOISE_MAX = 0.005


class DiffRec(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_projection = nn.Linear(TIME_DIM, TIME_DIM)
        self.denoiser = nn.Sequential(
            nn.Linear(NUM_ITEMS + TIME_DIM, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, NUM_ITEMS),
        )
        self.dropout = nn.Dropout(0.5)
        for layer in (self.time_projection, self.denoiser[0], self.denoiser[-1]):
            nn.init.xavier_normal_(layer.weight)
            nn.init.normal_(layer.bias, std=0.001)

        frequency = torch.exp(-math.log(10000) * torch.arange(TIME_DIM // 2) / (TIME_DIM // 2))
        phase = torch.arange(STEPS)[:, None] * frequency
        self.register_buffer("time_features", torch.cat((phase.cos(), phase.sin()), dim=1))

        retained = 1 - NOISE_SCALE * torch.linspace(NOISE_MIN, NOISE_MAX, STEPS, dtype=torch.float64)
        betas = 1 - retained[1:] / retained[:-1]
        betas = torch.cat((retained.new_tensor([1e-5]), betas))
        alpha = 1 - betas
        cumulative = alpha.cumprod(dim=0)
        previous = torch.cat((alpha.new_ones(1), cumulative[:-1]))
        variance = 1 - cumulative
        snr = cumulative / variance
        weights = torch.cat((snr.new_ones(1), snr[:-1] - snr[1:]))
        for name, value in {
            "signal": cumulative.sqrt(),
            "noise": variance.sqrt(),
            "clean_coefficient": betas * previous.sqrt() / variance,
            "noisy_coefficient": (1 - previous) * alpha.sqrt() / variance,
            "loss_weight": weights / weights.mean(),
        }.items():
            self.register_buffer(name, value.float())

    def predict_clean(self, noisy, steps):
        time = self.time_projection(self.time_features[steps])
        return self.denoiser(torch.cat((self.dropout(noisy), time), dim=1))

    def loss(self, history):
        steps = torch.randint(STEPS, (len(history),), device=history.device)
        noisy = self.signal[steps, None] * history + self.noise[steps, None] * torch.randn_like(history)
        mse = (self.predict_clean(noisy, steps) - history).square().mean(dim=1)
        return (self.loss_weight[steps] * mse).mean()

    def forward(self, history):
        scores = history
        for step in reversed(range(STEPS)):
            steps = torch.full((len(history),), step, device=history.device, dtype=torch.long)
            clean = self.predict_clean(scores, steps)
            scores = self.clean_coefficient[step] * clean + self.noisy_coefficient[step] * scores
        return scores, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "validation-file", "output-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--epochs", type=positive_int, default=25)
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
    batch_size, learning_rate = 512, 0.0001
    torch.cuda.reset_peak_memory_stats()
    model = DiffRec().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    metrics = {
        "model": "diffrec", "data_hash": fingerprint(pairs_array(data)),
        "split_hash": fingerprint(pairs_array(validation)), "training_seed": 42,
        "epochs_requested": args.epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "hidden_dim": HIDDEN, "time_dim": TIME_DIM, "steps": STEPS, "inference_forward_steps": 0,
        "noise_scale": NOISE_SCALE, "noise_min": NOISE_MIN, "noise_max": NOISE_MAX,
        "step_sampling": "uniform", "loss": "normalized_snr_weighted_x0_mse", "results": [],
    }
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        order = rng.permutation(training_users)
        total = torch.zeros((), device=device)
        for offset in range(0, len(order), batch_size):
            history = torch.from_numpy(interactions[order[offset:offset + batch_size]].toarray()).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(history)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(history)
        average = (total / len(order)).item()
        if not math.isfinite(average):
            raise ValueError("Nonfinite DiffRec training loss")
        result = {"epoch": epoch, "loss": average, "train_seconds": time.perf_counter() - start}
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
