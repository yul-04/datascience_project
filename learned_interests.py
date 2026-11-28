"""Learn multiple retrieval vectors from unordered user-item histories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, load_data
from lightgcn import fingerprint, load_split, pairs_array, sample_negatives, save_json


class InterestEncoder(nn.Module):
    def __init__(self, heads, dim=64):
        super().__init__()
        self.items = nn.Embedding(NUM_ITEMS + 1, dim, padding_idx=NUM_ITEMS)
        self.targets = nn.Embedding(NUM_ITEMS, dim)
        self.attention = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, heads))
        nn.init.normal_(self.items.weight, std=0.1)
        nn.init.normal_(self.targets.weight, std=0.1)

    def forward(self, history):
        vectors = self.items(history)
        logits = self.attention(vectors).transpose(1, 2)
        weights = logits.masked_fill(history[:, None] == NUM_ITEMS, -torch.inf).softmax(dim=-1)
        return weights @ vectors, weights


def batches(histories, order, rng=None, known_keys=None):
    for offset in range(0, len(order), 256):
        users = order[offset:offset + 256]
        rows = [histories[user] for user in users]
        width = max(map(len, rows))
        padded = np.full((len(rows), width), NUM_ITEMS, dtype=np.int64)
        for index, row in enumerate(rows):
            padded[index, :len(row)] = row
        if rng is None:
            yield users, torch.from_numpy(padded).cuda()
            continue
        target_positions = rng.integers(np.array(list(map(len, rows))))
        indices = np.arange(len(rows))
        positives = padded[indices, target_positions].copy()
        padded[indices, target_positions] = NUM_ITEMS
        negatives = sample_negatives(np.repeat(users, 127), known_keys, NUM_ITEMS, rng).reshape(len(rows), 127)
        candidates = np.column_stack((positives, negatives))
        yield torch.from_numpy(padded).cuda(), torch.from_numpy(candidates).cuda()


def round_robin(ranks, k):
    selected = {}
    for column in ranks.T:
        for item in column:
            selected[item] = None
            if len(selected) == k:
                return list(selected)
    raise ValueError("Insufficient distinct recommendation candidates")


@torch.inference_mode()
def evaluate(model, histories, users, validation, heads):
    model.eval()
    budgets = (20, 50, 100)
    counts = {(rule, k): 0 for rule in ("max", "round_robin") for k in budgets}
    targets = sum(len(validation[user]) for user in users)
    recall_denominator = sum(min(20, len(validation[user])) for user in users)
    for batch_users, history in batches(histories, users):
        vectors, _ = model(history)
        scores = vectors @ model.targets.weight.T
        seen_user, seen_column = torch.where(history != NUM_ITEMS)
        scores[seen_user, :, history[seen_user, seen_column]] = -torch.inf
        max_rank = scores.amax(dim=1).topk(100, dim=1).indices.cpu().numpy()
        head_rank = scores.topk(100, dim=2).indices.cpu().numpy() if heads > 1 else None
        for index, user in enumerate(batch_users):
            actual = validation[user]
            merged = round_robin(head_rank[index], 100) if head_rank is not None else max_rank[index]
            for k in budgets:
                counts["max", k] += len(actual.intersection(max_rank[index, :k]))
                counts["round_robin", k] += len(actual.intersection(merged[:k]))
    return [
        {"rule": rule, "candidate_k": k, "hits": hits, "coverage": hits / targets,
         **({"recall_at_20": hits / recall_denominator} if k == 20 else {})}
        for (rule, k), hits in counts.items()
    ]


def train_model(histories, training_users, known_keys, heads, epochs):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = InterestEncoder(heads).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    identity = torch.eye(heads, device="cuda")[None]
    for epoch in range(1, epochs + 1):
        total = torch.zeros((), device="cuda")
        for history, candidates in batches(histories, rng.permutation(training_users), rng, known_keys):
            optimizer.zero_grad(set_to_none=True)
            interests, attention = model(history)
            logits = interests @ model.targets(candidates).transpose(1, 2)
            scores = torch.logsumexp(logits * 4, dim=1) / 4
            loss = -scores.log_softmax(dim=1)[:, 0].mean()
            if heads > 1:
                normalized = F.normalize(attention, dim=-1)
                overlap = normalized @ normalized.transpose(1, 2)
                loss = loss + 0.02 * (overlap - identity).square().mean()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(history)
        value = (total / len(training_users)).item()
        if not np.isfinite(value):
            raise ValueError("Nonfinite interest training loss")
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(json.dumps({"heads": heads, "epoch": epoch, "loss": value}), flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "validation-file", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    pairs = pairs_array(train)
    known_keys = pairs[:, 0] * NUM_ITEMS + pairs[:, 1]
    histories = {user: np.array(sorted(items), dtype=np.int64) for user, items in train.items()}
    training_users = np.array(sorted(user for user, items in histories.items() if len(items) >= 2))
    users = sorted(user for user, items in validation.items() if items)
    epochs = 20
    metrics = {"data_hash": fingerprint(pairs_array(data)), "split_hash": fingerprint(pairs_array(validation)),
               "epochs": epochs, "training_seed": 42, "training_users": len(training_users),
               "evaluation_users": len(users), "results": {}}
    for heads in (1, 4):
        torch.cuda.reset_peak_memory_stats()
        model = train_model(histories, training_users, known_keys, heads, epochs)
        results = evaluate(model, histories, users, validation, heads)
        metrics["results"][str(heads)] = {"rankings": results,
                                         "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
        torch.save(model.state_dict(), args.output_dir / f"heads_{heads}.pt")
        save_json(args.output_dir / "metrics.json", metrics)
        print(json.dumps({"heads": heads, "rankings": results}), flush=True)


if __name__ == "__main__":
    main()
