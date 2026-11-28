"""Compare timestamp ordering and shuffled histories with a masked-item Transformer."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, load_data
from lightgcn import fingerprint, load_split, pairs_array, positive_int, recall_at_20, save_json


PAD = NUM_ITEMS
MASK = NUM_ITEMS + 1
MAX_HISTORY = 100


class MaskedItemTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.items = nn.Embedding(NUM_ITEMS + 2, 64, padding_idx=PAD)
        self.positions = nn.Embedding(MAX_HISTORY + 1, 64)
        block = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1,
                                           activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        nn.init.normal_(self.items.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)

    def forward(self, sequence, query_positions):
        positions = torch.arange(sequence.size(1), device=sequence.device)
        padding = sequence == PAD
        encoded = self.encoder(self.items(sequence) + self.positions(positions),
                               src_key_padding_mask=padding)
        rows = torch.arange(len(sequence), device=sequence.device)
        return F.linear(encoded[rows, query_positions], self.items.weight[:NUM_ITEMS])


def ordered_histories(path, train):
    latest = {user: {} for user in train}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            user, item = int(row["user_id"]), int(row["item_id"])
            if item in train[user]:
                timestamp = int(row["timestamp"])
                latest[user][item] = max(timestamp, latest[user].get(item, timestamp))
    return {
        user: np.asarray(sorted(items, key=lambda item: (items[item], item)), dtype=np.int64)
        for user, items in latest.items()
    }


def batches(histories, users, shuffle_rng, target_rng=None):
    for start in range(0, len(users), 256):
        batch_users = users[start:start + 256]
        rows = [histories[user][-MAX_HISTORY:] for user in batch_users]
        chosen = None
        if target_rng is not None:
            selected = target_rng.integers([len(history) for history in rows])
            chosen = np.asarray([row[index] for row, index in zip(rows, selected, strict=True)])
            rows = [np.delete(row, index) for row, index in zip(rows, selected, strict=True)]
        if shuffle_rng is not None:
            rows = [shuffle_rng.permutation(row) for row in rows]
        lengths = np.asarray([len(row) for row in rows])
        sequence = np.full((len(rows), int(lengths.max()) + 1), PAD, dtype=np.int64)
        for batch_index, row in enumerate(rows):
            sequence[batch_index, :len(row)] = row
            sequence[batch_index, len(row)] = MASK
        yield batch_users, torch.from_numpy(sequence).cuda(), torch.from_numpy(lengths).cuda(), chosen


@torch.inference_mode()
def evaluate(model, histories, users, validation, shuffled):
    model.eval()
    ranked = []
    rng = np.random.default_rng(2026) if shuffled else None
    for batch, sequence, positions, _ in batches(histories, users, rng):
        scores = model(sequence, positions)
        seen_users, seen_items = [], []
        for row, user in enumerate(batch):
            seen_users.extend([row] * len(histories[user]))
            seen_items.extend(histories[user])
        scores[seen_users, seen_items] = -torch.inf
        ranked.extend(scores.topk(100, dim=1).indices.cpu().tolist())
    targets = sum(len(validation[user]) for user in users)
    return ranked, {
        **recall_at_20(users, [items[:20] for items in ranked], validation),
        "candidate_coverage": {
            str(k): sum(len(validation[user].intersection(items[:k]))
                        for user, items in zip(users, ranked, strict=True)) / targets
            for k in (50, 100)
        },
    }


def train_encoder(histories, users, epochs, shuffled):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    shuffle_rng = np.random.default_rng(2026) if shuffled else None
    model = MaskedItemTransformer().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        running = torch.zeros((), device="cuda")
        model.train()
        for _, sequence, positions, target in batches(histories, rng.permutation(users), shuffle_rng, rng):
            logits = model(sequence, positions)
            rows, columns = torch.where(sequence < NUM_ITEMS)
            logits[rows, sequence[rows, columns]] = -torch.inf
            loss = F.cross_entropy(logits, torch.from_numpy(target).cuda())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.detach() * len(sequence)
        loss = (running / len(users)).item()
        if not np.isfinite(loss):
            raise ValueError("Nonfinite Transformer loss")
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(json.dumps({"shuffled": shuffled, "epoch": epoch, "loss": loss,
                              "seconds": time.perf_counter() - start}), flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "validation-file", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--epochs", type=positive_int, default=20)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    histories = ordered_histories(args.data_dir / "train.csv", train)
    training_users = np.asarray(sorted(user for user, items in histories.items() if len(items) >= 2))
    users = sorted(user for user, items in validation.items() if items)
    metrics = {"data_hash": fingerprint(pairs_array(data)), "split_hash": fingerprint(pairs_array(validation)),
               "epochs": args.epochs, "max_history": MAX_HISTORY, "results": {}}
    for name in ("chronological", "shuffled"):
        torch.cuda.reset_peak_memory_stats()
        model = train_encoder(histories, training_users, args.epochs, name == "shuffled")
        rank, result = evaluate(model, histories, users, validation, name == "shuffled")
        result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        metrics["results"][name] = result
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        np.savez_compressed(args.output_dir / f"{name}_candidates.npz", users=users,
                            item_ids=np.asarray(rank, dtype=np.int32))
        save_json(args.output_dir / "metrics.json", metrics)
        print(json.dumps({"condition": name, **result}), flush=True)
        del model


if __name__ == "__main__":
    main()
