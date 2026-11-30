"""Compare matched BPR and visual BPR on fixed recommendation splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data
from lightgcn import fingerprint, load_split, pairs_array, recall_at_20, sample_negatives, save_json


class BPR(nn.Module):
    def __init__(self, images=None):
        super().__init__()
        self.users = nn.Embedding(NUM_USERS, 64)
        self.items = nn.Embedding(NUM_ITEMS, 64)
        self.bias = nn.Parameter(torch.zeros(NUM_ITEMS))
        nn.init.normal_(self.users.weight, std=0.1)
        nn.init.normal_(self.items.weight, std=0.1)
        self.register_buffer("images", images, persistent=False)
        if images is not None:
            self.visual_users = nn.Embedding(NUM_USERS, 32)
            self.projection = nn.Linear(images.shape[1], 32, bias=False)
            self.visual_bias = nn.Linear(images.shape[1], 1, bias=False)
            nn.init.normal_(self.visual_users.weight, std=0.1)
            nn.init.zeros_(self.visual_bias.weight)

    def loss(self, users, positive, negative):
        u, p, n = self.users(users), self.items(positive), self.items(negative)
        delta = (u * (p - n)).sum(1) + self.bias[positive] - self.bias[negative]
        penalty = u.square().sum() + p.square().sum() + n.square().sum()
        if self.images is not None:
            visual_users = self.visual_users(users)
            difference = self.images[positive] - self.images[negative]
            delta = delta + (visual_users * self.projection(difference)).sum(1)
            delta = delta + self.visual_bias(difference).squeeze(1)
            penalty = penalty + visual_users.square().sum()
        return F.softplus(-delta).mean() + 0.0001 * penalty / (2 * len(users))

    def all_scores(self, users):
        scores = self.users.weight[users] @ self.items.weight.T + self.bias
        if self.images is not None:
            scores = scores + self.visual_users.weight[users] @ self.projection(self.images).T
            scores = scores + self.visual_bias(self.images).flatten()
        return scores


@torch.inference_mode()
def evaluate(model, users, train, validation, pools):
    model.eval()
    predictions = []
    for start in range(0, len(users), 1024):
        batch = users[start:start + 1024]
        scores = model.all_scores(batch)
        rows, cols = [], []
        for row, user in enumerate(batch):
            rows.extend([row] * len(train[user]))
            cols.extend(train[user])
        scores[rows, cols] = -torch.inf
        predictions.extend(scores.topk(TOP_K, dim=1).indices.cpu().tolist())
    new = [set(items).difference(*(source[i] for source in pools)) for i, items in enumerate(predictions)]
    return predictions, {
        **recall_at_20(users, predictions, validation),
        "added_hits": sum(len(validation[user] & items) for user, items in zip(users, new, strict=True)),
        "mean_added_candidates": sum(map(len, new)) / len(users),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "validation-file", "pool-dir", "embedding-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--visual-only", action="store_true", help="Reuse a previously measured ID-only BPR baseline")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    users = sorted(user for user, items in validation.items() if items)
    hashes = {"data_hash": fingerprint(pairs_array(data)), "split_hash": fingerprint(pairs_array(validation))}
    record = json.loads((args.pool_dir / "metrics.json").read_text(encoding="utf-8"))
    if any(record[key] != value for key, value in hashes.items()):
        raise ValueError("Candidate pool does not match the split")
    with np.load(args.pool_dir / "candidates.npz") as archive:
        if not np.array_equal(archive["users"], users):
            raise ValueError("Candidate users differ")
        pools = [archive[name] for name in ("graph", "item_cf", "ease", "ordering", "ensemble_extra")]
    with np.load(args.embedding_dir / "embeddings.npz") as archive:
        images = torch.from_numpy(archive["vectors"]).cuda()
    pairs = pairs_array(train)
    keys = pairs[:, 0] * NUM_ITEMS + pairs[:, 1]
    encoder = json.loads((args.embedding_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics = {**hashes, "epochs": 30, "training_seed": 42, "image_encoder": encoder, "results": {}}
    settings = (("vbpr", images),) if args.visual_only else (("bpr", None), ("vbpr", images))
    for name, image_input in settings:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = BPR(image_input).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        for epoch in range(1, 31):
            model.train()
            shuffled = pairs[rng.permutation(len(pairs))]
            negatives = sample_negatives(shuffled[:, 0], keys, NUM_ITEMS, rng)
            triples = torch.from_numpy(np.column_stack((shuffled, negatives))).cuda()
            for batch in triples.split(4096):
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(*batch.T)
                loss.backward()
                optimizer.step()
            if epoch % 10 == 0:
                print(json.dumps({"model": name, "epoch": epoch, "loss": loss.item()}), flush=True)
        ranked, result = evaluate(model, users, train, validation, pools)
        metrics["results"][name] = result
        np.savez_compressed(args.output_dir / f"{name}_candidates.npz", users=np.asarray(users),
                            item_ids=np.asarray(ranked, dtype=np.int32))
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        save_json(args.output_dir / "metrics.json", metrics)
        print(json.dumps({"model": name, **result}), flush=True)


if __name__ == "__main__":
    main()
