"""Train LightGCN or BPR-MF on a held-out split, then refit for submission."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data, read_ids
from baseline import split_interactions, write_csv


def pairs_array(interactions):
    return np.asarray(
        [(user, item) for user in sorted(interactions) for item in sorted(interactions[user])],
        dtype=np.int64,
    ).reshape(-1, 2)


def fingerprint(pairs):
    return hashlib.sha256(pairs.astype("<i8", copy=False).tobytes()).hexdigest()


def load_split(interactions, validation_file, seed, fraction):
    if validation_file is None:
        return split_interactions(interactions, fraction, seed)
    validation = {user: set() for user in interactions}
    for user, item in read_ids(validation_file, ("user_id", "item_id")):
        if user not in interactions or item not in interactions[user]:
            raise ValueError(f"Validation pair ({user}, {item}) is absent from train.csv")
        if item in validation[user]:
            raise ValueError(f"Duplicate validation pair ({user}, {item})")
        validation[user].add(item)
    train = {user: items - validation[user] for user, items in interactions.items()}
    if any(not items for items in train.values()):
        raise ValueError("Validation must leave at least one training item per user")
    return train, validation


def build_graph(pairs, num_users, num_items, device):
    users = torch.from_numpy(pairs[:, 0].copy())
    items = torch.from_numpy(pairs[:, 1].copy()) + num_users
    rows = torch.cat((users, items))
    columns = torch.cat((items, users))
    size = num_users + num_items
    degrees = torch.bincount(rows, minlength=size).float().clamp_min(1)
    weights = (degrees[rows] * degrees[columns]).rsqrt()
    return torch.sparse_coo_tensor(
        torch.stack((rows, columns)), weights, (size, size)
    ).coalesce().to(device)


class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim, layers, graph, item_bias=False):
        super().__init__()
        self.num_users = num_users
        self.layers = layers
        self.embedding = nn.Embedding(num_users + num_items, embedding_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.item_bias = nn.Parameter(torch.zeros(num_items)) if item_bias else None
        self.register_buffer("graph", graph, persistent=False)

    def forward(self):
        current = self.embedding.weight
        combined = current
        for _ in range(self.layers):
            current = torch.sparse.mm(self.graph, current)
            combined = combined + current
        combined = combined / (self.layers + 1)
        return combined[:self.num_users], combined[self.num_users:]

    def bpr_loss(self, users, positive, negative, regularization):
        user_vectors, item_vectors = self()
        difference = (
            user_vectors[users] * (item_vectors[positive] - item_vectors[negative])
        ).sum(dim=1)
        raw = self.embedding(torch.stack((users, positive + self.num_users,
                                         negative + self.num_users)))
        penalty = raw.square().sum()
        if self.item_bias is not None:
            positive_bias = self.item_bias[positive]
            negative_bias = self.item_bias[negative]
            difference = difference + positive_bias - negative_bias
            penalty = penalty + positive_bias.square().sum() + negative_bias.square().sum()
        penalty = penalty / (2 * len(users))
        return F.softplus(-difference).mean() + regularization * penalty


def sample_negatives(users, known_keys, num_items, rng):
    """Uniformly sample items outside each user's training interactions."""
    negatives = rng.integers(num_items, size=len(users), dtype=np.int64)
    pending = np.arange(len(users))
    while len(pending):
        keys = users[pending] * num_items + negatives[pending]
        positions = np.searchsorted(known_keys, keys)
        collisions = known_keys[np.minimum(positions, len(known_keys) - 1)] == keys
        pending = pending[collisions]
        negatives[pending] = rng.integers(num_items, size=len(pending))
    return negatives


def train_epoch(model, optimizer, pairs, known_keys, rng, config, device):
    model.train()
    shuffled = pairs[rng.permutation(len(pairs))]
    negative = sample_negatives(shuffled[:, 0], known_keys, NUM_ITEMS, rng)
    triples = torch.from_numpy(np.column_stack((shuffled, negative))).to(device)
    total_loss = torch.zeros((), device=device)
    for batch in triples.split(config["batch_size"]):
        optimizer.zero_grad(set_to_none=True)
        loss = model.bpr_loss(batch[:, 0], batch[:, 1], batch[:, 2], config["regularization"])
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(batch)
    average = (total_loss / len(pairs)).item()
    if not math.isfinite(average):
        raise ValueError("Non-finite training loss. Check the learning rate and input data")
    return average


@torch.no_grad()
def predict(model, users, seen, batch_size, depth=TOP_K):
    model.eval()
    user_vectors, item_vectors = model()
    device = user_vectors.device
    predictions = []
    for start in range(0, len(users), batch_size):
        batch_users = users[start:start + batch_size]
        indices = torch.tensor(batch_users, device=device)
        scores = user_vectors[indices] @ item_vectors.T
        if model.item_bias is not None:
            scores.add_(model.item_bias)
        mask_rows, mask_items = [], []
        for row, user in enumerate(batch_users):
            mask_rows.extend([row] * len(seen[user]))
            mask_items.extend(sorted(seen[user]))
        scores[torch.tensor(mask_rows, dtype=torch.long, device=device),
               torch.tensor(mask_items, dtype=torch.long, device=device)] = -torch.inf
        values, items = scores.topk(depth, dim=1)
        if not torch.isfinite(values).all().item():
            raise ValueError("Prediction requires at least 20 finite unseen item scores")
        predictions.extend(items.cpu().tolist())
    return predictions


def recall_at_20(users, predictions, validation):
    hits = sum(len(set(items) & validation[user]) for user, items in zip(users, predictions))
    denominator = sum(min(TOP_K, len(validation[user])) for user in users)
    if not denominator:
        raise ValueError("No validation targets are available")
    return {"recall_at_20": hits / denominator,
            "validation_hits": hits, "validation_denominator": denominator}


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, model, config, epoch, data_hash, split_hash, score):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model_name(config), "config": config, "epoch": epoch,
        "num_users": NUM_USERS, "num_items": NUM_ITEMS,
        "data_hash": data_hash, "split_hash": split_hash,
        "recall_at_20": score,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }, temporary)
    temporary.replace(path)


def model_name(config):
    return "lightgcn" if config["layers"] else "bpr_mf"


def initialize(interactions, config, device):
    if any(NUM_ITEMS - len(items) < TOP_K for items in interactions.values()):
        raise ValueError("Each user must have at least 20 unseen items")
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    pairs = pairs_array(interactions)
    known_keys = pairs[:, 0] * NUM_ITEMS + pairs[:, 1]
    graph = build_graph(pairs, NUM_USERS, NUM_ITEMS, device) if config["layers"] else None
    model = LightGCN(
        NUM_USERS, NUM_ITEMS, config["embedding_dim"], config["layers"], graph,
        item_bias=config.get("item_bias", False),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    return model, optimizer, pairs, known_keys, rng


def epoch_record(model, optimizer, pairs, known_keys, rng, config, device, epoch):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    loss = train_epoch(model, optimizer, pairs, known_keys, rng, config, device)
    return {"epoch": epoch, "loss": loss, "train_seconds": time.perf_counter() - start}


def train(args, interactions, data_hash, device):
    train_data, validation = load_split(interactions, args.validation_file, args.seed, args.val_fraction)
    validation_users = sorted(user for user, items in validation.items() if items)
    if not validation_users:
        raise ValueError("No validation targets. At least one user needs two items")
    validation_pairs = pairs_array(validation)
    split_hash = fingerprint(validation_pairs)
    write_csv(args.output_dir / "validation.csv", ("user_id", "item_id"), validation_pairs.tolist())
    config = {key: getattr(args, key) for key in (
        "seed", "embedding_dim", "layers", "batch_size", "learning_rate", "regularization",
        "item_bias",
    )}
    model, optimizer, pairs, known_keys, rng = initialize(train_data, config, device)
    best_score, best_epoch, stale_checks = -1.0, 0, 0
    history = []
    metrics = {
        "model": model_name(config), "config": config, "device": str(device),
        "torch_version": str(torch.__version__), "data_hash": data_hash,
        "split_hash": split_hash, "validation_pairs": len(validation_pairs),
        "validation_users": len(validation_users), "training_pairs": len(pairs),
        "epochs_requested": args.epochs, "eval_every": args.eval_every,
        "patience": args.patience,
    }
    for epoch in range(1, args.epochs + 1):
        record = epoch_record(model, optimizer, pairs, known_keys, rng, config, device, epoch)
        if epoch == args.epochs or (not args.fixed_epochs and (epoch == 1 or epoch % args.eval_every == 0)):
            start = time.perf_counter()
            predictions = predict(model, validation_users, train_data, args.eval_batch_size)
            result = recall_at_20(validation_users, predictions, validation)
            record.update(result)
            record["validation_seconds"] = time.perf_counter() - start
            stale_checks += 1
            if result["recall_at_20"] > best_score:
                best_score, best_epoch, stale_checks = result["recall_at_20"], epoch, 0
                metrics.update(result)
                save_checkpoint(args.output_dir / "best.pt", model, config, epoch,
                                data_hash, split_hash, best_score)
        history.append(record)
        metrics.update({"best_epoch": best_epoch, "epochs_completed": epoch, "history": history})
        save_json(args.output_dir / "metrics.json", metrics)
        print(json.dumps(record), flush=True)
        if stale_checks >= args.patience:
            print(f"Early stopping after {args.patience} evaluations without improvement.")
            break
    print(f"Best validation Recall@20={best_score:.6f}, epoch={best_epoch}")
    if device.type == "cuda":
        print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def submit(args, interactions, users, data_hash, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("model") not in ("lightgcn", "bpr_mf") or checkpoint.get("split_hash") is None:
        raise ValueError("--checkpoint must be a LightGCN or BPR-MF validation best.pt")
    if checkpoint["data_hash"] != data_hash:
        raise ValueError("train.csv differs from the data used to select this checkpoint")
    config = checkpoint["config"]
    epochs = checkpoint["epoch"]
    model, optimizer, pairs, known_keys, rng = initialize(interactions, config, device)
    metrics = {"model": model_name(config), "stage": "full_train", "config": config,
               "epochs": epochs, "data_hash": data_hash,
               "selection_recall_at_20": checkpoint["recall_at_20"],
               "split_hash": checkpoint["split_hash"], "history": []}
    print(f"Refitting from initialization on {len(pairs)} full training pairs for {epochs} epochs.")
    for epoch in range(1, epochs + 1):
        record = epoch_record(model, optimizer, pairs, known_keys, rng, config, device, epoch)
        metrics["history"].append(record)
        save_json(args.output_dir / "metrics.json", metrics)
        print(json.dumps(record), flush=True)
    save_checkpoint(args.output_dir / "final.pt", model, config, epochs, data_hash, None, None)
    predictions = predict(model, users, interactions, args.eval_batch_size)
    rows = []
    for user, items in zip(users, predictions):
        if len(items) != TOP_K or len(set(items)) != TOP_K or set(items) & interactions[user]:
            raise ValueError(f"Invalid Top-20 recommendations for user {user}")
        rows.append((user, " ".join(map(str, items))))
    if len(rows) != len(users):
        raise ValueError("Missing submission users")
    temporary = args.output_dir / "submission.csv.tmp"
    write_csv(temporary, ("user_id", "item_id"), rows)
    temporary.replace(args.output_dir / "submission.csv")
    metrics["submission_users"] = len(rows)
    save_json(args.output_dir / "metrics.json", metrics)
    print(f"Submission saved to {args.output_dir / 'submission.csv'}")


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Select a model using validation Recall@20")
    submission = commands.add_parser("submit", help="Refit on all training data and export predictions")
    for command in (training, submission):
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        command.add_argument("--eval-batch-size", type=positive_int, default=1024)
        command.add_argument("--cpu-threads", type=positive_int, default=4)
    training.add_argument("--validation-file", type=Path)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--val-fraction", type=float, default=0.1)
    training.add_argument("--embedding-dim", type=positive_int, default=64)
    training.add_argument("--layers", type=int, default=3,
                          help="Number of graph propagation layers (0 for BPR-MF)")
    training.add_argument("--batch-size", type=positive_int, default=4096)
    training.add_argument("--learning-rate", type=float, default=0.001)
    training.add_argument("--regularization", type=float, default=0.0001)
    training.add_argument("--item-bias", action="store_true", help="Learn an additive bias per item")
    training.add_argument("--epochs", type=positive_int, default=100)
    training.add_argument("--eval-every", type=positive_int, default=5)
    training.add_argument("--fixed-epochs", action="store_true", help="Evaluate only the final epoch")
    training.add_argument("--patience", type=positive_int, default=5,
                          help="Stop after this many evaluations without a higher Recall@20")
    submission.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        if args.layers < 0:
            parser.error("--layers must be nonnegative")
        if not 0 < args.val_fraction < 1:
            parser.error("--val-fraction must be between 0 and 1")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("--learning-rate must be finite and positive")
        if not math.isfinite(args.regularization) or args.regularization < 0:
            parser.error("--regularization must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Install CUDA-enabled PyTorch on the GPU laptop, "
                     "or use --device cpu for a small check")
    try:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError("Output folder contains files. Choose a new experiment folder")
        device = torch.device(args.device)
        torch.set_num_threads(args.cpu_threads)
        interactions, users, row_count = load_data(args.data_dir)
        data_hash = fingerprint(pairs_array(interactions))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Loaded {row_count} rows. Device: {device}", flush=True)
        if device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
            torch.cuda.reset_peak_memory_stats()
        if args.command == "train":
            train(args, interactions, data_hash, device)
        else:
            submit(args, interactions, users, data_hash, device)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
