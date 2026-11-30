"""Score fixed ranker candidates with FISM and measure its extra coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from baseline import load_data
from content_hybrid import binary_interactions, standardize_unseen
from fism import FISM
from diffrec import DiffRec
from lightgcn import fingerprint, load_split, pairs_array, save_json


FEATURES = ("fism_score", "fism_rank")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "validation-file", "score-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fism-dir", type=Path)
    group.add_argument("--diffrec-dir", type=Path)
    group.add_argument("--vbpr-dir", type=Path)
    parser.add_argument("--embedding-dir", type=Path)
    args = parser.parse_args()
    if bool(args.vbpr_dir) != bool(args.embedding_dir):
        parser.error("--vbpr-dir and --embedding-dir must be used together")
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    users = sorted(user for user, targets in validation.items() if targets)
    hashes = {"data_hash": fingerprint(pairs_array(data)), "split_hash": fingerprint(pairs_array(validation))}
    model_dir = args.fism_dir or args.diffrec_dir or args.vbpr_dir
    name = "fism" if args.fism_dir else "diffrec" if args.diffrec_dir else "vbpr"
    for directory in (model_dir, args.score_dir):
        record = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if any(record[key] != value for key, value in hashes.items()):
            raise ValueError("Checkpoint or candidates do not belong to this split")
    with np.load(args.score_dir / "scores.npz") as saved:
        if not np.array_equal(saved["users"], users):
            raise ValueError("Candidate users are misaligned")
        candidates = saved["items"]

    device = torch.device("cuda")
    pairs = pairs_array(train)
    interactions = binary_interactions(pairs)
    if args.vbpr_dir:
        from vbpr import BPR

        with np.load(args.embedding_dir / "embeddings.npz") as archive:
            vectors = archive["vectors"]
        images = torch.from_numpy(vectors).to(device)
        profiles = torch.nn.functional.normalize(torch.from_numpy(interactions @ vectors).to(device))
        model = BPR(images).to(device)
    else:
        model = (FISM(pairs, device) if args.fism_dir else DiffRec()).to(device)
    checkpoint = "vbpr.pt" if args.vbpr_dir else "best.pt"
    model.load_state_dict(torch.load(model_dir / checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    if args.fism_dir:
        user_vectors, item_vectors = model()
    score_rows, rank_rows = [], []
    image_rows = []
    added_hits = standalone_hits = added_candidates = 0
    for start in range(0, len(users), 512):
        batch = users[start:start + 512]
        fixed = candidates[start:start + len(batch)]
        ids = torch.as_tensor(fixed, dtype=torch.long, device=device)
        history = torch.from_numpy(interactions[batch].toarray()).to(device)
        if args.fism_dir:
            scores = user_vectors[batch] @ item_vectors.T + model.item_bias
        elif args.vbpr_dir:
            scores = model.all_scores(batch)
            similar = (profiles[batch] @ images.T).gather(1, ids)
            image_rows.append(similar.cpu().numpy())
        else:
            scores = model(history)[0]
        mask = history.bool()
        scores = standardize_unseen(scores, mask, (~mask).sum(dim=1, keepdim=True))
        scores.masked_fill_(mask, -torch.inf)
        ordering = scores.argsort(dim=1, descending=True, stable=True)
        positions = torch.arange(1, ordering.shape[1] + 1, dtype=torch.int32, device=device)
        ranks = torch.empty_like(ordering, dtype=torch.int32)
        ranks.scatter_(1, ordering, positions.expand_as(ordering))
        score_rows.append(scores.gather(1, ids).cpu().numpy())
        rank_rows.append(ranks.gather(1, ids).cpu().numpy())
        for user, current, ranked in zip(batch, fixed, ordering[:, :20].cpu().numpy(), strict=True):
            added = set(ranked) - set(current)
            added_candidates += len(added)
            standalone_hits += len(validation[user].intersection(ranked))
            added_hits += len(validation[user].intersection(added))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output_dir / "scores.npz", users=np.asarray(users), items=candidates,
                        **{f"{name}_score": np.concatenate(score_rows), f"{name}_rank": np.concatenate(rank_rows)},
                        **({"image_similarity": np.concatenate(image_rows)} if args.vbpr_dir else {}))
    metrics = {**hashes, "model": name, "standalone_top20_hits": standalone_hits, "added_hits_outside_union": added_hits,
               "added_candidates_outside_union": added_candidates, "users": len(users)}
    save_json(args.output_dir / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
