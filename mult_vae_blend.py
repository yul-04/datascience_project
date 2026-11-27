"""Compare a Mult-VAE score blend against the current Top-20 baseline."""

import argparse
import json
from pathlib import Path

import torch

from baseline import NUM_ITEMS, NUM_USERS, TOP_K, load_data, write_csv
from content_hybrid import item_cf_matrices, item_profiles, predict_hybrid, user_profiles
from lightgcn import LightGCN, build_graph, fingerprint, load_split, pairs_array, recall_at_20, save_json
from mult_vae import MultVAE


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "checkpoint", "vae-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation-file", type=Path)
    mode.add_argument("--submission-weight", type=float)
    parser.add_argument("--baseline-metrics", type=Path)
    args = parser.parse_args()
    if args.validation_file and not args.baseline_metrics:
        parser.error("--baseline-metrics is required for validation")
    if args.submission_weight is not None and not 0 <= args.submission_weight <= 1:
        parser.error("--submission-weight must be between 0 and 1")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    data, test_users, _ = load_data(args.data_dir)
    train, validation = (load_split(data, args.validation_file, 42, 0.1)
                         if args.validation_file else (data, {}))
    pairs = pairs_array(train)
    split_hash = fingerprint(pairs_array(validation)) if args.validation_file else None
    data_hash = fingerprint(pairs_array(data))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    vae_metrics = json.loads((args.vae_dir / "metrics.json").read_text(encoding="utf-8"))
    for record in (checkpoint, vae_metrics):
        if record["split_hash"] != split_hash or record["data_hash"] != data_hash:
            raise ValueError("Checkpoint or metrics do not match the validation data")
    if checkpoint["model"] != "lightgcn" or config.get("item_bias", False):
        raise ValueError("A bias-free LightGCN checkpoint is required")
    lightgcn = LightGCN(NUM_USERS, NUM_ITEMS, config["embedding_dim"], config["layers"],
                       build_graph(pairs, NUM_USERS, NUM_ITEMS, device)).to(device)
    lightgcn.load_state_dict(checkpoint["state_dict"])
    lightgcn.eval()
    vae = MultVAE().to(device)
    vae_path = args.vae_dir / ("best.pt" if args.validation_file else "final.pt")
    vae.load_state_dict(torch.load(vae_path, map_location="cpu", weights_only=True))
    vae.eval()
    features, _ = item_profiles(args.data_dir / "item_meta.jsonl")
    profiles = user_profiles(features, pairs, None, None)
    users = sorted(user for user, items in validation.items() if items) if args.validation_file else test_users
    weights = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 1.0) if args.validation_file else (args.submission_weight,)
    predictions = predict_hybrid(
        lightgcn, features, profiles, train, users, weights,
        1024, item_cf=item_cf_matrices(pairs), mult_vae=vae,
    )
    metrics = {
        "data_hash": data_hash, "split_hash": split_hash, "lightgcn_epoch": checkpoint["epoch"],
        "base_item_cf_weight": 0.15, "base_content_weight": 0.35,
    }
    if not args.validation_file:
        rows = []
        for user, items in zip(users, predictions[args.submission_weight], strict=True):
            if len(items) != TOP_K or len(set(items)) != TOP_K or set(items) & train[user]:
                raise ValueError(f"Invalid Top-20 recommendations for user {user}")
            rows.append((user, " ".join(map(str, items))))
        args.output_dir.mkdir(parents=True)
        submission = args.output_dir / "submission.csv"
        temporary = submission.with_suffix(".csv.tmp")
        write_csv(temporary, ("user_id", "item_id"), rows)
        temporary.replace(submission)
        metrics.update(mult_vae_epoch=vae_metrics["results"][-1]["epoch"],
                       mult_vae_weight=args.submission_weight, submission_users=len(rows))
        save_json(args.output_dir / "metrics.json", metrics)
        print(f"Submission saved to {submission}", flush=True)
        return
    baseline = json.loads(args.baseline_metrics.read_text(encoding="utf-8"))
    if baseline["data_hash"] != data_hash or baseline["split_hash"] != split_hash:
        raise ValueError("Baseline metrics do not match the validation data")
    results = [
        {"mult_vae_weight": weight, **recall_at_20(users, items, validation)}
        for weight, items in predictions.items()
    ]
    if results[0]["recall_at_20"] != baseline["baseline"]["recall_at_20"]:
        raise ValueError("The zero-weight control did not reproduce the baseline")
    if results[-1]["recall_at_20"] != vae_metrics["best"]["recall_at_20"]:
        raise ValueError("The standalone control did not reproduce the Mult-VAE checkpoint")
    args.output_dir.mkdir(parents=True)
    metrics.update(mult_vae_epoch=vae_metrics["best"]["epoch"], results=results)
    save_json(args.output_dir / "metrics.json", metrics)
    for result in results:
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
