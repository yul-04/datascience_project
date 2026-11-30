"""Build local image embeddings from supplied product URLs and measure candidate coverage."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from baseline import NUM_ITEMS, load_data
from content_hybrid import binary_interactions
from lightgcn import fingerprint, load_split, pairs_array, save_json


MODEL = "openai/clip-vit-base-patch32"
DINO = "facebook/dinov2-small"
SOURCES = ("graph", "item_cf", "ease", "ordering")


def image_urls(path):
    urls = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            images = item.get("images") or []
            images = sorted(images, key=lambda record: record.get("variant") != "MAIN")
            choices = [record.get(key) for record in images for key in ("large", "hi_res", "thumb")]
            for url in choices:
                if url and urlsplit(url).scheme == "https" and urlsplit(url).hostname == "m.media-amazon.com":
                    urls[item["item_id"]] = url
                    break
    return sorted(urls.items())


def download(row, cache):
    from io import BytesIO

    item, url = row
    path = cache / f"{item}.jpg"
    if path.exists():
        return item, path
    for attempt in range(2):
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=8) as response:
                if urlsplit(response.geturl()).hostname != "m.media-amazon.com":
                    return item, None
                payload = response.read(8 * 1024 * 1024 + 1)
            if len(payload) > 8 * 1024 * 1024:
                return item, None
            with Image.open(BytesIO(payload)) as image:
                image.thumbnail((448, 448))
                image.convert("RGB").save(path, quality=90)
            return item, path
        except (OSError, ValueError):
            if attempt == 0:
                time.sleep(0.25)
    return item, None


@torch.inference_mode()
def encode(args):
    from transformers import AutoImageProcessor, AutoModel, CLIPImageProcessor, CLIPVisionModelWithProjection

    args.output_dir.mkdir(parents=True, exist_ok=False)
    cache = args.output_dir.parent / "product_image_cache"
    cache.mkdir(exist_ok=True)
    urls = image_urls(args.data_dir / "item_meta.jsonl")
    if args.limit:
        indices = np.random.default_rng(42).choice(len(urls), size=min(len(urls), args.limit), replace=False)
        urls = [urls[i] for i in sorted(indices)]
    model_cache = args.output_dir.parent / "image_model_cache"
    if args.encoder == "dinov2":
        model_id = DINO
        processor = AutoImageProcessor.from_pretrained(model_id, cache_dir=model_cache)
        model = AutoModel.from_pretrained(model_id, cache_dir=model_cache, use_safetensors=True).cuda().eval()
        dimension = model.config.hidden_size
    else:
        model_id = MODEL
        processor = CLIPImageProcessor.from_pretrained(model_id, cache_dir=model_cache)
        model = CLIPVisionModelWithProjection.from_pretrained(model_id, cache_dir=model_cache,
                                                              use_safetensors=True).cuda().eval()
        dimension = model.config.projection_dim
    vectors = np.zeros((NUM_ITEMS, dimension), dtype=np.float32)
    available = np.zeros(NUM_ITEMS, dtype=bool)
    if args.encoder == "dinov2" and any(not (cache / f"{item}.jpg").is_file() for item, _ in urls):
        raise ValueError("DINOv2 comparison requires the same cached photos as the CLIP run")
    with ThreadPoolExecutor(max_workers=24) as executor:
        for start in range(0, len(urls), 256):
            rows = list(executor.map(lambda row: download(row, cache), urls[start:start + 256]))
            good = [(item, path) for item, path in rows if path is not None]
            for offset in range(0, len(good), 64):
                batch = good[offset:offset + 64]
                images = []
                for _, path in batch:
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                pixels = processor(images=images, return_tensors="pt").pixel_values.cuda()
                encoded = model(pixel_values=pixels)
                pooled = encoded.last_hidden_state[:, 0] if args.encoder == "dinov2" else encoded.image_embeds
                embedding = F.normalize(pooled).cpu().numpy()
                ids = [item for item, _ in batch]
                vectors[ids] = embedding
                available[ids] = True
            if start % 2048 == 0 or start + 256 >= len(urls):
                print(json.dumps({"processed": min(start + 256, len(urls)), "encoded": int(available.sum())}),
                      flush=True)
            if start == 0 and not available.any():
                raise ValueError("No images could be downloaded in the first batch")
    np.savez_compressed(args.output_dir / "embeddings.npz", vectors=vectors, available=available)
    save_json(args.output_dir / "metrics.json", {
        "model": model_id, "revision": model.config._commit_hash,
        "requested_images": len(urls), "encoded_images": int(available.sum()),
    })


@torch.inference_mode()
def evaluate(args):
    data, _, _ = load_data(args.data_dir)
    train, validation = load_split(data, args.validation_file, 42, 0.1)
    users = sorted(user for user, items in validation.items() if items)
    hashes = {"data_hash": fingerprint(pairs_array(data)), "split_hash": fingerprint(pairs_array(validation))}
    metadata = json.loads((args.pool_dir / "metrics.json").read_text(encoding="utf-8"))
    if any(metadata[key] != value for key, value in hashes.items()):
        raise ValueError("Candidate pool does not belong to this split")
    with np.load(args.pool_dir / "candidates.npz") as archive:
        if not np.array_equal(archive["users"], users):
            raise ValueError("Candidate user lists differ")
        source_ranks = [archive[name] for name in SOURCES]
        if "ensemble_extra" in archive:
            source_ranks.append(archive["ensemble_extra"])
    with np.load(args.embedding_dir / "embeddings.npz") as archive:
        vectors, available = archive["vectors"], archive["available"]
    interactions = binary_interactions(pairs_array(train))
    profiles = F.normalize(torch.from_numpy(interactions @ vectors).cuda())
    item_vectors = torch.from_numpy(vectors).cuda()
    missing = torch.from_numpy(~available).cuda()
    hits = {k: 0 for k in (5, 10, 20)}
    added = dict.fromkeys(hits, 0)
    added_hits = dict.fromkeys(hits, 0)
    original_hits = targets = 0
    ranked_items = []
    for start in range(0, len(users), 512):
        batch = users[start:start + 512]
        scores = profiles[batch] @ item_vectors.T
        scores[:, missing] = -torch.inf
        seen = interactions[batch].tocoo()
        scores[seen.row, seen.col] = -torch.inf
        scores[profiles[batch].norm(dim=1) == 0] = -torch.inf
        values, ranking = scores.topk(20, dim=1)
        ranking = ranking.masked_fill(~values.isfinite(), -1).cpu().numpy()
        ranked_items.append(ranking)
        for offset, (user, row) in enumerate(zip(batch, ranking, strict=True)):
            pool = set().union(*(source[start + offset] for source in source_ranks))
            truth = validation[user]
            targets += len(truth)
            original_hits += len(truth & pool)
            for k in hits:
                top = set(row[:k]) - {-1}
                new = top - pool
                hits[k] += len(truth & top)
                added[k] += len(new)
                added_hits[k] += len(truth & new)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output_dir / "candidates.npz", users=np.asarray(users),
                        item_ids=np.concatenate(ranked_items))
    result = {**hashes, "users": len(users), "targets": targets,
              "original_pool_hits": original_hits, "original_pool_coverage": original_hits / targets,
              "encoded_items": int(available.sum()),
              "results": [{"image_top_k": k, "standalone_hits": hits[k], "added_hits": added_hits[k],
                           "mean_added_candidates": added[k] / len(users),
                           "expanded_pool_coverage": (original_hits + added_hits[k]) / targets}
                          for k in hits]}
    save_json(args.output_dir / "metrics.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("encode", "evaluate"):
        mode = commands.add_parser(name)
        mode.add_argument("--data-dir", type=Path, required=True)
        mode.add_argument("--output-dir", type=Path, required=True)
        if name == "encode":
            mode.add_argument("--limit", type=int)
            mode.add_argument("--encoder", choices=("clip", "dinov2"), default="clip")
        else:
            for key in ("validation-file", "pool-dir", "embedding-dir"):
                mode.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    (encode if args.mode == "encode" else evaluate)(args)
