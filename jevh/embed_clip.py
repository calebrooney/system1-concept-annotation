"""Cache frozen CLIP ViT-L/14 image embeddings for JevH-CBM.

Usage:
  python -m jevh.embed_clip --dataset DermaMNIST --split train
  python -m jevh.embed_clip --dataset Shapes3d --split all
"""
import argparse
import json
import time

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

import annotate as A
import contamination as C
from train_cbm import Images, get_data, make_loader

OUT = C.ROOT / "results" / "embeddings"
MODEL_NAME, PRETRAINED = "ViT-L-14", "openai"


def out_path(name, split):
    """Path for one cached embedding file."""
    return OUT / f"{name}_{split}_clip_vitl14.pt"


def load_clip(device):
    """Frozen CLIP image tower and its preprocess transform."""
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, preprocess


def encode_split(name, split, batch_size, device, force):
    """Encode one split and write results/embeddings/{dataset}_{split}_clip_vitl14.pt."""
    path = out_path(name, split)
    if path.exists() and not force:
        print(f"skip {path.name}, exists", flush=True)
        return path
    data = get_data(name, split)
    # CLIP needs 224 RGB; reuse Images, then apply CLIP normalize via preprocess tensors.
    preload = name in ("Shapes3d", "DermaMNIST")
    ds = Images(data["ids"], data["source"], preload)
    loader = make_loader(ds, False, batch_size)
    model, preprocess = load_clip(device)
    # open_clip preprocess is a torchvision Compose ending in Normalize; rebuild for batches.
    mean = torch.tensor(preprocess.transforms[-1].mean).view(1, 3, 1, 1).to(device)
    std = torch.tensor(preprocess.transforms[-1].std).view(1, 3, 1, 1).to(device)

    emb = None
    t0 = time.time()
    with torch.no_grad():
        for x, k in tqdm(loader, desc=f"{name} {split}"):
            x = x.to(device).float() / 255
            if x.shape[-1] != 224:
                x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            z = model.encode_image(x)
            z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            if emb is None:
                emb = torch.zeros(len(ds), z.shape[1])
            emb[k] = z.cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    payload = dict(
        embeddings=emb,
        ids=[str(i) for i in data["ids"]],
        dataset=name,
        split=split,
        model=MODEL_NAME,
        pretrained=PRETRAINED,
    )
    torch.save(payload, path)
    meta = {k: v for k, v in payload.items() if k != "embeddings"}
    meta["dim"] = int(emb.shape[1])
    meta["n"] = int(emb.shape[0])
    meta["seconds"] = round(time.time() - t0, 1)
    (path.with_suffix(".json")).write_text(json.dumps(meta, indent=2))
    print(f"wrote {path} shape={tuple(emb.shape)} in {meta['seconds']}s", flush=True)
    return path


def load_embeddings(name, split):
    """Load cached (n, d) float tensor and id list; raises if missing."""
    path = out_path(name, split)
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run: python -m jevh.embed_clip --dataset {name} --split {split}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj["embeddings"].float(), obj["ids"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(A.SPLITS) + ["all"])
    ap.add_argument("--split", default="all",
                    choices=["train", "val", "val_task", "test", "all"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    datasets = list(A.SPLITS) if a.dataset == "all" else [a.dataset]
    splits = ["train", "val", "val_task", "test"] if a.split == "all" else [a.split]
    for name in datasets:
        for sp in splits:
            # CUB has no separate annotated val file; get_data still defines val/val_task/test.
            encode_split(name, sp, a.batch_size, device, a.force)
