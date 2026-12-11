"""Fine-tune CLIP ViT-L/14 last block + linear concept head on FullJev / JevH targets.

Unfreezes the last transformer resblock, ln_post, and proj. Writes
results/cbm/{dataset}_{mode}_clipft_seed{seed}/.

Usage:
  python train_cbm.py --backbone clipft --targets soft --dataset DermaMNIST --limit 64
  python train_cbm.py --backbone clipft --targets soft --dataset all --seed 132 213 312 --batch-size 64
"""
import argparse
import json
import time

import numpy as np
import open_clip
import torch
import torch.nn as nn

import annotate as A
from jevh.embed_clip import MODEL_NAME, PRETRAINED
from jevh.loss import GROUPS, group_concept_loss
from jevh.matrix import JEVH_METHODS
from train_cbm import (
    OUT, Images, concept_targets, get_data, make_loader, train_stage2,
)


def run_dir(name, mode, seed):
    """CLIP fine-tune run directory."""
    return OUT / f"{name}_{mode}_clipft_seed{seed}"


def load_clipft(k, device, lr):
    """CLIP image tower with last block trainable + linear concept head."""
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    visual = model.visual
    for p in visual.transformer.resblocks[-1].parameters():
        p.requires_grad = True
    if getattr(visual, "ln_post", None) is not None:
        for p in visual.ln_post.parameters():
            p.requires_grad = True
    if getattr(visual, "proj", None) is not None:
        visual.proj.requires_grad = True
    mean = torch.tensor(preprocess.transforms[-1].mean).view(1, 3, 1, 1).to(device)
    std = torch.tensor(preprocess.transforms[-1].std).view(1, 3, 1, 1).to(device)
    with torch.no_grad():
        dim = model.encode_image(torch.zeros(1, 3, 224, 224, device=device)).shape[-1]
    head = nn.Linear(dim, k).to(device)
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    return model, head, opt, mean, std


def prep_clip(x, mean, std, device, train, jitter):
    """Uint8 batch -> CLIP-normalized float batch; optional flip / brightness jitter."""
    x = x.to(device).float() / 255
    if x.shape[-1] != 224:
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    if train:
        flip = torch.rand(len(x), device=device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        if jitter:
            b = torch.empty(len(x), 1, 1, 1, device=device).uniform_(0.7, 1.3)
            c = torch.empty(len(x), 1, 1, 1, device=device).uniform_(0.5, 1.5)
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x * b - m * b) * c + m * b).clamp(0, 1)
    return (x - mean) / std


def forward(model, head, x, mean, std, device, train, jitter):
    """Concept logits from CLIP encode_image + linear head."""
    z = model.encode_image(prep_clip(x, mean, std, device, train, jitter))
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return head(z)


@torch.no_grad()
def concept_logits(model, head, loader, n, k_dim, mean, std, device):
    """Concept logits for every row of a split, in row order."""
    model.eval()
    head.eval()
    out = torch.zeros(n, k_dim)
    for x, k in loader:
        out[k] = forward(model, head, x, mean, std, device, False, False).cpu()
    return out


def train_stage1(model, head, opt, mean, std, name, train, val, train_loader, val_loader, mode, device, a):
    """Fit last CLIP block + concept head with group loss; early stop on val."""
    ytr, wtr, info = concept_targets(
        train, mode, name,
        budget_images=a.budget_images, expert_mass=a.expert_mass, min_expert=a.min_expert, seed=a._run_seed,
    )
    val_mode = "soft" if mode in JEVH_METHODS else mode
    yva, _, _ = concept_targets(val, val_mode, name)
    if info:
        print(f"jevh matrix: {info}", flush=True)
    k_dim = train["gt"].shape[1]
    groups = GROUPS.get(name, [])
    best_ckpt, best_stop, best_m, best_h, wait, log = 1e9, 1e9, None, None, 0, []
    for e in range(a.epochs):
        t0 = time.time()
        model.train()
        head.train()
        tl = []
        for x, k in train_loader:
            pred = forward(model, head, x, mean, std, device, True, name != "Shapes3d")
            yt = ytr[k].to(device)
            w = None if wtr is None else wtr[k].to(device)
            loss = group_concept_loss(pred, yt, weights=w, groups=groups)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        zva = concept_logits(model, head, val_loader, len(val["ids"]), k_dim, mean, std, device).to(device)
        vl = group_concept_loss(zva, yva.to(device), groups=groups).item()
        row = dict(epoch=e, train_loss=float(np.mean(tl)), val_loss=vl, seconds=round(time.time() - t0, 1))
        log.append(row)
        print(row, flush=True)
        if vl < best_ckpt:
            best_ckpt = vl
            best_m = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_h = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if vl < best_stop - a.min_delta:
            best_stop, wait = vl, 0
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(best_m)
    head.load_state_dict(best_h)
    return log, info


def run_one(name, mode, seed, a, device):
    """Train and save one CLIP-FT run."""
    d = run_dir(name, mode, seed)
    if (d / "test_preds.npz").exists() and not a.force:
        print(f"skip {d.name}, done", flush=True)
        return
    d.mkdir(parents=True, exist_ok=True)
    print(f"=== CLIP-FT {d.name} | device={device} | batch_size={a.batch_size} ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    a._run_seed = seed

    train, val, val_task, test = (get_data(name, s) for s in ("train", "val", "val_task", "test"))
    if a.limit:
        train = {k: (v[:a.limit] if isinstance(v, (list, np.ndarray)) else v) for k, v in train.items()}
    preload = name in ("Shapes3d", "DermaMNIST")
    train_ds = Images(train["ids"], train["source"], preload)
    val_ds = Images(val["ids"], val["source"], preload)
    same_val = val["ids"] == val_task["ids"]
    val_task_ds = val_ds if same_val else Images(val_task["ids"], val_task["source"], preload)
    test_ds = Images(test["ids"], test["source"], preload)
    bs = a.batch_size
    train_loader = make_loader(train_ds, True, bs, persist=True)
    train_eval_loader = make_loader(train_ds, False, bs)
    val_loader = make_loader(val_ds, False, bs, persist=True)
    val_task_loader = val_loader if same_val else make_loader(val_task_ds, False, bs)
    test_loader = make_loader(test_ds, False, bs)

    k_dim = train["gt"].shape[1]
    n_classes = int(max(train["y"].max(), test["y"].max())) + 1
    model, head, opt, mean, std = load_clipft(k_dim, device, a.lr)
    start = time.time()
    log, jevh_info = train_stage1(
        model, head, opt, mean, std, name, train, val, train_loader, val_loader, mode, device, a,
    )
    torch.save({"clip": model.state_dict(), "concept_head": head.state_dict()}, d / "backbone.pt")

    t_s2 = time.time()
    lg = {
        "train": concept_logits(model, head, train_eval_loader, len(train["ids"]), k_dim, mean, std, device),
        "val": concept_logits(model, head, val_task_loader, len(val_task["ids"]), k_dim, mean, std, device),
        "test": concept_logits(model, head, test_loader, len(test["ids"]), k_dim, mean, std, device),
    }
    task_head = train_stage2(
        lg["train"], torch.tensor(train["y"]), lg["val"], torch.tensor(val_task["y"]), n_classes, device,
    )
    torch.save(task_head.state_dict(), d / "head.pt")
    with torch.no_grad():
        task_logits = task_head(lg["test"].to(device)).cpu().numpy()
    np.savez(
        d / "test_preds.npz",
        concept_logits=lg["test"].numpy(), concept_gt=test["gt"],
        task_logits=task_logits, task_gt=test["y"],
        backbone=np.array("clip_vitl14_ft"),
    )
    secs = time.time() - start
    json.dump(
        dict(
            args={**{k: v for k, v in vars(a).items() if not k.startswith("_")},
                  "dataset": name, "targets": mode, "seed": seed, "backbone": "clipft"},
            jevh=jevh_info, seconds=secs, stage2_seconds=time.time() - t_s2, epochs=log,
        ),
        (d / "train_log.json").open("w"),
    )
    print(f"saved {d} in {secs:.1f}s", flush=True)


def run(a):
    """Run CLIP-FT for all requested dataset/target/seed jobs."""
    if a.batch_size >= 1024:
        a.batch_size = 64
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    datasets = ["DermaMNIST", "CUB", "CelebA", "Shapes3d"] if "all" in a.dataset else a.dataset
    for name in datasets:
        for mode in a.targets:
            for seed in a.seed:
                run_one(name, mode, seed, a, device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["all"], choices=list(A.SPLITS) + ["all"])
    ap.add_argument("--targets", nargs="+", default=["soft"], choices=["soft", "hard", "gt", *JEVH_METHODS])
    ap.add_argument("--seed", nargs="+", type=int, default=[132, 213, 312])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--min-delta", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--budget-images", type=int, default=340)
    ap.add_argument("--expert-mass", type=float, default=0.5)
    ap.add_argument("--min-expert", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())
