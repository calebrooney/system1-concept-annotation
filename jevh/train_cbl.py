"""Train CLIP CBMs: frozen CLIP embeddings -> linear concept head (group softmax) -> task head.

Handles FullJev-CLIP (soft/hard/gt) and JevH-CLIP (jevh_*). Requires embeddings from
`python -m jevh.embed_clip`. Outputs go to results/cbm/{dataset}_{mode}_clip_seed{seed}/
so ResNet soft/hard runs are left untouched.

Usage:
  python -m jevh.train_cbl --dataset all --targets soft jevh_unc --seed 132 213 312
  python -m jevh.train_cbl --dataset DermaMNIST --targets soft jevh_unc jevh_random
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

import annotate as A
from jevh.embed_clip import load_embeddings
from jevh.loss import GROUPS, group_concept_loss
from jevh.matrix import JEVH_METHODS
from train_cbm import OUT, concept_targets, get_data, train_stage2

CLIP_TARGETS = ["soft", "hard", "gt", *JEVH_METHODS]


def run_dir(name, mode, seed):
    """CLIP run directory (keeps ResNet {mode}_seed dirs intact)."""
    return OUT / f"{name}_{mode}_clip_seed{seed}"


def align_embeddings(emb, emb_ids, data_ids):
    """Reorder cached embeddings to match get_data id order."""
    index = {str(i): k for k, i in enumerate(emb_ids)}
    try:
        rows = [index[str(i)] for i in data_ids]
    except KeyError as e:
        raise KeyError(f"embedding cache missing id {e}; re-run jevh.embed_clip") from e
    return emb[rows]


def train_concept_head(ztr, ytr, wtr, zva, yva, name, device, a):
    """Fit linear concept head on frozen CLIP features; stop on patience + min_delta."""
    k = ytr.shape[1]
    head = nn.Linear(ztr.shape[1], k).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    groups = GROUPS.get(name, [])
    ztr, ytr = ztr.to(device), ytr.to(device)
    zva, yva = zva.to(device), yva.to(device)
    wtr = None if wtr is None else wtr.to(device)
    # best_ckpt tracks the weights to restore; best_stop drives early stopping with min_delta.
    best_ckpt, best_stop, best_state, wait, log = 1e9, 1e9, None, 0, []
    n = len(ztr)
    e = 0
    while True:
        t0 = time.time()
        head.train()
        perm = torch.randperm(n, device=device)
        tl = []
        for idx in perm.split(a.batch_size):
            logits = head(ztr[idx])
            w = None if wtr is None else wtr[idx]
            loss = group_concept_loss(logits, ytr[idx], weights=w, groups=groups)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        head.eval()
        with torch.no_grad():
            vl = group_concept_loss(head(zva), yva, groups=groups).item()
        row = dict(epoch=e, train_loss=float(np.mean(tl)), val_loss=vl, seconds=round(time.time() - t0, 2))
        log.append(row)
        print(row, flush=True)
        if vl < best_ckpt:
            best_ckpt = vl
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if vl < best_stop - a.min_delta:
            best_stop, wait = vl, 0
        else:
            wait += 1
            if wait >= a.patience:
                break
        e += 1
    head.load_state_dict(best_state)
    return head, log


@torch.no_grad()
def predict_logits(head, z, device, batch_size=4096):
    """Concept logits for all rows of a cached embedding tensor."""
    head.eval()
    z = z.to(device)
    outs = []
    for idx in torch.arange(len(z), device=device).split(batch_size):
        outs.append(head(z[idx]).cpu())
    return torch.cat(outs, 0)


def run_one(name, mode, seed, a, device):
    """Train and save one CLIP run under results/cbm/{dataset}_{mode}_clip_seed{seed}/."""
    d = run_dir(name, mode, seed)
    if (d / "test_preds.npz").exists() and not a.force:
        print(f"skip {d.name}, done", flush=True)
        return
    d.mkdir(parents=True, exist_ok=True)
    print(f"=== CLIP {d.name} | device={device} ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    train, val, val_task, test = (get_data(name, s) for s in ("train", "val", "val_task", "test"))
    if a.limit:
        train = {k: (v[:a.limit] if isinstance(v, (list, np.ndarray)) else v) for k, v in train.items()}

    caches = {}
    for sp, data in ("train", train), ("val", val), ("val_task", val_task), ("test", test):
        emb, ids = load_embeddings(name, sp)
        caches[sp] = align_embeddings(emb, ids, data["ids"])

    ytr, wtr, info = concept_targets(
        train, mode, name,
        budget_images=a.budget_images, expert_mass=a.expert_mass, min_expert=a.min_expert, seed=seed,
    )
    # Val: same soft/hard/gt mode; JevH keeps soft val (no expert edits on val).
    val_mode = "soft" if mode in JEVH_METHODS else mode
    yva, _, _ = concept_targets(val, val_mode, name)
    if info:
        print(f"jevh matrix: {info}", flush=True)

    start = time.time()
    concept_head, log = train_concept_head(
        caches["train"], ytr, wtr, caches["val"], yva, name, device, a,
    )
    torch.save(concept_head.state_dict(), d / "concept_head.pt")

    t_s2 = time.time()
    lg = {sp: predict_logits(concept_head, caches[sp], device) for sp in ("train", "val_task", "test")}
    n_classes = int(max(train["y"].max(), test["y"].max())) + 1
    task_head = train_stage2(
        lg["train"], torch.tensor(train["y"]),
        lg["val_task"], torch.tensor(val_task["y"]),
        n_classes, device,
    )
    torch.save(task_head.state_dict(), d / "head.pt")
    with torch.no_grad():
        task_logits = task_head(lg["test"].to(device)).cpu().numpy()
    np.savez(
        d / "test_preds.npz",
        concept_logits=lg["test"].numpy(),
        concept_gt=test["gt"],
        task_logits=task_logits,
        task_gt=test["y"],
        backbone=np.array("clip_vitl14"),
    )
    secs = time.time() - start
    json.dump(
        dict(
            args={**{k: v for k, v in vars(a).items() if not k.startswith("_")},
                  "dataset": name, "targets": mode, "seed": seed, "backbone": "clip_vitl14"},
            jevh=info,
            seconds=secs,
            stage2_seconds=time.time() - t_s2,
            epochs=log,
        ),
        (d / "train_log.json").open("w"),
    )
    print(f"saved {d} in {secs:.1f}s", flush=True)


def run(a):
    """Run all requested CLIP dataset/target/seed jobs."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    datasets = list(A.SPLITS) if "all" in a.dataset else a.dataset
    for name in datasets:
        for mode in a.targets:
            for seed in a.seed:
                run_one(name, mode, seed, a, device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["all"], choices=list(A.SPLITS) + ["all"])
    ap.add_argument("--targets", nargs="+", default=["soft", "jevh_unc"], choices=CLIP_TARGETS)
    ap.add_argument("--seed", nargs="+", type=int, default=[132, 213, 312])
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--min-delta", type=float, default=5e-4,
                    help="minimum val_loss drop to reset early stopping")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--budget-images", type=int, default=340)
    ap.add_argument("--expert-mass", type=float, default=0.5)
    ap.add_argument("--min-expert", type=int, default=20)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())
