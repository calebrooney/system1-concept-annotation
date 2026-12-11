"""Train sequential CBMs on cached FullJev concept labels.

--backbone clip: frozen CLIP embeddings + linear concept head (jevh/train_cbl.py)
  -> results/cbm/{dataset}_{mode}_clip_seed{seed}/
--backbone resnet: ResNet18 with group-structured concept loss (soft/hard/gt/jevh_*)
  -> results/cbm/{dataset}_{mode}_grp_seed{seed}/  (old non-_grp_ dirs left intact)
--backbone clipft: CLIP ViT-L/14 last-block fine-tune (jevh/train_clipft.py)
  -> results/cbm/{dataset}_{mode}_clipft_seed{seed}/

Usage:
  python -m jevh.embed_clip --dataset all --split all
  python train_cbm.py --dataset all --targets soft jevh_no_calib --backbone resnet --batch-size 256
  python train_cbm.py --dataset all --targets soft --backbone clipft --batch-size 64
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

import annotate as A
import contamination as C
from jevh.loss import group_concept_loss
from jevh.matrix import JEVH_METHODS, build_targets

OUT = C.ROOT / "results" / "cbm"
TARGET_CHOICES = ["soft", "hard", "gt", *JEVH_METHODS]
# Mutually exclusive concept groups (start, end) used to harden Jev probabilities by argmax.
GROUPS = {"Shapes3d": [(0, 10), (10, 20), (20, 30), (30, 38), (38, 42)], "DermaMNIST": [(0, 7)]}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def resnet_dir(name, mode, seed):
    """ResNet group-loss run directory (keeps legacy {mode}_seed dirs untouched)."""
    return OUT / f"{name}_{mode}_grp_seed{seed}"


def load_jev(name, split, columns, ids):
    """Cached FullJev probabilities as an (n, k) float array aligned to the given ids and concept columns."""
    rows = [json.loads(line) for line in A.out_path(name, split).open()]
    df = pd.DataFrame([r["answers"] for r in rows], index=[r["image_id"] for r in rows]).astype(float)
    return df.loc[[str(i) for i in ids], columns].values


def get_data(name, split):
    """Return dict(ids, source, gt, y, jev) for split in train, val, val_task, test.

    val is the annotated validation set (stage 1); val_task is the larger set used for stage 2 early stopping.
    gt: bool concept array, y: int task labels, jev: FullJev probabilities (None for val_task and test).
    """
    etl = C.load_etl(name)
    base = "val" if split == "val_task" else split
    if name == "CUB":
        imgs = etl.load_images().set_index("image_id")
        labels, names = etl.load_concepts()
        if split == "test":
            ids = list(imgs.index[imgs.split == "test"])
        else:  # 80/20 class-stratified split of the 5,994 annotated train images, fixed seed
            tr = imgs[imgs.split == "train"]
            val_ids = tr.groupby("class_id", group_keys=False).sample(frac=0.2, random_state=42).index
            ids = list(val_ids) if base == "val" else list(tr.index.difference(val_ids))
        gt = labels.loc[ids].astype(bool)
        gt.columns = [names[c] for c in gt.columns]
        y = imgs.loc[ids, "class_id"].values - 1
        source = lambda i: etl.DATA / "images" / imgs.loc[i, "path"]
        jev_split = "train"
    elif name == "CelebA":
        df = etl.concepts_df()
        if split == "test":
            rows = df[df.partition == "test"]
        elif split == "val_task":
            rows = df[df.partition == "valid"].sort_index().iloc[:5000]
        else:
            ids0 = A.get_split(name, split)["ids"]
            rows = df.loc[ids0]
        ids, y = list(rows.index), rows["Male"].values.astype(int)
        gt = rows.drop(columns=["partition", "Male"]).astype(bool)
        source = lambda i: etl.HERE / "img_align_celeba" / i
        jev_split = split
    elif name == "Shapes3d":
        idx = etl.load_splits()[{"train": "train", "val": "val", "val_task": "val", "test": "test"}[split]]
        if split == "train":
            idx = idx[:A.N_TRAIN["Shapes3d"]]
        elif split == "val":
            idx = idx[:A.N_VAL]
        ids, gt, y = list(idx), etl.concepts_df(idx), etl.task_labels(idx).values
        source = etl.load_image
        jev_split = split
    else:  # DermaMNIST
        s = "val" if split == "val_task" else split
        gt, y = etl.concepts_df(s), etl.task_labels(s).values
        ids = list(gt.index)
        source = lambda i: etl.load_image(s, i)
        jev_split = split
    jev = load_jev(name, jev_split, list(gt.columns), ids) if split in ("train", "val") else None
    return dict(ids=ids, source=source, gt=gt.values.astype(bool), y=np.asarray(y).astype(int), jev=jev)


class Images(torch.utils.data.Dataset):
    """Uint8 CHW images. Array sources are preloaded; file sources are decoded and resized to 224 in workers."""

    def __init__(self, ids, source, preload):
        # Resolve arrays or file paths up front so worker processes do not pickle source lambdas.
        self.arr = np.stack([source(i) for i in ids]) if preload else None
        self.paths = None if preload else [str(source(i)) for i in ids]

    def __len__(self):
        return len(self.arr) if self.arr is not None else len(self.paths)

    def __getitem__(self, k):
        if self.arr is not None:
            return torch.from_numpy(self.arr[k]).permute(2, 0, 1), k
        img = Image.open(self.paths[k]).convert("RGB").resize((224, 224), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1), k


def make_loader(ds, shuffle, batch_size, persist=False):
    """DataLoader yielding (uint8 images, row index). Keeps workers alive across epochs when requested."""
    workers = 0 if ds.arr is not None else 4
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, persistent_workers=persist and workers > 0
    )


def prep(x, device, train, jitter):
    """Uint8 batch -> normalized 224x224 float batch, with flip and brightness/contrast jitter when training."""
    x = x.to(device).float() / 255
    if x.shape[-1] != 224:
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    if train:
        flip = torch.rand(len(x), device=device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        if jitter:
            b = torch.empty(len(x), 1, 1, 1, device=device).uniform_(0.7, 1.3)
            c = torch.empty(len(x), 1, 1, 1, device=device).uniform_(0.5, 1.5)
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x * b - m * b) * c + m * b).clamp(0, 1)
    return (x - MEAN.to(device)) / STD.to(device)


def build_model(name, k):
    """ResNet18 concept extractor. Only layer4 (the last 5 conv layers) and the head are trainable."""
    if name == "CUB":  # ResNet18 fine-tuned on CUB (200 logits) plus a linear concept projection
        from pytorchcv.model_provider import get_model
        net = get_model("resnet18_cub", pretrained=True)
        trainable = net.features.stage4
        model = nn.Sequential(net, nn.Linear(200, k))
    else:
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        net.fc = nn.Sequential(nn.Dropout(0.01), nn.Linear(512, 1000), nn.ReLU(), nn.Linear(1000, k))
        trainable = net.layer4
        model = net
    for p in model.parameters():
        p.requires_grad = False
    for p in list(trainable.parameters()) + list((model[1] if name == "CUB" else net.fc).parameters()):
        p.requires_grad = True
    return model


@torch.no_grad()
def concept_logits(model, loader, n, k_dim, device):
    """Concept logits for every row of a split, in row order."""
    model.eval()
    out = torch.zeros(n, k_dim)
    for x, k in loader:
        out[k] = model(prep(x, device, False, False)).cpu()
    return out


def concept_targets(data, mode, name, budget_images=340, expert_mass=0.5, min_expert=20, seed=0):
    """Float concept supervision (and optional per-cell weights + info) for stage 1."""
    if mode in JEVH_METHODS:
        t, w, info = build_targets(
            data["jev"], data["gt"], mode,
            budget_images=budget_images, expert_mass=expert_mass, min_expert=min_expert, seed=seed,
        )
        return torch.tensor(t), torch.tensor(w), info
    if mode == "gt":
        return torch.tensor(data["gt"]).float(), None, {}
    p = data["jev"]
    if mode == "soft":
        return torch.tensor(p).float(), None, {}
    hard = p >= 0.5
    for a, b in GROUPS.get(name, []):  # exclusive groups: only the most likely value is present
        hard[:, a:b] = False
        hard[np.arange(len(p)), a + p[:, a:b].argmax(axis=1)] = True
    return torch.tensor(hard).float(), None, {}


def train_stage1(model, name, train, val, train_loader, val_loader, mode, device, a):
    """Fit concepts with group softmax CE + BCE; stop after patience without min_delta gain."""
    # Val always uses plain soft/hard/gt (no expert edits on val). Train may use JevH weights.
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
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    best_ckpt, best_stop, best_state, wait, log = 1e9, 1e9, None, 0, []
    for e in range(a.epochs):
        t0 = time.time()
        model.train()
        tl = []
        for x, k in train_loader:
            pred = model(prep(x, device, True, name != "Shapes3d"))
            yt = ytr[k].to(device)
            w = None if wtr is None else wtr[k].to(device)
            loss = group_concept_loss(pred, yt, weights=w, groups=groups)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        zva = concept_logits(model, val_loader, len(val["ids"]), k_dim, device).to(device)
        vl = group_concept_loss(zva, yva.to(device), groups=groups).item()
        log.append(dict(epoch=e, train_loss=float(np.mean(tl)), val_loss=vl, seconds=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
        if vl < best_ckpt:
            best_ckpt = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if vl < best_stop - a.min_delta:
            best_stop, wait = vl, 0
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(best_state)
    return log, info


def train_stage2(xtr, ytr, xva, yva, n_classes, device):
    """Linear task head on concept logits: CE plus elastic net (glm_saga settings), early stopping on val loss."""
    head = nn.Linear(xtr.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    xtr, ytr, xva, yva = xtr.to(device), ytr.to(device), xva.to(device), yva.to(device)
    best, best_state, wait = 1e9, None, 0
    for e in range(2000):
        for k in torch.randperm(len(xtr), device=device).split(1024):
            w = head.weight
            reg = 0.0007 * (0.99 * w.abs().sum(1).mean() + 0.01 / 2 * (w ** 2).sum(1).mean())
            loss = F.cross_entropy(head(xtr[k]), ytr[k]) + reg
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            vl = F.cross_entropy(head(xva), yva).item()
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                break
    head.load_state_dict(best_state)
    return head


def run_dataset(name, a, device):
    """Load one dataset and its DataLoaders once, then run all pending (targets, seed) pairs."""
    pairs = [(m, s) for m in a.targets for s in a.seed]
    pending = [(m, s) for m, s in pairs if a.force or not (resnet_dir(name, m, s) / "test_preds.npz").exists()]
    for m, s in pairs:
        if (m, s) not in pending:
            print(f"skip {resnet_dir(name, m, s).name}, done", flush=True)
    if not pending:
        return
    t_load = time.time()
    train, val, val_task, test = (get_data(name, s) for s in ("train", "val", "val_task", "test"))
    if a.limit:  # quick smoke test on a few rows
        train = {k: (v[:a.limit] if isinstance(v, (list, np.ndarray)) else v) for k, v in train.items()}
    preload = name in ("Shapes3d", "DermaMNIST")
    train_ds = Images(train["ids"], train["source"], preload)
    val_ds = Images(val["ids"], val["source"], preload)
    # Reuse val_ds when val and val_task cover the exact same rows (DermaMNIST, CUB).
    same_val = val["ids"] == val_task["ids"]
    val_task_ds = val_ds if same_val else Images(val_task["ids"], val_task["source"], preload)
    test_ds = Images(test["ids"], test["source"], preload)
    train_loader = make_loader(train_ds, True, a.batch_size, persist=True)
    train_eval_loader = make_loader(train_ds, False, a.batch_size)
    val_loader = make_loader(val_ds, False, a.batch_size, persist=True)
    val_task_loader = val_loader if same_val else make_loader(val_task_ds, False, a.batch_size)
    test_loader = make_loader(test_ds, False, a.batch_size)
    print(f"loaded {name} ({len(train['ids'])} train, {len(val['ids'])} val, {len(test['ids'])} test) "
          f"in {time.time() - t_load:.1f}s", flush=True)

    k_dim = train["gt"].shape[1]
    n_classes = int(max(train["y"].max(), test["y"].max())) + 1
    for mode, seed in pending:
        d = resnet_dir(name, mode, seed)
        d.mkdir(parents=True, exist_ok=True)
        print(f"=== {d.name} | device={device} | batch_size={a.batch_size} ===", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        a._run_seed = seed  # JevH cell selection seed matches the run seed
        model = build_model(name, k_dim).to(device)
        start = time.time()
        log, jevh_info = train_stage1(model, name, train, val, train_loader, val_loader, mode, device, a)
        torch.save(model.state_dict(), d / "backbone.pt")
        # Stage 2: frozen concept logits -> task labels
        t_s2 = time.time()
        lg = {
            "train": concept_logits(model, train_eval_loader, len(train["ids"]), k_dim, device),
            "val": concept_logits(model, val_task_loader, len(val_task["ids"]), k_dim, device),
            "test": concept_logits(model, test_loader, len(test["ids"]), k_dim, device),
        }
        head = train_stage2(lg["train"], torch.tensor(train["y"]), lg["val"], torch.tensor(val_task["y"]), n_classes, device)
        torch.save(head.state_dict(), d / "head.pt")
        with torch.no_grad():
            task_logits = head(lg["test"].to(device)).cpu().numpy()
        np.savez(
            d / "test_preds.npz",
            concept_logits=lg["test"].numpy(), concept_gt=test["gt"],
            task_logits=task_logits, task_gt=test["y"],
            backbone=np.array("resnet18_grp"),
        )
        run_args = {**{k: v for k, v in vars(a).items() if not k.startswith("_")},
                    "dataset": name, "targets": mode, "seed": seed}
        secs, s2_secs = time.time() - start, time.time() - t_s2
        json.dump(dict(args=run_args, jevh=jevh_info, seconds=secs, stage2_seconds=s2_secs, epochs=log),
                  (d / "train_log.json").open("w"))
        print(f"saved {d} in {secs:.1f}s (stage2 {s2_secs:.1f}s)", flush=True)


def run(a):
    """Run all requested datasets, target modes, and seeds sequentially."""
    backbone = getattr(a, "backbone", "resnet")
    if a.lr is None:
        a.lr = {"clip": 1e-3, "clipft": 1e-5, "resnet": 1e-4}[backbone]
    if backbone == "clip":
        from jevh.train_cbl import run as run_clip
        run_clip(argparse.Namespace(**vars(a)))
        return
    if backbone == "clipft":
        from jevh.train_clipft import run as run_clipft
        run_clipft(a)
        return
    # ResNet path: soft/hard/gt/jevh_* with group loss -> *_grp_seed* dirs.
    if a.batch_size >= 1024:  # CLIP default is large; ResNet image batches need to be smaller
        a.batch_size = 256
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    datasets = ["DermaMNIST", "CUB", "CelebA", "Shapes3d"] if "all" in a.dataset else a.dataset
    for name in datasets:
        run_dataset(name, a, device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["all"], choices=list(A.SPLITS) + ["all"],
                    help="dataset(s) to run, or 'all' for the full sweep")
    ap.add_argument("--targets", nargs="+", default=["soft", "jevh_no_calib"], choices=TARGET_CHOICES)
    ap.add_argument("--backbone", choices=["clip", "resnet", "clipft"], default="resnet",
                    help="resnet = group-loss ResNet; clip = frozen CLIP; clipft = CLIP last-block FT")
    ap.add_argument("--seed", nargs="+", type=int, default=[132, 213, 312])
    ap.add_argument("--epochs", type=int, default=100, help="maximum stage 1 epochs")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--min-delta", type=float, default=5e-4, help="minimum val_loss drop to reset early stopping")
    ap.add_argument("--batch-size", type=int, default=256, help="256 for ResNet/clipft; 4096 for frozen CLIP")
    ap.add_argument("--budget-images", type=int, default=340, help="JevH expert budget in image-equivalents (cells = budget * k)")
    ap.add_argument("--expert-mass", type=float, default=0.5, help="fraction of concept loss mass on expert cells")
    ap.add_argument("--min-expert", type=int, default=20, help="min expert cells per concept to fit Platt")
    ap.add_argument("--lr", type=float, default=None,
                    help="default: 1e-4 resnet, 1e-5 clipft, 1e-3 frozen clip")
    ap.add_argument("--limit", type=int, help="train on only this many rows (smoke test)")
    ap.add_argument("--force", action="store_true", help="retrain even if results exist")
    run(ap.parse_args())
