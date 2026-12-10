"""Train a sequential ResNet18 Jev-CBM (Debole et al. 2026, CBM@ baseline) on cached FullJev concept labels.

Stage 1 trains the image -> concept head on FullJev labels (train/val only, never the test split).
Stage 2 freezes it and fits a linear task head on the concept logits using true task labels.
Test concepts and task labels are ground truth and are only used to save predictions.

Usage (outputs go to results/cbm/{dataset}_{targets}_seed{seed}/):
  python train_cbm.py --dataset DermaMNIST --targets soft --seed 132
  --targets soft = Jev probabilities, hard = thresholded Jev labels, gt = ground-truth concepts (sanity check)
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

OUT = C.ROOT / "results" / "cbm"
# Mutually exclusive concept groups (start, end) used to harden Jev probabilities by argmax.
GROUPS = {"Shapes3d": [(0, 10), (10, 20), (20, 30), (30, 38), (38, 42)], "DermaMNIST": [(0, 7)]}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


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
        self.ids, self.source = ids, source
        self.arr = np.stack([source(i) for i in ids]) if preload else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        if self.arr is not None:
            return torch.from_numpy(self.arr[k]).permute(2, 0, 1), k
        img = Image.open(self.source(self.ids[k])).convert("RGB").resize((224, 224), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1), k


def make_loader(data, name, shuffle, batch_size):
    """DataLoader yielding (uint8 images, row index). Workers only for file-based datasets."""
    ds = Images(data["ids"], data["source"], preload=name in ("Shapes3d", "DermaMNIST"))
    workers = 0 if ds.arr is not None else 4
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers)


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
def concept_logits(model, data, name, device, batch_size):
    """Concept logits for every row of a split, in row order."""
    model.eval()
    out = torch.zeros(len(data["ids"]), data["gt"].shape[1])
    for x, k in make_loader(data, name, False, batch_size):
        out[k] = model(prep(x, device, False, False)).cpu()
    return out


def concept_targets(data, mode, name):
    """Float concept supervision for stage 1 from soft, hard or ground-truth labels."""
    if mode == "gt":
        return torch.tensor(data["gt"]).float()
    p = data["jev"]
    if mode == "soft":
        return torch.tensor(p).float()
    hard = p >= 0.5
    for a, b in GROUPS.get(name, []):  # exclusive groups: only the most likely value is present
        hard[:, a:b] = False
        hard[np.arange(len(p)), a + p[:, a:b].argmax(axis=1)] = True
    return torch.tensor(hard).float()


def train_stage1(model, name, train, val, mode, device, a):
    """Fit the concept head with BCE; keep the weights with the lowest validation loss."""
    ytr, yva = concept_targets(train, mode, name), concept_targets(val, mode, name)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    best, best_state, wait, log = 1e9, None, 0, []
    for e in range(a.epochs):
        model.train()
        tl = []
        for x, k in make_loader(train, name, True, a.batch_size):
            loss = F.binary_cross_entropy_with_logits(model(prep(x, device, True, name != "Shapes3d")), ytr[k].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        vl = F.binary_cross_entropy_with_logits(concept_logits(model, val, name, device, a.batch_size), yva).item()
        log.append(dict(epoch=e, train_loss=float(np.mean(tl)), val_loss=vl))
        print(log[-1], flush=True)
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(best_state)
    return log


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


def run(a):
    """Train both stages for one (dataset, targets, seed) and save test predictions."""
    d = OUT / f"{a.dataset}_{a.targets}_seed{a.seed}"
    if (d / "test_preds.npz").exists() and not a.force:
        print(f"skip {d.name}, done")
        return
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    name = a.dataset
    train, val, val_task, test = (get_data(name, s) for s in ("train", "val", "val_task", "test"))
    if a.limit:  # quick smoke test on a few rows
        train = {k: (v[:a.limit] if isinstance(v, (list, np.ndarray)) else v) for k, v in train.items()}
    model = build_model(name, train["gt"].shape[1]).to(device)
    start = time.time()
    log = train_stage1(model, name, train, val, a.targets, device, a)
    torch.save(model.state_dict(), d / "backbone.pt")
    # Stage 2: frozen concept logits -> task labels
    lg = {s: concept_logits(model, dd, name, device, a.batch_size)
          for s, dd in (("train", train), ("val", val_task), ("test", test))}
    n_classes = int(max(train["y"].max(), test["y"].max())) + 1
    head = train_stage2(lg["train"], torch.tensor(train["y"]), lg["val"], torch.tensor(val_task["y"]), n_classes, device)
    torch.save(head.state_dict(), d / "head.pt")
    with torch.no_grad():
        task_logits = head(lg["test"].to(device)).cpu().numpy()
    np.savez(d / "test_preds.npz", concept_logits=lg["test"].numpy(), concept_gt=test["gt"],
             task_logits=task_logits, task_gt=test["y"])
    json.dump(dict(args=vars(a), seconds=time.time() - start, epochs=log), (d / "train_log.json").open("w"))
    print(f"saved {d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(A.SPLITS))
    ap.add_argument("--targets", default="soft", choices=["soft", "hard", "gt"])
    ap.add_argument("--seed", type=int, default=132)
    ap.add_argument("--epochs", type=int, default=100, help="maximum stage 1 epochs")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--limit", type=int, help="train on only this many rows (smoke test)")
    ap.add_argument("--force", action="store_true", help="retrain even if results exist")
    run(ap.parse_args())
