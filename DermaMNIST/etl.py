"""DermaMNIST (224x224) loader: 7 one-hot lesion concepts, binary malignancy task, official splits.

Downloads dermamnist_224.npz from Zenodo (MedMNIST v2) on first use.
Matches VH-CBM (Debole et al. 2026, arXiv:2605.16405) splits (7,007 train / 1,003 val / 2,005 test).
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
NPZ_PATH = HERE / "dermamnist_224.npz"
URL = "https://zenodo.org/records/10519652/files/dermamnist_224.npz?download=1"

# MedMNIST v2 class names in exact index order (0..6).
CONCEPTS = [
    "actinic keratoses and intraepithelial carcinoma",
    "basal cell carcinoma",
    "benign keratosis-like lesions",
    "dermatofibroma",
    "melanoma",
    "melanocytic nevi",
    "vascular lesions",
]
# Binary task label ids matching debryu/vhcbm (CQA/datasets/dataset_classes.py).
TASK_POS_IDS = (0, 1, 5)

_data = None    # lazily loaded NPZ archive
_images = {}    # cached image arrays per split so each NPZ entry decompresses once


def _npz():
    """Return the loaded NPZ archive, downloading it first if missing."""
    global _data
    if _data is None:
        if not NPZ_PATH.exists():
            print(f"Downloading {NPZ_PATH.name} from Zenodo...")
            urllib.request.urlretrieve(URL, NPZ_PATH)
        _data = np.load(NPZ_PATH)
    return _data


def load_labels(split):
    """Return 1D integer class ids (0..6) for one split ('train', 'val', or 'test')."""
    return _npz()[f"{split}_labels"].reshape(-1).astype(int)


def concepts_df(split):
    """Return a bool DataFrame (rows = split index, columns = 7 one-hot lesion types)."""
    y = load_labels(split)
    cols = {name: y == k for k, name in enumerate(CONCEPTS)}
    return pd.DataFrame(cols, index=np.arange(len(y)))


def task_labels(split):
    """Return the binary task label (1 for class_id in {0, 1, 5}, else 0), matching debryu/vhcbm."""
    y = load_labels(split)
    return pd.Series(np.isin(y, TASK_POS_IDS).astype(int), index=np.arange(len(y)), name="malignant")


def load_image(split, i):
    """Return one 224x224x3 uint8 RGB image from the given split by row index."""
    if split not in _images:
        _images[split] = _npz()[f"{split}_images"]
    return _images[split][int(i)]


if __name__ == "__main__":
    for sp in ("train", "val", "test"):
        y = load_labels(sp)
        counts = dict(zip(*np.unique(y, return_counts=True)))
        print(f"{sp}: n={len(y)}, pos_rate={task_labels(sp).mean():.3f}, counts={counts}")
