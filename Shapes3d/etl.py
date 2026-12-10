"""Shapes3d loader: 42 binary concepts, task label, and fixed train/val/test splits.

Set SHAPES3D_H5 to the path of 3dshapes.h5 (default: Shapes3d/3dshapes.h5).
Images are read from the HDF5 file one row at a time, so RAM use stays small.
"""
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
H5_PATH = Path(os.environ.get("SHAPES3D_H5", HERE / "3dshapes.h5"))
SPLIT_PATH = HERE / "splits.npz"
SEED = 42
N_TRAIN, N_VAL, N_TEST = 48_000, 5_000, 30_000  # Debole et al. (2026)

# Concept vocabulary in the order of Debole et al. (2026), appendix A.7.2.
COLORS = ["red", "orange", "yellow", "green", "lime", "azure", "blue", "navy blue", "purple", "pink"]
SIZES = ["miniscule", "very small", "small", "medium size", "slightly big", "big", "very big", "enormous"]
SHAPES = ["cube", "cylinder", "sphere", "pill"]
CONCEPTS = (
    [f"{c} floor" for c in COLORS]
    + [f"{c} wall" for c in COLORS]
    + [f"{c} object" for c in COLORS]
    + [f"{s} object" for s in SIZES]
    + [f"{s} shaped object" for s in SHAPES]
)
COLOR_CONCEPTS = CONCEPTS[:30]
SHAPE_SIZE_CONCEPTS = CONCEPTS[30:]

_file = None  # lazily opened HDF5 handle
_block = (None, None)  # (chunk_id, array) cache for the active HDF5 image chunk


def _h5():
    """Return the open HDF5 file (opened once on first use)."""
    global _file
    if _file is None:
        _file = h5py.File(H5_PATH, "r")
    return _file


def load_factors():
    """Return the (480000, 6) factor table as class indices.

    Columns: floor_hue, wall_hue, object_hue, scale, shape, orientation.
    """
    raw = _h5()["labels"][:]
    out = np.zeros(raw.shape, dtype=int)
    out[:, :3] = np.rint(raw[:, :3] * 10)                     # hues 0.0 .. 0.9 -> 0 .. 9
    out[:, 3] = np.rint((raw[:, 3] - 0.75) / (0.5 / 7))       # scale 0.75 .. 1.25 -> 0 .. 7
    out[:, 4] = np.rint(raw[:, 4])                            # shape 0 .. 3
    out[:, 5] = np.rint(raw[:, 5])                            # orientation (unused)
    return out


def load_splits():
    """Return {'train','val','test'} index arrays; create and save them on first call."""
    if not SPLIT_PATH.exists():
        n = len(_h5()["labels"])
        perm = np.random.default_rng(SEED).permutation(n)
        np.savez(
            SPLIT_PATH,
            train=np.sort(perm[:N_TRAIN]),
            val=np.sort(perm[N_TRAIN:N_TRAIN + N_VAL]),
            test=np.sort(perm[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST]),
        )
    s = np.load(SPLIT_PATH)
    return {k: s[k] for k in ("train", "val", "test")}


def concepts_df(idx):
    """Return a bool DataFrame (rows = image index, columns = 42 concepts) for the given rows."""
    f = load_factors()[np.asarray(idx)]
    cols = {}
    for j, part in enumerate(["floor", "wall", "object"]):
        for k, c in enumerate(COLORS):
            cols[f"{c} {part}"] = f[:, j] == k
    for k, s in enumerate(SIZES):
        cols[f"{s} object"] = f[:, 3] == k
    for k, s in enumerate(SHAPES):
        cols[f"{s} shaped object"] = f[:, 4] == k
    return pd.DataFrame(cols, index=np.asarray(idx))[CONCEPTS]


def task_labels(idx):
    """Return the binary task label: 1 if the object is a red pill."""
    f = load_factors()[np.asarray(idx)]
    return pd.Series((f[:, 2] == 0) & (f[:, 4] == 3), index=np.asarray(idx), name="red_pill").astype(int)


def load_image(i):
    """Return one 64x64x3 uint8 image by row index, caching the active HDF5 chunk."""
    global _block
    ds = _h5()["images"]
    step = ds.chunks[0] if ds.chunks else 15_000  # 3dshapes.h5 packs 15,000 images per gzip chunk
    i = int(i)
    chunk_id = i // step
    if _block[0] != chunk_id:
        start = chunk_id * step
        _block = (chunk_id, ds[start:start + step])  # decompress the full chunk once instead of per row
    return _block[1][i - chunk_id * step].copy()  # copy 12 KB image so callers do not pin the 184 MB chunk


if __name__ == "__main__":
    sp = load_splits()
    print({k: len(v) for k, v in sp.items()})
    print(concepts_df(sp["train"][:5]).sum(axis=1).tolist())  # should be 5 concepts per image
    print(task_labels(sp["train"]).mean())
