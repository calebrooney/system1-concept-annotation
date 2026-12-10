"""Evaluate trained Jev-CBM runs and recreate Debole et al. (2026) Table 2 (mean +/- std over seeds).

Reads results/cbm/{dataset}_{targets}_seed{seed}/test_preds.npz (made by train_cbm.py) and writes:
  results/cbm/{run}/metrics.json   cached metrics per run (DIS is slow)
  results/cbm/table2_jevcbm.csv    published rows plus Jev-CBM (soft) and Jev-CBM (hard)
  figures/table2_jevcbm.{png,pdf}  summary figure

Usage: python eval_cbm.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

import contamination as C
from train_cbm import OUT

FIG_DIR = C.ROOT / "figures"
METRICS = ["F1(Y)", "F1(C)", "ROC_auc(C)", "DIS", "ECCE(C)"]
# Published Table 2 (Debole et al. 2026), each cell is (mean, std).
PUBLISHED = {
    "Shapes3d": {
        "CBM @100%": [(.99, .01), (.99, .01), (.99, .01), (.99, .01), (.38, .07)],
        "CBM @0.71%": [(.94, .01), (.77, .01), (.92, .01), (.63, .01), (.39, .07)],
        "LaBo": [(.76, .01), (.56, .01), (.72, .01), (.28, .01), (.89, .02)],
        "LF-CBM": [(.96, .01), (.57, .01), (.72, .01), (.28, .01), (.39, .29)],
        "VLG-CBM": [(.49, .06), (.54, .01), (.68, .01), (.24, .01), (.31, .25)],
        "VH-CBM CLIP": [(.99, .01), (.91, .01), (.95, .01), (.81, .01), (.03, .01)],
        "VH-CBM DINO": [(.98, .01), (.89, .01), (.96, .01), (.79, .03), (.03, .01)]},
    "CelebA": {
        "CBM @100%": [(.96, .01), (.77, .01), (.93, .01), (.75, .01), (.32, .15)],
        "CBM @1.4%": [(.90, .01), (.60, .01), (.81, .01), (.37, .02), (.31, .14)],
        "LaBo": [(.98, .01), (.55, .01), (.66, .01), (.28, .01), (.77, .20)],
        "LF-CBM": [(.99, .01), (.58, .01), (.68, .01), (.29, .01), (.40, .24)],
        "VLG-CBM": [(.98, .01), (.54, .01), (.62, .01), (.22, .01), (.42, .27)],
        "VH-CBM CLIP": [(.98, .01), (.69, .01), (.82, .01), (.40, .01), (.04, .03)],
        "VH-CBM DINO": [(.97, .01), (.65, .01), (.83, .01), (.43, .01), (.04, .03)]},
    "DermaMNIST": {
        "CBM @100%": [(.68, .03), (.65, .01), (.91, .00), (.28, .03), (.41, .11)],
        "CBM @4.8%": [(.65, .05), (.56, .02), (.80, .02), (.15, .03), (.40, .13)],
        "LaBo": [(.57, .01), (.42, .01), (.57, .01), (.04, .01), (.86, .22)],
        "LF-CBM": [(.51, .03), (.42, .01), (.56, .01), (.05, .01), (.14, .22)],
        "VLG-CBM": [(.43, .01), (.42, .01), (.50, .01), (.02, .01), (.27, .35)],
        "VH-CBM CLIP": [(.67, .01), (.67, .03), (.88, .02), (.28, .04), (.02, .01)],
        "VH-CBM DINO": [(.69, .01), (.66, .01), (.92, .01), (.33, .01), (.02, .01)]},
    "CUB": {
        "CBM @100%": [(.69, .01), (.86, .01), (.97, .01), (.75, .01), (.32, .13)],
        "CBM @7.0%": [(.63, .01), (.70, .01), (.84, .01), (.37, .01), (.32, .12)],
        "LaBo": [(.27, .01), (.56, .01), (.66, .01), (.19, .01), (.80, .13)],
        "LF-CBM": [(.67, .01), (.48, .01), (.45, .01), (.19, .01), (.21, .09)],
        "VLG-CBM": [(.60, .01), (.79, .01), (.91, .01), (.61, .01), (.23, .13)],
        "VH-CBM CLIP": [(.80, .01), (.82, .01), (.92, .01), (.56, .01), (.02, .01)],
        "VH-CBM DINO": [(.88, .01), (.89, .01), (.94, .01), (.71, .01), (.02, .01)]},
}


def kuiper(p, t):
    """ECCE-R for one concept: range of the cumulative (outcome - score) curve over probabilities sorted ascending."""
    rng = np.random.default_rng(0)
    p = np.clip(p, 0, 1).astype(np.float64)
    p = np.where(p <= 0, rng.uniform(1e-10, 1e-5, len(p)), p)
    p = np.where(p >= 1, 1 - rng.uniform(1e-10, 1e-5, len(p)), p)
    o = np.argsort(p, kind="stable")
    cum = np.concatenate([[0], np.cumsum(t[o] - p[o]) / len(p)])
    return cum.max() - cum.min()


def dci_disentanglement(z, gt):
    """DCI disentanglement (Eastwood and Williams 2018): gradient boosting importances, 70/30 split."""
    n = len(z)
    tr = np.random.default_rng(0).permutation(n)[: int(0.7 * n)]
    keep = [j for j in range(gt.shape[1]) if len(np.unique(gt[tr, j])) > 1]  # skip concepts absent from train
    imp = np.zeros((z.shape[1], len(keep)))
    for c, j in enumerate(keep):
        imp[:, c] = np.abs(GradientBoostingClassifier().fit(z[tr], gt[tr, j]).feature_importances_)
    per_code = 1 - scipy.stats.entropy(imp.T + 1e-11, base=imp.shape[1])
    return float((per_code * imp.sum(1) / imp.sum()).sum())


def run_metrics(d):
    """Table 2 metrics for one run directory (cached in metrics.json)."""
    cache = d / "metrics.json"
    if cache.exists():
        return json.load(cache.open())
    r = np.load(d / "test_preds.npz")
    z, gt = r["concept_logits"], r["concept_gt"].astype(int)
    prob = 1 / (1 + np.exp(-z))
    k = z.shape[1]
    m = {
        "F1(Y)": f1_score(r["task_gt"], r["task_logits"].argmax(1), average="macro"),
        "F1(C)": np.mean([f1_score(gt[:, j], prob[:, j] >= 0.5, average="macro") for j in range(k)]),
        "ROC_auc(C)": np.mean([roc_auc_score(gt[:, j], z[:, j]) for j in range(k) if len(np.unique(gt[:, j])) > 1]),
        "DIS": dci_disentanglement(z, gt),
        "ECCE(C)": np.mean([kuiper(prob[:, j], gt[:, j]) for j in range(k)]),
    }
    m = {a: float(b) for a, b in m.items()}
    json.dump(m, cache.open("w"))
    return m


def plot(table):
    """One panel per dataset and metric: bars of mean with std error bars for every method."""
    datasets = list(PUBLISHED)
    fig, axes = plt.subplots(len(datasets), len(METRICS), figsize=(18, 3.2 * len(datasets)), constrained_layout=True)
    for i, ds in enumerate(datasets):
        sub = table[table.dataset == ds].reset_index(drop=True)
        color = ["#C44E52" if m.startswith("Jev") else "#888888" for m in sub.method]
        for j, met in enumerate(METRICS):
            ax = axes[i, j]
            ax.barh(range(len(sub)), sub[met], xerr=sub[met + "_std"], color=color, capsize=2)
            ax.set_yticks(range(len(sub)))
            ax.set_yticklabels(sub.method if j == 0 else [], fontsize=8)
            ax.invert_yaxis()
            ax.set_title(f"{ds}: {met}" + (" (lower is better)" if met == "ECCE(C)" else ""), fontsize=9)
    fig.savefig(FIG_DIR / "table2_jevcbm.pdf")
    fig.savefig(FIG_DIR / "table2_jevcbm.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    rows = []
    for ds, methods in PUBLISHED.items():
        for method, cells in methods.items():
            row = dict(dataset=ds, method=method, n_seeds=3)
            for met, (mean, std) in zip(METRICS, cells):
                row[met], row[met + "_std"] = mean, std
            rows.append(row)
        for mode in ("soft", "hard", "gt"):
            runs = sorted(OUT.glob(f"{ds}_{mode}_seed*/test_preds.npz"))
            if not runs:
                continue
            ms = pd.DataFrame([run_metrics(p.parent) for p in runs])
            row = dict(dataset=ds, method=f"Jev-CBM ({mode})" if mode != "gt" else "CBM @100% (ours, GT)", n_seeds=len(runs))
            for met in METRICS:
                row[met], row[met + "_std"] = ms[met].mean(), ms[met].std(ddof=1) if len(ms) > 1 else 0.0
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "table2_jevcbm.csv", index=False)
    plot(table)
    show = table[["dataset", "method", "n_seeds"]].copy()
    for met in METRICS:
        show[met] = [f"{m:.2f} ± {s:.2f}" for m, s in zip(table[met], table[met + "_std"])]
    print(show.to_string(index=False))
