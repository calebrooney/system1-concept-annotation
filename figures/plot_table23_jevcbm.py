"""Merge table2 + table3 CSVs into one 7-metric bar chart.

Concept metrics (F1, AUC, DIS, ECCE) for Debole baselines come from 2026 Table 2.
LEAK/OIS come from 2025 Table 3. DermaMNIST LEAK/OIS panels are blank.

Usage: python figures/plot_table23_jevcbm.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import contamination as C
from eval_cbm import PUBLISHED as T2_PUB, bar_color as t2_color
from eval_cbm_leak import bar_color as t3_color

OUT = C.ROOT / "results" / "cbm"
FIG_DIR = C.ROOT / "figures"
# Table 2 metrics, then Table 3-only metrics.
METRICS = [
    ("F1(Y)", "F1(Y) ↑"),
    ("F1(C)", "F1(C) ↑"),
    ("ROC_auc(C)", "AUC(C) ↑"),
    ("DIS", "DIS ↑"),
    ("ECCE(C)", "ECCE(C) ↓"),
    ("LEAK", "LEAK ↓"),
    ("OIS", "OIS ↓"),
]
DATASETS = ["Shapes3d", "CelebA", "CUB", "DermaMNIST"]
T2_METRICS = ["F1(Y)", "F1(C)", "ROC_auc(C)", "DIS", "ECCE(C)"]
# Debole Table 3 name -> Concepts Worth Having Table 2 name (concept metrics).
T3_TO_T2 = {"CBM": "CBM @100%", "LaBo": "LaBo", "LF-CBM": "LF-CBM", "VLG-CBM": "VLG-CBM"}
# Ours methods to keep in the merged figure.
OURS_KEEP = {"Jev-CBM ResNet (soft)", "Jev-CBM ResNet (hard)"}
# Drop Debole Naïve (LLaVA-Phi3 labels only; missing F1(C)/ECCE; clutters the panel).
DROP = {"Naïve"}
# Debole Table 2 baselines for DermaMNIST (no LEAK/OIS in that paper).
DERMA_T2_METHODS = ["CBM @100%", "LaBo", "LF-CBM", "VLG-CBM", "VH-CBM CLIP"]
# CBM on top, VH-CBM second, then other VLM-CBMs, then ours.
METHOD_RANK = {
    "CBM": 0, "CBM @100%": 0, "VH-CBM CLIP": 1, "LaBo": 2, "LF-CBM": 3, "VLG-CBM": 4,
    "Jev-CBM ResNet (soft)": 10, "Jev-CBM ResNet (hard)": 11,
}
# Short y-tick labels so the figure stays readable at ICML textwidth.
SHORT = {
    "CBM": "CBM", "CBM @100%": "CBM", "VH-CBM CLIP": "VH-CBM",
    "LaBo": "LaBo", "LF-CBM": "LF-CBM", "VLG-CBM": "VLG-CBM",
    "Jev-CBM ResNet (soft)": "Jev soft", "Jev-CBM ResNet (hard)": "Jev hard",
}


def bar_color(method):
    """Prefer Table 3 colors for Debole names; else Table 2 colors."""
    if method in ("CBM", "LaBo", "LF-CBM", "VLG-CBM"):
        return t3_color(method)
    return t2_color(method)


def fill_t2_published(table):
    """Overwrite Debole concept metrics from 2026 Table 2; keep LEAK/OIS from Table 3.

    Table 3 AUC(C) disagrees with Table 2 (e.g. Shapes3d LaBo 0.31 vs 0.72).
    Use Table 2 for F1(Y), F1(C), AUC(C), DIS, ECCE(C) so rows stay coherent.
    """
    t2_idx = {m: i for i, m in enumerate(T2_METRICS)}
    rows = table.to_dict("records")
    for row in rows:
        if row["dataset"] not in T2_PUB:
            continue
        t2_name = T3_TO_T2.get(row["method"], row["method"])
        cells = T2_PUB[row["dataset"]].get(t2_name)
        if not cells:
            continue
        for met in T2_METRICS:
            mean, std = cells[t2_idx[met]]
            row[met], row[met + "_std"] = mean, std
    return pd.DataFrame(rows)


def t2_pub_rows(dataset, methods):
    """Published Debole Table 2 rows for one dataset (no LEAK/OIS)."""
    rows = []
    for method in methods:
        cells = T2_PUB[dataset][method]
        row = dict(dataset=dataset, method=method, n_seeds=3, source="Debole")
        for met, (mean, std) in zip(T2_METRICS, cells):
            row[met], row[met + "_std"] = mean, std
        rows.append(row)
    return rows


def keep_method(method):
    """Keep Debole baselines (except Naïve), VH-CBM CLIP, and soft Jev-CBM variants."""
    if method in DROP:
        return False
    if method in OURS_KEEP or method == "VH-CBM CLIP":
        return True
    if method.startswith(("Jev", "FullJev")):
        return False
    return True


def load_merged():
    """Outer-join ours runs with Table 3 LEAK/OIS; overwrite Debole concept metrics from Table 2."""
    t2 = pd.read_csv(OUT / "table2_jevcbm.csv")
    t3 = pd.read_csv(OUT / "table3_jevcbm.csv")
    # Keep LEAK/OIS from Table 3; concept metrics come from fill_t2_published / ours CSV.
    t3_keep = ["dataset", "method", "n_seeds", "source", "LEAK", "LEAK_std", "OIS", "OIS_std",
               "F1(Y)", "F1(Y)_std", "ROC_auc(C)", "ROC_auc(C)_std", "DIS", "DIS_std"]
    t3_slim = t3[[c for c in t3_keep if c in t3.columns]].copy()
    merged = t2.merge(t3_slim, on=["dataset", "method"], how="outer", suffixes=("", "_t3"))
    for c in ["F1(Y)", "F1(Y)_std", "ROC_auc(C)", "ROC_auc(C)_std", "DIS", "DIS_std"]:
        alt = c + "_t3"
        if alt in merged.columns:
            # Placeholder until fill_t2_published overwrites Debole rows; ours keep t2.
            merged[c] = merged[c].combine_first(merged[alt])
            merged = merged.drop(columns=[alt])
    merged = fill_t2_published(merged)
    # DermaMNIST Table 2 baselines; VH-CBM CLIP on every dataset.
    extra = t2_pub_rows("DermaMNIST", DERMA_T2_METHODS)
    for ds in DATASETS:
        if ds != "DermaMNIST":
            extra += t2_pub_rows(ds, ["VH-CBM CLIP"])
    merged = pd.concat([merged, pd.DataFrame(extra)], ignore_index=True)
    merged = merged[merged["method"].map(keep_method)].copy()
    # Drop duplicate (dataset, method) if VH was already present.
    merged = merged.drop_duplicates(subset=["dataset", "method"], keep="last")
    merged["_ds"] = merged["dataset"].map({d: i for i, d in enumerate(DATASETS)})
    merged["_m"] = merged["method"].map(lambda m: METHOD_RANK.get(m, 50))
    return merged.sort_values(["_ds", "_m"], kind="stable").drop(columns=["_ds", "_m"])


def plot(table):
    """4 datasets x 7 metrics; blank DermaMNIST LEAK and OIS panels.

    Drawn large so bars have room; fonts are oversized so they stay readable
    after includegraphics[width=\\textwidth] (~2x downscale).
    """
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    # Metric titles once on the top row; dataset name once on the left of each row.
    fig, axes = plt.subplots(
        len(DATASETS), len(METRICS), figsize=(18, 15),
        gridspec_kw={"hspace": 0.55, "wspace": 0.22},
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.04)
    for i, ds in enumerate(DATASETS):
        sub = table[table["dataset"] == ds].reset_index(drop=True)
        colors = [bar_color(m) for m in sub["method"]]
        labels = [SHORT.get(m, m) for m in sub["method"]]
        for j, (col, title) in enumerate(METRICS):
            ax = axes[i, j]
            # DermaMNIST: no LEAK/OIS charts (Debole has no baselines; do not show ours-only).
            if ds == "DermaMNIST" and col in ("LEAK", "OIS"):
                ax.axis("off")
                ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center", va="center",
                        fontsize=18, color="#888888")
                if i == 0:
                    ax.set_title(title, fontsize=16, pad=8)
                continue
            vals = sub[col].astype(float) if col in sub.columns else np.full(len(sub), np.nan)
            errs = sub[col + "_std"].astype(float) if col + "_std" in sub.columns else np.zeros(len(sub))
            y = np.arange(len(sub))
            ok = ~np.isnan(vals)
            ax.barh(y[ok], vals[ok], xerr=errs[ok], color=np.array(colors)[ok],
                    capsize=3, height=0.65, error_kw={"linewidth": 1.1})
            ax.set_yticks(y)
            ax.set_yticklabels(labels if j == 0 else [], fontsize=14)
            ax.set_ylim(len(sub) - 0.55, -0.55)
            if i == 0:
                ax.set_title(title, fontsize=16, pad=8)
            ax.set_xlim(0, 1.05)
            ax.tick_params(axis="x", labelsize=12)
            if j == 0:
                ax.set_ylabel(ds, fontsize=16, fontweight="bold")
            # Blue solid line under supervised baselines; dashed line above ours.
            vh = [k for k, m in enumerate(sub["method"]) if str(m).startswith("VH-CBM")]
            if vh:
                ax.axhline(max(vh) + 0.5, color="#2B6CB0", linestyle="-", linewidth=1.8)
            ours = [k for k, m in enumerate(sub["method"]) if str(m).startswith(("Jev", "FullJev"))]
            if ours and min(ours) > 0:
                ax.axhline(min(ours) - 0.5, color="#222222", linestyle="--", linewidth=1.3)
    handles = [
        Patch(color="#000000", label="CBM"),
        Patch(color="#555555", label="VH-CBM"),
        Patch(color="#BBBBBB", label="VLM-CBM"),
        Patch(color="#C44E52", label="Jev-CBM"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=14,
               bbox_to_anchor=(0.5, 0.955), columnspacing=1.6)
    fig.suptitle("Task and concept quality of Jev-CBM vs published CBMs", fontsize=18, y=0.99)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "table23_jevcbm.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "table23_jevcbm.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    table = load_merged()
    table.to_csv(OUT / "table23_jevcbm.csv", index=False)
    plot(table)
    print(f"wrote {FIG_DIR / 'table23_jevcbm.png'}")
    print(f"rows: {len(table)}; metrics: {[m for m, _ in METRICS]}")
