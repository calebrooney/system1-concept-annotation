"""Evaluate cached FullJev annotations (Debole et al. 2026, Section 4.1, Table 2).

Reads results/annotations/{dataset}_{split}_fulljev.jsonl (made by annotate.py) and writes:
  results/annotations/table2_fulljev.csv       Table 2 metrics only (MPr and MRc) for VLMs and FullJev
  results/annotations/jev_metrics.csv          FullJev-only metrics (F1, AUC, Brier, tokens, cost)
  results/annotations/per_concept_fulljev.csv  per-concept precision, recall, F1, AUC, Brier
  results/annotations/reliability_fulljev.csv  reliability and accuracy-vs-coverage curves
  figures/table2_fulljev.{png,pdf}             Table 2 recreation figure (MPr and MRc with std)
  figures/fulljev_calibration.{png,pdf}        calibration and confidence diagnostics

Usage: python eval_annotations.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import annotate as A
import contamination as C

OUT = A.OUT
FIG_DIR = C.ROOT / "figures"
# Published Table 2 values (Debole et al. 2026): (MPr, MPr std, MRc, MRc std).
PUBLISHED = {
    "Shapes3d": {"CLIP": (0.32, 0.23, 0.30, 0.23), "G-DINO": (0.18, 0.07, 0.64, 0.07), "LLaVa": (0.13, 0.06, 0.13, 0.06)},
    "CelebA": {"CLIP": (0.58, 0.08, 0.65, 0.08), "G-DINO": (0.56, 0.11, 0.54, 0.11), "LLaVa": (0.69, 0.13, 0.67, 0.13)},
    "CUB": {"CLIP": (0.53, 0.04, 0.58, 0.04), "G-DINO": (0.97, 0.07, 0.90, 0.07), "LLaVa": (0.92, 0.08, 0.66, 0.08)},
}
# Shapes3d concepts come in mutually exclusive groups: floor, wall, object color, size, shape.
SHAPES_GROUPS = [(0, 10), (10, 20), (20, 30), (30, 38), (38, 42)]


def load_run(name, split):
    """Return (probs, truth, tokens) aligned on image id, or None if the cache file is missing."""
    path = A.out_path(name, split)
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.open()]
    probs = pd.DataFrame([r["answers"] for r in rows], index=[r["image_id"] for r in rows]).astype(float)
    truth = A.get_split(name, split)["truth"]
    truth.index = truth.index.astype(str)
    truth = truth.loc[probs.index, probs.columns]
    return probs, truth, sum(r["tokens"] for r in rows)


def group_argmax(pred_probs):
    """Shapes3d only: in each mutually exclusive group, mark only the most likely concept as present."""
    out = np.zeros(pred_probs.shape, dtype=bool)
    for a, b in SHAPES_GROUPS:
        out[np.arange(len(out)), a + pred_probs[:, a:b].argmax(axis=1)] = True
    return out


def auc(score, t):
    """Area under the ROC curve from ranks (NaN if only one class is present)."""
    n1, n0 = t.sum(), (~t).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(score).rank().values
    return (ranks[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def concept_stats(score, pred, t):
    """Macro precision, macro recall, macro F1, AUC and Brier for one concept."""
    precs, recs, f1s = [], [], []
    for cls in np.union1d(t, pred):  # classes seen in truth or predictions; 0/0 counts as 0
        tc, pc = t == cls, pred == cls
        tp = (tc & pc).sum()
        p = tp / pc.sum() if pc.sum() else 0.0
        r = tp / tc.sum() if tc.sum() else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return np.mean(precs), np.mean(recs), np.mean(f1s), auc(score, t), ((score - t) ** 2).mean()


def shapes3d_group_stats(pred, T):
    """Compute Shapes3d Table 2 metrics as in debryu/CQA: positive-class P and R per group, then across 5 groups."""
    grp_p, grp_r = [], []
    for a, b in SHAPES_GROUPS:
        ps, rs = [], []
        for j in range(a, b):
            tp = (T[:, j] & pred[:, j]).sum()
            ps.append(tp / pred[:, j].sum() if pred[:, j].sum() else 0.0)
            rs.append(tp / T[:, j].sum() if T[:, j].sum() else 0.0)
        grp_p.append(np.mean(ps))
        grp_r.append(np.mean(rs))
    return np.mean(grp_p), np.std(grp_p), np.mean(grp_r), np.std(grp_r)


def evaluate(name, split, probs, truth, tokens, grouped=False):
    """Per-concept table and one summary row (Table 2 metrics plus cost)."""
    P, T = probs.values, truth.values.astype(bool)
    pred = group_argmax(P) if grouped else P >= 0.5
    rows = [concept_stats(P[:, j], pred[:, j], T[:, j]) for j in range(P.shape[1])]
    per = pd.DataFrame(rows, index=probs.columns, columns=["precision", "recall", "f1", "auc", "brier"])
    per["prevalence"] = T.mean(axis=0)
    # Match debryu/CQA Table 2 scoring: 5-group positive-class average for Shapes3d, 2-class macro for CelebA/CUB.
    if name == "Shapes3d":
        mpr, mpr_std, mrc, mrc_std = shapes3d_group_stats(pred, T)
    else:
        mpr, mpr_std = per.precision.mean(), per.precision.std(ddof=0)
        mrc, mrc_std = per.recall.mean(), per.recall.std(ddof=0)
    usd = tokens * C.PRICE
    summary = {
        "dataset": name, "split": split, "method": "FullJev (group argmax)" if grouped else "FullJev",
        "n_images": len(P), "n_concepts": P.shape[1],
        "MPr": mpr, "MPr_std": mpr_std, "MRc": mrc, "MRc_std": mrc_std,
        "macro_f1": per.f1.mean(), "auc": per.auc.mean(), "brier": per.brier.mean(),
        "tokens": tokens, "usd": usd, "usd_per_1k_images": 1000 * usd / len(P),
    }
    return per, summary


def curves(probs, truth):
    """Reliability (10 probability bins) and accuracy-vs-coverage over all (image, concept) cells."""
    p, t = probs.values.ravel(), truth.values.astype(bool).ravel()
    bins = np.minimum((p * 10).astype(int), 9)
    rel = pd.DataFrame({
        "bin_mid": np.arange(10) / 10 + 0.05,
        "mean_pred": [p[bins == b].mean() if (bins == b).any() else np.nan for b in range(10)],
        "frac_pos": [t[bins == b].mean() if (bins == b).any() else np.nan for b in range(10)],
        "count": [(bins == b).sum() for b in range(10)],
    })
    conf, correct = np.maximum(p, 1 - p), (p >= 0.5) == t
    cov = pd.DataFrame({"conf_threshold": np.linspace(0.5, 0.99, 50)})
    cov["coverage"] = [(conf >= c).mean() for c in cov.conf_threshold]
    cov["accuracy"] = [correct[conf >= c].mean() if (conf >= c).any() else np.nan for c in cov.conf_threshold]
    return rel, cov


def plot(runs, curve_data):
    """Three panels per dataset: reliability, accuracy vs coverage, sorted per-concept recall."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for name, col in zip(curve_data, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        rel, cov = curve_data[name]
        axes[0].plot(rel.mean_pred, rel.frac_pos, "o-", color=col, label=name)
        axes[1].plot(cov.coverage, cov.accuracy, color=col, label=name)
        axes[2].plot(np.sort(runs[name].recall.values), color=col, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set(xlabel="Mean Jev probability", ylabel="Fraction truly present", title="Reliability (all cells)")
    axes[1].set(xlabel="Coverage (share of cells kept)", ylabel="Accuracy on kept cells",
                title="Accuracy vs confidence cutoff")
    axes[2].set(xlabel="Concept rank", ylabel="Macro recall", title="Per-concept macro recall (sorted)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG_DIR / "fulljev_calibration.pdf")
    fig.savefig(FIG_DIR / "fulljev_calibration.png", dpi=200)
    plt.close(fig)


def plot_table2(table2):
    """Plot Table 2 (MPr and MRc with std) across datasets for published VLMs and FullJev."""
    datasets = list(PUBLISHED)
    max_rows = max((table2.dataset == d).sum() for d in datasets)
    fig, axes = plt.subplots(1, len(datasets), figsize=(15.5, 4.6), constrained_layout=True)
    h = 0.34
    err_kw = dict(ecolor="#333333", elinewidth=1.0, capsize=2.5)
    for idx, (ax, d) in enumerate(zip(axes, datasets)):
        sub = table2[table2.dataset == d].reset_index(drop=True)
        y = np.arange(len(sub))
        # Shade FullJev rows and draw a divider below the published VLM baselines.
        jev_rows = [i for i, m in enumerate(sub.method) if m.startswith("FullJev")]
        if jev_rows:
            ax.axhspan(min(jev_rows) - 0.48, max(jev_rows) + 0.48, color="#EEF3FA", zorder=0)
            ax.axhline(min(jev_rows) - 0.5, color="#888888", linestyle="--", linewidth=0.9, zorder=1)
        ax.barh(y - h / 2, sub.MPr, h, xerr=sub.MPr_std, color="#4C72B0",
                error_kw=err_kw, label="MPr (macro precision)" if idx == 0 else None, zorder=2)
        ax.barh(y + h / 2, sub.MRc, h, xerr=sub.MRc_std, color="#DD8452",
                error_kw=err_kw, label="MRc (macro recall)" if idx == 0 else None, zorder=2)
        # Print exact Table 2 values in a neat column to the right of the bars.
        for i, r in sub.iterrows():
            ax.text(1.07, i - h / 2, f"{r.MPr:.2f} ± {r.MPr_std:.2f}",
                    va="center", ha="left", fontsize=8.5, color="#2B4C7E")
            ax.text(1.07, i + h / 2, f"{r.MRc:.2f} ± {r.MRc_std:.2f}",
                    va="center", ha="left", fontsize=8.5, color="#A85422")
        ax.set_yticks(y)
        ax.set_yticklabels([m.replace(" (group argmax)", "\n(group argmax)") for m in sub.method], fontsize=9.5)
        for tick, m in zip(ax.get_yticklabels(), sub.method):
            if m.startswith("FullJev"):
                tick.set_fontweight("bold")
        ax.set_ylim(max_rows - 0.5, -0.5)
        ax.set_xlim(0, 1.50)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.axvline(1.0, color="#CCCCCC", linewidth=0.8, zorder=1)
        ax.grid(axis="x", color="#EEEEEE", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_bounds(0, 1.0)
        ax.set_title(d, fontsize=11, fontweight="bold", pad=8)
        unit = "5 concept groups" if d == "Shapes3d" else "concepts"
        ax.set_xlabel(f"Score (mean ± std across {unit})", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Table 2 recreation: concept annotation quality (Debole et al. 2026 vs FullJev)",
                 fontsize=12, fontweight="bold", y=1.14)
    note = ("Metrics match debryu/CQA: Shapes3d uses 5-group positive-class macro avg; CelebA and CUB use per-concept "
            "2-class macro avg. FullJev CUB evaluates all 5,994 official train images (paper uses 4,796 from Koh et al.).")
    fig.text(0.5, -0.04, note, ha="center", va="top", fontsize=8, color="#555555")
    fig.savefig(FIG_DIR / "table2_fulljev.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "table2_fulljev.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    summaries, per_rows, curve_rows = [], [], []
    per_train, curve_data = {}, {}
    for name, splits in A.SPLITS.items():
        for split in splits:
            run = load_run(name, split)
            if run is None:
                continue
            probs, truth, tokens = run
            for grouped in ([False, True] if name == "Shapes3d" else [False]):
                per, summary = evaluate(name, split, probs, truth, tokens, grouped)
                summaries.append(summary)
                if not grouped:
                    base_per = per  # the per-concept table and plots use plain thresholding
                    per_rows.append(per.reset_index(names="concept").assign(dataset=name, split=split))
            rel, cov = curves(probs, truth)
            curve_rows += [rel.assign(dataset=name, split=split, curve="reliability"),
                           cov.assign(dataset=name, split=split, curve="coverage")]
            if split == "train" or name not in per_train:
                per_train[name], curve_data[name] = base_per, (rel, cov)
    if not summaries:
        raise SystemExit("No cached annotations found. Run annotate.py first.")
    # Split outputs into Table 2 metrics only (for VLMs + FullJev) and FullJev-specific metrics.
    all_jev = pd.DataFrame(summaries)
    t2_rows = []
    for d, vlm_rows in PUBLISHED.items():
        for m, v in vlm_rows.items():
            t2_rows.append(dict(dataset=d, method=m, MPr=v[0], MPr_std=v[1], MRc=v[2], MRc_std=v[3]))
        sub = all_jev[all_jev.dataset == d]
        pick = sub[sub.split == "train"] if (sub.split == "train").any() else sub
        for _, r in pick.iterrows():
            t2_rows.append(dict(dataset=d, method=r.method, MPr=r.MPr, MPr_std=r.MPr_std, MRc=r.MRc, MRc_std=r.MRc_std))
    table2 = pd.DataFrame(t2_rows)
    jev_cols = ["dataset", "split", "method", "n_images", "n_concepts",
                "macro_f1", "auc", "brier", "tokens", "usd", "usd_per_1k_images"]
    jev_table = all_jev[jev_cols].sort_values(["dataset", "split", "method"], kind="stable")
    OUT.mkdir(parents=True, exist_ok=True)
    table2.to_csv(OUT / "table2_fulljev.csv", index=False)
    jev_table.to_csv(OUT / "jev_metrics.csv", index=False)
    pd.concat(per_rows).to_csv(OUT / "per_concept_fulljev.csv", index=False)
    pd.concat(curve_rows).to_csv(OUT / "reliability_fulljev.csv", index=False)
    plot_table2(table2)
    plot(per_train, curve_data)
    # Print Table 2 and FullJev-specific metrics as two separate, readable tables.
    pd.set_option("display.width", 220, "display.max_columns", None)
    t2_show = pd.DataFrame({
        "dataset": table2.dataset,
        "method": table2.method,
        "MPr": [f"{m:.2f} ± {s:.2f}" for m, s in zip(table2.MPr, table2.MPr_std)],
        "MRc": [f"{m:.2f} ± {s:.2f}" for m, s in zip(table2.MRc, table2.MRc_std)],
    })
    print("Table 2 recreation (MPr and MRc)")
    print(t2_show.to_string(index=False))
    print("\nFullJev-specific metrics")
    print(jev_table.round(3).to_string(index=False))
    for name, per in per_train.items():  # five weakest concepts per dataset
        print(f"\n{name}: weakest concepts by macro recall")
        print(per.sort_values("recall").head(5)[["recall", "precision", "prevalence"]].round(3))
