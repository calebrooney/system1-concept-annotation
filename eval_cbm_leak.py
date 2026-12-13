"""Debole et al. LEAK / OIS on trained Jev-CBM concept predictions (Table 3 style).

Uses results/cbm/*/test_preds.npz. Reuses cached F1(Y), ROC_auc(C), DIS from metrics.json.
Writes LEAK and OIS into each run's metrics.json, then:
  results/cbm/table3_jevcbm.csv
  results/cbm/leak_gaps_jevcbm.csv
  figures/table3_jevcbm.{png,pdf}
  figures/leak_gaps_jevcbm.{png,pdf}

Probe train/holdout: 70/30 split of the saved test predictions (train logits were not cached).
Usage: python eval_cbm_leak.py
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

import contamination as C
from jevh.loss import logits_to_probs
from train_cbm import OUT

FIG_DIR = C.ROOT / "figures"
SEED = 42
LEAK_MAX = 8000
RF_MAX = 3000
RF_TREES = 25
# Main methods only (Debole datasets + DermaMNIST soft/hard/grp/clip).
METHOD_PAT = re.compile(
    r"^(Shapes3d|CelebA|CUB|DermaMNIST)_(soft|hard|soft_grp|soft_clip)_seed\d+$"
)
LABEL = {"soft": "Jev-CBM ResNet (soft)", "hard": "Jev-CBM ResNet (hard)",
         "soft_grp": "Jev-CBM ResNet (soft, group)",
         "soft_clip": "FullJev-CLIP (softmax)"}
# Debole et al. Table 3 (arXiv:2504.19774): (F1(Y), AUC(C), LEAK, DIS, OIS) as (mean, std).
PUBLISHED = {
    "Shapes3d": {
        "CBM": [(.99, .01), (.99, .01), (.18, .06), (.99, .01), (.08, .01)],
        "Naïve": [(.54, .06), (.17, .01), (.14, .01), (.20, .01), (.16, .01)],
        "LaBo": [(.76, .01), (.31, .01), (.81, .01), (.28, .01), (.15, .01)],
        "LF-CBM": [(.96, .01), (.31, .01), (.64, .01), (.28, .01), (.15, .01)],
        "VLG-CBM": [(.52, .01), (.24, .01), (.06, .10), (.24, .01), (.16, .01)],
    },
    "CelebA": {
        "CBM": [(.95, .01), (.75, .01), (.41, .01), (.74, .01), (.13, .01)],
        "Naïve": [(.95, .01), (.51, .01), (.99, .01), (.39, .01), (.16, .01)],
        "LaBo": [(.97, .01), (.38, .01), (.42, .01), (.28, .01), (.18, .01)],
        "LF-CBM": [(.99, .01), (.41, .01), (.53, .01), (.29, .01), (.17, .01)],
        "VLG-CBM": [(.98, .01), (.32, .01), (.92, .01), (.21, .01), (.20, .01)],
    },
    "CUB": {
        "CBM": [(.69, .01), (.91, .01), (.10, .02), (.75, .01), (.09, .01)],
        "Naïve": [(.66, .01), (.43, .03), (.02, .01), (.27, .02), (.15, .01)],
        "LaBo": [(.27, .01), (.25, .01), (.01, .01), (.18, .01), (.15, .01)],
        "LF-CBM": [(.68, .01), (.25, .01), (.01, .01), (.19, .01), (.16, .01)],
        "VLG-CBM": [(.60, .01), (.79, .01), (.02, .01), (.60, .01), (.10, .01)],
    },
}
METRIC_COLS = ["F1(Y)", "ROC_auc(C)", "LEAK", "DIS", "OIS"]
LIGHT_GREY, DARK_GREY = "#BBBBBB", "#555555"
RED, PURPLE = "#C44E52", "#8172B3"


def bar_color(method):
    """Black CBM baseline, grey published VLMs, red Jev-CBM, purple FullJev."""
    if method == "CBM":
        return "#000000"
    if method in ("Naïve", "LaBo", "LF-CBM", "VLG-CBM"):
        return LIGHT_GREY if method != "Naïve" else DARK_GREY
    if method.startswith("Jev-CBM"):
        return RED
    if method.startswith("FullJev"):
        return PURPLE
    return LIGHT_GREY


def published_rows():
    """One table row per Debole Table 3 published method (no DermaMNIST in that paper)."""
    rows = []
    for ds, methods in PUBLISHED.items():
        for method, cells in methods.items():
            row = dict(dataset=ds, method=method, n_seeds=5, source="Debole")
            for col, (mean, std) in zip(METRIC_COLS, cells):
                row[col], row[col + "_std"] = mean, std
            rows.append(row)
    return rows


def dataset_of(run_name):
    """Dataset prefix from a run directory name."""
    return next(d for d in ("DermaMNIST", "Shapes3d", "CelebA", "CUB") if run_name.startswith(d + "_"))


def mode_of(run_name):
    """soft / hard / soft_clip from a run directory name."""
    body = re.sub(r"_seed\d+$", "", run_name)
    return body.split("_", 1)[1]  # after dataset


def concept_probs(z, name, run_name):
    """Concept probabilities from logits (same rule as eval_cbm.run_metrics)."""
    use_groups = "_clip_" in run_name or "_grp_" in run_name or "jevh_" in run_name
    if use_groups:
        return logits_to_probs(z, name)
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def leak_gaps(c_hat, c_gt, y):
    """LEAK and per-ell gaps on one run's concept matrix (70/30 probe split)."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    idx = rng.permutation(n)
    n_tr = int(0.7 * n)
    tr, ho = idx[:n_tr], idx[n_tr:]
    # Cap probe-train size for speed.
    if len(tr) > LEAK_MAX:
        tr = tr[:LEAK_MAX]

    y_tr, y_ho = y[tr], y[ho]
    # Sort concepts by gold Pearson corr with y (least first).
    if len(np.unique(y_tr)) > 2:
        corr = []
        for j in range(c_gt.shape[1]):
            best = 0.0
            col = c_gt[tr, j].astype(float)
            for cls in np.unique(y_tr):
                ind = (y_tr == cls).astype(float)
                if ind.std() == 0 or col.std() == 0:
                    continue
                r = np.corrcoef(col, ind)[0, 1]
                if abs(r) > abs(best):
                    best = r
            corr.append(best)
        corr = np.asarray(corr)
    else:
        yf = y_tr.astype(float)
        corr = np.array([
            0.0 if c_gt[tr, j].std() == 0 or yf.std() == 0
            else np.corrcoef(c_gt[tr, j].astype(float), yf)[0, 1]
            for j in range(c_gt.shape[1])
        ])
    order = np.argsort(corr)
    Chat_tr, Chat_ho = c_hat[tr][:, order], c_hat[ho][:, order]
    C_tr, C_ho = c_gt[tr][:, order].astype(float), c_gt[ho][:, order].astype(float)

    # Dense ell grid for binary; coarser for multiclass (CUB). SGD for many classes.
    k = C_tr.shape[1]
    n_cls = len(np.unique(y_tr))
    step = 1 if n_cls <= 2 else max(1, k // 20)
    ells = list(range(1, k + 1, step))
    if ells[-1] != k:
        ells.append(k)

    def probe():
        if n_cls <= 2:
            return LinearSVC(C=1.0, class_weight="balanced", max_iter=1000, dual="auto")
        return SGDClassifier(loss="hinge", class_weight="balanced", max_iter=2000,
                             random_state=SEED, tol=1e-3)

    gaps, f1_gt, f1_hat = [], [], []
    for ell in ells:
        g, h = probe(), probe()
        g.fit(C_tr[:, :ell], y_tr)
        h.fit(Chat_tr[:, :ell], y_tr)
        fg = float(f1_score(y_ho, g.predict(C_ho[:, :ell]), average="macro", zero_division=0))
        fh = float(f1_score(y_ho, h.predict(Chat_ho[:, :ell]), average="macro", zero_division=0))
        f1_gt.append(fg)
        f1_hat.append(fh)
        gaps.append(fh - fg)
        print(f"    LEAK ell={ell}/{k} gap={gaps[-1]:+.3f}", flush=True)
    gaps = np.asarray(gaps)
    f1_gt = np.asarray(f1_gt)
    Z = 1.0 - f1_gt.mean()
    if Z <= 1e-12:
        Z = 1.0
    # Average over the evaluated prefixes (same formula as Debole, fewer ells when stepped).
    leak = float(np.maximum(gaps, 0).sum() / (len(ells) * Z))
    return leak, gaps, f1_gt, f1_hat, np.asarray(ells)


def importance(X, Y):
    """Random-forest relevance matrix R[i,j] for predicting gold concept j from features."""
    rng = np.random.default_rng(SEED)
    if len(X) > RF_MAX:
        idx = rng.choice(len(X), size=RF_MAX, replace=False)
        X, Y = X[idx], Y[idx]
    k = Y.shape[1]
    R = np.zeros((X.shape[1], k))
    for j in range(k):
        if len(np.unique(Y[:, j])) < 2:
            continue
        rf = RandomForestClassifier(n_estimators=RF_TREES, max_depth=8, n_jobs=-1, random_state=SEED + j)
        rf.fit(X, Y[:, j])
        R[:, j] = rf.feature_importances_
    return R


def dis_ois(c_hat, c_gt):
    """DIS and OIS from predicted concepts vs gold (same formulas as Debole Section 3)."""
    Y = c_gt.astype(int)
    R = importance(c_hat, Y)
    R_gt = importance(Y.astype(float), Y)
    row = R.sum(axis=1, keepdims=True)
    P = np.divide(R, row, out=np.zeros_like(R), where=row > 0)
    k = R.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        logP = np.where(P > 0, np.log(P) / np.log(max(k, 2)), 0.0)
    D = 1.0 - (-(P * logP).sum(axis=1))
    mass = R.sum(axis=1)
    dis = float((mass / mass.sum() * D).sum()) if mass.sum() > 0 else 0.0
    ois = float((2.0 / k) * ((R - R_gt) ** 2).sum())
    return dis, ois


def eval_run(d):
    """Compute LEAK/OIS for one run; reuse cached F1(Y)/AUC/DIS; update metrics.json."""
    cache = d / "metrics.json"
    gaps_path = d / "leak_gaps.csv"
    m = json.load(cache.open()) if cache.exists() else {}
    if "LEAK" in m and "OIS" in m and gaps_path.exists():
        print(f"cached {d.name}", flush=True)
        return m, pd.read_csv(gaps_path)
    r = np.load(d / "test_preds.npz")
    name = dataset_of(d.name)
    z, gt, y = r["concept_logits"], r["concept_gt"].astype(int), r["task_gt"]
    c_hat = concept_probs(z, name, d.name)
    need_leak = "LEAK" not in m or not gaps_path.exists()
    need_ois = "OIS" not in m or "DIS" not in m
    if need_leak:
        print(f"LEAK {d.name} (n={len(y)}, k={z.shape[1]})", flush=True)
        leak, gaps, f1_gt, f1_hat, ells = leak_gaps(c_hat, gt, y)
        m["LEAK"] = leak
        gap_df = pd.DataFrame({
            "run": d.name, "dataset": name, "mode": mode_of(d.name),
            "ell": ells, "gap": gaps, "f1_hat": f1_hat, "f1_gt": f1_gt,
        })
        gap_df.to_csv(gaps_path, index=False)
    else:
        gap_df = pd.read_csv(gaps_path)
    if need_ois:
        print(f"OIS {d.name}", flush=True)
        dis, ois = dis_ois(c_hat, gt)
        m.setdefault("DIS", dis)
        m["OIS"] = ois
    with cache.open("w") as f:
        json.dump(m, f)
    return m, gap_df


def plot_gaps(gaps_df):
    """Debole Fig. 3 style: mean F1 gap vs concept prefix, one panel per dataset."""
    datasets = [d for d in ("Shapes3d", "CelebA", "CUB", "DermaMNIST") if d in set(gaps_df["dataset"])]
    modes = [m for m in ("soft", "hard", "soft_grp", "soft_clip") if m in set(gaps_df["mode"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 4.0), constrained_layout=True)
    if len(datasets) == 1:
        axes = [axes]
    colors = {"soft": "#C44E52", "hard": "#4C72B0", "soft_grp": "#DD8452", "soft_clip": "#8172B3"}
    for ax, ds in zip(axes, datasets):
        for mode in modes:
            sub = gaps_df[(gaps_df["dataset"] == ds) & (gaps_df["mode"] == mode)]
            if sub.empty:
                continue
            mean = sub.groupby("ell")["gap"].mean()
            ax.plot(mean.index, mean.values, color=colors[mode], label=LABEL[mode], linewidth=1.5)
        ax.axhline(0, color="#888888", linewidth=0.8, linestyle="--")
        ax.set_title(ds, fontweight="bold")
        ax.set_xlabel("Concepts (least label-correlated first)")
        ax.set_ylabel("F1 gap (pred − GT)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Concept leakage gaps on trained Jev-CBM predictions", fontsize=12)
    fig.savefig(FIG_DIR / "leak_gaps_jevcbm.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "leak_gaps_jevcbm.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_table3(table):
    """Bars for F1(Y), AUC(C), LEAK, DIS, OIS: Debole baselines + Jev methods, colored by family."""
    metrics = [("F1(Y)", "F1(Y) ↑"), ("ROC_auc(C)", "AUC(C) ↑"), ("LEAK", "LEAK ↓"),
               ("DIS", "DIS ↑"), ("OIS", "OIS ↓")]
    # Debole Table 3 datasets first; DermaMNIST last (no published LEAK/OIS baselines).
    datasets = [d for d in ("Shapes3d", "CelebA", "CUB", "DermaMNIST") if d in set(table["dataset"])]
    fig, axes = plt.subplots(len(datasets), len(metrics), figsize=(17, 3.4 * len(datasets)),
                             constrained_layout=True)
    if len(datasets) == 1:
        axes = np.array([axes])
    for i, ds in enumerate(datasets):
        sub = table[table["dataset"] == ds].reset_index(drop=True)
        colors = [bar_color(m) for m in sub["method"]]
        for j, (col, title) in enumerate(metrics):
            ax = axes[i, j]
            ax.barh(range(len(sub)), sub[col], xerr=sub[col + "_std"], color=colors, capsize=2)
            ax.set_yticks(range(len(sub)))
            ax.set_yticklabels(sub["method"] if j == 0 else [], fontsize=7.5)
            ax.invert_yaxis()
            ax.set_title(f"{ds}: {title}", fontsize=9)
            ax.set_xlim(0, 1.05)
            # Divider between Debole baselines and our methods.
            ours = [k for k, m in enumerate(sub["method"]) if m.startswith(("Jev", "FullJev"))]
            if ours and min(ours) > 0:
                ax.axhline(min(ours) - 0.5, color="#888888", linestyle="--", linewidth=0.8)
    # Color legend once at the top.
    from matplotlib.patches import Patch
    handles = [
        Patch(color="#000000", label="Debole CBM"),
        Patch(color=DARK_GREY, label="Debole Naïve"),
        Patch(color=LIGHT_GREY, label="Debole VLM-CBM"),
        Patch(color=RED, label="Jev-CBM (ours)"),
        Patch(color=PURPLE, label="FullJev-CLIP (ours)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Table 3: concept quality vs Debole et al. (2025) baselines", fontsize=12, y=1.06)
    note = ("Published rows from Debole et al. Table 3 (arXiv:2504.19774). "
            "DermaMNIST has no LEAK/OIS baselines in that paper. "
            "Ours: LEAK/OIS on trained CBM test predictions (3 seeds).")
    fig.text(0.5, -0.02, note, ha="center", fontsize=8, color="#555555")
    fig.savefig(FIG_DIR / "table3_jevcbm.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "table3_jevcbm.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    runs = sorted(p.parent for p in OUT.glob("*/test_preds.npz") if METHOD_PAT.match(p.parent.name))
    # Binary / small-k datasets first so useful results land early; CUB last.
    order = {"Shapes3d": 0, "CelebA": 1, "DermaMNIST": 2, "CUB": 3}
    runs = sorted(runs, key=lambda d: (order.get(dataset_of(d.name), 9), d.name))
    if not runs:
        raise SystemExit("No matching CBM runs with test_preds.npz")
    gap_parts, by_key = [], {}
    for d in runs:
        m, gaps = eval_run(d)
        key = (dataset_of(d.name), mode_of(d.name))
        by_key.setdefault(key, []).append(m)
        if gaps is not None:
            gap_parts.append(gaps)
        print(f"  {d.name}: LEAK={m['LEAK']:.3f} OIS={m['OIS']:.3f} DIS={m.get('DIS', float('nan')):.3f}",
              flush=True)

    rows = published_rows()
    for (ds, mode), ms in sorted(by_key.items()):
        df = pd.DataFrame(ms)
        row = dict(dataset=ds, method=LABEL[mode], n_seeds=len(df), source="ours")
        for col in METRIC_COLS:
            row[col] = float(df[col].mean()) if col in df else float("nan")
            row[col + "_std"] = float(df[col].std(ddof=1)) if col in df and len(df) > 1 else 0.0
        rows.append(row)
    # Stable order: Debole datasets with published first, then our methods under each.
    method_rank = {m: i for i, m in enumerate(
        ["CBM", "Naïve", "LaBo", "LF-CBM", "VLG-CBM",
         "Jev-CBM ResNet (hard)", "Jev-CBM ResNet (soft)",
         "Jev-CBM ResNet (soft, group)", "FullJev-CLIP (softmax)"])}
    ds_rank = {"Shapes3d": 0, "CelebA": 1, "CUB": 2, "DermaMNIST": 3}
    table = pd.DataFrame(rows)
    table["_ds"] = table["dataset"].map(ds_rank)
    table["_m"] = table["method"].map(lambda m: method_rank.get(m, 50))
    table = table.sort_values(["_ds", "_m"], kind="stable").drop(columns=["_ds", "_m"])
    OUT.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "table3_jevcbm.csv", index=False)
    gaps_df = pd.concat(gap_parts, ignore_index=True) if gap_parts else pd.DataFrame()
    if not gaps_df.empty:
        gaps_df.to_csv(OUT / "leak_gaps_jevcbm.csv", index=False)
        plot_gaps(gaps_df)
    plot_table3(table)
    show = table[["dataset", "method", "source", "n_seeds"]].copy()
    for col in METRIC_COLS:
        show[col] = [f"{m:.2f} ± {s:.2f}" for m, s in zip(table[col], table[col + "_std"])]
    print("\nTable 3 (Debole baselines + Jev-CBM)")
    print(show.to_string(index=False))
