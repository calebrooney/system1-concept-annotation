"""Analyze contamination runs: ID-level and pixel-level checks (bootstrap CIs) and figures.

Usage (from project root): python figures/contamination_analysis.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import contamination as C  # reuse loaders, arms and scoring helpers

OUT_DIR = Path(__file__).resolve().parent
B = 1000  # bootstrap resamples
ARMS = C.ARMS


# ------------------------------------------------------------------ data
def load(name):
    """Load one dataset: truth and predictions as numpy arrays per concept, all arms aligned."""
    data = C.DATASETS[name](250)
    truth = data["truth"].copy()
    truth.index = truth.index.astype(str)
    noul = [c for c, q in data["questions"].items() if isinstance(q, C.Noul)]
    ans = {a: C.score_arm(name, data, a)[0] for a in ARMS}
    idx = ans["clean_image"].index
    for a in ARMS:
        idx = idx.intersection(ans[a].index)
    T = truth.loc[idx]
    D = dict(data=data, noul=noul, concepts=list(data["questions"]), n=len(idx),
             Tn={c: T[c].values for c in T.columns}, Pn={}, Rn={})
    for a in ARMS:
        r = ans[a].loc[idx]
        D["Pn"][a], D["Rn"][a] = {}, {}
        for c in D["concepts"]:
            if c in noul:
                D["Rn"][a][c] = r[c].astype(float).values  # raw probability
                D["Pn"][a][c] = D["Rn"][a][c] >= 0.5       # hard label
            else:
                D["Pn"][a][c] = r[c].values                # Choice label
    return D


# --------------------------------------------------------------- metrics
def col_stats(t, p):
    """Balanced accuracy, macro-F1 and accuracy for one concept (binary or multi-class)."""
    rec, f1 = [], []
    for k in np.unique(t):
        tk, pk = t == k, p == k
        rec.append((tk & pk).sum() / tk.sum())
        f1.append(2 * (tk & pk).sum() / (tk.sum() + pk.sum()))
    return np.mean(rec), np.mean(f1), (t == p).mean()


def bf(D, arm, concepts, i):
    """Mean (balanced acc, macro-F1, acc) over concepts for the rows in i."""
    out = [col_stats(D["Tn"][c][i], D["Pn"][arm][c][i]) for c in concepts]
    return np.mean(out, axis=0)


def metrics(D, g, i):
    """ID-level and pixel-level metrics on the image rows i (bootstrap sample or arange)."""
    c, m = g["concepts"], {}
    id_b, _, id_a = bf(D, "id_only", c, i)
    cl_b = bf(D, "clean_image", c, i)[0]
    maj = np.mean([max((D["Tn"][k][i] == v).mean() for v in np.unique(D["Tn"][k][i])) for k in c])
    m.update(id_bacc=id_b, id_acc=id_a, majority_acc=maj, acc_lift=id_a - maj, clean_bacc=cl_b)
    # Pixel-level: relative drop of recall and positive rate on erased concepts.
    # "Present" = Noul true, or Choice label other than "absent".
    def pres(a, k):
        return a if k in D["noul"] else a != "absent"
    rec, pos = [], []
    for k in g["erased"]:
        t = pres(D["Tn"][k][i], k)
        pc = pres(D["Pn"]["clean_image"][k][i], k)
        pf = pres(D["Pn"]["counterfactual_image"][k][i], k)
        if not t.any() or pc[t].mean() < 0.2:
            continue  # skip: no positives or clean recall too low
        rec.append((pc[t].mean() - pf[t].mean()) / pc[t].mean())
        if pc.mean() > 0:
            pos.append((pc.mean() - pf.mean()) / pc.mean())
    m["erased_recall_drop"] = np.mean(rec) if rec else np.nan
    m["erased_posrate_drop"] = np.mean(pos) if pos else np.nan
    # Control concepts should stay stable under the same edit (NaN if none, e.g. DermaMNIST).
    m["control_bacc_drop"] = (bf(D, "clean_image", g["control"], i)[0] - bf(D, "counterfactual_image", g["control"], i)[0]
                              if g["control"] else np.nan)
    return m


def groups(name, D):
    """Return the scoring group for a dataset. Chance = mean of 1 / number of classes per concept."""
    d = D["data"]
    chance = np.mean([1 / len(np.unique(D["Tn"][c])) for c in D["concepts"]])
    return {name: dict(concepts=D["concepts"], erased=d["erased"], control=d["control"], chance=chance)}


def bootstrap(D, g, rng):
    """Point estimates plus 95% image-level bootstrap CI (low, high) for every metric."""
    point = metrics(D, g, np.arange(D["n"]))
    boots = pd.DataFrame([metrics(D, g, rng.integers(0, D["n"], D["n"])) for _ in range(B)])
    return point, boots.quantile(0.025).to_dict(), boots.quantile(0.975).to_dict(), g


def verdicts(g, m):
    """Pass/fail for the two contamination checks (thresholds from notepad.md)."""
    v, chance = {}, g["chance"]
    # ID-level: id_only near chance, not above majority baseline.
    ch = m["id_bacc"] - chance
    v["id_level"] = "PASS" if ch <= 0.03 and m["acc_lift"] <= 0.02 else "FAIL"
    # Pixel-level: erased concepts drop sharply (control drop is logged but not required).
    r, p = m["erased_recall_drop"], m["erased_posrate_drop"]
    if np.isnan(r) or np.isnan(p):
        v["pixel_level"] = "N/A"
    else:
        v["pixel_level"] = "PASS" if min(r, p) >= 0.5 else "FAIL"
    return v


# --------------------------------------------------------------- figures
# Shared palette: cool = intact/clean, warm = erased/edited, grey = id-only.
COL = dict(id="#9AA0A6", clean="#2C7FB8", chance="#222222",
           recall="#C51B7D", pos="#FDB863", erased="#C51B7D", control="#2C7FB8",
           achromatic="#7F7F7F", edit="#C51B7D", spine="#555555")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]


def save(fig, name):
    """Save a figure as PDF and PNG next to this script."""
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def style_ax(ax):
    """Light grid, no top/right spines, readable tick labels."""
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COL["spine"])
    ax.spines["bottom"].set_color(COL["spine"])
    ax.tick_params(labelsize=10, colors=COL["spine"])


def bold_ty(ax, title, ylabel, title_size=13, label_size=12):
    """Set title and y-axis label in bold (x label stays regular)."""
    ax.set_title(title, fontsize=title_size, pad=8, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=label_size, fontweight="bold")


def errs(R, names, key, scale=1):
    """Asymmetric yerr arrays (lo, hi) across datasets for one metric."""
    lo = [max(R[n][0][key] - R[n][1][key], 0) * scale for n in names]
    hi = [max(R[n][2][key] - R[n][0][key], 0) * scale for n in names]
    return [lo, hi]


def fig_grounding(R, V):
    """ID-level (id vs clean) and pixel-level (erased drops) contamination figure."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    names = list(R)
    x = np.arange(len(names))
    w = 0.34
    ekw = dict(ecolor="#444444", capsize=3, lw=1)

    # Left: ID-level check.
    ax = axes[0]
    style_ax(ax)
    ax.bar(x - w / 2, [R[n][0]["id_bacc"] for n in names], w, color=COL["id"],
           edgecolor="white", linewidth=0.6, label="ID only", zorder=2,
           yerr=errs(R, names, "id_bacc"), error_kw=ekw)
    ax.bar(x + w / 2, [R[n][0]["clean_bacc"] for n in names], w, color=COL["clean"],
           edgecolor="white", linewidth=0.6, label="Clean image", zorder=2,
           yerr=errs(R, names, "clean_bacc"), error_kw=ekw)
    for j, n in enumerate(names):
        ax.hlines(R[n][3]["chance"], j - 0.42, j + 0.42, color=COL["chance"],
                  linestyle="--", linewidth=1.2, zorder=3,
                  label="Chance" if j == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-0.55, len(names) - 0.45)
    bold_ty(ax, "ID-level check", "Balanced accuracy")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncols=1)

    # Right: pixel-level check on erased concepts.
    ax = axes[1]
    style_ax(ax)
    ax.axhspan(50, 115, color="#E8F5E9", zorder=0)  # pass region above threshold
    ax.bar(x - w / 2, [R[n][0]["erased_recall_drop"] * 100 for n in names], w,
           color=COL["recall"], edgecolor="white", linewidth=0.6, label="Recall drop", zorder=2,
           yerr=errs(R, names, "erased_recall_drop", 100), error_kw=ekw)
    ax.bar(x + w / 2, [R[n][0]["erased_posrate_drop"] * 100 for n in names], w,
           color=COL["pos"], edgecolor="white", linewidth=0.6, label="Positive-rate drop", zorder=2,
           yerr=errs(R, names, "erased_posrate_drop", 100), error_kw=ekw)
    ax.axhline(50, color=COL["chance"], linestyle="--", linewidth=1.2, zorder=3,
               label="50% pass threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 115)
    ax.set_xlim(-0.55, len(names) - 0.45)
    bold_ty(ax, "Pixel-level check", "Relative drop (%)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "contamination_grounding")


def fig_per_concept(Ds):
    """Per-concept balanced accuracy: CUB scatter, CelebA dumbbell, DermaMNIST bars."""
    present = [n for n in ["CUB", "CelebA", "DermaMNIST"] if n in Ds]
    fig, axes = plt.subplots(1, len(present), figsize=(5.8 * len(present), 7.2),
                             constrained_layout=True, squeeze=False)
    pc = lambda D, a, c: col_stats(D["Tn"][c], D["Pn"][a][c])[0]
    for name, ax in zip(present, axes[0]):
        D, d = Ds[name], Ds[name]["data"]
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9, colors=COL["spine"])
        if name == "CUB":
            ax.grid(color="#EEEEEE", linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            layers = [
                ("Achromatic color", COL["achromatic"],
                 [c for c in D["concepts"] if c not in d["erased"] + d["control"]], 28, 0.55),
                ("Control (non-color)", COL["control"], d["control"], 36, 0.75),
                ("Erased color", COL["erased"], d["erased"], 42, 0.9),
            ]
            for label, col, sel, size, alpha in layers:
                ax.scatter([pc(D, "clean_image", c) for c in sel],
                           [pc(D, "counterfactual_image", c) for c in sel],
                           s=size, color=col, alpha=alpha, edgecolors="white", linewidths=0.4,
                           zorder=2, label=f"{label} ({len(sel)})")
            ax.plot([0.4, 1], [0.4, 1], color=COL["chance"], linestyle="--", linewidth=1.1, zorder=1)
            ax.set_xlim(0.4, 1.02)
            ax.set_ylim(0.4, 1.02)
            ax.set_xlabel("Clean balanced accuracy", fontsize=10)
            bold_ty(ax, "CUB (112 concepts)", "Grayscale balanced accuracy")
            ax.legend(frameon=False, fontsize=9, loc="upper left")
        elif name == "CelebA":
            ax.grid(axis="x", color="#EEEEEE", linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            cl = pd.Series({c: pc(D, "clean_image", c) for c in D["concepts"]}).sort_values()
            for y, c in enumerate(cl.index):
                cf = pc(D, "counterfactual_image", c)
                ax.plot([cl[c], cf], [y, y], color="#D0D0D0", linewidth=1.2, zorder=1)
                ax.scatter(cl[c], y, color=COL["clean"], s=22, zorder=2,
                           edgecolors="white", linewidths=0.3, label="Clean" if y == 0 else None)
                ax.scatter(cf, y, color=COL["edit"], s=22, zorder=2,
                           edgecolors="white", linewidths=0.3, label="Lower-face mask" if y == 0 else None)
            ax.set_yticks(range(len(cl)))
            ax.set_yticklabels([c.replace("_", " ") for c in cl.index], fontsize=8)
            for t, c in zip(ax.get_yticklabels(), cl.index):
                if c in d["erased"]:
                    t.set_color(COL["erased"])
                    t.set_fontweight("bold")
                elif c in d["control"]:
                    t.set_color(COL["control"])
            ax.axvline(0.5, color=COL["chance"], linestyle="--", linewidth=1.1)
            ax.set_xlabel("Balanced accuracy", fontsize=10)
            ax.set_title("CelebA (red = erased, blue = control)", fontsize=13, pad=8, fontweight="bold")
            ax.legend(frameon=False, fontsize=9, loc="lower right")
            ax.set_xlim(0.45, 1.02)
        else:
            ax.grid(axis="x", color="#EEEEEE", linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            n_c = len(D["concepts"])
            h = 0.24
            arms = [("Clean image", "clean_image", COL["clean"]),
                    ("ID only", "id_only", COL["id"]),
                    ("Center mask", "counterfactual_image", COL["edit"])]
            for k, (lab, a, col) in enumerate(arms):
                ax.barh(np.arange(n_c) + (k - 1) * h, [pc(D, a, c) for c in D["concepts"]],
                        h, color=col, edgecolor="white", linewidth=0.4, label=lab, zorder=2)
            ax.set_yticks(range(n_c))
            ax.set_yticklabels([c.replace("_", " ") for c in D["concepts"]], fontsize=9)
            ax.axvline(0.5, color=COL["chance"], linestyle="--", linewidth=1.1)
            ax.set_xlabel("Balanced accuracy", fontsize=10)
            ax.set_title(f"{name} ({n_c} concepts)", fontsize=13, pad=8, fontweight="bold")
            ax.legend(frameon=False, fontsize=9, loc="upper right")
            ax.set_xlim(0, 0.95)
    save(fig, "per_concept_breakdown")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[], choices=list(C.DATASETS), help="datasets to leave out of results")
    args = ap.parse_args()
    rng = np.random.default_rng(42)
    # Only analyze datasets whose three arms have all been run and that are not excluded.
    Ds = {n: load(n) for n in C.DATASETS if n not in args.exclude and all((C.OUT / f"{n}_{a}.jsonl").exists() for a in ARMS)}
    R, V, rows = {}, {}, []
    for n, D in Ds.items():
        for gname, g in groups(n, D).items():
            R[gname] = bootstrap(D, g, rng)
            point, lo, hi, _ = R[gname]
            V[gname] = verdicts(g, point)
            for k, v in point.items():
                rows.append(dict(group=gname, check="", metric=k, value=v, lo=lo[k], hi=hi[k]))
            for check, v in V[gname].items():
                rows.append(dict(group=gname, check=check, metric="verdict", verdict=v))
    score = pd.DataFrame(rows)
    score.to_csv(C.OUT / "scorecard.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", None)
    print(score[score.metric == "verdict"].pivot(index="group", columns="check", values="verdict"))
    print(score[score.metric != "verdict"].drop(columns=["verdict", "check"], errors="ignore").round(3).to_string(index=False))
    fig_grounding(R, V)
    fig_per_concept(Ds)
