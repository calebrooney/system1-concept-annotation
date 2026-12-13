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
def save(fig, name):
    """Save a figure as PDF and PNG next to this script."""
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=200)
    plt.close(fig)


def err(res, key):
    """Asymmetric error-bar array for a metric from the bootstrap result (value, lo, hi)."""
    v, lo, hi = res[0][key], res[1][key], res[2][key]
    return [[max(v - lo, 0)], [max(hi - v, 0)]]


def fig_grounding(R, V):
    """ID-level (id vs clean) and pixel-level (erased vs control drops) contamination figure."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    names = list(R)
    # Left: ID-level check.
    ax = axes[0]
    for j, n in enumerate(names):
        for off, key, col, lab in [(-0.2, "id_bacc", "#999999", "id_only"), (0.2, "clean_bacc", "#4C72B0", "clean_image")]:
            ax.bar(j + off, R[n][0][key], 0.4, color=col, label=lab if j == 0 else None,
                   yerr=err(R[n], key), capsize=3)
        ax.hlines(R[n][3]["chance"], j - 0.4, j + 0.4, color="black", linestyle="--", linewidth=1,
                  label="chance" if j == 0 else None)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("Balanced accuracy (95% CI)")
    ax.set_ylim(0, 1)
    ax.set_title("ID-level check")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    # Right: pixel-level check (erased drops only; DermaMNIST has no control concepts).
    ax = axes[1]
    bars = [("Recall drop", "erased_recall_drop", "#C44E52"),
            ("Pos. rate drop", "erased_posrate_drop", "#DD8452")]
    for j, n in enumerate(names):
        for k, (lab, key, col) in enumerate(bars):
            ax.bar(j + (k - 0.5) * 0.4, R[n][0][key] * 100, 0.4, color=col,
                   label=lab if j == 0 else None, yerr=np.array(err(R[n], key)) * 100, capsize=2)
    ax.axhline(50, color="black", linestyle="--", linewidth=0.8, label="50% pass threshold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("Relative drop on erased concepts (%)")
    ax.set_title("Pixel-level check")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "contamination_grounding")


def fig_per_concept(Ds):
    """Per-concept balanced accuracy: CUB scatter, CelebA dumbbell, grouped bars for DermaMNIST.

    Only datasets present in Ds get a panel. Optional appendix detail.
    """
    present = [n for n in ["CUB", "CelebA", "DermaMNIST"] if n in Ds]
    fig, axes = plt.subplots(1, len(present), figsize=(5.7 * len(present), 7), constrained_layout=True, squeeze=False)
    pc = lambda D, a, c: col_stats(D["Tn"][c], D["Pn"][a][c])[0]
    for name, ax in zip(present, axes[0]):
        D = Ds[name]
        d = D["data"]
        if name == "CUB":
            for label, col, sel in [("erased color", "#C44E52", d["erased"]), ("control (non-color)", "#4C72B0", d["control"]),
                                    ("achromatic color", "#999999", [c for c in D["concepts"] if c not in d["erased"] + d["control"]])]:
                ax.scatter([pc(D, "clean_image", c) for c in sel], [pc(D, "counterfactual_image", c) for c in sel],
                           s=18, color=col, alpha=0.8, label=f"{label} ({len(sel)})")
            ax.plot([0.4, 1], [0.4, 1], "k--", linewidth=1)
            ax.set(xlabel="clean_image balanced acc", ylabel="counterfactual (grayscale) balanced acc", title="CUB (112 concepts)")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        elif name == "CelebA":
            cl = pd.Series({c: pc(D, "clean_image", c) for c in D["concepts"]}).sort_values()
            for y, c in enumerate(cl.index):
                cf = pc(D, "counterfactual_image", c)
                ax.plot([cl[c], cf], [y, y], color="#bbbbbb", zorder=1)
                ax.scatter(cl[c], y, color="#4C72B0", s=14, zorder=2, label="clean" if y == 0 else None)
                ax.scatter(cf, y, color="#C44E52", s=14, zorder=2, label="lower-face mask" if y == 0 else None)
            ax.set_yticks(range(len(cl)))
            ax.set_yticklabels([c.replace("_", " ") for c in cl.index], fontsize=7)
            for t, c in zip(ax.get_yticklabels(), cl.index):
                t.set_color("#C44E52" if c in d["erased"] else "#4C72B0" if c in d["control"] else "black")
            ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
            ax.set(xlabel="Balanced accuracy", title="CelebA (red label = erased, blue = control)")
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        else:
            n_c = len(D["concepts"])
            for k, (a, col) in enumerate([("clean_image", "#4C72B0"), ("id_only", "#999999"), ("counterfactual_image", "#C44E52")]):
                ax.barh(np.arange(n_c) + (k - 1) * 0.27, [pc(D, a, c) for c in D["concepts"]], 0.27, color=col, label=a)
            ax.set_yticks(range(n_c))
            ax.set_yticklabels([c.replace("_", " ") + (" (erased)" if c in d["erased"] and d["control"] else " (control)" if c in d["control"] else "")
                                for c in D["concepts"]], fontsize=8)
            ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
            ax.set(xlabel="Balanced accuracy", title=f"{name} ({n_c} concepts)")
            ax.legend(frameon=False, fontsize=8, loc="upper right")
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
