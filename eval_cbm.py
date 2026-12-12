"""Evaluate trained Jev-CBM runs and recreate Debole et al. (2026) Table 2 (mean +/- std over seeds).

Reads results/cbm/{dataset}_{targets}_seed{seed}/test_preds.npz (made by train_cbm.py) and writes:
  results/cbm/{run}/metrics.json   cached metrics per run (DIS is slow)
  results/cbm/table2_jevcbm.csv    published rows plus Jev-CBM (soft) and Jev-CBM (hard)
  figures/table2_jevcbm.{png,pdf}  summary figure

Usage:
  python eval_cbm.py              # all metrics (DIS is slow)
  python eval_cbm.py --no-dis     # skip DIS; cache the rest
  python eval_cbm.py --dis-only   # fill in DIS on existing metrics.json caches
  python eval_cbm.py --exclude "JevH-CLIP (unc)" "JevH-CLIP (random)"
  python eval_cbm.py --exclude ablations VLM CBM@ VH JevH
  python eval_cbm.py --no-dis --include VLM FullJev Jev-CBM
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

import contamination as C
from jevh.matrix import JEVH_METHODS
from train_cbm import OUT

FIG_DIR = C.ROOT / "figures"
METRICS = ["F1(Y)", "F1(C)", "ROC_auc(C)", "DIS", "ECCE(C)"]
FAST = [m for m in METRICS if m != "DIS"]
# Bar colors: black baselines, light/dark grey published, red Jev, purple FullJev, blue JevH.
LIGHT_GREY, MID_GREY, DARK_GREY = "#BBBBBB", "#888888", "#555555"
RED, PURPLE, BLUE = "#C44E52", "#8172B3", "#4C72B0"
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
# Ours method labels used by mode_specs below (and by --include / --exclude).
JEV_CBM_LABELS = {
    "Jev-CBM ResNet (soft)", "Jev-CBM ResNet (hard)",
    "Jev-CBM ResNet (soft, group)", "Jev-CBM ResNet (hard, group)",
}
FULLJEV_LABELS = {
    "FullJev-CLIP (softmax)", "FullJev-CLIP (hard)", "FullJev-CLIP (gt)",
    "FullJev-CLIP-FT (soft)",
}
# Shortcuts for --exclude / --include: expand to exact method names.
METHOD_ALIASES = {
    "ablations": {
        f"JevH-CLIP ({m.removeprefix('jevh_')})"
        for m in JEVH_METHODS if m not in ("jevh_unc", "jevh_no_calib")
    },
    "JevH": {
        f"JevH-{tag} ({m.removeprefix('jevh_')})"
        for tag in ("CLIP", "ResNet") for m in JEVH_METHODS
    },
    "Jev-CBM": JEV_CBM_LABELS,
    "FullJev": FULLJEV_LABELS,
    "VLM": {"LaBo", "LF-CBM", "VLG-CBM"},
    "CBM@": {m for methods in PUBLISHED.values() for m in methods if m.startswith("CBM @")},
    "VH": {"VH-CBM CLIP", "VH-CBM DINO"},
}


def expand_methods(tokens):
    """Expand alias or exact method tokens into a set of method names."""
    out = set()
    for tok in tokens:
        out |= METHOD_ALIASES.get(tok, {tok})
    return out


def want_method(label, skip, keep):
    """True if label survives --exclude and optional --include allowlist."""
    if label in skip:
        return False
    return not keep or label in keep


def kuiper(p, t):
    """ECCE-R for one concept: range of the cumulative (outcome - score) curve over probabilities sorted ascending."""
    rng = np.random.default_rng(0)
    p = np.clip(p, 0, 1).astype(np.float64)
    p = np.where(p <= 0, rng.uniform(1e-10, 1e-5, len(p)), p)
    p = np.where(p >= 1, 1 - rng.uniform(1e-10, 1e-5, len(p)), p)
    o = np.argsort(p, kind="stable")
    cum = np.concatenate([[0], np.cumsum(t[o] - p[o]) / len(p)])
    return cum.max() - cum.min()


def dci_disentanglement(z, gt, label=""):
    """DCI disentanglement (Eastwood and Williams 2018): gradient boosting importances, 70/30 split."""
    n = len(z)
    tr = np.random.default_rng(0).permutation(n)[: int(0.7 * n)]
    keep = [j for j in range(gt.shape[1]) if len(np.unique(gt[tr, j])) > 1]  # skip concepts absent from train
    imp = np.zeros((z.shape[1], len(keep)))
    for c, j in enumerate(keep):
        print(f"  DIS {label} concept {c + 1}/{len(keep)}", flush=True)
        imp[:, c] = np.abs(GradientBoostingClassifier().fit(z[tr], gt[tr, j]).feature_importances_)
    per_code = 1 - scipy.stats.entropy(imp.T + 1e-11, base=imp.shape[1])
    return float((per_code * imp.sum(1) / imp.sum()).sum())


def run_metrics(d, compute_dis=True, dis_only=False):
    """Table 2 metrics for one run directory (cached in metrics.json; DIS can be filled in later)."""
    cache = d / "metrics.json"
    m = json.load(cache.open()) if cache.exists() else {}
    need = ["DIS"] if dis_only else (METRICS if compute_dis else FAST)
    if all(k in m for k in need):
        print(f"cached {d.name}", flush=True)
        return m
    r = np.load(d / "test_preds.npz", allow_pickle=True)
    z, gt = r["concept_logits"], r["concept_gt"].astype(int)
    ds_name = next(c for c in ("DermaMNIST", "Shapes3d", "CelebA", "CUB") if d.name.startswith(c + "_"))
    # Group softmax for CLIP / clipft / _grp_ ResNet / JevH; legacy ResNet soft/hard stay sigmoid.
    use_groups = (
        "_clip_" in d.name or "_clipft_" in d.name or "_grp_" in d.name or "_gp_" in d.name
        or "jevh_" in d.name
        or ("backbone" in r.files and "clip" in str(r["backbone"]))
    )
    if use_groups:
        from jevh.loss import logits_to_probs
        prob = logits_to_probs(z, ds_name)
    else:
        prob = 1 / (1 + np.exp(-np.clip(z, -50, 50)))
    k = z.shape[1]
    if not dis_only:
        print(f"metrics {d.name} (n={len(z)}, k={k})", flush=True)
        m.update({
            "F1(Y)": float(f1_score(r["task_gt"], r["task_logits"].argmax(1), average="macro")),
            "F1(C)": float(np.mean([f1_score(gt[:, j], prob[:, j] >= 0.5, average="macro") for j in range(k)])),
            "ROC_auc(C)": float(np.mean(
                [roc_auc_score(gt[:, j], z[:, j]) for j in range(k) if len(np.unique(gt[:, j])) > 1])),
            "ECCE(C)": float(np.mean([kuiper(prob[:, j], gt[:, j]) for j in range(k)])),
        })
    if compute_dis and "DIS" not in m:
        print(f"DIS {d.name} (n={len(z)}, k={k}) ...", flush=True)
        m["DIS"] = dci_disentanglement(z, gt, label=d.name)
    json.dump(m, cache.open("w"))
    return m


def bar_color(method):
    """Color for one method bar: black / light grey / dark grey / red / purple / blue."""
    if method.startswith("CBM @"):
        return "#000000"
    if method in ("LaBo", "LF-CBM", "VLG-CBM"):
        return LIGHT_GREY
    if method.startswith("VH-CBM"):
        return DARK_GREY
    if method.startswith("vhcbm_"):
        return DARK_GREY
    if method.startswith("Jev-CBM"):
        return RED
    if method.startswith("FullJev"):
        return PURPLE
    if method.startswith("JevH"):
        return BLUE
    return MID_GREY


def plot(table):
    """One panel per dataset and metric: bars of mean with std error bars for every method."""
    datasets = list(PUBLISHED)
    fig, axes = plt.subplots(len(datasets), len(METRICS), figsize=(18, 3.2 * len(datasets)), constrained_layout=True)
    for i, ds in enumerate(datasets):
        sub = table[table.dataset == ds].reset_index(drop=True)
        color = [bar_color(m) for m in sub.method]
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


def fmt(mean, std):
    """Format mean +/- std, or n/a when the metric is missing."""
    return "n/a" if pd.isna(mean) else f"{mean:.2f} ± {std:.2f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-dis", action="store_true", help="skip slow DIS; cache the other metrics")
    g.add_argument("--dis-only", action="store_true", help="only compute missing DIS on cached metrics")
    ap.add_argument("--exclude", nargs="+", default=[],
                    help="method names or aliases to drop (ablations, JevH, Jev-CBM, FullJev, VLM, CBM@, VH)")
    ap.add_argument("--include", nargs="+", default=[],
                    help="if set, keep only these method names or aliases (same tokens as --exclude)")
    a = ap.parse_args()
    skip = expand_methods(a.exclude)
    keep = expand_methods(a.include)

    rows = []
    for ds, methods in PUBLISHED.items():
        for method, cells in methods.items():
            if not want_method(method, skip, keep):
                continue
            row = dict(dataset=ds, method=method, n_seeds=3)
            for met, (mean, std) in zip(METRICS, cells):
                row[met], row[met + "_std"] = mean, std
            rows.append(row)
        # tag: legacy | grp | clip | clipft  -> glob under results/cbm/
        mode_specs = (
            [("soft", "legacy", "Jev-CBM ResNet (soft)"),
             ("hard", "legacy", "Jev-CBM ResNet (hard)"),
             ("gt", "legacy", "CBM @100% (ours, GT ResNet)"),
             ("soft", "grp", "Jev-CBM ResNet (soft, group)"),
             ("hard", "grp", "Jev-CBM ResNet (hard, group)"),
             ("soft", "clip", "FullJev-CLIP (softmax)"),
             ("hard", "clip", "FullJev-CLIP (hard)"),
             ("gt", "clip", "FullJev-CLIP (gt)"),
             ("soft", "clipft", "FullJev-CLIP-FT (soft)")]
            + [(m, "clip", f"JevH-CLIP ({m.removeprefix('jevh_')})") for m in JEVH_METHODS]
            + [(m, "grp", f"JevH-ResNet ({m.removeprefix('jevh_')})") for m in JEVH_METHODS]
            + [("vhcbm_repro", "gp", "vhcbm_repro (ours)"),
               ("vhcbm_jev", "gp", "vhcbm_jev (ours)")]
        )
        for mode, tag, label in mode_specs:
            if not want_method(label, skip, keep):
                continue
            if tag == "legacy":
                pat = f"{ds}_{mode}_seed*/test_preds.npz"
                runs = sorted(p for p in OUT.glob(pat)
                              if "_clip_" not in p.parent.name and "_clipft_" not in p.parent.name
                              and "_grp_" not in p.parent.name and "_gp_" not in p.parent.name)
            elif tag == "grp":
                runs = sorted(OUT.glob(f"{ds}_{mode}_grp_seed*/test_preds.npz"))
            elif tag == "clipft":
                runs = sorted(OUT.glob(f"{ds}_{mode}_clipft_seed*/test_preds.npz"))
            elif tag == "gp":
                runs = sorted(OUT.glob(f"{ds}_{mode}_gp_seed*/test_preds.npz"))
            else:
                runs = sorted(OUT.glob(f"{ds}_{mode}_clip_seed*/test_preds.npz"))
            if not runs:
                continue
            print(f"=== {ds} {label}: {len(runs)} runs ===", flush=True)
            ms = pd.DataFrame([
                run_metrics(p.parent, compute_dis=not a.no_dis, dis_only=a.dis_only) for p in runs])
            row = dict(dataset=ds, method=label, n_seeds=len(runs))
            for met in METRICS:
                if met not in ms.columns:
                    row[met], row[met + "_std"] = float("nan"), float("nan")
                else:
                    row[met] = ms[met].mean()
                    row[met + "_std"] = ms[met].std(ddof=1) if len(ms) > 1 else 0.0
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "table2_jevcbm.csv", index=False)
    plot(table)
    show = table[["dataset", "method", "n_seeds"]].copy()
    for met in METRICS:
        show[met] = [fmt(m, s) for m, s in zip(table[met], table[met + "_std"])]
    print(show.to_string(index=False))
