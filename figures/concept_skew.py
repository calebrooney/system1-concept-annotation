from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow imports from workspace dataset folders.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from CelebA import etl as celeba_etl
from Derm7pt import etl as derm_etl

OUT_DIR = Path(__file__).resolve().parent


def load_cub_test_rates():
    """Return sorted per-attribute positive rates on the CUB test split."""
    cub_dir = ROOT / "CUB" / "CUB_200_2011"
    splits = pd.read_csv(
        cub_dir / "train_test_split.txt", sep=" ", names=["img_id", "is_train"]
    )
    test_ids = set(splits.loc[splits["is_train"] == 0, "img_id"])

    # Count positive labels per attribute while skipping extra malformed columns.
    pos = {}
    tot = {}
    with open(cub_dir / "attributes" / "image_attribute_labels.txt") as f:
        for line in f:
            parts = line.split()
            img_id = int(parts[0])
            if img_id in test_ids:
                attr_id = int(parts[1])
                pos[attr_id] = pos.get(attr_id, 0) + int(parts[2])
                tot[attr_id] = tot.get(attr_id, 0) + 1

    rates = pd.Series({k: pos[k] / tot[k] for k in pos}).sort_values()
    return rates


def load_celeba_test_rates():
    """Return sorted per-attribute positive rates on the CelebA test split."""
    df = celeba_etl.concepts_df()
    test = df[df["partition"] == "test"].drop(columns=["partition"])
    return test.mean().sort_values()


def load_derm_test_props():
    """Return per-concept class proportions and mean majority accuracy on Derm7pt test."""
    meta = derm_etl.load_meta()
    test = meta.iloc[derm_etl.load_splits()["test"]]
    props = {}
    maj = []
    for col in derm_etl.CONCEPTS:
        vc = test[col].value_counts(normalize=True)
        # Put 'absent' first so each bar starts with the negative class.
        ordered = {}
        if "absent" in vc:
            ordered["absent"] = vc["absent"]
        for k, v in vc.items():
            if k != "absent":
                ordered[k] = v
        props[col] = ordered
        maj.append(vc.iloc[0])
    return props, float(np.mean(maj))


def plot_concept_skew():
    """Generate a 3-panel appendix figure showing test-split concept skew."""
    cub_rates = load_cub_test_rates()
    celeba_rates = load_celeba_test_rates()
    derm_props, derm_maj = load_derm_test_props()

    cub_maj = np.maximum(cub_rates, 1 - cub_rates).mean()
    celeba_maj = np.maximum(celeba_rates, 1 - celeba_rates).mean()

    fig, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)

    # Panel A: CUB sorted positive-rate curve.
    ax = axes[0]
    x = np.arange(1, len(cub_rates) + 1)
    ax.fill_between(x, cub_rates.values, color="#4C72B0", alpha=0.35)
    ax.plot(x, cub_rates.values, color="#4C72B0", linewidth=2)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="50% balanced")
    ax.set_title(f"CUB-200-2011 ({len(cub_rates)} attrs)\nMean majority acc: {cub_maj:.1%}")
    ax.set_xlabel("Attributes (sorted by prevalence)")
    ax.set_ylabel("Test-split positive rate")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False)

    # Panel B: CelebA sorted horizontal bars.
    ax = axes[1]
    y = np.arange(len(celeba_rates))
    ax.barh(y, celeba_rates.values, color="#55A868", height=0.8)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("_", " ") for c in celeba_rates.index], fontsize=7)
    ax.set_title(f"CelebA ({len(celeba_rates)} attrs)\nMean majority acc: {celeba_maj:.1%}")
    ax.set_xlabel("Test-split positive rate")
    ax.set_xlim(0, 1)

    # Panel C: Derm7pt stacked class proportions.
    ax = axes[2]
    cols = list(derm_props.keys())
    palette = ["#D9D9D9", "#C44E52", "#4C72B0", "#55A868", "#8172B2", "#CCB974", "#64B5CD", "#DD8452"]
    for i, col in enumerate(cols):
        left = 0.0
        for j, (label, val) in enumerate(derm_props[col].items()):
            color = palette[0] if label == "absent" else palette[(j % (len(palette) - 1)) + 1]
            ax.barh(i, val, left=left, color=color, edgecolor="white", height=0.65)
            # Label wide segments directly inside the bar.
            if val >= 0.16:
                text_color = "black" if label == "absent" else "white"
                ax.text(
                    left + val / 2, i, f"{label}\n{val:.0%}",
                    ha="center", va="center", fontsize=6.5, color=text_color,
                )
            left += val
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(np.arange(len(cols)))
    ax.set_yticklabels([c.replace("_", " ") for c in cols], fontsize=9)
    ax.set_title(f"Derm7pt ({len(cols)} concepts)\nMean majority acc: {derm_maj:.1%}")
    ax.set_xlabel("Test-split class proportion (gray = absent)")
    ax.set_xlim(0, 1)

    fig.savefig(OUT_DIR / "concept_skew.pdf")
    fig.savefig(OUT_DIR / "concept_skew.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot_concept_skew()
