from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow imports from workspace dataset folders.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from CelebA import etl as celeba_etl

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


def plot_concept_skew():
    """Generate a 2-panel figure showing test-split concept skew for CUB and CelebA."""
    cub_rates = load_cub_test_rates()
    celeba_rates = load_celeba_test_rates()

    cub_maj = np.maximum(cub_rates, 1 - cub_rates).mean()
    celeba_maj = np.maximum(celeba_rates, 1 - celeba_rates).mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)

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

    fig.savefig(OUT_DIR / "concept_skew.pdf")
    fig.savefig(OUT_DIR / "concept_skew.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot_concept_skew()
