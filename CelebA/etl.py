from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent


def load_attributes():
    """Return a DataFrame of 40 binary concept labels indexed by image name."""
    # Line 1 holds the row count and line 2 holds the column names.
    df = pd.read_csv(HERE / "list_attr_celeba.txt", sep=r"\s+", skiprows=1)
    # Convert -1 values to 0 so every concept uses 0 or 1.
    return df.replace(-1, 0)


def load_partition():
    """Return a DataFrame that maps each image name to its dataset split."""
    df = pd.read_csv(
        HERE / "list_eval_partition.txt",
        sep=r"\s+",
        header=None,
        names=["image_id", "partition"],
    ).set_index("image_id")
    # Replace split numbers with readable split names.
    df["partition"] = df["partition"].map({0: "train", 1: "valid", 2: "test"})
    return df


def concepts_df():
    """Return the per-image concept labels joined with their dataset split."""
    return load_attributes().join(load_partition())


if __name__ == "__main__":
    attrs = load_attributes()
    print(attrs.shape)
    print(attrs.columns.tolist())
    print(attrs.head())
    print(load_partition()["partition"].value_counts())
