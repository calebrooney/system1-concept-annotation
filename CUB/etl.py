import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "CUB_200_2011"
JSON_PATH = Path(__file__).parent / "cvm3y-5hh21.json"


def load_tables():
    """Load the CUB metadata JSON and return flattened tables for exploration."""
    with open(JSON_PATH) as f:
        record = json.load(f)

    # Flatten nested JSON fields into dotted column names.
    flat = pd.json_normalize(record, sep=".")
    # Build one table for each list field in the metadata record.
    creators = pd.json_normalize(
        [c["person_or_org"] for c in record["metadata"]["creators"]], sep="."
    )
    dates = pd.json_normalize(record["metadata"]["dates"], sep=".")
    stats = pd.json_normalize(record["stats"], sep=".")
    return flat, creators, dates, stats


def load_images():
    """Return one row per image: path, class_id, class_name, and split (train/test)."""
    img = pd.read_csv(DATA / "images.txt", sep=" ", header=None, names=["image_id", "path"])
    lab = pd.read_csv(DATA / "image_class_labels.txt", sep=" ", header=None, names=["image_id", "class_id"])
    spl = pd.read_csv(DATA / "train_test_split.txt", sep=" ", header=None, names=["image_id", "is_train"])
    cls = pd.read_csv(DATA / "classes.txt", sep=" ", header=None, names=["class_id", "class_name"])
    df = img.merge(lab).merge(spl).merge(cls)
    df["split"] = df["is_train"].map({1: "train", 0: "test"})
    return df.drop(columns="is_train").sort_values("image_id").reset_index(drop=True)


# Exact 0-based attribute indices from Koh et al. (2020), CUB/generate_new_data.py.
KOH_0BASED_INDICES = [
    1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50,
    51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101,
    106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152,
    153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194,
    196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225, 235, 236,
    238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277,
    283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311,
]
KOH_CONCEPT_IDS = [i + 1 for i in KOH_0BASED_INDICES]


def load_attribute_labels():
    """Return a long table (image_id, attr_id, is_present, certainty) from the raw attribute file."""
    rows = []
    with open(DATA / "attributes" / "image_attribute_labels.txt") as f:
        for line in f:
            # Keep only the first 4 tokens: 606 rows have an extra column.
            t = line.split()[:4]
            if len(t) == 4:
                rows.append((int(t[0]), int(t[1]), int(t[2]), int(t[3])))
    return pd.DataFrame(rows, columns=["image_id", "attr_id", "is_present", "certainty"])


def load_concepts(class_level=True):
    """Return (labels, names): a 0/1 image x 112 concept table and attr_id -> name map.

    Reproduces Koh et al. (2020) (yewsiang/ConceptBottleneck): uses their exact
    112 attribute IDs, excludes only (is_present=0, certainty=1) votes, breaks
    class-level ties in favor of 1, and assigns class-level concept labels by
    default (set class_level=False for raw instance-level labels).
    """
    names = pd.read_csv(HERE / "attributes.txt", sep=" ", header=None, index_col=0)[1]
    raw = load_attribute_labels()
    lab = raw.pivot(index="image_id", columns="attr_id", values="is_present")
    if not class_level:
        return lab[KOH_CONCEPT_IDS], names[KOH_CONCEPT_IDS]

    imgs = load_images()
    cert = raw.pivot(index="image_id", columns="attr_id", values="certainty")
    # Koh et al. skip only "not visible" negatives (is_present == 0 and certainty == 1).
    masked = lab.mask((lab == 0) & (cert == 1))
    cls = imgs.set_index("image_id")["class_id"]
    train = imgs[imgs.split == "train"].image_id
    # Class-level majority vote on train images; ties (>= 0.5) resolve to 1.
    class_attr = (masked.loc[train].groupby(cls[train]).mean() >= 0.5).astype(int)
    labels = class_attr.loc[cls.loc[lab.index], KOH_CONCEPT_IDS]
    labels.index = lab.index
    return labels, names[KOH_CONCEPT_IDS]


if __name__ == "__main__":
    labels, names = load_concepts()
    print(labels.shape, len(load_images()))
    print(names.head())
