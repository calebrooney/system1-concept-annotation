from pathlib import Path
import pandas as pd

META_DIR = Path(__file__).parent / "release_v0" / "meta"

# Map each 7-point checklist concept label to its diagnostic score.
CONCEPTS = {
    "pigment_network": {"absent": 0, "typical": 0, "atypical": 2},
    "blue_whitish_veil": {"absent": 0, "present": 2},
    "vascular_structures": {
        "absent": 0, "arborizing": 0, "comma": 0, "hairpin": 0,
        "within regression": 0, "wreath": 0, "dotted": 2, "linear irregular": 2,
    },
    "pigmentation": {
        "absent": 0, "diffuse regular": 0, "localized regular": 0,
        "diffuse irregular": 1, "localized irregular": 1,
    },
    "streaks": {"absent": 0, "regular": 0, "irregular": 1},
    "dots_and_globules": {"absent": 0, "regular": 0, "irregular": 1},
    "regression_structures": {
        "absent": 0, "blue areas": 1, "white areas": 1, "combinations": 1,
    },
}


def load_meta():
    """Return the Derm7pt metadata table with one row per case."""
    return pd.read_csv(META_DIR / "meta.csv")


def load_splits():
    """Return a dict of row index lists for the train, valid, and test splits."""
    return {
        name: pd.read_csv(META_DIR / f"{name}_indexes.csv")["indexes"].tolist()
        for name in ("train", "valid", "test")
    }


def concepts_df():
    """Return the seven checklist concept columns and diagnosis for each case."""
    meta = load_meta()
    return meta[list(CONCEPTS) + ["diagnosis"]].copy()


def concept_scores_df():
    """Return numeric 7-point scores for each concept and the total score."""
    meta = load_meta()
    # Replace each string concept label with its diagnostic score.
    scores = pd.DataFrame({col: meta[col].map(m) for col, m in CONCEPTS.items()})
    scores["total_7pt_score"] = scores.sum(axis=1)
    return scores


if __name__ == "__main__":
    meta = load_meta()
    print(meta.shape)
    print(meta.columns.tolist())
    print(concepts_df().head())
    print(concept_scores_df().head())
    print({k: len(v) for k, v in load_splits().items()})
