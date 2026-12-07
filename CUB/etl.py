import json
from pathlib import Path
import pandas as pd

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


if __name__ == "__main__":
    flat, creators, dates, stats = load_tables()
    print(flat.shape)
    print(flat.T)
    print(creators)
    print(dates)
    print(stats)
