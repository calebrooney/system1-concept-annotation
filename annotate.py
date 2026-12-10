"""One-time FullJev concept annotation of train/val images (CUB, CelebA, Shapes3d, DermaMNIST).

Each image gets one Jev request with every concept as a Noul question. Raw
probabilities are appended to results/annotations/{dataset}_{split}_fulljev.jsonl,
so an interrupted run resumes without paying again. The test split is never annotated.

Usage (needs TYPESAFE_API_KEY in env or .env):
  python annotate.py --dataset CUB --split train --dry-run     counts and projected cost, no API calls
  python annotate.py --dataset CelebA --split val --limit 20   small real run
  python annotate.py --dataset Shapes3d --split train          full run
"""
import argparse
import asyncio
import json
import time

import contamination as C
from typesafe_sdk import AsyncTypeSafeClient, Image

OUT = C.ROOT / "results" / "annotations"
SPLITS = {
    "CUB": ["train"],
    "CelebA": ["train", "val"],
    "Shapes3d": ["train", "val"],
    "DermaMNIST": ["train", "val"],
}
N_TRAIN, N_VAL = {"CelebA": 25_000, "Shapes3d": 48_000}, 1_000
# Rough input tokens per image for the cost estimate (from clean_image contamination runs).
TOKENS_PER_IMAGE = {"CUB": 3300, "CelebA": 1380, "Shapes3d": 1260, "DermaMNIST": 950}


def get_split(name, split):
    """Return dict(ids, source, questions, truth) for one dataset split.

    ids:       list of image ids (the key in the JSONL file)
    source:    function id -> image file path or numpy array
    questions: {concept: Noul question}
    truth:     bool DataFrame (index = ids, one column per concept)
    """
    if split not in SPLITS[name]:
        raise SystemExit(f"{name} supports splits {SPLITS[name]}, not '{split}'")
    etl = C.load_etl(name)
    if name == "CUB":
        # All 5,994 official train images; concept labels follow Koh et al. (2020).
        imgs = etl.load_images()
        train = imgs[imgs.split == "train"].set_index("image_id")
        labels, names = etl.load_concepts()
        truth = labels.loc[train.index].astype(bool)
        truth.columns = [names[c] for c in truth.columns]
        questions = {c: C.cub_question(c) for c in truth.columns}
        source = lambda i: etl.DATA / "images" / train.loc[i, "path"]
    elif name == "CelebA":
        # 25k train and 1k val images drawn with a fixed seed; the 39 concepts exclude Male (the task label).
        df = etl.concepts_df()
        part, n = ("train", N_TRAIN["CelebA"]) if split == "train" else ("valid", N_VAL)
        rows = df[df.partition == part].sample(n=n, random_state=42).sort_index()
        truth = rows.drop(columns=["partition", "Male"]).astype(bool)
        questions = {c: C.celeba_question(c) for c in truth.columns}
        source = lambda i: etl.HERE / "img_align_celeba" / i
    elif name == "Shapes3d":
        # Shapes3d: 48k train images and the first 1k of the 5k val images.
        idx = etl.load_splits()["train" if split == "train" else "val"]
        idx = idx[:N_TRAIN["Shapes3d"] if split == "train" else N_VAL]
        truth = etl.concepts_df(idx)
        questions = {c: C.shapes_question(etl, c) for c in truth.columns}
        source = etl.load_image
    else:
        # DermaMNIST (224x224): official 7,007 train and 1,003 val splits with 7 one-hot lesion concepts.
        truth = etl.concepts_df(split)
        questions = {c: C.dermamnist_question(c) for c in truth.columns}
        source = lambda i: etl.load_image(split, i)
    return dict(ids=list(truth.index), source=source, questions=questions, truth=truth)


def out_path(name, split):
    """Path of the cache file for one dataset split."""
    return OUT / f"{name}_{split}_fulljev.jsonl"


async def run(name, split, limit, concurrency, dry_run):
    """Annotate the images that are not yet in the cache file."""
    data = get_split(name, split)
    path = out_path(name, split)
    done = {json.loads(line)["image_id"] for line in path.open()} if path.exists() else set()
    todo = [i for i in data["ids"] if str(i) not in done]
    if limit:
        todo = todo[:limit]
    est = len(todo) * TOKENS_PER_IMAGE[name] * C.PRICE
    print(f"{name} {split}: {len(data['ids'])} images, {len(done)} cached, {len(todo)} to run, "
          f"{len(data['questions'])} concepts, projected cost ~${est:.2f}")
    if dry_run or not todo:
        return
    C.load_env()
    OUT.mkdir(parents=True, exist_ok=True)
    client = AsyncTypeSafeClient(model=C.MODEL, headers={"TypeSafe-Danger-Zone-Images": "true"})
    sem = asyncio.Semaphore(concurrency)
    count = {"ok": 0, "fail": 0}

    async def one(image_id):
        async with sem:  # prepare the image inside the semaphore to keep memory low
            png = C.prepare_image(data["source"](image_id))
            try:
                res = await client.system_one(state={"item": Image(png)}, questions=data["questions"], model=C.MODEL)
            except Exception as e:
                count["fail"] += 1
                print(f"fail {name} {split} {image_id}: {e}")
                return
        row = {"image_id": str(image_id), "tokens": res.usage.input_tokens,
               "answers": {c: C.answer_value(res, c, q) for c, q in data["questions"].items()}}
        with path.open("a") as f:  # append right away so a crash loses nothing
            f.write(json.dumps(row) + "\n")
        count["ok"] += 1
        if count["ok"] % 500 == 0:
            print(f"{count['ok']}/{len(todo)} done")

    start = time.time()
    await asyncio.gather(*(one(i) for i in todo))
    print(f"finished {count['ok']} ok, {count['fail']} failed in {time.time() - start:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(SPLITS))
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--limit", type=int, help="annotate at most this many images")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel requests")
    ap.add_argument("--dry-run", action="store_true", help="print counts and projected cost, no API calls")
    a = ap.parse_args()
    asyncio.run(run(a.dataset, a.split, a.limit, a.concurrency, a.dry_run))
