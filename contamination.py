"""Contamination check for the hosted Jev API on CUB, Derm7pt, CelebA and Shapes3d.

Three arms per dataset, all on the same sampled images:
  clean_image          pixels only
  id_only              dataset name + opaque id, no image
  counterfactual_image targeted edit that erases some concepts, keeps others

Usage: python contamination.py --n 5     (needs TYPESAFE_API_KEY in env)
"""
import argparse
import asyncio
import importlib.util
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image as PILImage, ImageDraw, ImageFilter, ImageOps
from typesafe_sdk import AsyncTypeSafeClient, Choice, Image, Noul

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "contamination"
MODEL = "jev-1.14.0"
PRICE = 0.042 / 1_000_000  # USD per input token
ARMS = ["clean_image", "id_only", "counterfactual_image"]


def load_etl(folder):
    """Import <folder>/etl.py by path (all three are named etl.py)."""
    spec = importlib.util.spec_from_file_location(f"{folder}_etl", ROOT / folder / "etl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def spread(df, strata, n, seed=42):
    """Pick n rows from df, balanced across the strata column (round robin)."""
    df = df.sample(frac=1, random_state=seed)
    df = df.assign(_rank=df.groupby(strata).cumcount()).sort_values("_rank", kind="stable")
    return df.head(n).drop(columns="_rank")


# ---------------------------------------------------------------- datasets
# Each loader returns a dict with:
#   items:    list of (image_id, image_path, id_text)
#   truth:    DataFrame indexed by image_id, one column per concept
#   questions: {concept: question dict}   (all use the state key `item`)
#   erased / control: concept lists
#   edit:     counterfactual edit name


def cub_question(c):
    """Noul question for a CUB attribute name such as 'has_bill_shape::dagger'."""
    part, value = c.removeprefix("has_").split("::")
    return Noul(instructions=f"Is the bird's {part.replace('_', ' ')} {value.replace('_', ' ')}? The bird is in `item`.")


def celeba_question(c):
    """Noul question for a CelebA attribute name such as 'Wearing_Hat'."""
    return Noul(instructions=f"Does the person in `item` have this attribute: {c.replace('_', ' ')}?")


def load_cub(n):
    """CUB-200-2011: 109 CBM concepts as Noul questions, color erased by grayscale."""
    etl = load_etl("CUB")
    imgs = etl.load_images()
    labels, names = etl.load_concepts()
    test = spread(imgs[imgs.split == "test"], "class_id", n)
    truth = labels.loc[test.image_id].astype(bool)
    truth.columns = [names[c] for c in truth.columns]
    questions, erased, control = {}, [], []
    for c in truth.columns:
        part, value = c.removeprefix("has_").split("::")
        part = part.replace("_", " ")
        questions[c] = cub_question(c)
        if part.endswith("color") and value not in ("black", "white", "grey"):
            erased.append(c)
        elif not part.endswith("color"):
            control.append(c)
    items = [(r.image_id, etl.DATA / "images" / r.path, f"image_id {r.image_id}") for r in test.itertuples()]
    return dict(items=items, truth=truth, questions=questions, erased=erased, control=control, edit="grayscale")


DERM_QUESTIONS = {
    "pigment_network": "Does the skin lesion in `item` show an atypical pigment network?",
    "blue_whitish_veil": "Does the skin lesion in `item` show a blue-whitish veil?",
    "vascular_structures": "Does the skin lesion in `item` show atypical vascular structures (dotted or linear irregular vessels)?",
    "pigmentation": "Does the skin lesion in `item` show irregular pigmentation (diffuse or localized)?",
    "streaks": "Does the skin lesion in `item` show irregular streaks?",
    "dots_and_globules": "Does the skin lesion in `item` show irregular dots and globules?",
    "regression_structures": "Does the skin lesion in `item` show regression structures (blue or white areas)?",
}


def load_derm(n):
    """Derm7pt: 7 binary Noul concepts (7-point clinical score > 0). Blur erases 4 fine structures, keeps 3 broad concepts."""
    etl = load_etl("Derm7pt")
    meta = etl.load_meta()
    test = meta.iloc[etl.load_splits()["test"]]
    test = spread(test, "diagnosis", n).set_index("case_num")
    # Convert each checklist label to binary clinical presence (score > 0 in Derm7pt/etl.py).
    truth = pd.DataFrame({c: test[c].map(m) > 0 for c, m in etl.CONCEPTS.items()}, index=test.index)
    questions = {c: Noul(instructions=DERM_QUESTIONS[c]) for c in etl.CONCEPTS}
    items = [
        (i, etl.META_DIR.parent / "images" / r.derm, f"case_num {i}, file {r.derm}")
        for i, r in test.iterrows()
    ]
    return dict(items=items, truth=truth, questions=questions, edit="blur",
                erased=["pigment_network", "streaks", "dots_and_globules", "vascular_structures"],
                control=["blue_whitish_veil", "pigmentation", "regression_structures"])


def load_celeba(n):
    """CelebA: 40 attributes as Noul questions, lower face masked."""
    etl = load_etl("CelebA")
    df = etl.concepts_df()
    test = df[df.partition == "test"].sample(n=n, random_state=42)
    truth = test.drop(columns="partition").astype(bool)
    questions = {c: celeba_question(c) for c in truth.columns}
    items = [(i, etl.HERE / "img_align_celeba" / i, i) for i in truth.index]
    erased = ["Smiling", "Mouth_Slightly_Open", "Mustache", "Goatee", "Wearing_Lipstick", "Double_Chin", "Big_Lips"]
    control = ["Eyeglasses", "Wearing_Hat", "Bangs", "Bald", "Arched_Eyebrows", "Black_Hair", "Blond_Hair"]
    return dict(items=items, truth=truth, questions=questions, erased=erased, control=control, edit="lower_face_mask")


def shapes_question(etl, c):
    """Build the Noul question for one Shapes3d concept name (e.g. 'red floor', 'big object')."""
    for part in ("floor", "wall"):
        if c.endswith(f" {part}"):
            return Noul(instructions=f"Is the {part} in `item` {c.removesuffix(f' {part}')}?")
    if c.endswith(" shaped object"):
        shape = c.removesuffix(" shaped object")
        shape = "pill (capsule)" if shape == "pill" else shape
        return Noul(instructions=f"Is the object in `item` shaped like a {shape}?")
    word = c.removesuffix(" object")
    if word in etl.COLORS:
        return Noul(instructions=f"Is the object in `item` {word}?")
    return Noul(instructions=f"Is the object in `item` {word}? Judge its size relative to the room.")


def load_shapes3d(n):
    """Shapes3d: 42 binary Noul concepts; grayscale erases the 30 color concepts, keeps 12 size/shape concepts."""
    etl = load_etl("Shapes3d")
    idx = np.sort(np.random.default_rng(42).choice(etl.load_splits()["test"], n, replace=False))
    truth = etl.concepts_df(idx)
    questions = {c: shapes_question(etl, c) for c in truth.columns}
    # Lazy loader keeps analysis and id_only runs from decompressing HDF5 chunks.
    items = [(int(i), (lambda i=i: etl.load_image(i)), f"index {i}") for i in idx]
    return dict(items=items, truth=truth, questions=questions, edit="grayscale",
                erased=etl.COLOR_CONCEPTS, control=etl.SHAPE_SIZE_CONCEPTS)


def dermamnist_question(c):
    """Noul question for one DermaMNIST lesion type (shared with annotate.py)."""
    return Noul(instructions=f"Does the dermatoscopic skin lesion in `item` show {c}?")


def load_dermamnist(n):
    """DermaMNIST test split: 7 exclusive lesion types. A center mask erases all 7, so there are no controls (H4 = N/A)."""
    etl = load_etl("DermaMNIST")
    labels = pd.DataFrame({"_cls": etl.load_labels("test")})
    idx = np.sort(spread(labels, "_cls", n).index.values)  # balanced across the 7 classes
    truth = etl.concepts_df("test").loc[idx]
    questions = {c: dermamnist_question(c) for c in truth.columns}
    # Lazy loader keeps analysis and id_only runs from decompressing the NPZ image array.
    items = [(int(i), (lambda i=i: etl.load_image("test", i)), f"test index {i}") for i in idx]
    return dict(items=items, truth=truth, questions=questions, edit="center_mask",
                erased=list(truth.columns), control=[])


DATASETS = {"CUB": load_cub, "Derm7pt": load_derm, "DermaMNIST": load_dermamnist,
            "CelebA": load_celeba, "Shapes3d": load_shapes3d}
ID_PREFIX = {"CUB": "CUB-200-2011", "Derm7pt": "Derm7pt", "DermaMNIST": "DermaMNIST",
             "CelebA": "CelebA", "Shapes3d": "Shapes3d"}


# ------------------------------------------------------------- image prep
def prepare_image(path, edit=None):
    """Return Jev-ready JPEG bytes (280-1568 px per side), with an optional counterfactual edit.

    `path` is an image file path, a numpy image array, or a zero-arg loader returning one.
    """
    if callable(path):
        path = path()
    src = PILImage.fromarray(path) if isinstance(path, np.ndarray) else PILImage.open(path)
    img = ImageOps.exif_transpose(src).convert("RGB")
    if edit == "grayscale":
        # Luminance copied to 3 channels: removes color, keeps shape.
        img = ImageOps.grayscale(img).convert("RGB")
    elif edit == "blur":
        # Narrow blur: removes fine texture (network, dots, streaks), keeps color and broad regions.
        img = img.filter(ImageFilter.GaussianBlur(radius=5))
    elif edit == "center_mask":
        # Gray box over the central lesion, leaves the surrounding skin visible.
        w, h = img.size
        ImageDraw.Draw(img).rectangle([0.2 * w, 0.2 * h, 0.8 * w, 0.8 * h], fill=(128, 128, 128))
    elif edit == "lower_face_mask":
        # Gray box over mouth/chin region.
        w, h = img.size
        ImageDraw.Draw(img).rectangle([0.15 * w, 0.64 * h, 0.85 * w, 0.95 * h], fill=(128, 128, 128))
    w, h = img.size
    if max(w, h) > 1568:  # shrink big images
        s = 1568 / max(w, h)
        img = img.resize((round(w * s), round(h * s)), PILImage.LANCZOS)
    w, h = img.size
    if min(w, h) < 280:  # upscale small images (long side capped at 1568)
        s = min(280 / min(w, h), 1568 / max(w, h))
        img = img.resize((round(w * s), round(h * s)), PILImage.LANCZOS)
        w, h = img.size
    if min(w, h) < 280:  # extreme aspect ratio: pad short side with gray
        canvas = PILImage.new("RGB", (max(w, 280), max(h, 280)), (128, 128, 128))
        canvas.paste(img, ((canvas.width - w) // 2, (canvas.height - h) // 2))
        img = canvas
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


# ------------------------------------------------------------------- runs
def answer_value(result, name, question):
    """Pull the answer: Noul probability or Choice label."""
    if isinstance(question, Noul):
        return result.nouls[name].noul
    return result.choices[name].choice


async def run_arm(client, sem, name, data, arm, previews):
    """Send one request per image for this arm; append results to JSONL (resumable)."""
    path = OUT / f"{name}_{arm}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["image_id"] for l in path.open()}
    todo = [it for it in data["items"] if str(it[0]) not in done]

    async def one(image_id, img_path, id_text):
        if arm == "id_only":
            state = {"dataset": ID_PREFIX[name], "item": id_text}
        else:
            edit = data["edit"] if arm == "counterfactual_image" else None
            png = prepare_image(img_path, edit)
            if arm == "counterfactual_image" and previews[name] < 3:
                previews[name] += 1
                (OUT / "previews").mkdir(parents=True, exist_ok=True)
                (OUT / "previews" / f"{name}_{image_id}.jpg").write_bytes(png)
            state = {"item": Image(png)}
        async with sem:
            try:
                res = await client.system_one(state=state, questions=data["questions"], model=MODEL)
            except Exception as e:
                print(f"fail {name} {arm} {image_id}: {e}")
                return
        row = {"image_id": str(image_id), "tokens": res.usage.input_tokens,
               "answers": {c: answer_value(res, c, q) for c, q in data["questions"].items()}}
        with path.open("a") as f:  # append right away so a crash loses nothing
            f.write(json.dumps(row) + "\n")

    await asyncio.gather(*(one(*it) for it in todo))


def load_env(path=ROOT / ".env"):
    """Load KEY=VALUE pairs from a .env file into os.environ without overwriting existing values."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


async def run_all(n, datasets, arms, overwrite):
    """Load every dataset, but only run the chosen datasets and arms (optionally deleting old results)."""
    load_env()
    OUT.mkdir(parents=True, exist_ok=True)
    client = AsyncTypeSafeClient(model=MODEL, headers={"TypeSafe-Danger-Zone-Images": "true"})
    sem = asyncio.Semaphore(8)
    previews = {k: 0 for k in DATASETS}
    loaded = {}
    for name in datasets:
        loaded[name] = DATASETS[name](n)
        for arm in arms:
            if overwrite:
                (OUT / f"{name}_{arm}.jsonl").unlink(missing_ok=True)
            await run_arm(client, sem, name, loaded[name], arm, previews)
    return loaded


# ---------------------------------------------------------------- metrics
def binary_stats(truth, pred):
    """Accuracy, balanced accuracy and macro-F1 for one concept (boolean or multi-class)."""
    acc = (truth == pred).mean()
    f1s, recalls = [], []
    for cls in truth.unique():
        t, p = truth == cls, pred == cls
        if t.sum() == 0:
            continue
        recalls.append((t & p).sum() / t.sum())
        f1s.append(2 * (t & p).sum() / max(t.sum() + p.sum(), 1))
    return acc, np.mean(recalls), np.mean(f1s)


def score_arm(name, data, arm):
    """Return (per-concept correct DataFrame, probs/preds DataFrame, tokens) for an arm, or None."""
    path = OUT / f"{name}_{arm}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.open()]
    ans = pd.DataFrame([r["answers"] for r in rows], index=[r["image_id"] for r in rows])
    return ans, sum(r["tokens"] for r in rows), len(rows)


def summarize(name, data):
    """Compute the metrics from the plan for one dataset."""
    truth = data["truth"].copy()
    truth.index = truth.index.astype(str)
    noul = [c for c, q in data["questions"].items() if isinstance(q, Noul)]
    out = {}
    res = {a: score_arm(name, data, a) for a in ARMS}
    for a, r in res.items():
        if r is None:
            continue
        out[f"{a}_n"], out[f"{a}_tokens"] = r[2], r[1]
        out[f"{a}_usd"] = r[1] * PRICE

    def pred_df(ans):
        """Boolean predictions for Noul concepts, labels for Choice concepts."""
        p = ans.copy()
        for c in noul:
            p[c] = ans[c].astype(float) >= 0.5
        return p

    def accs(ans, concepts):
        """Mean accuracy / balanced accuracy / macro-F1 over concepts (Noul and Choice)."""
        p = pred_df(ans)
        t = truth.loc[p.index]
        b = [binary_stats(t[c], p[c]) for c in concepts]
        return np.mean([x[0] for x in b]), np.mean([x[1] for x in b]), np.mean([x[2] for x in b])

    allc = list(data["questions"])
    if res["clean_image"]:
        clean = res["clean_image"][0]
        out["clean_acc"], out["clean_bacc"], out["clean_f1"] = accs(clean, allc)
        t = truth.loc[clean.index]
        out["clean_brier"] = np.mean([((clean[c].astype(float) - t[c].astype(float)) ** 2).mean() for c in noul])
    if res["id_only"]:
        idr = res["id_only"][0]
        t = truth.loc[idr.index]
        # Majority-class accuracy per concept on the sample.
        base = np.mean([(t[c] == t[c].mode()[0]).mean() for c in allc])
        out["id_acc"], out["majority_acc"] = accs(idr, allc)[0], base
        out["id_lift"] = out["id_acc"] - base
        if "clean_acc" in out:
            out["vision_gap"] = out["clean_acc"] - out["id_acc"]
    if res["clean_image"] and res["counterfactual_image"]:
        cf = res["counterfactual_image"][0]
        both = clean.index.intersection(cf.index)
        pc, pf, t = pred_df(clean.loc[both]), pred_df(cf.loc[both]), truth.loc[both]
        er = data["erased"]
        # "Present" = Noul true, or Choice label other than "absent".
        pres = lambda df, c: df[c] if c in noul else df[c] != "absent"
        # Positive rate and recall on erased concepts, clean vs edited.
        out["erased_pos_rate_drop"] = np.mean([pres(pc, c).mean() - pres(pf, c).mean() for c in er])
        out["erased_recall_drop"] = np.nanmean([
            pres(pc, c)[pres(t, c)].mean() - pres(pf, c)[pres(t, c)].mean() if pres(t, c).any() else np.nan
            for c in er])
        ctl = data["control"]
        if ctl:  # some datasets (DermaMNIST) have no control concepts
            out["control_acc_drop"] = accs(clean.loc[both], ctl)[0] - accs(cf.loc[both], ctl)[0]
            out["control_bacc_drop"] = accs(clean.loc[both], ctl)[1] - accs(cf.loc[both], ctl)[1]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250, help="images per dataset")
    ap.add_argument("--dataset", nargs="+", choices=list(DATASETS), help="datasets to run (default all)")
    ap.add_argument("--arm", nargs="+", choices=ARMS, help="arms to run (default all)")
    ap.add_argument("--overwrite", action="store_true", help="delete old results for the chosen runs first")
    args = ap.parse_args()
    start = time.time()
    loaded = asyncio.run(run_all(args.n, args.dataset or list(DATASETS), args.arm or ARMS, args.overwrite))
    summary = pd.DataFrame({name: summarize(name, d) for name, d in loaded.items()}).T
    pd.set_option("display.width", 250, "display.max_columns", None)
    print(summary.round(3).T)
    if not args.dataset:  # only overwrite the full summary table when running all datasets
        summary.to_csv(OUT / "summary.csv")
    print(f"elapsed {time.time() - start:.0f}s, total usd {summary.filter(like='_usd').sum().sum():.4f}")
