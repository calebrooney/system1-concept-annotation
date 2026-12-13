# Reproduction

This repo trains and evaluates Jev concept-bottleneck models on CUB, CelebA, Shapes3d, and DermaMNIST.

## Setup

1. Create a virtual environment and install packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install typesafe-sdk
```

2. Put your TypeSafe API key in a `.env` file at the repo root only if you plan to re-run annotations. Training and evaluation can use the shipped caches with no API key.

```
TYPESAFE_API_KEY=your_key_here
```

## Cached FullJev annotations

`results/annotations/` already holds the FullJev concept labels used in the paper (89,004 images across the seven train and val splits). Each file is JSONL with one row per image: `image_id`, `tokens`, and `answers` (per-concept probabilities in `[0, 1]`).

| File | Images |
| --- | ---: |
| `CUB_train_fulljev.jsonl` | 5,994 |
| `CelebA_train_fulljev.jsonl` | 25,000 |
| `CelebA_val_fulljev.jsonl` | 1,000 |
| `Shapes3d_train_fulljev.jsonl` | 48,000 |
| `Shapes3d_val_fulljev.jsonl` | 1,000 |
| `DermaMNIST_train_fulljev.jsonl` | 7,007 |
| `DermaMNIST_val_fulljev.jsonl` | 1,003 |

Skip the annotate step below unless you want to regenerate labels. `annotate.py` resumes from these caches and only calls the API for missing image ids.

## Datasets

Download each dataset from the source below, then place the files as listed. DermaMNIST downloads itself on first use.

- [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/): extract `CUB_200_2011` under `CUB/`, and keep `CUB/attributes.txt`
- [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html): put `img_align_celeba/`, `list_attr_celeba.txt`, and `list_eval_partition.txt` under `CelebA/`
- [Shapes3d](https://github.com/google-deepmind/3d-shapes): put `3dshapes.h5` under `Shapes3d/` (or set `SHAPES3D_H5` to its path)
- [DermaMNIST](https://medmnist.com/) (`dermamnist_224.npz` from [Zenodo](https://zenodo.org/records/10519652)): no action needed (`DermaMNIST/etl.py` fetches the file)

## Annotate images with FullJev (optional)

Run only if you need to regenerate or extend the caches. Interrupted runs resume from the JSONL files above. Annotation calls use paid TypeSafe API credits.

```bash
python annotate.py --dataset CUB --split train
python annotate.py --dataset CelebA --split train
python annotate.py --dataset CelebA --split val
python annotate.py --dataset Shapes3d --split train
python annotate.py --dataset Shapes3d --split val
python annotate.py --dataset DermaMNIST --split train
python annotate.py --dataset DermaMNIST --split val
```

Use `--dry-run` to count images and estimate cost with no API calls.

## Evaluate FullJev annotations

```bash
python eval_annotations.py
```

## Train concept bottleneck models

Cache CLIP embeddings, then train CLIP and ResNet runs:

```bash
bash jevh/run_all_clip.sh
bash jevh/run_all_resnet.sh
```

Or train one backbone by hand:

```bash
python -m jevh.embed_clip --dataset all --split all
python train_cbm.py --backbone clip --dataset all --targets soft jevh_no_calib --seed 132 213 312
python train_cbm.py --backbone resnet --dataset all --targets soft jevh_no_calib --seed 132 213 312 --batch-size 256
```

## Evaluate trained models

```bash
python eval_cbm.py --no-dis #disentanglement is not a quick calculation on a laptop
python eval_cbm.py --dis-only
python eval_cbm_leak.py
```

Outputs land in `results/` and `figures/`.

## Contamination check (optional)

```bash
python contamination.py --n 5
```
