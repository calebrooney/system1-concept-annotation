#!/usr/bin/env bash
# Local: ResNet soft+group then jevh_no_calib+group (all datasets x 3 seeds), then eval.
# CLIP-FT runs on Colab in parallel (see colab/clipft_train.ipynb).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"

echo "=== ResNet soft + group loss ==="
"$PY" train_cbm.py --backbone resnet --targets soft \
  --dataset all --seed 132 213 312 --batch-size 256 --lr 1e-4

echo "=== ResNet jevh_no_calib + group loss ==="
"$PY" train_cbm.py --backbone resnet --targets jevh_no_calib \
  --dataset all --seed 132 213 312 --batch-size 256 --lr 1e-4 \
  --budget-images 340 --expert-mass 0.5

echo "=== eval fast metrics ==="
"$PY" eval_cbm.py --no-dis

echo "=== eval DIS ==="
"$PY" eval_cbm.py --dis-only

echo "=== local done ==="
echo "After Colab CLIP-FT results land in results/cbm/*_clipft_seed*, re-run:"
echo "  $PY eval_cbm.py --no-dis && $PY eval_cbm.py --dis-only"
