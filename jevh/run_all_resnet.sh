#!/usr/bin/env bash
# Train ResNet group-loss FullJev (soft) + JevH (jevh_no_calib) on every dataset x 3 seeds,
# then cache fast Table 2 metrics, then fill DIS. Skips finished train dirs.
# Safe to start while a separate CLIP --dis-only job is still running: training is long,
# and the final --dis-only here waits until that training finishes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"

echo "=== ResNet training: soft + jevh_no_calib (group loss -> *_grp_seed*) ==="
"$PY" train_cbm.py \
  --backbone resnet \
  --dataset all \
  --targets soft jevh_no_calib \
  --seed 132 213 312 \
  --budget-images 340 \
  --expert-mass 0.5 \
  --patience 8 \
  --min-delta 5e-4 \
  --batch-size 256

echo "=== eval: fast metrics (no DIS) ==="
"$PY" eval_cbm.py --no-dis

echo "=== eval: DIS only (fills missing DIS on all cached runs) ==="
"$PY" eval_cbm.py --dis-only

echo "=== done ==="
