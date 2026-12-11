#!/usr/bin/env bash
# Cache any missing CLIP embeddings, then train FullJev-CLIP (soft) + all JevH-CLIP ablations
# on every dataset x 3 seeds. Stops on patience + min_delta (no epoch cap). Skips finished runs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"

echo "=== CLIP embeddings (skip existing) ==="
"$PY" -m jevh.embed_clip --dataset all --split all

echo "=== CLIP training: soft + JevH ablations ==="
"$PY" -m jevh.train_cbl \
  --dataset all \
  --targets soft jevh_unc jevh_no_calib jevh_no_upweight jevh_random jevh_oracle_error \
  --seed 132 213 312 \
  --budget-images 340 \
  --expert-mass 0.5 \
  --patience 8 \
  --min-delta 5e-4 \
  --batch-size 4096 \
  --lr 1e-3

echo "=== done ==="
echo "Evaluate with: $PY eval_cbm.py --no-dis"
