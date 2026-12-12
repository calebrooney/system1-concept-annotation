#!/usr/bin/env bash
# VH-CBM GP arms on cached CLIP embeddings. You run these (local or Kaggle TBD).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"

# Smoke (Shapes3d, one seed, short GP iters, small train slice):
#   $PY -m jevh.train_vhcbm --dataset Shapes3d --arm vhcbm_repro vhcbm_jev \
#       --seed 132 --gp-iters 200 --limit 800 --verbose

# Full sweep (frozen CLIP caches required under results/embeddings/):
#   $PY -m jevh.train_vhcbm --dataset all --arm vhcbm_repro vhcbm_jev \
#       --seed 132 213 312 --gp-iters 8000

# Eval into Table 2:
#   $PY eval_cbm.py --no-dis

echo "Edit this script or run the commands in the comments above."
echo "Smoke example:"
echo "  $PY -m jevh.train_vhcbm --dataset Shapes3d --arm vhcbm_repro vhcbm_jev --seed 132 --gp-iters 200 --limit 800 --verbose"
