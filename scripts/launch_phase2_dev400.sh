#!/usr/bin/env bash
set -euo pipefail
cd /home/sukuna/Desktop/Enveda-CASMI-2026---Molecule-ID-From-Mass-Spectra
CACHE="experiments/phase2_runs/_cache_dev400"

echo "=== START V42 DEV_400 GPU $(date -u) ==="
.venv_v42/bin/python -u scripts/run_phase2_local.py \
  --notebook deploy_kernel_v42/casmi26-v4n-engine-fusion-union-lb-0-399.ipynb \
  --local-input datasets/local_kaggle_input/dev_400_v42 \
  --workdir experiments/phase2_runs/v42_dev400 \
  --clean --reuse-eng "$CACHE/eng_lists.json" --reuse-pc "$CACHE/pc_lists.json"
echo "=== DONE V42 DEV_400 $(date -u) ==="

echo "=== START PUB0511 DEV_400 GPU $(date -u) ==="
.venv_v42/bin/python -u scripts/run_phase2_local.py \
  --notebook public_baselines/ozertuu_peaks/casmi26-from-peaks-to-structures.ipynb \
  --local-input datasets/local_kaggle_input/dev_400_pub0511 \
  --workdir experiments/phase2_runs/pub0511_dev400 \
  --clean --reuse-eng "$CACHE/eng_lists.json" --reuse-pc "$CACHE/pc_lists.json"
echo "=== ALL_PHASE2_DEV400_DONE $(date -u) ==="
