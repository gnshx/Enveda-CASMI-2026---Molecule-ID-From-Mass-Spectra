#!/usr/bin/env bash
set -euo pipefail
cd /home/sukuna/Desktop/Enveda-CASMI-2026---Molecule-ID-From-Mass-Spectra
CACHE="experiments/phase2_runs/_cache_lockbox"
GL_IN="$CACHE/gl_779613e72dcc2278.in.json"
GL_OUT="$CACHE/gl_779613e72dcc2278.json"

echo "=== 1. PRECOMPUTE LOCKBOX GLACIER $(date -u) ==="
if [ ! -f "${GL_OUT}.meta.json" ] || ! grep -q "\"status\": \"ok\"" "${GL_OUT}.meta.json"; then
  .venv_v42/bin/python -u datasets/kaggle_cache/v4g_assets/casmi26-glacier/gl_runner.py \
    datasets/kaggle_cache/v4g_assets/casmi26-glacier \
    "$GL_IN" "$GL_OUT" \
    --device cuda --budget 1800 \
    --site experiments/phase2_runs/v52_lockbox/ice_site
fi
cat "${GL_OUT}.meta.json" || true
echo ""

echo "=== 2. RUN V52 LOCKBOX $(date -u) ==="
.venv_v42/bin/python -u scripts/run_phase2_local.py \
  --notebook deploy_kernel_v52/casmi26-v52-complementary-fusion.ipynb \
  --local-input datasets/local_kaggle_input/lockbox_pub0511 \
  --workdir experiments/phase2_runs/v52_lockbox \
  --clean --reuse-eng "$CACHE/eng_lists.json" --reuse-pc "$CACHE/pc_lists.json"
echo "=== DONE V52 LOCKBOX $(date -u) ==="

echo "=== 3. RUN PUB0511 LOCKBOX $(date -u) ==="
.venv_v42/bin/python -u scripts/run_phase2_local.py \
  --notebook public_baselines/ozertuu_peaks/casmi26-from-peaks-to-structures.ipynb \
  --local-input datasets/local_kaggle_input/lockbox_pub0511 \
  --workdir experiments/phase2_runs/pub0511_lockbox \
  --clean --reuse-eng "$CACHE/eng_lists.json" --reuse-pc "$CACHE/pc_lists.json"
echo "=== ALL_LOCKBOX_EVAL_DONE $(date -u) ==="
