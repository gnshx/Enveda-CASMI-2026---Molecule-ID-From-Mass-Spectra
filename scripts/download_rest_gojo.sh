#!/usr/bin/env bash
set -euo pipefail
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)
KAG="/home/gojo/casmi26/.venv_v42/bin/kaggle"

dl_ds() {
  local slug="$1"
  local out="$2"
  mkdir -p "$out"
  if [ -z "$(ls -A "$out" 2>/dev/null)" ]; then
    echo "Downloading $slug -> $out"
    "$KAG" datasets download -d "$slug" -p "$out" --unzip || echo "WARN: failed $slug"
  else
    echo "Already non-empty: $out"
  fi
}

dl_ds "dmitriigluzdov/casmi26-natural-product-knowledge-table" "datasets/kaggle_cache/np_knowledge"
dl_ds "dmitriigluzdov/casmi26-natural-product-panel-benchmark" "datasets/kaggle_cache/np_panel"
dl_ds "metric/rdkit-2026-3-3-wheel" "datasets/kaggle_cache/rdkit_wheel"
dl_ds "ishankarnick/casmi-scorer-x1full" "datasets/kaggle_cache/x1full"
dl_ds "taeyangg4/casmi26-fr3to25-clean" "datasets/kaggle_cache/fr3to25"
dl_ds "taeyangg4/casmi26-extlib-gnps-full" "datasets/kaggle_cache/gnps_full"
dl_ds "samartalwar/casmi-2026-spectral-library-massbankharmonized" "datasets/kaggle_cache/massbank_harm"
dl_ds "ishankarnick/casmi26-vt0" "datasets/kaggle_cache/vt0"
dl_ds "ishankarnick/casmi26-vtlp" "datasets/kaggle_cache/vtlp"
dl_ds "ahmedberatozer/casmi26-iceberg" "datasets/kaggle_cache/iceberg_0514"
dl_ds "ahmedberatozer/casmi26-glacier" "datasets/kaggle_cache/glacier_0514"

# fold-safe-fpnet individual files fallback
mkdir -p datasets/kaggle_cache/fold_safe_fpnet
for f in fpnet_fold0.pt fp_bits.npy MODEL_INPUTS.json SPLIT_AUDIT.json PANEL_REPLAY_PUBLIC.json split.parquet; do
  if [ ! -f "datasets/kaggle_cache/fold_safe_fpnet/$f" ]; then
    "$KAG" datasets download -d "dmitriigluzdov/casmi26-fold-safe-fpnet" -f "$f" -p "datasets/kaggle_cache/fold_safe_fpnet" || true
    [ -f "datasets/kaggle_cache/fold_safe_fpnet/$f.zip" ] && unzip -o -q "datasets/kaggle_cache/fold_safe_fpnet/$f.zip" -d "datasets/kaggle_cache/fold_safe_fpnet" && rm -f "datasets/kaggle_cache/fold_safe_fpnet/$f.zip"
  fi
done

if [ -z "$(ls -A datasets/kaggle_cache/popwenman_v80 2>/dev/null)" ]; then
  mkdir -p datasets/kaggle_cache/popwenman_v80
  echo "Downloading kernel output popwenman/casmi26-scorer-train-v80..."
  "$KAG" kernels output popwenman/casmi26-scorer-train-v80 -p datasets/kaggle_cache/popwenman_v80
fi
echo "ALL_REST_DONE"
