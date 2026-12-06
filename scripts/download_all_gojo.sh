#!/usr/bin/env bash
set -euo pipefail
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)
KAG="/home/gojo/casmi26/.venv_v42/bin/kaggle"

echo "[1/19] Competition data..."
if [ ! -f data/train.parquet ]; then
  "$KAG" competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data
  unzip -o -q data/enveda-CASMI26-molecule-id-mass-spectra.zip -d data
  rm -f data/enveda-CASMI26-molecule-id-mass-spectra.zip
fi

dl_ds() {
  local slug="$1"
  local out="$2"
  mkdir -p "$out"
  if [ -z "$(ls -A "$out" 2>/dev/null)" ]; then
    echo "Downloading $slug -> $out"
    "$KAG" datasets download -d "$slug" -p "$out" --unzip
  else
    echo "Already non-empty: $out"
  fi
}

dl_ds "sanpier/casmi-spectrum-model-v1" "datasets/saner_model"
dl_ds "bgunshui/casmi26-scorer-v2-model" "datasets/scorer_v2"
dl_ds "sanpier/catalogue-experiment-saner" "datasets/catalogue_saner"
dl_ds "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets" "datasets/kaggle_cache/v4g_assets"
dl_ds "dmitriigluzdov/casmi26-pubchem-popularity-prior" "datasets/kaggle_cache/pubchem_prior"
dl_ds "dmitriigluzdov/casmi26-fold-safe-fpnet" "datasets/kaggle_cache/fold_safe_fpnet"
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

if [ -z "$(ls -A datasets/kaggle_cache/popwenman_v80 2>/dev/null)" ]; then
  mkdir -p datasets/kaggle_cache/popwenman_v80
  echo "Downloading kernel output popwenman/casmi26-scorer-train-v80..."
  "$KAG" kernels output popwenman/casmi26-scorer-train-v80 -p datasets/kaggle_cache/popwenman_v80
fi
echo "ALL_GOJO_DOWNLOADS_DONE"
