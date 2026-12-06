#!/usr/bin/env python3
"""Audit spec2mol and vtlp leakage against saner_val / dev_400 / class3_dev / lockbox."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KC = ROOT / "datasets/kaggle_cache"
V4G = KC / "v4g_assets"

gt_dev = set(pd.read_parquet(ROOT / "data/phase2_cohort/dev_400/ground_truth.parquet")["canon_ik14"].astype(str))
gt_lock = set(pd.read_parquet(ROOT / "data/phase2_cohort/lockbox/ground_truth.parquet")["canon_ik14"].astype(str))
gt_c3 = set(pd.read_parquet(ROOT / "data/phase3_cohort/class3_dev/ground_truth.parquet")["canon_ik14"].astype(str))
gt_c1 = set(pd.read_parquet(ROOT / "data/phase3_cohort/class1_dev/ground_truth.parquet")["canon_ik14"].astype(str))

ts = pd.read_parquet(V4G / "casmi26-v2-pool/train_structs.parquet")
held_sids = set(np.load(V4G / "casmi26-spec2mol/held_out_sids.npy").astype(int).tolist())
# Per casmi26-spec2mol/TRAINING.md: held out are row%20==0 or in held_out_sids; all other rows in train_structs were trained!
unseen_mask = (np.arange(len(ts)) % 20 == 0) | ts.index.isin(held_sids)
trained_iks = set(ts.loc[~unseen_mask, "key"].astype(str)) | set(ts.loc[~unseen_mask, "inchikey14"].astype(str))

for name, s in [("dev_400", gt_dev), ("lockbox", gt_lock), ("class3_dev", gt_c3), ("class1_dev", gt_c1)]:
    overlap = len(s & trained_iks)
    print(f"spec2mol trained-overlap on {name:12s}: {overlap}/{len(s)} ({100*overlap/max(len(s),1):.1f}%)")
