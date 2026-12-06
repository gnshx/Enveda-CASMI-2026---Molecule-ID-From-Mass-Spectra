#!/usr/bin/env python3
"""Check LGBMRanker feature importances and Pure Forward+Phys+Saner generalization on dev_400."""
import sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import paired_bootstrap, score_submission
from train_eval_v54 import rerank_with_scores

w = ROOT / "experiments/phase3_runs/p0514_dev400"
df = pd.read_parquet(w / "v54_features_c27.parquet")
gt = pd.read_parquet(ROOT / "data/phase2_cohort/dev_400/ground_truth.parquet")
res_0514 = score_submission(w / "submission.csv", gt)
has_gt = df.groupby(["molecule_id", "formula"])["is_gt"].transform("max").to_numpy() > 0
y = df["is_gt"].to_numpy()
groups = df["analogue_cluster"].astype(str).to_numpy()

SUBSETS = {
    "1_Forward_Phys_Only": [
        "z_inv_rank", "z_ice", "diff0_ice", "ice_cov_flag", "z_gl", "diff0_gl", "gl_cov_flag",
        "z_ice_gl_prod", "z_ice_gl_min", "z_phys", "excl_gain", "excl_loss", "excl_net", "excl_n_peaks", "tan_to_g0"
    ],
    "2_+Saner_Neural": [
        "z_inv_rank", "z_ice", "diff0_ice", "ice_cov_flag", "z_gl", "diff0_gl", "gl_cov_flag",
        "z_ice_gl_prod", "z_ice_gl_min", "z_phys", "excl_gain", "excl_loss", "excl_net", "excl_n_peaks", "tan_to_g0",
        "z_pub", "z_pub_cos"
    ],
    "3_+Ours_Neural": [
        "z_inv_rank", "z_ice", "diff0_ice", "ice_cov_flag", "z_gl", "diff0_gl", "gl_cov_flag",
        "z_ice_gl_prod", "z_ice_gl_min", "z_phys", "excl_gain", "excl_loss", "excl_net", "excl_n_peaks", "tan_to_g0",
        "z_pub", "z_pub_cos", "z_ours", "z_ours_cos", "diff0_ours"
    ],
}

for name, cols in SUBSETS.items():
    X = df[cols].fillna(0.0).to_numpy(dtype=np.float64)
    oof_lgb = np.zeros(len(df))
    oof_lr = np.zeros(len(df))
    imps = np.zeros(len(cols))
    for fold, (tr, va) in enumerate(GroupKFold(5).split(X, y, groups)):
        tr_m = tr[has_gt[tr]]
        sc = StandardScaler()
        lr = LogisticRegression(C=0.05, max_iter=1000).fit(sc.fit_transform(X[tr_m]), y[tr_m])
        oof_lr[va] = lr.decision_function(sc.transform(X[va]))

        tr_df = df.iloc[tr_m].copy()
        tr_df["_idx"] = tr_m
        tr_df = tr_df.sort_values(["molecule_id", "formula"])
        gsz = tr_df.groupby(["molecule_id", "formula"], sort=False).size().tolist()
        rk = lgb.LGBMRanker(
            n_estimators=100, learning_rate=0.03, num_leaves=7, min_child_samples=25,
            subsample=0.8, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=5.0,
            random_state=42 + fold, verbose=-1
        )
        rk.fit(X[tr_df["_idx"].to_numpy()], y[tr_df["_idx"].to_numpy()].astype(int), group=gsz)
        oof_lgb[va] = rk.predict(X[va])
        imps += rk.feature_importances_ / 5.0

    for mname, arr in [("LR", oof_lr), ("LGB", oof_lgb)]:
        df["oof_tmp"] = arr
        r = rerank_with_scores(w / "stage_submissions/after_cell_27.csv", df, "oof_tmp", gt, Path("/tmp/v54_aud.csv"))
        ci = paired_bootstrap(res_0514["per_mol"], r["per_mol"])
        print(f"{name:22s} {mname:3s}: MRR={r['mrr25']:.5f} R@1={r['r1']:.4f} R@5={r['r5']:.4f} sf={r['same_fm_miss_of_top25_hits']:3d} | d={ci['delta_mrr']:+.5f} CI={ci['ci95']} (+{ci['improved_mols']}/-{ci['regressed_mols']})")
    top_i = sorted(zip(cols, imps.tolist()), key=lambda kv: -kv[1])[:8]
    print("   LGB top split features:", [(k, round(v, 1)) for k, v in top_i])
