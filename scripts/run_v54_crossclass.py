#!/usr/bin/env python3
"""Phase D (V54): Cross-class leak-free evaluation & export of Contrastive Isomer Discriminator."""
from __future__ import annotations

import argparse
import json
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

FEATURE_SETS = {
    "V54_Forward_Phys": [
        "z_inv_rank", "z_ice", "diff0_ice", "ice_cov_flag", "z_gl", "diff0_gl", "gl_cov_flag",
        "z_ice_gl_prod", "z_ice_gl_min", "z_phys", "excl_gain", "excl_loss", "excl_net",
        "excl_n_peaks", "excl_ce_consist", "excl_pol_agree", "tan_to_g0",
    ],
    "V54_Forward_Phys_Saner": [
        "z_inv_rank", "z_ice", "diff0_ice", "ice_cov_flag", "z_gl", "diff0_gl", "gl_cov_flag",
        "z_ice_gl_prod", "z_ice_gl_min", "z_phys", "excl_gain", "excl_loss", "excl_net",
        "excl_n_peaks", "excl_ce_consist", "excl_pol_agree", "tan_to_g0",
        "z_pub", "z_pub_cos",
    ],
    "V54_Base_NoExclAgree": [
        "z_inv_rank", "z_ice", "diff0_ice", "ice_cov_flag", "z_gl", "diff0_gl", "gl_cov_flag",
        "z_ice_gl_prod", "z_ice_gl_min", "z_phys", "excl_gain", "excl_loss", "excl_net",
        "excl_n_peaks", "tan_to_g0", "z_pub", "z_pub_cos",
    ],
}

COHORTS = {
    "class1": (
        ROOT / "experiments/phase3_runs/p0514_class1",
        ROOT / "data/phase3_cohort/class1_dev/ground_truth.parquet",
    ),
    "class2": (
        ROOT / "experiments/phase3_runs/p0514_dev400",
        ROOT / "data/phase2_cohort/dev_400/ground_truth.parquet",
    ),
    "class3": (
        ROOT / "experiments/phase3_runs/p0514_class3",
        ROOT / "data/phase3_cohort/class3_dev/ground_truth.parquet",
    ),
}

MIXTURES = {
    "25_40_35": {"class1": 0.25, "class2": 0.40, "class3": 0.35},
    "20_50_30": {"class1": 0.20, "class2": 0.50, "class3": 0.30},
    "30_45_25": {"class1": 0.30, "class2": 0.45, "class3": 0.25},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-name", default="v54_features.parquet")
    ap.add_argument("--base-sub-rel", default="stage_submissions/after_cell_27.csv")
    ap.add_argument("--out-dir", default="experiments/phase3_runs/v54_crossclass")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = {}
    gts = {}
    base_csvs = {}
    b0514_res = {}
    for cname, (wdir, gtp) in COHORTS.items():
        fp = wdir / args.feat_name
        assert fp.is_file(), f"Missing {fp}; run build_v54_features.py first"
        d = pd.read_parquet(fp)
        d["cohort"] = cname
        dfs[cname] = d
        gt = pd.read_parquet(gtp)
        gts[cname] = gt
        bsub = wdir / args.base_sub_rel
        if not bsub.is_file():
            bsub = wdir / "submission_pre_icegl2.csv"
        base_csvs[cname] = bsub
        b0514_res[cname] = score_submission(wdir / "submission.csv", gt)

    full = pd.concat(list(dfs.values()), ignore_index=True)
    y = full["is_gt"].to_numpy(dtype=np.float64)
    has_gt = full.groupby(["cohort", "molecule_id", "formula"])["is_gt"].transform("max").to_numpy() > 0
    clusters = full["analogue_cluster"].astype(str).to_numpy()

    summary = {"baseline_0514": {c: {k: v for k, v in b0514_res[c].items() if k != "per_mol"} for c in COHORTS}, "models": {}}

    for fset_name, cols in FEATURE_SETS.items():
        cols_ok = [c for c in cols if c in full.columns]
        X = full[cols_ok].fillna(0.0).to_numpy(dtype=np.float64)
        oof_lr = np.zeros(len(full))
        oof_lgb = np.zeros(len(full))
        for fold, (tr, va) in enumerate(GroupKFold(5).split(X, y, clusters)):
            tr_m = tr[has_gt[tr]]
            sc = StandardScaler()
            lr = LogisticRegression(C=0.05, max_iter=1000).fit(sc.fit_transform(X[tr_m]), y[tr_m])
            oof_lr[va] = lr.decision_function(sc.transform(X[va]))

            tr_df = full.iloc[tr_m].copy()
            tr_df["_idx"] = tr_m
            tr_df = tr_df.sort_values(["cohort", "molecule_id", "formula"])
            gsz = tr_df.groupby(["cohort", "molecule_id", "formula"], sort=False).size().tolist()
            rk = lgb.LGBMRanker(
                n_estimators=100, learning_rate=0.03, num_leaves=7, min_child_samples=25,
                subsample=0.8, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=5.0,
                random_state=42 + fold, n_jobs=4, verbose=-1,
            )
            rk.fit(X[tr_df["_idx"].to_numpy()], y[tr_df["_idx"].to_numpy()].astype(int), group=gsz)
            oof_lgb[va] = rk.predict(X[va])

        for mtype, preds in [("LR", oof_lr), ("LGB", oof_lgb), ("Blend50", 0.5 * oof_lr + 0.5 * oof_lgb)]:
            tag = f"{fset_name}_{mtype}"
            full[f"pred_{tag}"] = preds
            per_c = {}
            for cname in COHORTS:
                sub_df = full[full["cohort"] == cname].copy()
                r = rerank_with_scores(base_csvs[cname], sub_df, f"pred_{tag}", gts[cname], out_dir / f"{tag}_{cname}.csv")
                ci = paired_bootstrap(b0514_res[cname]["per_mol"], r["per_mol"])
                per_c[cname] = {"metrics": {k: v for k, v in r.items() if k != "per_mol"}, "vs_0514": ci}
            mix_s = {mk: round(sum(mw[c] * per_c[c]["metrics"]["mrr25"] for c in mw), 5) for mk, mw in MIXTURES.items()}
            b_mix = {mk: round(sum(mw[c] * b0514_res[c]["mrr25"] for c in mw), 5) for mk, mw in MIXTURES.items()}
            c_line = " | ".join(
                f"{c}:{per_c[c]['metrics']['mrr25']:.5f}({per_c[c]['vs_0514']['delta_mrr']:+.5f},CI={per_c[c]['vs_0514']['ci95']})"
                for c in ("class1", "class2", "class3")
            )
            m_line = " ".join(f"{mk}:{mix_s[mk]:.5f}({mix_s[mk]-b_mix[mk]:+.5f})" for mk in MIXTURES)
            print(f"{tag:30s} | {c_line} || {m_line}", flush=True)
            summary["models"][tag] = {"cohorts": per_c, "mixtures": mix_s, "features": cols_ok}

    # Export final LR weights + LGB booster trained on all 3 dev cohorts for Kaggle notebook cell
    best_cols = [c for c in FEATURE_SETS["V54_Forward_Phys_Saner"] if c in full.columns]
    X_all = full[best_cols].fillna(0.0).to_numpy(dtype=np.float64)
    m_all = has_gt
    sc_all = StandardScaler().fit(X_all[m_all])
    lr_all = LogisticRegression(C=0.05, max_iter=1000).fit(sc_all.transform(X_all[m_all]), y[m_all])
    tr_df = full.loc[m_all, ["cohort", "molecule_id", "formula"]].copy()
    tr_df["_idx"] = np.flatnonzero(m_all)
    tr_df = tr_df.sort_values(["cohort", "molecule_id", "formula"])
    gsz = tr_df.groupby(["cohort", "molecule_id", "formula"], sort=False).size().tolist()
    rk_all = lgb.LGBMRanker(
        n_estimators=100, learning_rate=0.03, num_leaves=7, min_child_samples=25,
        subsample=0.8, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=5.0,
        random_state=42, n_jobs=4, verbose=-1,
    )
    rk_all.fit(X_all[tr_df["_idx"].to_numpy()], y[tr_df["_idx"].to_numpy()].astype(int), group=gsz)
    rk_all.booster_.save_model(str(out_dir / "v54_lgb_ranker.txt"))

    lr_export = {
        "features": best_cols,
        "mean": sc_all.mean_.tolist(),
        "scale": sc_all.scale_.tolist(),
        "coef": lr_all.coef_[0].tolist(),
        "intercept": float(lr_all.intercept_[0]),
    }
    (out_dir / "v54_lr_model.json").write_text(json.dumps(lr_export, indent=2))
    (out_dir / "v54_crossclass_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Exported V54 models + summary -> {out_dir}")


if __name__ == "__main__":
    main()
