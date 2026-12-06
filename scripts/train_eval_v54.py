#!/usr/bin/env python3
"""Train and evaluate leak-free Phase D (V54) contrastive same-formula isomer discriminator."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import paired_bootstrap, score_submission

FEATURE_COLS = [
    "z_inv_rank",
    "z_ice",
    "diff0_ice",
    "ice_cov_flag",
    "z_gl",
    "diff0_gl",
    "gl_cov_flag",
    "z_ice_gl_prod",
    "z_ice_gl_min",
    "z_pub",
    "z_pub_cos",
    "z_ours",
    "z_ours_cos",
    "diff0_ours",
    "z_phys",
    "excl_gain",
    "excl_loss",
    "excl_net",
    "excl_n_peaks",
    "tan_to_g0",
    "d_logp",
    "d_tpsa",
    "d_hbd",
    "d_hba",
    "d_arom",
    "d_fsp3",
]


def rerank_with_scores(base_csv: Path, feat_df: pd.DataFrame, score_col: str, gt_df: pd.DataFrame, out_csv: Path) -> dict:
    df_sub = pd.read_csv(base_csv, dtype=str, keep_default_na=False)
    mids = list(df_sub.molecule_id)
    base_map = {str(m): [t.strip() for t in s.split(";") if t.strip()][:25] for m, s in zip(df_sub.molecule_id, df_sub.smiles)}

    sc_map = {}
    grp_map = {}
    for r in feat_df.itertuples():
        mid = str(r.molecule_id)
        sc_map[(mid, int(r.rank))] = float(getattr(r, score_col))
        grp_map.setdefault(mid, {}).setdefault(str(r.formula), []).append(int(r.rank))

    out_rows = []
    for mid in mids:
        smis = list(base_map.get(mid, [])[:25])
        fms = grp_map.get(mid, {})
        if not fms or len(smis) < 2:
            out_rows.append(";".join(smis))
            continue
        order = list(range(len(smis)))
        for fm, ranks in fms.items():
            idxs = [rk - 1 for rk in sorted(ranks) if 0 <= rk - 1 < len(smis)]
            if len(idxs) < 2:
                continue
            vals = np.array([sc_map.get((mid, rk + 1), -1e9) for rk in idxs], dtype=np.float64)
            new_idxs = [idxs[k] for k in sorted(range(len(idxs)), key=lambda k: (-vals[k], k))]
            for slot, src in zip(idxs, new_idxs):
                order[slot] = src
        out_rows.append(";".join([smis[i] for i in order]))

    pd.DataFrame({"molecule_id": mids, "smiles": out_rows}).to_csv(out_csv, index=False)
    return score_submission(out_csv, gt_df)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-parquet", required=True)
    ap.add_argument("--base-csv", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--baseline-0514-csv", required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_df = pd.read_parquet(ROOT / args.feat_parquet if not Path(args.feat_parquet).is_absolute() else Path(args.feat_parquet))
    gt_df = pd.read_parquet(ROOT / args.gt if not Path(args.gt).is_absolute() else Path(args.gt))
    base_csv = ROOT / args.base_csv if not Path(args.base_csv).is_absolute() else Path(args.base_csv)
    b0514_csv = ROOT / args.baseline_0514_csv if not Path(args.baseline_0514_csv).is_absolute() else Path(args.baseline_0514_csv)

    X = feat_df[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    y = feat_df["is_gt"].to_numpy(dtype=np.float64)
    groups = feat_df["analogue_cluster"].astype(str).to_numpy()
    has_gt = feat_df.groupby(["molecule_id", "formula"])["is_gt"].transform("max").to_numpy() > 0

    gkf = GroupKFold(n_splits=args.n_folds)
    oof_lr = np.zeros(len(feat_df), dtype=np.float64)
    oof_ridge = np.zeros(len(feat_df), dtype=np.float64)
    oof_lgb = np.zeros(len(feat_df), dtype=np.float64)
    coefs_lr = []

    try:
        import lightgbm as lgb
        have_lgb = True
    except Exception:
        have_lgb = False

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        tr_m = tr[has_gt[tr]]
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr_m])
        Xva = scaler.transform(X[va])

        lr = LogisticRegression(C=0.05, max_iter=1000)
        lr.fit(Xtr, y[tr_m])
        oof_lr[va] = lr.decision_function(Xva)
        coefs_lr.append(lr.coef_[0])

        rg = Ridge(alpha=50.0)
        rg.fit(Xtr, y[tr_m])
        oof_ridge[va] = rg.predict(Xva)

        if have_lgb:
            tr_df = feat_df.iloc[tr_m].copy()
            tr_df["_idx"] = tr_m
            tr_df = tr_df.sort_values(["molecule_id", "formula"])
            grp_sizes = tr_df.groupby(["molecule_id", "formula"], sort=False).size().tolist()
            ranker = lgb.LGBMRanker(
                n_estimators=100,
                learning_rate=0.03,
                num_leaves=7,
                min_child_samples=25,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=42 + fold,
                verbose=-1,
            )
            ranker.fit(X[tr_df["_idx"].to_numpy()], y[tr_df["_idx"].to_numpy()].astype(int), group=grp_sizes)
            oof_lgb[va] = ranker.predict(X[va])

    feat_df["pred_lr"] = oof_lr
    feat_df["pred_ridge"] = oof_ridge
    feat_df["pred_lgb"] = oof_lgb
    feat_df["pred_blend"] = 0.6 * oof_lr + 0.4 * oof_lgb if have_lgb else oof_lr

    res_base = score_submission(base_csv, gt_df)
    res_0514 = score_submission(b0514_csv, gt_df)
    print(f"Base (pre-rerank)    MRR={res_base['mrr25']:.5f} R@1={res_base['r1']:.4f} R@5={res_base['r5']:.4f}")
    print(f"Baseline 0.514       MRR={res_0514['mrr25']:.5f} R@1={res_0514['r1']:.4f} R@5={res_0514['r5']:.4f}")

    summary = {"base": {k: v for k, v in res_base.items() if k != "per_mol"}, "b0514": {k: v for k, v in res_0514.items() if k != "per_mol"}, "models": {}}
    cols_to_eval = ["pred_lr", "pred_ridge"] + (["pred_lgb", "pred_blend"] if have_lgb else [])
    for col in cols_to_eval:
        r = rerank_with_scores(base_csv, feat_df, col, gt_df, out_dir / f"oof_{col}.csv")
        ci_0514 = paired_bootstrap(res_0514["per_mol"], r["per_mol"])
        summary["models"][col] = {"metrics": {k: v for k, v in r.items() if k != "per_mol"}, "vs_0514": ci_0514}
        print(f"{col:20s} MRR={r['mrr25']:.5f} R@1={r['r1']:.4f} R@5={r['r5']:.4f} sf_err={r['same_fm_miss_of_top25_hits']} | vs_0514={ci_0514['delta_mrr']:+.5f} CI={ci_0514['ci95']} (+{ci_0514['improved_mols']}/-{ci_0514['regressed_mols']}) p={ci_0514['p_win']:.4f}")

    mean_w = np.mean(coefs_lr, axis=0)
    top_feats = sorted(zip(FEATURE_COLS, mean_w.tolist()), key=lambda kv: -abs(kv[1]))[:15]
    print("Top 15 LR standardized weights:", [(k, round(v, 4)) for k, v in top_feats])
    summary["top_lr_weights"] = top_feats
    (out_dir / "v54_oof_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
