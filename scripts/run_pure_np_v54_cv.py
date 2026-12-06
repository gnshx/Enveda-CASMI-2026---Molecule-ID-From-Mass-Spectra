#!/usr/bin/env python3
"""Pure-NP V54-NP + V58 CV (trained ONLY on in_enveda_180 == False) & V53-S vs [3,8] VT0 audit."""
from __future__ import annotations

import json
import sys
import time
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
from run_v54_crossclass import COHORTS, FEATURE_SETS


def subset_mrr(res, gt_df, mask):
    mids = set(gt_df.loc[mask, "molecule_id"].astype(str))
    rr = [res["per_mol"][m]["rr"] for m in mids if m in res["per_mol"]]
    r1 = [float(res["per_mol"][m]["rank"] == 1) for m in mids if m in res["per_mol"]]
    return float(np.mean(rr)), float(np.mean(r1)), len(rr)


def main():
    t0 = time.time()
    full = pd.read_parquet(ROOT / "experiments/phase3_runs/v58_cache/v54_v58_features.parquet")
    gts = {c: pd.read_parquet(p) for c, (_, p) in COHORTS.items()}

    # Map (cohort, molecule_id) -> in_enveda_180, cohort_stratum
    meta_rows = []
    for cname, gt in gts.items():
        s = gt[["molecule_id", "in_enveda_180"]].copy()
        s["cohort"] = cname
        s["molecule_id"] = s["molecule_id"].astype(str)
        s["in_enveda_180"] = s["in_enveda_180"].fillna(False).astype(bool)
        if "cohort_stratum" in gt.columns:
            s["cohort_stratum"] = gt["cohort_stratum"].astype(str)
        else:
            s["cohort_stratum"] = np.where(s["in_enveda_180"], "enveda180", "np_public")
        meta_rows.append(s)
    meta = pd.concat(meta_rows, ignore_index=True)
    full["molecule_id"] = full["molecule_id"].astype(str)
    full = full.merge(meta, on=["cohort", "molecule_id"], how="left")
    full["in_enveda_180"] = full["in_enveda_180"].fillna(False).astype(bool)

    y = full["is_gt"].to_numpy(dtype=np.float64)
    has_gt = full.groupby(["cohort", "molecule_id", "formula"])["is_gt"].transform("max").to_numpy() > 0
    is_real_np = (~full["in_enveda_180"]).to_numpy(dtype=bool)
    clusters = full["analogue_cluster"].astype(str).to_numpy()

    folds = np.zeros(len(full), dtype=int)
    for f, (_, va) in enumerate(GroupKFold(5).split(full, y, clusters)):
        folds[va] = f

    base_cols = [c for c in FEATURE_SETS["V54_Forward_Phys_Saner"] if c in full.columns]

    # Baselines: 0514 (after_cell_27) & V53-S (_v53_V53-S_score_only)
    print("=== REAL_NP vs SYN_E180 BASELINES ===", flush=True)
    b0514, bv53s = {}, {}
    for cname, (wdir, _) in COHORTS.items():
        gt = gts[cname]
        b0514[cname] = score_submission(wdir / "submission.csv", gt)
        bv53s[cname] = score_submission(wdir / "_v53_V53-S_score_only.csv", gt)
        e180 = gt["in_enveda_180"].fillna(False).to_numpy(bool)
        for label, m in [("ALL", np.ones(len(gt), bool)), ("REAL_NP", ~e180), ("SYN_E180", e180)]:
            if not m.any(): continue
            m0, r0, n = subset_mrr(b0514[cname], gt, m)
            m1, r1, _ = subset_mrr(bv53s[cname], gt, m)
            print(f"  {cname:7s} {label:8s} (n={n:3d}): 0514={m0:.5f}(R1={r0:.3f}) | V53-S={m1:.5f}(R1={r1:.3f}) | delta={m1-m0:+.5f}", flush=True)

    configs = [
        ("V54-All_LR", base_cols, True, False),
        ("V54-NP_LR", base_cols, False, False),
        ("V54-NP_LR+LGB", base_cols, False, True),
        ("V54-NP+zNPcls_LR", base_cols + ["z_np_cls"], False, False),
        ("V54-NP+zNPcls_LR+LGB", base_cols + ["z_np_cls"], False, True),
        ("V54-NP+zNPsup_LR", base_cols + ["z_np_sup"], False, False),
        ("V54-NP+zBoth_LR", base_cols + ["z_np_cls", "z_np_sup"], False, False),
    ]

    out_dir = ROOT / "experiments/phase4_runs/v54_np_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for tag, cols, allow_e180, use_lgb in configs:
        X = full[cols].fillna(0.0).to_numpy(dtype=np.float64)
        oof = np.zeros(len(full), dtype=np.float64)
        for f in range(5):
            tr_m = (folds != f) & has_gt & (np.ones(len(full), bool) if allow_e180 else is_real_np)
            va_m = (folds == f)
            sc = StandardScaler()
            lr = LogisticRegression(C=0.05, max_iter=1000).fit(sc.fit_transform(X[tr_m]), y[tr_m])
            p_lr = lr.decision_function(sc.transform(X[va_m]))
            if use_lgb:
                tr_df = full.iloc[tr_m].copy(); tr_df["_idx"] = np.flatnonzero(tr_m)
                tr_df = tr_df.sort_values(["cohort", "molecule_id", "formula"])
                gsz = tr_df.groupby(["cohort", "molecule_id", "formula"], sort=False).size().tolist()
                rk = lgb.LGBMRanker(n_estimators=100, learning_rate=0.03, num_leaves=7, min_child_samples=25,
                                    subsample=0.8, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=5.0,
                                    random_state=42+f, n_jobs=4, verbose=-1)
                rk.fit(X[tr_df["_idx"].to_numpy()], y[tr_df["_idx"].to_numpy()].astype(int), group=gsz)
                oof[va_m] = 0.5 * p_lr + 0.5 * rk.predict(X[va_m])
            else:
                oof[va_m] = p_lr

        full["pred_sc"] = oof
        summary[tag] = {}
        print(f"\n--- {tag} ---", flush=True)
        for base_tag, sub_rel in [("c27", "stage_submissions/after_cell_27.csv"), ("V53S", "_v53_V53-S_score_only.csv")]:
            np_mrrs = []
            parts = []
            for cname, (wdir, _) in COHORTS.items():
                sub_df = full[full["cohort"] == cname].copy()
                gt = gts[cname]
                r = rerank_with_scores(wdir / sub_rel, sub_df, "pred_sc", gt, out_dir / f"{tag}_{base_tag}_{cname}.csv")
                e180 = gt["in_enveda_180"].fillna(False).to_numpy(bool)
                m_np, r1_np, n_np = subset_mrr(r, gt, ~e180)
                m0_np, _, _ = subset_mrr(b0514[cname], gt, ~e180)
                ci_all = paired_bootstrap(b0514[cname]["per_mol"], r["per_mol"])
                np_mrrs.append(m_np)
                parts.append(f"{cname}:NP={m_np:.5f}({m_np-m0_np:+.5f},R1={r1_np:.3f}) ALL={r.get("mrr25"):.5f}({ci_all.get("delta_mrr"):+.5f})")
                summary[tag][f"{base_tag}_{cname}"] = {"all_mrr": r["mrr25"], "np_mrr": m_np, "np_r1": r1_np, "np_delta_vs_0514": m_np - m0_np}
            mean_np = float(np.mean(np_mrrs))
            print(f"  [{base_tag}] mean_NP={mean_np:.5f} | " + " | ".join(parts), flush=True)

    # Save full-fit V54-NP_LR weights to compare against V54-All_LR
    for tag, allow_e180, cols in [("V54-All_LR", True, base_cols), ("V54-NP_LR", False, base_cols), ("V54-NP+zNPcls_LR", False, base_cols + ["z_np_cls"])]:
        tr_m = has_gt & (np.ones(len(full), bool) if allow_e180 else is_real_np)
        X = full[cols].fillna(0.0).to_numpy(dtype=np.float64)
        sc = StandardScaler()
        lr = LogisticRegression(C=0.05, max_iter=1000).fit(sc.fit_transform(X[tr_m]), y[tr_m])
        w = {f: float(c) for f, c in zip(cols, lr.coef_[0])}
        print(f"\nWeights {tag} (n_rows={tr_m.sum()}, n_pos={int(y[tr_m].sum())}):", {k: round(v, 4) for k, v in sorted(w.items(), key=lambda x: -abs(x[1]))[:10]})

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
