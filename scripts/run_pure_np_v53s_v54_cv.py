#!/usr/bin/env python3
"""Aligned Pure-NP V54-NP + V58 CV directly on v54_features_v53s.parquet (_v53_V53-S_score_only.csv)."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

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
    v58_df = pd.read_parquet(ROOT / "experiments/phase3_runs/v58_cache/v54_v58_features.parquet")
    # Build lookup (cohort, molecule_id, smiles) -> (np_cls_logp, np_sup_logp)
    v58_df["molecule_id"] = v58_df["molecule_id"].astype(str)
    logp_map = {}
    mol_sp_map = {}
    for r in v58_df.itertuples():
        logp_map[(str(r.cohort), str(r.molecule_id), str(r.smiles))] = (float(r.np_cls_logp), float(r.np_sup_logp))

    # Load v58 classifiers for any V53-S rows missing from v54_v58_features.parquet
    with open(ROOT / "experiments/phase3_runs/v58_cache/fp_class_clfs.pkl", "rb") as f:
        fp_clfs = pickle.load(f)
    sp_data = np.load(ROOT / "experiments/phase3_runs/v58_cache/spec_np_train.npz", allow_pickle=True)
    # Recompute spec->np probs per cohort using run_v58 cached spec_np_train
    s_dir = ROOT / "datasets/saner_model/casmi_spectrum_model_v1"
    sys.path.insert(0, str(s_dir))
    import features as s_feat, model as s_mod, torch
    s_cfg = json.loads((s_dir / "config.json").read_text())
    net = s_mod.SpectrumCandidateModel(s_cfg)
    ckpt = torch.load(s_dir / "best_validation_model.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["state_dict"]); net.eval()
    clf_sp_pw = LogisticRegression(C=0.5, max_iter=1000).fit(sp_data["X"], sp_data["y_pw"])
    clf_sp_sup = LogisticRegression(C=0.5, max_iter=1000).fit(sp_data["X"], sp_data["y_sup"])
    clf_fp_pw, clf_fp_sup, _ = fp_clfs
    np_df = pd.read_parquet(
        ROOT / "datasets/kaggle_cache/np_knowledge/natural_products.parquet",
        columns=["ik14", "np_pathway", "np_superclass"],
    ).dropna(subset=["ik14", "np_pathway"]).drop_duplicates("ik14").reset_index(drop=True)
    pathways = sorted(np_df["np_pathway"].unique().tolist())
    pw_map = {p: i for i, p in enumerate(pathways)}
    sup_classes = np_df["np_superclass"].value_counts().head(16).index.tolist() + ["Other"]
    sup_map = {s: i for i, s in enumerate(sup_classes)}
    np_ik_pw = dict(zip(np_df["ik14"].astype(str), np_df["np_pathway"].map(pw_map)))
    np_ik_sup = dict(zip(np_df["ik14"].astype(str), np_df["np_superclass"].map(lambda x: sup_map.get(x, sup_map["Other"]))))
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    dfs = {}
    gts = {}
    for cname, (wdir, gtp) in COHORTS.items():
        df = pd.read_parquet(wdir / "v54_features_v53s.parquet")
        df["cohort"] = cname
        df["molecule_id"] = df["molecule_id"].astype(str)
        gt = pd.read_parquet(gtp)
        gts[cname] = gt
        meta = gt[["molecule_id", "in_enveda_180"]].copy()
        meta["molecule_id"] = meta["molecule_id"].astype(str)
        meta["in_enveda_180"] = meta["in_enveda_180"].fillna(False).astype(bool)
        df = df.merge(meta, on="molecule_id", how="left")
        df["in_enveda_180"] = df["in_enveda_180"].fillna(False).astype(bool)

        # Fill np_cls_logp, np_sup_logp cleanly
        miss_mask = [((cname, str(r.molecule_id), str(r.smiles)) not in logp_map) for r in df.itertuples()]
        if any(miss_mask):
            # Compute spec->NP probs for query spectra in this cohort
            spec_df = pd.read_parquet(wdir / "effective_query_spectra.parquet")
            q_embs = {}
            for mid, grp in spec_df.groupby("molecule_id", sort=False):
                xs = []
                for r in grp.itertuples():
                    try:
                        px, ln = s_feat.peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), max_peaks=s_cfg["max_peaks"])
                        mt, ax = s_feat.metadata(float(r.precursor_mz), str(r.adduct), r.ionization_mode, r.collision_energy_ev)
                        with torch.no_grad():
                            e_s, fp_l = net.encode_spectra(torch.tensor(px[None]), torch.tensor([ln]), torch.tensor(mt[None]), torch.tensor([ax]))
                            fp_pr = torch.sigmoid(fp_l).view(-1, 64, 32).mean(-1).numpy()[0]
                            xs.append(np.concatenate([e_s[0].numpy(), fp_pr, mt[[0, 3]]]))
                    except Exception:
                        pass
                if xs:
                    xm = np.mean(xs, axis=0)
                    q_embs[str(mid)] = (clf_sp_pw.predict_proba(xm[None])[0], clf_sp_sup.predict_proba(xm[None])[0])
            for idx_m in np.flatnonzero(miss_mask):
                r = df.iloc[idx_m]
                mid, smi, ik = str(r.molecule_id), str(r.smiles), str(r.canon_ik14)
                if mid not in q_embs:
                    logp_map[(cname, mid, smi)] = (0.0, 0.0); continue
                sp_pw, sp_sup = q_embs[mid]
                if ik in np_ik_pw:
                    c_pw = np.zeros(len(pw_map), np.float32); c_pw[np_ik_pw[ik]] = 1.0
                    c_sup = np.zeros(len(sup_map), np.float32); c_sup[np_ik_sup[ik]] = 1.0
                else:
                    m = Chem.MolFromSmiles(smi)
                    if m is None:
                        logp_map[(cname, mid, smi)] = (0.0, 0.0); continue
                    Chem.RemoveStereochemistry(m)
                    fp = morgan.GetFingerprintAsNumPy(m).astype(np.float32)[None]
                    c_pw = clf_fp_pw.predict_proba(fp)[0]
                    c_sup = clf_fp_sup.predict_proba(fp)[0]
                logp_map[(cname, mid, smi)] = (float(np.log(float(np.dot(sp_pw, c_pw)) + 1e-4)),
                                               float(np.log(float(np.dot(sp_sup, c_sup)) + 1e-4)))

        vals = [logp_map[(cname, str(r.molecule_id), str(r.smiles))] for r in df.itertuples()]
        df["np_cls_logp"] = [v[0] for v in vals]
        df["np_sup_logp"] = [v[1] for v in vals]
        for col, zc in [("np_cls_logp", "z_np_cls"), ("np_sup_logp", "z_np_sup")]:
            g = df.groupby(["molecule_id", "formula"], sort=False)[col]
            mu = g.transform("mean"); sd = g.transform("std").fillna(0.0)
            df[zc] = np.where(sd > 1e-9, (df[col] - mu) / sd, 0.0)
        dfs[cname] = df
        print(f"Loaded {cname}: rows={len(df)}, missed_v58={sum(miss_mask)}", flush=True)

    full = pd.concat(list(dfs.values()), ignore_index=True)
    out_dir = ROOT / "experiments/phase4_runs/v54_np_v53s_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_dir / "v54_v58_v53s_features.parquet", index=False)

    y = full["is_gt"].to_numpy(dtype=np.float64)
    has_gt = full.groupby(["cohort", "molecule_id", "formula"])["is_gt"].transform("max").to_numpy() > 0
    is_real_np = (~full["in_enveda_180"]).to_numpy(dtype=bool)
    clusters = full["analogue_cluster"].astype(str).to_numpy()
    folds = np.zeros(len(full), dtype=int)
    for f, (_, va) in enumerate(GroupKFold(5).split(full, y, clusters)):
        folds[va] = f

    base_cols = [c for c in FEATURE_SETS["V54_Forward_Phys_Saner"] if c in full.columns]

    b0514 = {c: score_submission(wdir / "submission.csv", gts[c]) for c, (wdir, _) in COHORTS.items()}
    bv53s = {c: score_submission(wdir / "_v53_V53-S_score_only.csv", gts[c]) for c, (wdir, _) in COHORTS.items()}

    # Print baselines cleanly
    print("=== REAL_NP BASELINES ON V53-S ===", flush=True)
    for c in COHORTS:
        gt = gts[c]; e180 = gt["in_enveda_180"].fillna(False).to_numpy(bool)
        m0, _, _ = subset_mrr(b0514[c], gt, ~e180)
        m1, r1, n = subset_mrr(bv53s[c], gt, ~e180)
        print(f"  {c:7s} REAL_NP (n={n}): 0514={m0:.5f} | V53-S={m1:.5f} (R1={r1:.3f}, delta={m1-m0:+.5f})", flush=True)

    configs = [
        ("V54-All_LR", base_cols, True, False),
        ("V54-NP_LR", base_cols, False, False),
        ("V54-NP_LR+LGB", base_cols, False, True),
        ("V54-NP+zNPcls_LR", base_cols + ["z_np_cls"], False, False),
        ("V54-NP+zNPcls_LR+LGB", base_cols + ["z_np_cls"], False, True),
        ("V54-NP+zBoth_LR+LGB", base_cols + ["z_np_cls", "z_np_sup"], False, True),
    ]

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
        np_mrrs, parts = [], []
        for cname, (wdir, _) in COHORTS.items():
            sub_df = full[full["cohort"] == cname].copy()
            gt = gts[cname]
            r = rerank_with_scores(wdir / "_v53_V53-S_score_only.csv", sub_df, "pred_sc", gt, out_dir / f"{tag}_{cname}.csv")
            e180 = gt["in_enveda_180"].fillna(False).to_numpy(bool)
            m_np, r1_np, _ = subset_mrr(r, gt, ~e180)
            m_v53, _, _ = subset_mrr(bv53s[cname], gt, ~e180)
            ci_all = paired_bootstrap(bv53s[cname]["per_mol"], r["per_mol"])
            np_mrrs.append(m_np)
            d_np = m_np - m_v53
            d_all = ci_all["delta_mrr"]
            all_mrr = r["mrr25"]
            parts.append(f"{cname}:NP={m_np:.5f}({d_np:+.5f},R1={r1_np:.3f}) ALL={all_mrr:.5f}({d_all:+.5f})")
            summary[tag][cname] = {"np_mrr": m_np, "np_delta_vs_v53s": d_np, "all_mrr": all_mrr, "all_delta_vs_v53s": d_all}
        mean_np = float(np.mean(np_mrrs))
        print(f"  {tag:22s} mean_NP={mean_np:.5f} | " + " | ".join(parts), flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
