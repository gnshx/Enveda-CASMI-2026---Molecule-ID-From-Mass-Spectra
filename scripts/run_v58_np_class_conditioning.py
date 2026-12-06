#!/usr/bin/env python3
"""Phase 4 (V58): Spectrum-to-Natural-Product Class Conditioning & V54+V58 Evaluation."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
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

ADDUCT_DELTA = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989221, "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158, "[M+HCOO]-": 44.998201, "[M-H2O+H]+": -17.003288, "[M-2H2O+H]+": -35.013853,
}

_WM = None
def _fp2048(smi: str):
    global _WM
    if _WM is None:
        _WM = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None: return None
        Chem.RemoveStereochemistry(m)
        return _WM.GetFingerprintAsNumPy(m).astype(np.uint8)
    except Exception:
        return None


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(8)

    s_dir = ROOT / "datasets/saner_model/casmi_spectrum_model_v1"
    sys.path.insert(0, str(s_dir))
    import features as s_feat, model as s_mod
    s_cfg = json.loads((s_dir / "config.json").read_text())
    net = s_mod.SpectrumCandidateModel(s_cfg)
    net.load_state_dict(torch.load(s_dir / "best_validation_model.pt", map_location="cpu", weights_only=True)["state_dict"])
    net.eval()

    np_df = pd.read_parquet(
        ROOT / "datasets/kaggle_cache/np_knowledge/natural_products.parquet",
        columns=["ik14", "smiles", "np_pathway", "np_superclass"],
    ).dropna(subset=["ik14", "np_pathway"]).drop_duplicates("ik14").reset_index(drop=True)
    sm = pd.read_parquet(s_dir / "molecules.parquet", columns=["key", "split"])
    train_keys = set(sm.loc[sm["split"] == "train", "key"].astype(str))
    val_keys = set(sm.loc[sm["split"] == "validation", "key"].astype(str))
    # Exclude ALL cohort GT keys from structure & spectrum NP training!
    cohort_iks = set(val_keys)
    for gtp in [
        "data/phase3_cohort/class1_dev/ground_truth.parquet",
        "data/phase2_cohort/dev_400/ground_truth.parquet",
        "data/phase3_cohort/class3_dev/ground_truth.parquet",
        "data/phase2_cohort/lockbox/ground_truth.parquet",
    ]:
        if (ROOT / gtp).is_file():
            cohort_iks |= set(pd.read_parquet(ROOT / gtp, columns=["canon_ik14"])["canon_ik14"].astype(str))

    pathways = sorted(np_df["np_pathway"].unique().tolist())
    pw_to_id = {p: i for i, p in enumerate(pathways)}
    top_sups = np_df["np_superclass"].value_counts().head(16).index.tolist()
    sup_classes = top_sups + ["Other"]
    sup_to_id = {s: i for i, s in enumerate(sup_classes)}

    np_ik_to_pw = dict(zip(np_df["ik14"].astype(str), np_df["np_pathway"].map(pw_to_id)))
    np_ik_to_sup = dict(zip(np_df["ik14"].astype(str), np_df["np_superclass"].map(lambda x: sup_to_id.get(x, sup_to_id["Other"]))))

    # 1. Extract spectrum embeddings on Saner-train NP spectra (cap 2 spectra per molecule for speed)
    cache_p = ROOT / "experiments/phase3_runs/v58_cache/spec_np_train.npz"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    if cache_p.is_file():
        d = np.load(cache_p)
        X_spec_tr, y_pw_tr, y_sup_tr = d["X"], d["y_pw"], d["y_sup"]
    else:
        t_scan = time.time()
        target_tr = train_keys & set(np_ik_to_pw.keys()) - cohort_iks
        pf = pq.ParquetFile(ROOT / "data/phase3_cohort/class3_train_ref.parquet")
        mol_specs = {}
        cols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
        for batch in pf.iter_batches(batch_size=200_000, columns=cols):
            dfb = batch.to_pandas()
            sub = dfb[dfb["inchikey14"].astype(str).isin(target_tr)]
            for r in sub.itertuples():
                k = str(r.inchikey14)
                lst = mol_specs.setdefault(k, [])
                if len(lst) < 2:
                    lst.append((r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), str(r.adduct), str(r.ionization_mode), r.collision_energy_ev))
        print(f"[v58] Scanned {len(mol_specs):,} train NP molecules in {time.time()-t_scan:.1f}s", flush=True)

        # Encode spectra in batches on CPU
        recs_px, recs_ln, recs_mt, recs_ax, recs_k = [], [], [], [], []
        for k, lst in mol_specs.items():
            for mz, it, pmz, ad, md, ce in lst:
                try:
                    px, ln = s_feat.peaks(mz, it, pmz, max_peaks=s_cfg["max_peaks"])
                    mt, ax = s_feat.metadata(pmz, ad, md, ce)
                    recs_px.append(px); recs_ln.append(ln); recs_mt.append(mt); recs_ax.append(ax); recs_k.append(k)
                except Exception:
                    pass
        embs_all = {}
        with torch.no_grad():
            for st_i in range(0, len(recs_px), 512):
                en_i = min(st_i + 512, len(recs_px))
                e_b, p_b = net.encode_spectra(
                    torch.tensor(np.stack(recs_px[st_i:en_i])),
                    torch.tensor(recs_ln[st_i:en_i]),
                    torch.tensor(np.stack(recs_mt[st_i:en_i])),
                    torch.tensor(recs_ax[st_i:en_i]),
                )
                # Compact representation: e_spec (192) + binned fp_probs (64 groups of 32 bits) + mass + pol = 258 dims!
                fp_pr = torch.sigmoid(p_b).view(-1, 64, 32).mean(-1).numpy()
                mt_np = np.stack(recs_mt[st_i:en_i])[:, [0, 3]]
                vec = np.concatenate([e_b.numpy(), fp_pr, mt_np], axis=1)
                for j, k in enumerate(recs_k[st_i:en_i]):
                    embs_all.setdefault(k, []).append(vec[j])
        X_list, y_pw_l, y_sup_l = [], [], []
        for k, vs in embs_all.items():
            X_list.append(np.mean(vs, axis=0))
            y_pw_l.append(np_ik_to_pw[k])
            y_sup_l.append(np_ik_to_sup[k])
        X_spec_tr = np.stack(X_list).astype(np.float32)
        y_pw_tr = np.array(y_pw_l, dtype=np.int64)
        y_sup_tr = np.array(y_sup_l, dtype=np.int64)
        np.savez(cache_p, X=X_spec_tr, y_pw=y_pw_tr, y_sup=y_sup_tr)
        print(f"[v58] Saved spec NP train matrix {X_spec_tr.shape} -> {cache_p}", flush=True)

    # Train lightweight Spectrum -> Pathway & Spectrum -> Superclass classifiers
    sc_sp = StandardScaler()
    X_spec_s = sc_sp.fit_transform(X_spec_tr)
    clf_spec_pw = LogisticRegression(C=0.2, max_iter=500).fit(X_spec_s, y_pw_tr)
    clf_spec_sup = LogisticRegression(C=0.2, max_iter=500).fit(X_spec_s, y_sup_tr)

    # 2. Train Structure FP -> Pathway / Superclass fallback model (strictly excluding cohort_iks!)
    str_cache = ROOT / "experiments/phase3_runs/v58_cache/struct_np_model.npz"
    import pickle
    fp_clf_p = ROOT / "experiments/phase3_runs/v58_cache/fp_class_clfs.pkl"
    if fp_clf_p.is_file():
        clf_fp_pw, clf_fp_sup, n_fp_tr = pickle.loads(fp_clf_p.read_bytes())
        X_fp_tr = np.empty((n_fp_tr, 0))
    else:
        np_clean = np_df[~np_df["ik14"].astype(str).isin(cohort_iks)].reset_index(drop=True)
        np_sub = np_clean.sample(n=min(35000, len(np_clean)), random_state=42).reset_index(drop=True)
        with ProcessPoolExecutor(max_workers=12) as ex:
            fps_l = list(ex.map(_fp2048, np_sub["smiles"].astype(str).tolist(), chunksize=1000))
        ok_idx = [i for i, f in enumerate(fps_l) if f is not None]
        X_fp_tr = np.stack([fps_l[i] for i in ok_idx]).astype(np.float32)
        y_fp_pw = np_sub["np_pathway"].iloc[ok_idx].map(pw_to_id).to_numpy()
        y_fp_sup = np_sub["np_superclass"].iloc[ok_idx].map(lambda x: sup_to_id.get(x, sup_to_id["Other"])).to_numpy()
        clf_fp_pw = LogisticRegression(C=0.5, max_iter=300).fit(X_fp_tr, y_fp_pw)
        clf_fp_sup = LogisticRegression(C=0.5, max_iter=300).fit(X_fp_tr, y_fp_sup)
        fp_clf_p.write_bytes(pickle.dumps((clf_fp_pw, clf_fp_sup, len(X_fp_tr))))
    print(f"[v58] Trained Spec->Class ({len(X_spec_tr):,}) & FP->Class ({len(X_fp_tr):,}) in {time.time()-t0:.1f}s", flush=True)

    # 3. Evaluate Spectrum->NP accuracy on held-out NP targets & compute candidate compatibility features for V54+V58!
    morph = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    dfs_v54 = {}
    gts = {}
    b0514 = {}
    acc_stats = {}

    for cname, (wdir, gtp) in COHORTS.items():
        gt = pd.read_parquet(gtp)
        gts[cname] = gt
        b0514[cname] = score_submission(wdir / "submission.csv", gt)
        v54_df = pd.read_parquet(wdir / "v54_features.parquet")
        v54_df["cohort"] = cname
        spec_df = pd.read_parquet(wdir / "effective_query_spectra.parquet")

        # Predict spectrum pathway/superclass probs per molecule
        mol_pw_p, mol_sup_p = {}, {}
        for mid, grp in spec_df.groupby("molecule_id", sort=False):
            vecs = []
            for r in grp.itertuples():
                try:
                    px, ln = s_feat.peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), max_peaks=s_cfg["max_peaks"])
                    mt, ax = s_feat.metadata(float(r.precursor_mz), str(r.adduct), r.ionization_mode, r.collision_energy_ev)
                    with torch.no_grad():
                        e_b, p_b = net.encode_spectra(torch.tensor(px[None]), torch.tensor([ln]), torch.tensor(mt[None]), torch.tensor([ax]))
                    fp_pr = torch.sigmoid(p_b).view(-1, 64, 32).mean(-1).numpy()[0]
                    vecs.append(np.concatenate([e_b.numpy()[0], fp_pr, mt[[0, 3]]]))
                except Exception:
                    pass
            if vecs:
                vx = sc_sp.transform(np.mean(vecs, axis=0, keepdims=True))
                mol_pw_p[str(mid)] = clf_spec_pw.predict_proba(vx)[0]
                mol_sup_p[str(mid)] = clf_spec_sup.predict_proba(vx)[0]

        # Measure held-out NP pathway & superclass Top-1 / Top-3 accuracy!
        pw_top1 = pw_top3 = sup_top1 = sup_top3 = n_eval_np = 0
        for r in gt.itertuples():
            ik = str(r.canon_ik14); mid = str(r.molecule_id)
            if ik in np_ik_to_pw and mid in mol_pw_p:
                n_eval_np += 1
                p_pw = mol_pw_p[mid]; true_pw = np_ik_to_pw[ik]
                ord_pw = np.argsort(-p_pw)
                pw_top1 += int(ord_pw[0] == true_pw); pw_top3 += int(true_pw in ord_pw[:3])
                p_sup = mol_sup_p[mid]; true_sup = np_ik_to_sup[ik]
                ord_sup = np.argsort(-p_sup)
                sup_top1 += int(ord_sup[0] == true_sup); sup_top3 += int(true_sup in ord_sup[:3])
        acc_stats[cname] = {"n_np": n_eval_np, "pw_top1": pw_top1 / max(1, n_eval_np), "pw_top3": pw_top3 / max(1, n_eval_np),
                            "sup_top1": sup_top1 / max(1, n_eval_np), "sup_top3": sup_top3 / max(1, n_eval_np)}
        print(f"  [V58 Spec->NP {cname:7s}] n={n_eval_np}: pathway Top1={acc_stats[cname]['pw_top1']:.3f} Top3={acc_stats[cname]['pw_top3']:.3f} | superclass Top1={acc_stats[cname]['sup_top1']:.3f} Top3={acc_stats[cname]['sup_top3']:.3f}", flush=True)

        # Compute candidate P(class | cand) & soft compatibility for every V54 candidate row!
        uniq_smis = v54_df["smiles"].unique().tolist()
        smi_to_cprobs = {}
        fps_u, smis_u = [], []
        for smi in uniq_smis:
            f = _fp2048(smi)
            if f is not None:
                fps_u.append(f); smis_u.append(smi)
        if fps_u:
            X_u = np.stack(fps_u).astype(np.float32)
            pr_pw_u = clf_fp_pw.predict_proba(X_u)
            pr_sup_u = clf_fp_sup.predict_proba(X_u)
            for j, smi in enumerate(smis_u):
                smi_to_cprobs[smi] = (pr_pw_u[j], pr_sup_u[j])

        cls_logp, sup_logp = [], []
        for r in v54_df.itertuples():
            sp_pw = mol_pw_p.get(str(r.molecule_id))
            sp_sup = mol_sup_p.get(str(r.molecule_id))
            ik = str(r.canon_ik14)
            if sp_pw is None:
                cls_logp.append(0.0); sup_logp.append(0.0); continue
            if ik in np_ik_to_pw:
                c_pw = np.zeros(len(pathways), dtype=np.float32); c_pw[np_ik_to_pw[ik]] = 1.0
                c_sup = np.zeros(len(sup_classes), dtype=np.float32); c_sup[np_ik_to_sup[ik]] = 1.0
            elif str(r.smiles) in smi_to_cprobs:
                c_pw, c_sup = smi_to_cprobs[str(r.smiles)]
            else:
                cls_logp.append(0.0); sup_logp.append(0.0); continue
            cls_logp.append(float(np.log(float(np.dot(sp_pw, c_pw)) + 1e-4)))
            sup_logp.append(float(np.log(float(np.dot(sp_sup, c_sup)) + 1e-4)))

        v54_df["np_cls_logp"] = cls_logp
        v54_df["np_sup_logp"] = sup_logp
        # Z-score within formula group cleanly
        for col, zc in [("np_cls_logp", "z_np_cls"), ("np_sup_logp", "z_np_sup")]:
            g = v54_df.groupby(["molecule_id", "formula"], sort=False)[col]
            mu = g.transform("mean")
            sd = g.transform("std").fillna(0.0)
            v54_df[zc] = np.where(sd > 1e-9, (v54_df[col] - mu) / sd, 0.0)
        dfs_v54[cname] = v54_df

    # 4. 5-fold GroupKFold CV comparison: V54 (19 feat) vs V54+V58 (+3 soft NP-class features)
    full = pd.concat(list(dfs_v54.values()), ignore_index=True)
    full.to_parquet(ROOT / "experiments/phase3_runs/v58_cache/v54_v58_features.parquet", index=False)
    y = full["is_gt"].to_numpy(dtype=np.float64)
    has_gt = full.groupby(["cohort", "molecule_id", "formula"])["is_gt"].transform("max").to_numpy() > 0
    clusters = full["analogue_cluster"].astype(str).to_numpy()
    folds = np.zeros(len(full), dtype=int)
    for f, (_, va) in enumerate(GroupKFold(5).split(full, y, clusters)):
        folds[va] = f

    base_cols = [c for c in FEATURE_SETS["V54_Forward_Phys_Saner"] if c in full.columns]
    v58_cols = base_cols + ["z_np_cls", "z_np_sup", "np_cls_logp"]

    summary = {"spec_to_np_acc": acc_stats, "cv": {}}
    for tag, cols in [("V54_base", base_cols), ("V54_plus_V58", v58_cols)]:
        X = full[cols].fillna(0.0).to_numpy(dtype=np.float64)
        oof = np.zeros(len(full), dtype=np.float64)
        for f in range(5):
            tr_m = (folds != f) & has_gt
            va_m = (folds == f)
            sc = StandardScaler()
            lr = LogisticRegression(C=0.05, max_iter=1000).fit(sc.fit_transform(X[tr_m]), y[tr_m])
            p_lr = lr.decision_function(sc.transform(X[va_m]))
            tr_df = full.iloc[tr_m].copy(); tr_df["_idx"] = np.flatnonzero(tr_m)
            tr_df = tr_df.sort_values(["cohort", "molecule_id", "formula"])
            gsz = tr_df.groupby(["cohort", "molecule_id", "formula"], sort=False).size().tolist()
            rk = lgb.LGBMRanker(n_estimators=100, learning_rate=0.03, num_leaves=7, min_child_samples=25,
                                subsample=0.8, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=5.0,
                                random_state=42+f, n_jobs=4, verbose=-1)
            rk.fit(X[tr_df["_idx"].to_numpy()], y[tr_df["_idx"].to_numpy()].astype(int), group=gsz)
            oof[va_m] = 0.5 * p_lr + 0.5 * rk.predict(X[va_m])

        full["pred_sc"] = oof
        summary["cv"][tag] = {}
        for cname, (wdir, _) in COHORTS.items():
            sub_df = full[full["cohort"] == cname].copy()
            r = rerank_with_scores(wdir / "stage_submissions/after_cell_27.csv", sub_df, "pred_sc", gts[cname], ROOT / f"experiments/phase3_runs/v58_cache/{tag}_{cname}.csv")
            ci = paired_bootstrap(b0514[cname]["per_mol"], r["per_mol"])
            summary["cv"][tag][cname] = {"mrr25": r["mrr25"], "strata": r["strata"], "vs_0514": ci}
            print(f"  [{tag:12s} {cname:7s}] MRR={r['mrr25']:.5f} (vs 0514: {ci['delta_mrr']:+.5f}, p={ci['p_win']:.3f}) | strata={ {k: round(v['mrr25'],5) for k,v in r['strata'].items()} }", flush=True)

    out_p = ROOT / "experiments/phase3_runs/v58_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v58] Saved -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
