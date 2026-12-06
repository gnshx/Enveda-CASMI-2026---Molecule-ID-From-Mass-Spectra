#!/usr/bin/env python3
"""Phase 2+4 Unified V56+V58 Module: Reachable-Delta NeurFP + 2-Step Beam + Spec->NP Class Conditioning."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.linear_model import LogisticRegression

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datasets/kaggle_cache/v4g_assets/casmi26-v3-models/code"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi import derive
from eval_phase3_cohorts import paired_bootstrap, score_submission

EXTRA_TRANSFORMS = {
    "deethyl_O": ("[O:1][CH2][CH3]>>[O:1]", dict(C=-2, H=-4)),
    "deethyl_N": ("[N:1][CH2][CH3]>>[N:1]", dict(C=-2, H=-4)),
    "deisopropyl_O": ("[O:1]C(C)C>>[O:1]", dict(C=-3, H=-6)),
    "debenzoyl_O": ("[O:1]C(=O)c1ccccc1>>[O:1]", dict(C=-7, H=-4, O=-1)),
    "decoumaroyl_O": ("[O:1]C(=O)C=Cc1ccc([O;H1])cc1>>[O:1]", dict(C=-9, H=-6, O=-2)),
    "degalloyl_O": ("[O:1]C(=O)c1cc([O;H1])c([O;H1])c([O;H1])c1>>[O:1]", dict(C=-7, H=-4, O=-4)),
    "isomer_swap_OH": ("[c:1]([OH])[c;H1:2]>>[c;H1:1][c:2]([OH])", dict()),
    "isomer_swap_OMe": ("[c:1](O[CH3])[c;H1:2]>>[c;H1:1][c:2](O[CH3])", dict()),
}
for _k, _v in EXTRA_TRANSFORMS.items():
    derive._TRANSFORMS.setdefault(_k, _v)
derive._COMBOS = None

ADDUCT_DELTA = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989221, "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158, "[M+HCOO]-": 44.998201, "[M-H2O+H]+": -17.003288, "[M-2H2O+H]+": -35.013853,
}


def _canon_info(smi: str, taut, morgan):
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        m_t = taut.Canonicalize(m)
        ik = Chem.MolToInchiKey(m_t)[:14]
        mass = float(rdMolDescriptors.CalcExactMolWt(m_t))
        fm = rdMolDescriptors.CalcMolFormula(m_t)
        fp = morgan.GetFingerprintAsNumPy(m_t).astype(np.float32)
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m_t))
        n_hal = sum(1 for a in m_t.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))
        n_arom = float(rdMolDescriptors.CalcNumAromaticRings(m_t))
        np_prior = 0.35 * fsp3 - 0.30 * float(n_hal > 0) - 0.05 * max(0.0, n_arom - 3.0)
        return Chem.MolToSmiles(m_t), ik, mass, fm, fp, np_prior
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--base-csv", default="submission.csv")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--exclude-gt", action="store_true", help="Exclude GT canon_ik14 from V56 parent library (Class 3)")
    ap.add_argument("--lib-max-gate", type=float, default=0.78)
    ap.add_argument("--n-nf1", type=int, default=20)
    ap.add_argument("--n-nf2", type=int, default=16)
    ap.add_argument("--beam-width", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads)
    wdir = ROOT / args.workdir
    out_dir = Path(args.out_dir) if args.out_dir else (wdir / "v56_v58_out")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gt = pd.read_parquet(ROOT / args.gt)
    gt_iks = set(gt["canon_ik14"].astype(str))

    s_dir = ROOT / "datasets/saner_model/casmi_spectrum_model_v1"
    sys.path.insert(0, str(s_dir))
    import features as s_feat, model as s_mod
    s_cfg = json.loads((s_dir / "config.json").read_text())
    net = s_mod.SpectrumCandidateModel(s_cfg)
    ckpt = torch.load(s_dir / "best_validation_model.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    # Load leak-free V58 Spec->NP & FP->NP classifiers (trained on saner_train excluding val_saner)
    sp_data = np.load(ROOT / "experiments/phase3_runs/v58_cache/spec_np_train.npz", allow_pickle=True)
    clf_sp_pw = LogisticRegression(C=0.5, max_iter=1000).fit(sp_data["X"], sp_data["y_pw"])
    clf_sp_sup = LogisticRegression(C=0.5, max_iter=1000).fit(sp_data["X"], sp_data["y_sup"])
    with open(ROOT / "experiments/phase3_runs/v58_cache/fp_class_clfs.pkl", "rb") as f:
        clf_fp_pw, clf_fp_sup, _ = pickle.load(f)

    sys.path.insert(0, str(wdir))
    import frag_rescore
    frag_rescore.warmup()
    fcfg = frag_rescore.resolve_cfg(None)
    fweights = [1.0, float(fcfg["w1"]), float(fcfg["w2"])][: int(fcfg["max_breaks"]) + 1]
    ftol = float(fcfg["tol"])

    d_lib = np.load(ROOT / "experiments/phase3_runs/v56_cache/c3blind_lib_fp2048.npz", allow_pickle=False)
    lib_emb_all = np.load(ROOT / "experiments/phase3_runs/v56_cache/c3blind_saner_val_emb.npy")
    if args.exclude_gt:
        safe = np.array([k not in gt_iks for k in d_lib["keys"]], dtype=bool)
    else:
        safe = np.ones(len(d_lib["keys"]), dtype=bool)
    sids = d_lib["sids"][safe]
    lib_masses = d_lib["masses"][safe]
    lib_smis = d_lib["smiles"][safe]
    lib_fp_u8 = d_lib["fp_u8"][safe]
    lib_is_np = d_lib["is_np"][safe]
    lib_emb = lib_emb_all[safe]
    lib_bits = np.unpackbits(lib_fp_u8, axis=1)[:, :2048].astype(np.float32)
    lib_cnt = lib_bits.sum(axis=1)
    sid_to_idx = {int(s): i for i, s in enumerate(sids)}

    m_ord = np.argsort(lib_masses, kind="mergesort")
    lib_masses_s = lib_masses[m_ord]
    combos_all = derive._combos(2)
    dm1_vals = sorted({round(dm, 5) for c, dm in combos_all if len(c) == 1})
    dm2_vals = sorted({round(dm, 5) for c, dm in combos_all})

    def reachable_parent_indices(target_mass: float, tol: float, dm_list: list[float]) -> np.ndarray:
        chunks = []
        for dm in dm_list:
            pm = target_mass - dm
            lo = np.searchsorted(lib_masses_s, pm - tol, "left")
            hi = np.searchsorted(lib_masses_s, pm + tol, "right")
            if hi > lo:
                chunks.append(m_ord[lo:hi])
        return np.unique(np.concatenate(chunks)) if chunks else np.zeros(0, dtype=np.int64)

    base_csv_p = wdir / args.base_csv
    sub_df = pd.read_csv(base_csv_p, dtype=str, keep_default_na=False)
    sub_map = {str(m): [x.strip() for x in s.split(";") if x.strip()][:25] for m, s in zip(sub_df.molecule_id, sub_df.smiles)}
    p5_p = wdir / "p5tail_e1.json"
    p5_data = json.load(open(p5_p))["molecules_data"] if p5_p.is_file() else {}
    ev_df = pd.read_parquet(wdir / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    lib_max_map = ev_df.groupby("molecule_id")["library_max"].max().to_dict()
    spec_df = pd.read_parquet(wdir / "effective_query_spectra.parquet")

    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(16); taut.SetMaxTransforms(32)
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def peak_credit(levels, prep):
        iw, q, ns, npk = prep
        best = np.zeros(npk, dtype=np.float64)
        for arr, wt in zip(levels, fweights):
            if len(arr) == 0 or wt <= 0:
                continue
            a = np.searchsorted(arr, q - ftol, "left")
            b = np.searchsorted(arr, q + ftol, "right")
            hit = (b > a).reshape(ns, npk).any(axis=0)
            best = np.where(hit & (wt > best), wt, best)
        return best

    queries = {}
    for mid, grp in spec_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        masses, preps, embs, fp_logs, fp_probs, v58_vecs = [], [], [], [], [], []
        for r in grp.itertuples():
            ad = str(r.adduct)
            if ad in ADDUCT_DELTA:
                masses.append(float(r.precursor_mz) - ADDUCT_DELTA[ad])
            try:
                sd = dict(
                    mz=np.asarray(r.ms2_mzs, np.float64),
                    it=np.asarray(r.ms2_normalized_intensities, np.float64),
                    adduct=ad, prec=float(r.precursor_mz),
                    mode=1 if "pos" in str(r.ionization_mode).lower() else -1,
                )
                pr = frag_rescore._prep_spectrum(sd, fcfg)
                if pr is not None:
                    preps.append(pr)
                px, ln = s_feat.peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), max_peaks=s_cfg["max_peaks"])
                mt, ax = s_feat.metadata(float(r.precursor_mz), ad, r.ionization_mode, r.collision_energy_ev)
                with torch.no_grad():
                    e_s, fp_l = net.encode_spectra(torch.tensor(px[None]), torch.tensor([ln]), torch.tensor(mt[None]), torch.tensor([ax]))
                    embs.append(e_s[0].numpy()); fp_logs.append(fp_l[0].numpy()); fp_probs.append(torch.sigmoid(fp_l[0]).numpy())
                    fp_pr = torch.sigmoid(fp_l).view(-1, 64, 32).mean(-1).numpy()[0]
                    v58_vecs.append(np.concatenate([e_s[0].numpy(), fp_pr, mt[[0, 3]]]))
            except Exception:
                pass
        if masses and embs:
            e_m = np.mean(embs, axis=0)
            e_m /= (np.linalg.norm(e_m) + 1e-9)
            xv = np.mean(v58_vecs, axis=0)[None]
            queries[mid_s] = {
                "target_mass": float(np.median(masses)),
                "preps": preps,
                "e_spec": e_m.astype(np.float32),
                "fp_log": np.mean(fp_logs, axis=0).astype(np.float32),
                "p_fp": np.mean(fp_probs, axis=0).astype(np.float32),
                "sp_pw": clf_sp_pw.predict_proba(xv)[0].astype(np.float32),
                "sp_sup": clf_sp_sup.predict_proba(xv)[0].astype(np.float32),
            }

    def matching_combos(delta: float, tol: float, max_steps: int):
        return [c for c, dm in combos_all if abs(dm - delta) <= tol and len(c) <= max_steps]

    def score_batch(fps: np.ndarray, q: dict):
        with torch.no_grad():
            em = net.encode_molecules(torch.from_numpy(fps)).numpy()
        s_emb = em @ q["e_spec"]
        s_saner = s_emb / 0.1 + 2.0 * (fps @ q["fp_log"]) / 2048.0
        inter = fps @ q["p_fp"]
        s_tan = inter / (fps.sum(axis=1) + float(q["p_fp"].sum()) - inter + 1e-9)
        c_pw = clf_fp_pw.predict_proba(fps)
        c_sup = clf_fp_sup.predict_proba(fps)
        cls_logp = np.log((c_pw @ q["sp_pw"]) + 1e-4)
        sup_logp = np.log((c_sup @ q["sp_sup"]) + 1e-4)
        return s_emb, s_saner, s_tan, cls_logp, sup_logp

    frag_cache = {}
    cand_records = {}
    t_loop = time.time()

    for qi, gt_r in enumerate(gt.itertuples(), 1):
        mid, gt_ik = str(gt_r.molecule_id), str(gt_r.canon_ik14)
        orig = sub_map.get(mid, [])
        orig_info = [_canon_info(s, taut, morgan) for s in orig]
        q = queries.get(mid)
        lm = float(lib_max_map.get(mid, 0.0))
        if q is None or lm >= args.lib_max_gate:
            cand_records[mid] = []
            continue

        tmass = q["target_mass"]
        tol = max(0.015, tmass * 20e-6)
        reach1 = reachable_parent_indices(tmass, tol, dm1_vals)
        reach2 = reachable_parent_indices(tmass, tol, dm2_vals)

        def rank_parents(idxs: np.ndarray, k: int):
            if len(idxs) == 0:
                return []
            se = lib_emb[idxs] @ q["e_spec"]
            iw = lib_bits[idxs] @ q["p_fp"]
            sf = iw / (lib_cnt[idxs] + float(q["p_fp"].sum()) - iw + 1e-9)
            sc = 0.55 * se + 0.45 * sf + 0.08 * lib_is_np[idxs]
            top = np.argsort(-sc)[:k]
            return [(int(idxs[j]), float(sc[j])) for j in top]

        p1_list = rank_parents(reach1, args.n_nf1)
        p2_list = rank_parents(reach2, args.n_nf2)
        ms_idxs = [sid_to_idx[int(it[0] if isinstance(it, list) else it)]
                   for it in p5_data.get(mid, {}).get("p6", [])[:8]
                   if int(it[0] if isinstance(it, list) else it) in sid_to_idx]

        gen_cands = {}
        p1_seen = {idx_p: psc for idx_p, psc in p1_list}
        for idx_p in ms_idxs:
            p1_seen.setdefault(idx_p, 0.25)

        for idx_p, psc in p1_seen.items():
            pmol = Chem.MolFromSmiles(str(lib_smis[idx_p]))
            if pmol is None: continue
            delta = tmass - float(lib_masses[idx_p])
            for c1 in matching_combos(delta, tol, 1):
                for pr in derive.apply_transform(pmol, c1[0], max_products=24):
                    ci = _canon_info(Chem.MolToSmiles(pr), taut, morgan)
                    if ci and abs(ci[2] - tmass) <= tol and ci[1] not in gen_cands:
                        gen_cands[ci[1]] = (ci[0], ci[2], ci[4], ci[5], 1, psc)

        step1_pool = {}
        p2_seen = {idx_p: psc for idx_p, psc in p2_list}
        for idx_p in ms_idxs[:6]:
            p2_seen.setdefault(idx_p, 0.25)
        for idx_p, psc in p2_seen.items():
            pmol = Chem.MolFromSmiles(str(lib_smis[idx_p]))
            if pmol is None: continue
            delta = tmass - float(lib_masses[idx_p])
            combos2 = [c for c in matching_combos(delta, tol, 2) if len(c) == 2]
            if not combos2: continue
            t1_to_t2 = {}
            for a, b in combos2:
                t1_to_t2.setdefault(a, set()).add(b)
                t1_to_t2.setdefault(b, set()).add(a)
            for t1, t2_set in t1_to_t2.items():
                for pr in derive.apply_transform(pmol, t1, max_products=10):
                    ci = _canon_info(Chem.MolToSmiles(pr), taut, morgan)
                    if ci is None: continue
                    ik1 = ci[1]
                    if ik1 not in step1_pool:
                        step1_pool[ik1] = [pr, ci[2], ci[4], ci[5], psc, set(t2_set)]
                    else:
                        step1_pool[ik1][5].update(t2_set)

        if step1_pool:
            m_items = list(step1_pool.values())
            fps_m = np.stack([x[2] for x in m_items], axis=0)
            s_e_m, _, s_t_m, cls_m, _ = score_batch(fps_m, q)
            z_cls_m = (cls_m - cls_m.mean()) / (cls_m.std() + 1e-6) if len(cls_m) > 1 else np.zeros_like(cls_m)
            bsc = 0.55 * s_e_m + 0.35 * s_t_m + 0.10 * np.array([x[3] for x in m_items]) + 0.10 * np.array([x[4] for x in m_items]) + 0.04 * z_cls_m
            for bi in np.argsort(-bsc)[:args.beam_width]:
                m_mid, _, _, _, psc, t2_set = m_items[int(bi)]
                for t2 in t2_set:
                    for pr2 in derive.apply_transform(m_mid, t2, max_products=10):
                        ci2 = _canon_info(Chem.MolToSmiles(pr2), taut, morgan)
                        if ci2 and abs(ci2[2] - tmass) <= tol and ci2[1] not in gen_cands:
                            gen_cands[ci2[1]] = (ci2[0], ci2[2], ci2[4], ci2[5], 2, psc)

        recs = []
        if gen_cands:
            items = list(gen_cands.items())
            fps_c = np.stack([v[2] for _, v in items], axis=0)
            s_emb_c, s_san_c, s_tan_c, cls_c, sup_c = score_batch(fps_c, q)
            z_cls = (cls_c - cls_c.mean()) / (cls_c.std() + 1e-6) if len(cls_c) > 1 else np.zeros_like(cls_c)
            base_fps = [c[4] for c in orig_info if c is not None]
            base_san_p5 = float(np.percentile(score_batch(np.stack(base_fps[:10]), q)[1], 50)) if base_fps else 0.0
            for k_idx, (ik, (smi, ms, fp, np_p, steps, p_ret)) in enumerate(items):
                s_fr = 0.0
                if q["preps"]:
                    lv = frag_rescore.candidate_levels(smi, cfg=fcfg, cache=frag_cache)
                    if lv is not None:
                        s_fr = float(np.mean([float(pr[0] @ peak_credit(lv, pr)) for pr in q["preps"]]))
                ppm = abs(ms - tmass) / max(tmass, 1.0) * 1e6
                s_form = -min(1.0, ppm / 20.0)
                base_sm = (
                    0.50 * float(s_emb_c[k_idx])
                    + 0.30 * float(s_tan_c[k_idx])
                    + 0.25 * s_fr
                    + 0.05 * s_form
                    + 0.15 * float(np_p)
                    + 0.10 * float(p_ret)
                    - 0.06 * float(steps - 1)
                )
                recs.append({
                    "smiles": smi, "ik": ik, "steps": int(steps),
                    "base_sm": float(base_sm), "z_cls": float(z_cls[k_idx]),
                    "d_san": float(s_san_c[k_idx] - base_san_p5),
                })
        cand_records[mid] = recs
        if qi % 50 == 0 or qi == len(gt):
            print(f"[v56+v58] {qi}/{len(gt)} ({time.time()-t_loop:.1f}s)", flush=True)

    (out_dir / "v56_v58_cands.json").write_text(json.dumps(cand_records), encoding="utf-8")

    # Evaluate across w_cls grid & insertion rules
    base_res = score_submission(base_csv_p, gt)
    summary = {"base_csv": str(base_csv_p), "base_mrr25": base_res["mrr25"], "base_r25": base_res["r25"], "configs": {}}
    print(f"\n=== BASE ({base_csv_p.name}): MRR={base_res['mrr25']:.5f} R@1={base_res['r1']:.3f} R@25={base_res['r25']:.3f} ===", flush=True)

    for w_cls in [0.0, 0.05, 0.10, 0.15]:
        for cfg_name, slots, san_gate, top_k in [
            ("mid_2_san0", [4, 8], 0.0, 2),
            ("mid_3_all", [4, 7, 10], -99.0, 3),
            ("an2_slot2", [1], 0.0, 1),
        ]:
            rows = []
            oracle_25 = r50 = r100 = 0
            for gt_r in gt.itertuples():
                mid, gt_ik = str(gt_r.molecule_id), str(gt_r.canon_ik14)
                orig = list(sub_map.get(mid, []))
                c_l = sorted(cand_records.get(mid, []), key=lambda x: -(x["base_sm"] + w_cls * x["z_cls"]))
                ex_iks = {_canon_info(s, taut, morgan)[1] for s in orig if _canon_info(s, taut, morgan)}
                if gt_ik in ex_iks or any(x["ik"] == gt_ik for x in c_l[:25]): oracle_25 += 1
                if gt_ik in ex_iks or any(x["ik"] == gt_ik for x in c_l[:50]): r50 += 1
                if gt_ik in ex_iks or any(x["ik"] == gt_ik for x in c_l[:100]): r100 += 1
                adds = []
                for rec in c_l:
                    if rec["ik"] not in ex_iks and rec["d_san"] >= san_gate:
                        adds.append(rec["smiles"]); ex_iks.add(rec["ik"])
                    if len(adds) >= top_k:
                        break
                new_l = list(orig)
                for pos, smi in zip(slots, adds):
                    new_l.insert(min(pos, len(new_l)), smi)
                rows.append({"molecule_id": mid, "smiles": ";".join(new_l[:25])})
            tag = f"w{w_cls:.2f}_{cfg_name}"
            p_csv = out_dir / f"{tag}.csv"
            pd.DataFrame(rows).to_csv(p_csv, index=False)
            res = score_submission(p_csv, gt)
            ci = paired_bootstrap(base_res["per_mol"], res["per_mol"])
            summary["configs"][tag] = {"mrr25": res["mrr25"], "r1": res["r1"], "r25": res["r25"],
                                       "u_r25": oracle_25 / len(gt), "u_r50": r50 / len(gt), "u_r100": r100 / len(gt),
                                       "vs_base": ci}
            print(f"  {tag:20s}: MRR={res['mrr25']:.5f} ({ci['delta_mrr']:+.5f}, CI={ci['ci95']}) | R@25={res['r25']:.3f} | gen_U@25={oracle_25}/{len(gt)}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v56+v58] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
