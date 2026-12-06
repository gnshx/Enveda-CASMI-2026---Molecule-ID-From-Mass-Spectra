#!/usr/bin/env python3
"""Phase 2 (V56): Fingerprint-Guided Analog Parent Retrieval & Bounded Graph-Edit Beam Search."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datasets/kaggle_cache/v4g_assets/casmi26-v3-models/code"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi import derive
from eval_phase3_cohorts import paired_bootstrap, score_submission

ADDUCT_DELTA = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989221,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M+HCOO]-": 44.998201,
    "[M-H2O+H]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
}

_WORKER_MORGAN = None


def _worker_fp(smi: str):
    global _WORKER_MORGAN
    if _WORKER_MORGAN is None:
        _WORKER_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        arr = _WORKER_MORGAN.GetFingerprintAsNumPy(m).astype(np.uint8)
        return np.packbits(arr)
    except Exception:
        return None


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


def load_or_build_lib_cache(st_df: pd.DataFrame, nat_iks: set[str], cache_path: Path):
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        return d["sids"], d["masses"], d["smiles"], d["keys"], d["fp_u8"], d["is_np"]
    t0 = time.time()
    mask_ok = ~st_df["key"].astype(str).str.startswith("MASKED_")
    sub = st_df[mask_ok].reset_index(drop=True)
    smis = sub["smiles"].astype(str).tolist()
    print(f"[v56] Computing 2048-bit Morgan FPs for {len(smis):,} unmasked Library structs...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        fps = list(ex.map(_worker_fp, smis, chunksize=2000))
    keep = [i for i, f in enumerate(fps) if f is not None]
    sids = sub["sid"].to_numpy(dtype=np.int64)[keep]
    masses = sub["mass"].to_numpy(dtype=np.float64)[keep]
    smiles = np.array([smis[i] for i in keep], dtype=str)
    keys = sub["key"].astype(str).to_numpy()[keep].astype(str)
    fp_u8 = np.stack([fps[i] for i in keep], axis=0)
    is_np = np.array([str(k) in nat_iks for k in keys], dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, sids=sids, masses=masses, smiles=smiles, keys=keys, fp_u8=fp_u8, is_np=is_np)
    print(f"[v56] Cached {len(sids):,} lib FPs -> {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return sids, masses, smiles, keys, fp_u8, is_np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="experiments/phase3_runs/p0514_class3")
    ap.add_argument("--gt", default="data/phase3_cohort/class3_dev/ground_truth.parquet")
    ap.add_argument("--n-nf-parents", type=int, default=16)
    ap.add_argument("--n-ms-parents", type=int, default=8)
    ap.add_argument("--beam-width", type=int, default=24)
    ap.add_argument("--edit-lambda", type=float, default=0.06)
    args = ap.parse_args()

    t0 = time.time()
    wdir = ROOT / args.workdir
    gt = pd.read_parquet(ROOT / args.gt)
    gt_iks = set(gt["canon_ik14"].astype(str))

    # Load holdout-safe Saner v1 best_validation_model.pt (ZERO validation leak on class3_dev!)
    s_dir = ROOT / "datasets/saner_model/casmi_spectrum_model_v1"
    sys.path.insert(0, str(s_dir))
    import features as s_feat
    import model as s_mod
    s_cfg = json.loads((s_dir / "config.json").read_text())
    torch.set_num_threads(8)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = s_mod.SpectrumCandidateModel(s_cfg).to(dev)
    ckpt = torch.load(s_dir / "best_validation_model.pt", map_location=dev, weights_only=True)
    net.load_state_dict(ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ck)
    net.eval()

    sys.path.insert(0, str(wdir))
    import frag_rescore
    frag_rescore.warmup()
    fcfg = frag_rescore.resolve_cfg(None)
    fweights = [1.0, float(fcfg["w1"]), float(fcfg["w2"])][: int(fcfg["max_breaks"]) + 1]
    ftol = float(fcfg["tol"])

    nat_df = pd.read_parquet(ROOT / "datasets/kaggle_cache/np_knowledge/natural_products.parquet", columns=["ik14"])
    nat_iks = set(nat_df["ik14"].dropna().astype(str))

    st = pd.read_parquet(wdir / "work/train_structs.parquet")
    sids, lib_masses, lib_smis, lib_keys, lib_fp_u8, lib_is_np = load_or_build_lib_cache(
        st, nat_iks, ROOT / "experiments/phase3_runs/v56_cache/c3blind_lib_fp2048.npz"
    )
    safe_mask = np.array([k not in gt_iks for k in lib_keys], dtype=bool)
    sids, lib_masses, lib_smis, lib_keys, lib_fp_u8, lib_is_np = (
        sids[safe_mask], lib_masses[safe_mask], lib_smis[safe_mask], lib_keys[safe_mask], lib_fp_u8[safe_mask], lib_is_np[safe_mask]
    )
    sid_to_idx = {int(s): i for i, s in enumerate(sids)}

    t_enc = time.time()
    n_lib = len(sids)
    emb_cache = ROOT / "experiments/phase3_runs/v56_cache/c3blind_saner_val_emb.npy"
    if emb_cache.is_file() and emb_cache.stat().st_size == n_lib * s_cfg["embedding"] * 4:
        lib_emb = np.load(emb_cache)
    else:
        lib_emb = np.zeros((n_lib, s_cfg["embedding"]), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n_lib, 4096):
                end = min(start + 4096, n_lib)
                bits = np.unpackbits(lib_fp_u8[start:end], axis=1)[:, :2048].astype(np.float32)
                em = net.encode_molecules(torch.from_numpy(bits).to(dev))
                lib_emb[start:end] = em.cpu().numpy()
        np.save(emb_cache, lib_emb)
    lib_fp_counts = np.unpackbits(lib_fp_u8, axis=1)[:, :2048].sum(axis=1).astype(np.float32)
    print(f"[v56] Encoded {n_lib:,} Library embeddings in {time.time()-t_enc:.1f}s", flush=True)

    base_csv = wdir / "stage_submissions/after_cell_27_v53s.csv"
    if not base_csv.is_file():
        base_csv = wdir / "submission.csv"
    sub_df = pd.read_csv(base_csv, dtype=str, keep_default_na=False)
    sub_map = {str(m): [x.strip() for x in s.split(";") if x.strip()][:25] for m, s in zip(sub_df.molecule_id, sub_df.smiles)}
    p5_data = json.load(open(wdir / "p5tail_e1.json"))["molecules_data"]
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
        masses, preps, embs, fp_probs = [], [], [], []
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
                px, ln = s_feat.peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), max_peaks=s_cfg.get("max_peaks", 96))
                meta, ad_ix = s_feat.metadata(float(r.precursor_mz), ad, r.ionization_mode, r.collision_energy_ev)
                with torch.no_grad():
                    e_s, fp_log = net.encode_spectra(
                        torch.tensor(px[None], device=dev),
                        torch.tensor([ln], device=dev),
                        torch.tensor(meta[None], device=dev),
                        torch.tensor([ad_ix], device=dev),
                    )
                    embs.append(e_s[0].cpu().numpy())
                    fp_probs.append(torch.sigmoid(fp_log[0]).cpu().numpy())
            except Exception:
                pass
        if masses and embs:
            e_m = np.mean(embs, axis=0)
            e_m = e_m / (np.linalg.norm(e_m) + 1e-9)
            p_m = np.mean(fp_probs, axis=0)
            queries[mid_s] = {
                "target_mass": float(np.median(masses)),
                "preps": preps,
                "e_spec": e_m.astype(np.float32),
                "p_fp": p_m.astype(np.float32),
            }

    combos_all = derive._combos(2)

    def matching_combos(delta: float, tol: float, max_steps: int):
        return [c for c, dm in combos_all if abs(dm - delta) <= tol and len(c) <= max_steps]

    def score_mol_batch(fps: np.ndarray, e_spec: np.ndarray, p_fp: np.ndarray):
        with torch.no_grad():
            em = net.encode_molecules(torch.from_numpy(fps).to(dev)).cpu().numpy()
        s_emb = em @ e_spec
        p_norm = float(p_fp.sum())
        inter = fps @ p_fp
        s_fp = inter / (fps.sum(axis=1) + p_norm - inter + 1e-9)
        return s_emb, s_fp

    results = {arm: {"novel_oracle": 0, "hard_np_oracle": 0, "r25": 0, "r50": 0, "r100": 0, "hard_r25": 0, "hard_r50": 0, "hard_r100": 0, "cands": {}}
               for arm in ("A_MSMS_1step", "B_NeurFP_1step", "C_V56_Beam2")}

    frag_cache = {}
    t_loop = time.time()
    for qi, gt_r in enumerate(gt.itertuples(), 1):
        mid = str(gt_r.molecule_id)
        gt_ik = str(gt_r.canon_ik14)
        is_hard = (str(gt_r.cohort_stratum) == "class3_hard_np")
        base_cands = sub_map.get(mid, [])
        base_iks = set()
        for s in base_cands:
            ci = _canon_info(s, taut, morgan)
            if ci:
                base_iks.add(ci[1])
        already_hit = gt_ik in base_iks
        q = queries.get(mid)
        if q is None:
            continue

        tmass = q["target_mass"]
        tol = max(0.015, tmass * 20e-6)
        e_spec = q["e_spec"]
        p_fp = q["p_fp"]
        preps = q["preps"]

        win = np.flatnonzero(np.abs(lib_masses - tmass) <= 220.0)
        p_u8_bits = np.unpackbits(lib_fp_u8[win], axis=1)[:, :2048].astype(np.float32)
        s_emb_w = lib_emb[win] @ e_spec
        inter_w = p_u8_bits @ p_fp
        s_fp_w = inter_w / (lib_fp_counts[win] + float(p_fp.sum()) - inter_w + 1e-9)
        s_ret = 0.55 * s_emb_w + 0.45 * s_fp_w + 0.08 * lib_is_np[win]
        top_nf_loc = np.argsort(-s_ret)[:args.n_nf_parents]
        nf_parent_idxs = [int(win[j]) for j in top_nf_loc]

        ms_parent_idxs = []
        for item in p5_data.get(mid, {}).get("p6", [])[:12]:
            sid = int(item[0] if isinstance(item, list) else item)
            if sid in sid_to_idx:
                ms_parent_idxs.append(sid_to_idx[sid])

        def eval_and_record(arm_name: str, cand_dict: dict):
            if gt_ik in cand_dict:
                results[arm_name]["novel_oracle"] += 1
                if is_hard:
                    results[arm_name]["hard_np_oracle"] += 1
            if not cand_dict:
                results[arm_name]["cands"][mid] = []
                return
            items = list(cand_dict.items())
            fps = np.stack([v[2] for _, v in items], axis=0)
            s_emb_c, s_fp_c = score_mol_batch(fps, e_spec, p_fp)
            scored = []
            for k_idx, (ik, (smi, ms, fp, np_p, steps, p_ret)) in enumerate(items):
                s_fr = 0.0
                if preps:
                    lv = frag_rescore.candidate_levels(smi, cfg=fcfg, cache=frag_cache)
                    if lv is not None:
                        s_fr = float(np.mean([float(pr[0] @ peak_credit(lv, pr)) for pr in preps]))
                ppm = abs(ms - tmass) / max(tmass, 1.0) * 1e6
                s_form = -min(1.0, ppm / 20.0)
                S_m = (
                    0.50 * float(s_emb_c[k_idx])
                    + 0.30 * float(s_fp_c[k_idx])
                    + 0.25 * s_fr
                    + 0.05 * s_form
                    + 0.15 * float(np_p)
                    + 0.10 * float(p_ret)
                    - args.edit_lambda * float(steps - 1)
                )
                scored.append((S_m, smi, ik, steps))
            scored.sort(key=lambda x: -x[0])
            results[arm_name]["cands"][mid] = scored
            ranked_iks = [x[2] for x in scored]
            for K, rkey, hkey in [(25, "r25", "hard_r25"), (50, "r50", "hard_r50"), (100, "r100", "hard_r100")]:
                hit_u = already_hit or (gt_ik in ranked_iks[:K])
                results[arm_name][rkey] += int(hit_u)
                if is_hard:
                    results[arm_name][hkey] += int(hit_u)

        # ---- Arm A: MS/MS parents, 1-step ----
        cands_a = {}
        for idx_p in ms_parent_idxs[:12]:
            psmi, pmass = lib_smis[idx_p], lib_masses[idx_p]
            pmol = Chem.MolFromSmiles(psmi)
            if pmol is None: continue
            delta = tmass - pmass
            for c1 in matching_combos(delta, tol, 1):
                for pr in derive.apply_transform(pmol, c1[0], max_products=24):
                    ci = _canon_info(Chem.MolToSmiles(pr), taut, morgan)
                    if ci and abs(ci[2] - tmass) <= tol and ci[1] not in cands_a:
                        cands_a[ci[1]] = (ci[0], ci[2], ci[4], ci[5], 1, 0.0)
        eval_and_record("A_MSMS_1step", cands_a)

        # ---- Arm B: Neural-FP + MS/MS parents, 1-step ----
        union_parents = []
        seen_p = set()
        for idx_p in nf_parent_idxs + ms_parent_idxs[:args.n_ms_parents]:
            if idx_p not in seen_p:
                seen_p.add(idx_p)
                union_parents.append(idx_p)

        cands_b = {}
        p_scores = {}
        for idx_p in union_parents:
            fp_b = np.unpackbits(lib_fp_u8[idx_p])[:2048].astype(np.float32)
            inter_p = float((fp_b * p_fp).sum())
            sf = inter_p / (float(fp_b.sum()) + float(p_fp.sum()) - inter_p + 1e-9)
            p_scores[idx_p] = 0.55 * float(lib_emb[idx_p] @ e_spec) + 0.45 * sf

        for idx_p in union_parents:
            psmi, pmass = lib_smis[idx_p], lib_masses[idx_p]
            pmol = Chem.MolFromSmiles(psmi)
            if pmol is None: continue
            delta = tmass - pmass
            for c1 in matching_combos(delta, tol, 1):
                for pr in derive.apply_transform(pmol, c1[0], max_products=24):
                    ci = _canon_info(Chem.MolToSmiles(pr), taut, morgan)
                    if ci and abs(ci[2] - tmass) <= tol and ci[1] not in cands_b:
                        cands_b[ci[1]] = (ci[0], ci[2], ci[4], ci[5], 1, p_scores[idx_p])
        eval_and_record("B_NeurFP_1step", cands_b)

        # ---- Arm C: V56 Fingerprint-Guided 1-step + Bounded 2-step Beam Search ----
        cands_c = dict(cands_b)
        step1_pool = {}
        for idx_p in union_parents[:16]:
            psmi, pmass = lib_smis[idx_p], lib_masses[idx_p]
            pmol = Chem.MolFromSmiles(psmi)
            if pmol is None: continue
            delta = tmass - pmass
            combos2 = [c for c in matching_combos(delta, tol, 2) if len(c) == 2]
            if not combos2: continue
            t1_to_t2 = {}
            for a, b in combos2:
                t1_to_t2.setdefault(a, set()).add(b)
                t1_to_t2.setdefault(b, set()).add(a)
            for t1, t2_set in t1_to_t2.items():
                for pr in derive.apply_transform(pmol, t1, max_products=12):
                    ci = _canon_info(Chem.MolToSmiles(pr), taut, morgan)
                    if ci is None: continue
                    ik1 = ci[1]
                    if ik1 not in step1_pool:
                        step1_pool[ik1] = [pr, ci[2], ci[4], ci[5], p_scores[idx_p], set(t2_set)]
                    else:
                        step1_pool[ik1][5].update(t2_set)

        if step1_pool:
            mid_items = list(step1_pool.values())
            fps_mid = np.stack([x[2] for x in mid_items], axis=0)
            s_emb_m, s_fp_m = score_mol_batch(fps_mid, e_spec, p_fp)
            beam_scores = 0.50 * s_emb_m + 0.35 * s_fp_m + 0.15 * np.array([x[3] for x in mid_items]) + 0.10 * np.array([x[4] for x in mid_items])
            top_b = np.argsort(-beam_scores)[:args.beam_width]
            for bi in top_b:
                m_mid, _, _, _, p_ret, t2_set = mid_items[int(bi)]
                for t2 in t2_set:
                    for pr2 in derive.apply_transform(m_mid, t2, max_products=12):
                        ci2 = _canon_info(Chem.MolToSmiles(pr2), taut, morgan)
                        if ci2 and abs(ci2[2] - tmass) <= tol and ci2[1] not in cands_c:
                            cands_c[ci2[1]] = (ci2[0], ci2[2], ci2[4], ci2[5], 2, p_ret)
        eval_and_record("C_V56_Beam2", cands_c)

        if qi % 50 == 0 or qi == len(gt):
            print(f"[v56] {qi}/{len(gt)} ({time.time()-t_loop:.1f}s) | Beam2 hard_np: oracle={results['C_V56_Beam2']['hard_np_oracle']}/99, R@25={results['C_V56_Beam2']['hard_r25']}/99, R@50={results['C_V56_Beam2']['hard_r50']}/99", flush=True)

    base_res = score_submission(base_csv, gt)
    ctrl_res = score_submission(wdir / "submission.csv", gt)
    print(f"\n=== V56 CLASS 3 SUMMARY (n={len(gt)}, ctrl0514 MRR={ctrl_res['mrr25']:.5f}, V53-S MRR={base_res['mrr25']:.5f}) ===", flush=True)
    summary = {"ctrl0514": ctrl_res["mrr25"], "v53s": base_res["mrr25"], "arms": {}}
    for arm, d in results.items():
        ins_rows = []
        for mid in sub_df["molecule_id"].astype(str):
            orig = sub_map.get(mid, [])
            lm = float(lib_max_map.get(mid, 0.0))
            cand_l = d["cands"].get(mid, [])
            if lm < 0.78 and cand_l:
                existing_iks = {_canon_info(s, taut, morgan)[1] for s in orig if _canon_info(s, taut, morgan)}
                add_smis = []
                for S_m, smi, ik, stp in cand_l:
                    if ik not in existing_iks and S_m >= 0.15:
                        add_smis.append(smi); existing_iks.add(ik)
                    if len(add_smis) >= 3:
                        break
                new_l = (list(orig[:3]) + add_smis + [s for s in orig[3:]])[:25] if add_smis else orig
            else:
                new_l = orig
            ins_rows.append({"molecule_id": mid, "smiles": ";".join(new_l)})
        out_csv = wdir / f"_v56_{arm}.csv"
        pd.DataFrame(ins_rows).to_csv(out_csv, index=False)
        res = score_submission(out_csv, gt)
        ci_b = paired_bootstrap(base_res["per_mol"], res["per_mol"])
        ci_0 = paired_bootstrap(ctrl_res["per_mol"], res["per_mol"])
        summary["arms"][arm] = {
            "novel_oracle": d["novel_oracle"],
            "hard_np_oracle": d["hard_np_oracle"],
            "r25": d["r25"] / len(gt), "r50": d["r50"] / len(gt), "r100": d["r100"] / len(gt),
            "hard_r25": d["hard_r25"] / 99.0, "hard_r50": d["hard_r50"] / 99.0, "hard_r100": d["hard_r100"] / 99.0,
            "mrr25": res["mrr25"],
            "strata": res["strata"],
            "vs_v53s": ci_b,
            "vs_0514": ci_0,
        }
        print(f"  {arm:15s}: hard_np R@25={d['hard_r25']}/99 R@50={d['hard_r50']}/99 R@100={d['hard_r100']}/99 | novel_oracle={d['novel_oracle']}/199 (hard={d['hard_np_oracle']}) | ins_MRR={res['mrr25']:.5f} (vs V53-S: {ci_b['delta_mrr']:+.5f}, CI={ci_b['ci95']})", flush=True)

    out_json = ROOT / "experiments/phase3_runs/v56_beam_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[v56] Saved -> {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
