#!/usr/bin/env python3
"""Phase 2 (V56 v2): Reachable-Delta Neural-FP Parent Retrieval + Guided Beam Editing."""
from __future__ import annotations

import argparse
import json
import sys
import time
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

from casmi import chem, derive
from eval_phase3_cohorts import paired_bootstrap, score_submission

# Augment derive._TRANSFORMS locally with key missing biological/metabolic removals (-C2H4, -CH2, etc.)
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
derive._COMBOS = None  # force rebuild on demand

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
    ap.add_argument("--workdir", default="experiments/phase3_runs/p0514_class3")
    ap.add_argument("--gt", default="data/phase3_cohort/class3_dev/ground_truth.parquet")
    ap.add_argument("--n-nf1", type=int, default=20, help="Top 1-step-reachable NeurFP parents")
    ap.add_argument("--n-nf2", type=int, default=16, help="Top 2-step-reachable NeurFP parents")
    ap.add_argument("--beam-width", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    wdir = ROOT / args.workdir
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

    sys.path.insert(0, str(wdir))
    import frag_rescore
    frag_rescore.warmup()
    fcfg = frag_rescore.resolve_cfg(None)
    fweights = [1.0, float(fcfg["w1"]), float(fcfg["w2"])][: int(fcfg["max_breaks"]) + 1]
    ftol = float(fcfg["tol"])

    d_lib = np.load(ROOT / "experiments/phase3_runs/v56_cache/c3blind_lib_fp2048.npz", allow_pickle=False)
    safe = np.array([k not in gt_iks for k in d_lib["keys"]], dtype=bool)
    sids = d_lib["sids"][safe]
    lib_masses = d_lib["masses"][safe]
    lib_smis = d_lib["smiles"][safe]
    lib_fp_u8 = d_lib["fp_u8"][safe]
    lib_is_np = d_lib["is_np"][safe]
    lib_emb = np.load(ROOT / "experiments/phase3_runs/v56_cache/c3blind_saner_val_emb.npy")
    lib_bits = np.unpackbits(lib_fp_u8, axis=1)[:, :2048].astype(np.float32)
    lib_cnt = lib_bits.sum(axis=1)
    sid_to_idx = {int(s): i for i, s in enumerate(sids)}

    # Sort lib by mass for O(log N) multi-delta window lookup!
    m_ord = np.argsort(lib_masses, kind="mergesort")
    lib_masses_s = lib_masses[m_ord]

    # Precompute unique delta masses for 1-step & 2-step combos
    combos_all = derive._combos(2)
    dm1_vals = sorted({round(dm, 5) for c, dm in combos_all if len(c) == 1})
    dm2_vals = sorted({round(dm, 5) for c, dm in combos_all})  # includes 1-step + 2-step

    def reachable_parent_indices(target_mass: float, tol: float, dm_list: list[float]) -> np.ndarray:
        chunks = []
        for dm in dm_list:
            pm = target_mass - dm
            lo = np.searchsorted(lib_masses_s, pm - tol, "left")
            hi = np.searchsorted(lib_masses_s, pm + tol, "right")
            if hi > lo:
                chunks.append(m_ord[lo:hi])
        if not chunks:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate(chunks))

    # Post-ICEGL V53-S baseline (`_v53_V53-S_score_only.csv`, MRR=0.06774) and ctrl0514 (`submission.csv`)
    v53s_csv = wdir / "_v53_V53-S_score_only.csv"
    sub_df = pd.read_csv(v53s_csv, dtype=str, keep_default_na=False)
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
        masses, preps, embs, fp_logs, fp_probs = [], [], [], [], []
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
                meta, ax = s_feat.metadata(float(r.precursor_mz), ad, r.ionization_mode, r.collision_energy_ev)
                with torch.no_grad():
                    e_s, fp_l = net.encode_spectra(torch.tensor(px[None]), torch.tensor([ln]), torch.tensor(meta[None]), torch.tensor([ax]))
                    embs.append(e_s[0].numpy()); fp_logs.append(fp_l[0].numpy()); fp_probs.append(torch.sigmoid(fp_l[0]).numpy())
            except Exception:
                pass
        if masses and embs:
            e_m = np.mean(embs, axis=0)
            e_m /= (np.linalg.norm(e_m) + 1e-9)
            queries[mid_s] = {
                "target_mass": float(np.median(masses)),
                "preps": preps,
                "e_spec": e_m.astype(np.float32),
                "fp_log": np.mean(fp_logs, axis=0).astype(np.float32),
                "p_fp": np.mean(fp_probs, axis=0).astype(np.float32),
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
        return s_emb, s_saner, s_tan

    frag_cache = {}
    hard_r25 = hard_r50 = hard_r100 = hard_oracle = 0
    all_r25 = all_r50 = all_r100 = all_oracle = 0
    cand_lists = {}
    t_loop = time.time()

    for qi, gt_r in enumerate(gt.itertuples(), 1):
        mid, gt_ik = str(gt_r.molecule_id), str(gt_r.canon_ik14)
        is_hard = (str(gt_r.cohort_stratum) == "class3_hard_np")
        orig = sub_map.get(mid, [])
        orig_info = [_canon_info(s, taut, morgan) for s in orig]
        orig_iks = {c[1] for c in orig_info if c is not None}
        already_hit = gt_ik in orig_iks
        q = queries.get(mid)
        if q is None:
            cand_lists[mid] = []
            continue

        tmass = q["target_mass"]
        tol = max(0.015, tmass * 20e-6)

        # 1. Reachable-delta Neural-FP retrieval (orders of magnitude cleaner than raw +-220 Da!)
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
        # Union MS/MS parents
        ms_idxs = [sid_to_idx[int(it[0] if isinstance(it, list) else it)]
                   for it in p5_data.get(mid, {}).get("p6", [])[:8]
                   if int(it[0] if isinstance(it, list) else it) in sid_to_idx]

        # Collect generated candidates
        gen_cands = {}
        # Expand 1-step from all reachable 1-step NF parents + MS parents
        p1_seen = {}
        for idx_p, psc in p1_list:
            p1_seen[idx_p] = psc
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

        # Expand 2-step beam search from reachable 2-step NF parents + MS parents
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
            s_e_m, _, s_t_m = score_batch(fps_m, q)
            bsc = 0.55 * s_e_m + 0.35 * s_t_m + 0.10 * np.array([x[3] for x in m_items]) + 0.10 * np.array([x[4] for x in m_items])
            for bi in np.argsort(-bsc)[:args.beam_width]:
                m_mid, _, _, _, psc, t2_set = m_items[int(bi)]
                for t2 in t2_set:
                    for pr2 in derive.apply_transform(m_mid, t2, max_products=10):
                        ci2 = _canon_info(Chem.MolToSmiles(pr2), taut, morgan)
                        if ci2 and abs(ci2[2] - tmass) <= tol and ci2[1] not in gen_cands:
                            gen_cands[ci2[1]] = (ci2[0], ci2[2], ci2[4], ci2[5], 2, psc)

        # Score all exact-mass generated candidates via S(m) AND calibrate relative to existing V53-S tail!
        all_oracle += int(gt_ik in gen_cands)
        if is_hard:
            hard_oracle += int(gt_ik in gen_cands)

        scored = []
        if gen_cands:
            items = list(gen_cands.items())
            fps_c = np.stack([v[2] for _, v in items], axis=0)
            s_emb_c, s_san_c, s_tan_c = score_batch(fps_c, q)
            # Also get Saner score of top existing base candidates to calibrate insertion confidence!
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
                S_m = (
                    0.50 * float(s_emb_c[k_idx])
                    + 0.30 * float(s_tan_c[k_idx])
                    + 0.25 * s_fr
                    + 0.05 * s_form
                    + 0.15 * float(np_p)
                    + 0.10 * float(p_ret)
                    - 0.06 * float(steps - 1)
                )
                scored.append((S_m, float(s_san_c[k_idx] - base_san_p5), smi, ik, steps))
            scored.sort(key=lambda x: -x[0])

        cand_lists[mid] = scored
        r_iks = [x[3] for x in scored]
        for K, flag in [(25, "r25"), (50, "r50"), (100, "r100")]:
            hit_u = already_hit or (gt_ik in r_iks[:K])
            if flag == "r25":
                all_r25 += int(hit_u); hard_r25 += int(hit_u and is_hard)
            elif flag == "r50":
                all_r50 += int(hit_u); hard_r50 += int(hit_u and is_hard)
            else:
                all_r100 += int(hit_u); hard_r100 += int(hit_u and is_hard)

        if qi % 50 == 0 or qi == len(gt):
            print(f"[v56_v2] {qi}/{len(gt)} ({time.time()-t_loop:.1f}s) | hard_np oracle={hard_oracle}/99 R@25={hard_r25}/99 R@50={hard_r50}/99 R@100={hard_r100}/99 | all R@25={all_r25}/199", flush=True)

    # Test score-calibrated insertion into V53-S baseline (`_v53_V53-S_score_only.csv` and post-ICEGL `submission.csv`)
    base_res = score_submission(v53s_csv, gt)
    ctrl_res = score_submission(wdir / "submission.csv", gt)
    print(f"\n=== V56 v2 RECALL (n=199): all R@25={all_r25}/199 ({all_r25/199:.3f}) R@50={all_r50}/199 R@100={all_r100}/199 | hard_np (n=99): oracle={hard_oracle}/99 R@25={hard_r25}/99 R@50={hard_r50}/99 R@100={hard_r100}/99 ===", flush=True)

    out_summary = {"ctrl0514": ctrl_res["mrr25"], "v53s": base_res["mrr25"],
                   "recall": {"all_r25": all_r25, "all_r50": all_r50, "all_r100": all_r100, "all_oracle": all_oracle,
                              "hard_r25": hard_r25, "hard_r50": hard_r50, "hard_r100": hard_r100, "hard_oracle": hard_oracle},
                   "insertions": {}}

    for cfg_name, slots, san_gate, top_k in [
        ("tail_3_slot20", [19, 21, 23], -1.0, 3),
        ("mid_2_san0", [4, 8], 0.0, 2),
        ("mid_3_all", [4, 7, 10], -99.0, 3),
    ]:
        rows = []
        for mid in sub_df["molecule_id"].astype(str):
            orig = list(sub_map.get(mid, []))
            lm = float(lib_max_map.get(mid, 0.0))
            c_l = cand_lists.get(mid, [])
            if lm < 0.78 and c_l:
                ex_iks = {_canon_info(s, taut, morgan)[1] for s in orig if _canon_info(s, taut, morgan)}
                adds = []
                for S_m, d_san, smi, ik, stp in c_l:
                    if ik not in ex_iks and d_san >= san_gate:
                        adds.append(smi); ex_iks.add(ik)
                    if len(adds) >= top_k:
                        break
                if adds:
                    # Insert at slots without displacing rank 1!
                    new_l = list(orig)
                    for pos, smi in zip(slots, adds):
                        idx = min(pos, len(new_l))
                        new_l.insert(idx, smi)
                    new_l = new_l[:25]
                else:
                    new_l = orig
            else:
                new_l = orig
            rows.append({"molecule_id": mid, "smiles": ";".join(new_l)})
        p_csv = wdir / f"_v56_v2_{cfg_name}.csv"
        pd.DataFrame(rows).to_csv(p_csv, index=False)
        res = score_submission(p_csv, gt)
        ci_v = paired_bootstrap(base_res["per_mol"], res["per_mol"])
        ci_0 = paired_bootstrap(ctrl_res["per_mol"], res["per_mol"])
        out_summary["insertions"][cfg_name] = {"mrr25": res["mrr25"], "strata": res["strata"], "vs_v53s": ci_v, "vs_0514": ci_0}
        print(f"  {cfg_name:15s}: MRR={res['mrr25']:.5f} (hard_np={res['strata']['class3_hard_np']['mrr25']:.5f}) | vs V53-S: {ci_v['delta_mrr']:+.5f} CI={ci_v['ci95']} | vs 0514: {ci_0['delta_mrr']:+.5f}", flush=True)

    Path("experiments/phase3_runs/v56_v2_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"[v56_v2] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
