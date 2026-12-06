#!/usr/bin/env python3
"""Build leak-free Phase D (V54) same-formula Top-25 isomer discrimination feature table.

Works on any completed Phase 2/3 run workdir (dev_400, class1_dev, class3_dev, lockbox)
using strictly saved runtime artifacts + local chemistry (frag_rescore.py + RDKit + NP/pop priors).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_TAUT = rdMolStandardize.TautomerEnumerator()
_MOL_CACHE: dict[str, tuple[str | None, str | None, object | None, tuple[float, ...]]] = {}


def mol_props(smi: str):
    if smi in _MOL_CACHE:
        return _MOL_CACHE[smi]
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            res = (None, None, None, (0.0,) * 8)
            _MOL_CACHE[smi] = res
            return res
        Chem.RemoveStereochemistry(m)
        m = _TAUT.Canonicalize(m)
        ik = Chem.MolToInchiKey(m)[:14]
        fm = rdMolDescriptors.CalcMolFormula(m)
        fp = _MORGAN.GetFingerprint(m)
        props = (
            float(Descriptors.MolLogP(m)),
            float(Descriptors.TPSA(m)),
            float(Descriptors.NumHDonors(m)),
            float(Descriptors.NumHAcceptors(m)),
            float(rdMolDescriptors.CalcNumAromaticRings(m)),
            float(rdMolDescriptors.CalcNumAliphaticRings(m)),
            float(rdMolDescriptors.CalcFractionCSP3(m)),
            float(m.GetNumHeavyAtoms()),
        )
        res = (ik, fm, fp, props)
    except Exception:
        res = (None, None, None, (0.0,) * 8)
    _MOL_CACHE[smi] = res
    return res


def peak_credit_vec(levels, weights, prep, tol: float) -> np.ndarray:
    iw, q, ns, npk = prep
    best = np.zeros(npk, dtype=np.float64)
    for arr, wt in zip(levels, weights):
        if len(arr) == 0 or wt <= 0:
            continue
        a = np.searchsorted(arr, q - tol, "left")
        b = np.searchsorted(arr, q + tol, "right")
        hit = (b > a).reshape(ns, npk).any(axis=0)
        best = np.where(hit & (wt > best), wt, best)
    return best


def z_group(vals: np.ndarray) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    ok = np.isfinite(vals)
    if ok.sum() >= 2:
        xs = vals[ok]
        sd = float(xs.std(ddof=1))
        if sd > 1e-12:
            out[ok] = (xs - float(xs.mean())) / sd
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--sub-csv", default=None, help="Optional base Top-25 CSV (default: stage_submissions/after_cell_27.csv or submission.csv)")
    ap.add_argument("--local-input", required=True)
    ap.add_argument("--out-parquet", required=True)
    args = ap.parse_args()

    t0 = time.time()
    wdir = ROOT / args.workdir if not Path(args.workdir).is_absolute() else Path(args.workdir)
    inp = ROOT / args.local_input if not Path(args.local_input).is_absolute() else Path(args.local_input)
    gt = pd.read_parquet(ROOT / args.gt if not Path(args.gt).is_absolute() else Path(args.gt))

    sys.path.insert(0, str(wdir))
    import frag_rescore

    frag_rescore.warmup()
    cfg = frag_rescore.resolve_cfg(None)
    weights = [1.0, float(cfg["w1"]), float(cfg["w2"])][: int(cfg["max_breaks"]) + 1]
    tol = float(cfg["tol"])

    # Load priors (pool_popularity + natural_products + pool_meta keys)
    pop_map, np_map = {}, {}
    pop_hits = sorted(inp.rglob("pool_popularity.csv"))
    if pop_hits:
        pdf = pd.read_csv(pop_hits[0], usecols=["inchikey14", "pop", "np_coconut", "np_lotus", "np_npatlas", "src_natural_product"])
        pop_map = dict(zip(pdf["inchikey14"].astype(str), pd.to_numeric(pdf["pop"], errors="coerce").fillna(0.0)))
        np_flag = (pdf["np_coconut"].fillna(0).astype(int) | pdf["np_lotus"].fillna(0).astype(int) | pdf["np_npatlas"].fillna(0).astype(int) | pdf["src_natural_product"].fillna(0).astype(int))
        np_map = dict(zip(pdf["inchikey14"].astype(str), np_flag.astype(float)))

    np_table_hits = sorted(inp.rglob("natural_products.parquet"))
    np_table_iks = set()
    if np_table_hits:
        ndf = pd.read_parquet(np_table_hits[0], columns=["ik14"])
        np_table_iks = set(ndf["ik14"].dropna().astype(str))

    pool_hits = sorted(inp.rglob("pool_meta.parquet"))
    pool_iks = set()
    if pool_hits:
        pm = pd.read_parquet(pool_hits[0], columns=["smiles"])
        # Keep raw exact lookup by string/canon optional; exact smiles membership is fast
        pool_smis = set(pm["smiles"].dropna().astype(str))
    else:
        pool_smis = set()

    # Load evidence & scores
    sub_p = Path(args.sub_csv) if args.sub_csv else (wdir / "stage_submissions" / "after_cell_27.csv")
    if not sub_p.is_absolute():
        sub_p = ROOT / sub_p
    if not sub_p.is_file():
        sub_p = wdir / "submission.csv"
    df_sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    sub_map = {str(m): [t.strip() for t in s.split(";") if t.strip()][:25] for m, s in zip(df_sub.molecule_id, df_sub.smiles)}

    # Optional pre-VT0 / FR3-25 stage ranks
    c21_map, c26_map = {}, {}
    for p, target_d in [(wdir / "stage_submissions/after_cell_21.csv", c21_map), (wdir / "stage_submissions/after_cell_26.csv", c26_map)]:
        if p.is_file():
            tdf = pd.read_csv(p, dtype=str, keep_default_na=False)
            for m, s in zip(tdf.molecule_id, tdf.smiles):
                target_d[str(m)] = {mol_props(tok)[0] or tok: r for r, tok in enumerate([x.strip() for x in s.split(";") if x.strip()][:25], 1)}

    ice = json.load(open(wdir / "ice_work/ice_out.json")) if (wdir / "ice_work/ice_out.json").is_file() else {}
    gl = json.load(open(wdir / "gl_work/gl_out.json")) if (wdir / "gl_work/gl_out.json").is_file() else {}

    pub_df = pd.read_parquet(wdir / "neural_public.parquet")
    ours_df = pd.read_parquet(wdir / "neural_ours.parquet")
    ev_df = pd.read_parquet(wdir / "frozen_candidate_evidence.parquet")

    pub_map = {(str(r.molecule_id), str(r.smiles)): r for r in pub_df.itertuples()}
    ours_map = {(str(r.molecule_id), str(r.smiles)): r for r in ours_df.itertuples()}
    ev_map = {(str(r.molecule_id), str(r.smiles)): r for r in ev_df.itertuples()}

    # Load spectra -> preps per molecule
    spec_df = pd.read_parquet(wdir / "effective_query_spectra.parquet")
    spec_preps = {}
    spec_modes = {}
    spec_meta = {}
    for mid, grp in spec_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        sp_list = []
        preps = []
        modes_kept = []
        for r in grp.itertuples():
            sd = dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                adduct=str(r.adduct),
                prec=float(r.precursor_mz),
                mode=1 if "pos" in str(r.ionization_mode).lower() else -1,
            )
            p = frag_rescore._prep_spectrum(sd, cfg)
            if p is not None:
                preps.append(p)
                modes_kept.append(sd["mode"])
            sp_list.append(sd)
        spec_preps[mid_s] = preps
        spec_modes[mid_s] = modes_kept
        spec_meta[mid_s] = (len(sp_list), len({s["adduct"] for s in sp_list}), int(any(s["mode"] == 1 for s in sp_list)))

    frag_cache = {}
    rows = []
    for gt_r in gt.itertuples():
        mid = str(gt_r.molecule_id)
        gt_ik = str(gt_r.canon_ik14)
        cluster = str(getattr(gt_r, "analogue_cluster", mid))
        cands = sub_map.get(mid, [])[:25]
        if not cands:
            continue

        parsed = [mol_props(s) for s in cands]
        # Group by formula inside Top-25
        fm_groups: dict[str, list[int]] = {}
        for idx, (ik, fm, _, _) in enumerate(parsed):
            if fm:
                fm_groups.setdefault(fm, []).append(idx)

        preps = spec_preps.get(mid, [])
        modes_k = spec_modes.get(mid, [])
        n_spec, n_add, is_pos = spec_meta.get(mid, (1, 1, 1))

        # Precompute per-cand fragment credits per spectrum
        cand_credits = []
        cand_phys = np.full(len(cands), np.nan, dtype=np.float64)
        for idx, smi in enumerate(cands):
            lv = frag_rescore.candidate_levels(smi, cfg=cfg, cache=frag_cache)
            if lv is None or not preps:
                cand_credits.append([])
                if lv is not None:
                    cand_phys[idx] = 0.0
            else:
                vecs = [peak_credit_vec(lv, weights, pr, tol) for pr in preps]
                cand_credits.append(vecs)
                cand_phys[idx] = float(np.mean([float(pr[0] @ v) for pr, v in zip(preps, vecs)]))

        mi = ice.get(mid, {})
        mg = gl.get(mid, {})

        for fm, g_idxs in fm_groups.items():
            if len(g_idxs) < 2:
                continue
            g0 = g_idxs[0]  # incumbent best-ranked member of this same-formula group
            fp0 = parsed[g0][2]
            props0 = parsed[g0][3]

            # Raw arrays within group
            raw_inv_rank = np.array([1.0 / (i + 1) for i in g_idxs], dtype=np.float64)
            raw_ice = np.array([float(mi[cands[i]]) if mi.get(cands[i]) is not None else np.nan for i in g_idxs], dtype=np.float64)
            raw_gl = np.array([float(mg[cands[i]]) if mg.get(cands[i]) is not None else np.nan for i in g_idxs], dtype=np.float64)
            raw_phys = cand_phys[g_idxs]

            raw_pub = np.array([
                float(pub_map[(mid, cands[i])].neural_score)
                if ((mid, cands[i]) in pub_map and pub_map[(mid, cands[i])].neural_ok)
                else np.nan
                for i in g_idxs
            ], dtype=np.float64)
            raw_pub_cos = np.array([
                float(pub_map[(mid, cands[i])].neural_cos)
                if ((mid, cands[i]) in pub_map and pub_map[(mid, cands[i])].neural_ok)
                else np.nan
                for i in g_idxs
            ], dtype=np.float64)
            raw_ours = np.array([
                float(ours_map[(mid, cands[i])].neural_score)
                if ((mid, cands[i]) in ours_map and ours_map[(mid, cands[i])].neural_ok)
                else np.nan
                for i in g_idxs
            ], dtype=np.float64)
            raw_ours_cos = np.array([
                float(ours_map[(mid, cands[i])].neural_cos)
                if ((mid, cands[i]) in ours_map and ours_map[(mid, cands[i])].neural_ok)
                else np.nan
                for i in g_idxs
            ], dtype=np.float64)

            z_inv = z_group(raw_inv_rank)
            z_ice = z_group(raw_ice)
            z_gl = z_group(raw_gl)
            z_phys = z_group(raw_phys)
            z_pub = z_group(raw_pub)
            z_pub_cos = z_group(raw_pub_cos)
            z_ours = z_group(raw_ours)
            z_ours_cos = z_group(raw_ours_cos)

            ice_cov = int(np.isfinite(raw_ice).sum())
            gl_cov = int(np.isfinite(raw_gl).sum())

            for pos_in_g, idx in enumerate(g_idxs):
                smi = cands[idx]
                ik, _, fp, props = parsed[idx]
                evr = ev_map.get((mid, smi))
                lib_max = float(evr.library_max) if evr is not None else 0.0
                eng2_r = float(evr.engine2_rank) if (evr is not None and np.isfinite(evr.engine2_rank)) else 50.0
                main_r = float(evr.main_rank) if (evr is not None and np.isfinite(evr.main_rank)) else 50.0
                pc_r = float(evr.pubchem_rank) if (evr is not None and np.isfinite(evr.pubchem_rank)) else 50.0

                # Exclusive fragment intensity vs group leader g0 + CE/polarity agreement
                excl_gain, excl_loss, excl_n_peaks = 0.0, 0.0, 0
                excl_ce_consist, excl_pol_agree = 0.0, 0.0
                vecs_i = cand_credits[idx]
                vecs_0 = cand_credits[g0]
                if preps and vecs_i and vecs_0:
                    gains, losses, nps, signs = [], [], [], []
                    pos_m, neg_m = [], []
                    for pr, vi, v0, md_k in zip(preps, vecs_i, vecs_0, modes_k or [1] * len(preps)):
                        iw = pr[0]
                        diff = vi - v0
                        g_v = float(iw @ np.maximum(0.0, diff))
                        l_v = float(iw @ np.maximum(0.0, -diff))
                        gains.append(g_v)
                        losses.append(l_v)
                        nps.append(int(((vi > 0) & (v0 == 0)).sum()) - int(((v0 > 0) & (vi == 0)).sum()))
                        net_m = g_v - l_v
                        if net_m > 1e-9:
                            signs.append(1.0)
                        elif net_m < -1e-9:
                            signs.append(-1.0)
                        else:
                            signs.append(0.0)
                        if md_k == 1:
                            pos_m.append(net_m)
                        else:
                            neg_m.append(net_m)
                    excl_gain = float(np.mean(gains))
                    excl_loss = float(np.mean(losses))
                    excl_n_peaks = float(np.mean(nps))
                    excl_ce_consist = float(np.mean(signs))
                    if pos_m and neg_m:
                        mp_m, mn_m = float(np.mean(pos_m)), float(np.mean(neg_m))
                        if mp_m > 1e-9 and mn_m > 1e-9:
                            excl_pol_agree = 1.0
                        elif mp_m < -1e-9 and mn_m < -1e-9:
                            excl_pol_agree = -1.0

                tan_0 = float(DataStructs.TanimotoSimilarity(fp, fp0)) if (fp is not None and fp0 is not None) else 0.0
                c21_r = c21_map.get(mid, {}).get(ik, 30)
                c26_r = c26_map.get(mid, {}).get(ik, 30)

                def diff0(arr, k):
                    return float(arr[k] - arr[0]) if (np.isfinite(arr[k]) and np.isfinite(arr[0])) else 0.0

                rows.append({
                    "molecule_id": mid,
                    "analogue_cluster": cluster,
                    "formula": fm,
                    "group_size": len(g_idxs),
                    "rank": idx + 1,
                    "group_pos": pos_in_g,
                    "smiles": smi,
                    "canon_ik14": ik,
                    "is_gt": int(ik == gt_ik),
                    "inv_rank": float(raw_inv_rank[pos_in_g]),
                    "z_inv_rank": float(z_inv[pos_in_g]),
                    "c21_inv_rank": 1.0 / float(c21_r),
                    "c26_inv_rank": 1.0 / float(c26_r),
                    "ice_raw": float(raw_ice[pos_in_g]) if np.isfinite(raw_ice[pos_in_g]) else 0.0,
                    "ice_cov_flag": float(np.isfinite(raw_ice[pos_in_g])),
                    "ice_cov_n": float(ice_cov),
                    "z_ice": float(z_ice[pos_in_g]),
                    "diff0_ice": diff0(raw_ice, pos_in_g),
                    "gl_raw": float(raw_gl[pos_in_g]) if np.isfinite(raw_gl[pos_in_g]) else 0.0,
                    "gl_cov_flag": float(np.isfinite(raw_gl[pos_in_g])),
                    "gl_cov_n": float(gl_cov),
                    "z_gl": float(z_gl[pos_in_g]),
                    "diff0_gl": diff0(raw_gl, pos_in_g),
                    "z_ice_gl_prod": float(z_ice[pos_in_g] * z_gl[pos_in_g]),
                    "z_ice_gl_min": float(min(z_ice[pos_in_g], z_gl[pos_in_g])) if (ice_cov >= 2 and gl_cov >= 2) else 0.0,
                    "z_pub": float(z_pub[pos_in_g]),
                    "z_pub_cos": float(z_pub_cos[pos_in_g]),
                    "z_ours": float(z_ours[pos_in_g]),
                    "z_ours_cos": float(z_ours_cos[pos_in_g]),
                    "diff0_ours": diff0(raw_ours, pos_in_g),
                    "z_phys": float(z_phys[pos_in_g]),
                    "phys_raw": float(raw_phys[pos_in_g]) if np.isfinite(raw_phys[pos_in_g]) else 0.0,
                    "excl_gain": excl_gain,
                    "excl_loss": excl_loss,
                    "excl_net": excl_gain - excl_loss,
                    "excl_n_peaks": excl_n_peaks,
                    "excl_ce_consist": excl_ce_consist,
                    "excl_pol_agree": excl_pol_agree,
                    "eng2_inv_rank": (1.0 / eng2_r) if 0 < eng2_r < 50 else 0.0,
                    "main_inv_rank": (1.0 / main_r) if 0 < main_r < 50 else 0.0,
                    "pc_inv_rank": (1.0 / pc_r) if 0 < pc_r < 50 else 0.0,
                    "library_max": lib_max,
                    "pop": float(pop_map.get(ik, 0.0)),
                    "is_np": float(ik in np_table_iks or np_map.get(ik, 0.0) > 0),
                    "in_pool": float(smi in pool_smis),
                    "tan_to_g0": tan_0,
                    "d_logp": props[0] - props0[0],
                    "d_tpsa": (props[1] - props0[1]) / 50.0,
                    "d_hbd": props[2] - props0[2],
                    "d_hba": props[3] - props0[3],
                    "d_arom": props[4] - props0[4],
                    "d_aliph": props[5] - props0[5],
                    "d_fsp3": props[6] - props0[6],
                    "n_spec": float(n_spec),
                    "n_add": float(n_add),
                    "is_pos": float(is_pos),
                })

    out_df = pd.DataFrame(rows)
    out_p = ROOT / args.out_parquet if not Path(args.out_parquet).is_absolute() else Path(args.out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_p, index=False)
    print(f"Saved {len(out_df)} group-candidate rows ({out_df['molecule_id'].nunique()} mols, {out_df['is_gt'].sum()} gt hits) -> {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
