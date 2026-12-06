#!/usr/bin/env python3
"""Phase E (V55): Analog-conditioned 1-step & 2-step derive recovery + gated neural/frag scoring."""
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
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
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
_TAUT = rdMolStandardize.TautomerEnumerator()
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def canon_ik(smi: str) -> str | None:
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        m = _TAUT.Canonicalize(m)
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--local-input", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--max-parents", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=2)
    ap.add_argument("--lib-gate", type=float, default=0.72)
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

    # Load Saner v1 scorer on CUDA for scoring new derived candidates
    s_dir = inp / "casmi-spectrum-model-v1/casmi_spectrum_model_v1"
    sys.path.insert(0, str(s_dir))
    import features as s_feat
    import model as s_mod
    s_cfg = json.loads((s_dir / "config_used.json").read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = s_mod.SpectrumCandidateModel(s_cfg).to(dev)
    net.load_state_dict(torch.load(s_dir / "final_model.pt", map_location=dev, weights_only=True))
    net.eval()

    sub_df = pd.read_csv(wdir / "submission.csv", dtype=str, keep_default_na=False)
    pre_vt = pd.read_csv(wdir / "stage_submissions/after_cell_26.csv", dtype=str, keep_default_na=False)
    pre_map = {str(m): [t.strip() for t in s.split(";") if t.strip()][:25] for m, s in zip(pre_vt.molecule_id, pre_vt.smiles)}
    sub_map = {str(m): [t.strip() for t in s.split(";") if t.strip()][:25] for m, s in zip(sub_df.molecule_id, sub_df.smiles)}

    ev = pd.read_parquet(wdir / "frozen_candidate_evidence.parquet")
    lm = ev.groupby("molecule_id")["library_max"].max().to_dict()
    eng_lists = json.load(open(wdir / "eng_lists.json")) if (wdir / "eng_lists.json").is_file() else {}
    spec_df = pd.read_parquet(wdir / "effective_query_spectra.parquet")

    # Precompute spectrum embeddings & frag preps per molecule
    spec_data = {}
    for mid, grp in spec_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        masses, preps = [], []
        embs = []
        for r in grp.itertuples():
            ad = str(r.adduct)
            if ad in ADDUCT_DELTA:
                masses.append(float(r.precursor_mz) - ADDUCT_DELTA[ad])
            sd = dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                adduct=ad, prec=float(r.precursor_mz),
                mode=1 if "pos" in str(r.ionization_mode).lower() else -1,
            )
            pr = frag_rescore._prep_spectrum(sd, cfg)
            if pr is not None:
                preps.append(pr)
            try:
                px, ln = s_feat.peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), max_peaks=s_cfg.get("max_peaks", 96))
                meta, ad_ix = s_feat.metadata(float(r.precursor_mz), ad, r.ionization_mode, r.collision_energy_ev)
                with torch.no_grad():
                    e_s, _ = net.encode_spectra(
                        torch.tensor(px[None], device=dev),
                        torch.tensor([ln], device=dev),
                        torch.tensor(meta[None], device=dev),
                        torch.tensor([ad_ix], device=dev),
                    )
                    embs.append(e_s[0].cpu().numpy())
            except Exception:
                pass
        if masses and embs:
            spec_data[mid_s] = {
                "target_mass": float(np.median(masses)),
                "preps": preps,
                "spec_emb": np.mean(embs, axis=0),
            }

    b_res = score_submission(wdir / "submission.csv", gt)
    n_missed = 0
    n_recovered_1step = 0
    n_recovered_2step = 0
    cand_pool_all = {}

    for gt_r in gt.itertuples():
        mid = str(gt_r.molecule_id)
        gt_ik = str(gt_r.canon_ik14)
        cur = sub_map.get(mid, [])
        if mid not in spec_data or float(lm.get(mid, 0.0) or 0.0) >= args.lib_gate:
            continue
        sd = spec_data[mid]
        m_t = sd["target_mass"]

        parents = []
        seen_p = set()
        for src_list in (pre_map.get(mid, []), eng_lists.get(mid, {}).get("smiles", [])):
            for s in src_list[:10]:
                ik = canon_ik(s)
                if ik and ik not in seen_p:
                    seen_p.add(ik)
                    parents.append(s)
                if len(parents) >= args.max_parents:
                    break
            if len(parents) >= args.max_parents:
                break

        cur_iks = {canon_ik(s) for s in cur if canon_ik(s)}
        miss = gt_ik not in cur_iks
        if miss:
            n_missed += 1

        der_1, der_2 = set(), set()
        for p_smi in parents:
            mol_p = Chem.MolFromSmiles(p_smi)
            if mol_p is None:
                continue
            m_p = rdMolDescriptors.CalcExactMolWt(mol_p)
            delta = m_t - m_p
            if abs(delta) < 0.5 or abs(delta) > 260.0:
                continue
            prods1 = derive.derive(p_smi, delta, tol=0.005, max_steps=1, max_per_analog=40)
            der_1.update(prods1)
            if args.max_steps >= 2:
                prods2 = derive.derive(p_smi, delta, tol=0.005, max_steps=2, max_per_analog=60)
                der_2.update(prods2)

        all_new = {}
        for s in list(der_1 | der_2):
            ik = canon_ik(s)
            if ik and ik not in cur_iks and ik not in all_new:
                all_new[ik] = s

        if miss:
            if gt_ik in {canon_ik(s) for s in der_1}:
                n_recovered_1step += 1
            if gt_ik in all_new:
                n_recovered_2step += 1

        if not all_new:
            continue

        # Score new derived candidates with Saner v1 + frag_rescore
        new_smis = list(all_new.values())[:60]
        fps = []
        valid_smis = []
        for s in new_smis:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                fps.append(_MORGAN.GetFingerprintAsNumPy(m))
                valid_smis.append(s)
        if not valid_smis:
            continue
        with torch.no_grad():
            m_emb = net.encode_molecules(torch.tensor(np.asarray(fps, dtype=np.float32), device=dev)).cpu().numpy()
        cos_new = m_emb @ sd["spec_emb"]
        frag_new = []
        for s in valid_smis:
            lv = frag_rescore.candidate_levels(s, cfg=cfg)
            if lv is None or not sd["preps"]:
                frag_new.append(0.0)
            else:
                vals = []
                for pr in sd["preps"]:
                    iw, q, ns, npk = pr
                    best = np.zeros(npk, dtype=np.float64)
                    for arr, wt in zip(lv, weights):
                        if len(arr) == 0 or wt <= 0: continue
                        a = np.searchsorted(arr, q - tol, "left")
                        b = np.searchsorted(arr, q + tol, "right")
                        hit = (b > a).reshape(ns, npk).any(axis=0)
                        best = np.where(hit & (wt > best), wt, best)
                    vals.append(float(iw @ best))
                frag_new.append(float(np.mean(vals)))
        comb_new = cos_new + 0.35 * np.asarray(frag_new)
        order = np.argsort(-comb_new)
        cand_pool_all[mid] = [(valid_smis[i], float(cos_new[i]), float(frag_new[i]), float(comb_new[i])) for i in order[:5]]

    # Test tail-slot & mid-slot gated insertions ([rank 6..12] vs [rank 15..20])
    for ins_pos in (5, 8, 12, 16):
        tmp_rows = []
        for mid, smis_s in zip(sub_df.molecule_id, sub_df.smiles):
            L = [t for t in smis_s.split(";") if t][:25]
            c_new = [x[0] for x in cand_pool_all.get(str(mid), [])[:3]]
            if c_new:
                out = L[:ins_pos] + c_new + L[ins_pos:]
                seen = set()
                out = [s for s in out if not (canon_ik(s) in seen or seen.add(canon_ik(s)))][:25]
            else:
                out = L
            tmp_rows.append(";".join(out))
        tmp_p = wdir / f"_v55_ins{ins_pos}.csv"
        pd.DataFrame({"molecule_id": sub_df.molecule_id, "smiles": tmp_rows}).to_csv(tmp_p, index=False)
        r = score_submission(tmp_p, gt)
        ci = paired_bootstrap(b_res["per_mol"], r["per_mol"])
        print(f"V55 insert@{ins_pos:2d} MRR={r['mrr25']:.5f} R@1={r['r1']:.4f} R@5={r['r5']:.4f} R@25={r['r25']:.4f} | d={ci['delta_mrr']:+.5f} CI={ci['ci95']} (+{ci['improved_mols']}/-{ci['regressed_mols']})")

    print(f"\nMissed Top-25 under lib_gate<{args.lib_gate}: {n_missed} | 1-step recovered={n_recovered_1step} | 2-step recovered={n_recovered_2step} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
