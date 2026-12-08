#!/usr/bin/env python3
"""Test V60 Unified Candidate Pool Recovery (eng_lists + analog_cands) scored by
V10, V9, CP, V11 on np_c1, np_c2, np_c3.
"""
from __future__ import annotations

import glob
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import canon_info, score_submission  # noqa: E402


def score_extra_neural(cohort: str, extra_by_mid: dict[str, list[str]]) -> dict[str, dict[str, dict[str, float]]]:
    """Score extra_by_mid[mid] = [top25 + extras] using V10, V9, CP, V11."""
    local_input = ROOT / "datasets" / "local_kaggle_input" / f"{cohort}_0531"
    v10_hits = sorted(glob.glob(f"{local_input}/**/final_v10_fwdfrag.pt", recursive=True))
    v10_cv = sorted(glob.glob(f"{local_input}/**/best_validation_v10_fwdfrag.pt", recursive=True))
    v9_hits = sorted(glob.glob(f"{local_input}/**/final_v9_fwdfrag.pt", recursive=True))
    cp_hits = sorted(glob.glob(f"{local_input}/**/final_crossphys.pt", recursive=True))
    v7g_hits = sorted(glob.glob(f"{local_input}/**/v7_g_xinst_final/final_model.pt", recursive=True))
    v11_cv = sorted(glob.glob(f"{local_input}/**/best_validation_v11_isomercross.pt", recursive=True))
    v11_fn = sorted(glob.glob(f"{local_input}/**/final_v11_isomercross.pt", recursive=True))

    for p in (
        str(Path(v11_cv[0]).parent),
        str(Path(v10_hits[0]).parent),
        str(Path(v9_hits[0]).parent),
        str(Path(cp_hits[0]).parent),
        str(Path(v7g_hits[0]).parent.parent),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    import magma_v2_kit as mk
    import v6_phys_kit as v6k
    import v7_crossphys_kit as v7c
    import v9_fwdfrag_kit as v9k
    import v10_fwdfrag_kit as v10k
    import v11_isomer_crossphys_kit as v11k

    test_df = pd.read_parquet(local_input / "enveda-CASMI26-molecule-id-mass-spectra" / "test.parquet")
    qrows = {}
    for r in test_df.itertuples(index=False):
        qrows.setdefault(str(r.molecule_id), []).append(r)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    dtype = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)

    gcache, fcache, fcache255, fcache256, elcache, ftcache = {}, {}, {}, {}, {}, {}
    for cs in extra_by_mid.values():
        for s in cs:
            if s not in fcache:
                fi = mk.enumerate_cleavage_v2(str(s), return_masks=True)
                fcache[s] = fi
                mol = Chem.MolFromSmiles(str(s))
                if fi is not None and mol is not None:
                    elcache[s] = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][: int(fi["n_atoms"])], dtype=np.uint8)
                else:
                    elcache[s] = np.zeros(1, dtype=np.uint8)
            if s not in gcache:
                gcache[s] = v6k.smiles_to_graph(str(s), max_atoms=96)

    def _run_model_v10(ckpts):
        acc = {}
        for p in ckpts:
            ck = torch.load(p, map_location=dev, weights_only=False)
            net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(dev)
            net.load_state_dict(ck["state_dict"], strict=True)
            net.eval()
            with torch.inference_mode():
                for mid, cs in extra_by_mid.items():
                    rows = qrows.get(mid, [])[:32]
                    if not rows or len(cs) < 2:
                        continue
                    gs = [gcache.get(s) or dummy_g for s in cs]
                    vg = [gcache.get(s) is not None for s in cs]
                    K = len(cs)
                    gb = v6k.collate_graphs(gs, torch.device(dev))
                    with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                        H, av, gm, adj, ae = net.encode_graphs(gb, edge_drop=0.0)
                    Ag = H.shape[1]
                    mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
                    for s in cs:
                        fi = fcache.get(s)
                        if fi is not None and len(fi["mass"]) > 255:
                            fi = fcache255.setdefault(s, mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True))
                        mr, ff, fm, fn = v10k.build_frag_tensors_v10(fi, max_atoms=Ag, max_frags=256)
                        el = elcache.get(s, np.zeros(1, dtype=np.uint8))
                        mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(el); fn_l.append(fn)
                    max_k = max(max(fn_l), 1)
                    mret_t = torch.zeros((K, max_k, Ag), dtype=torch.float32, device=dev)
                    fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=dev)
                    fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
                    for ci, fn in enumerate(fn_l):
                        if fn > 0:
                            mret_t[ci, :fn, :Ag] = torch.from_numpy(mr_l[ci][:, :Ag]).to(dev)
                            fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                            fvt_t[ci, :fn] = True
                    cgroups = {}
                    for r in rows:
                        try:
                            prec = float(r.precursor_mz)
                            mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                            it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                            if len(mz) != len(it) or len(mz) < 2:
                                continue
                            ad = str(getattr(r, "adduct", "") or "")
                            aid = v6k.adduct_to_index(ad)
                            pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                            cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                            cgroups.setdefault((ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1)), []).append((mz, it, prec))
                        except Exception:
                            continue
                    sc_tot = np.zeros(K, dtype=np.float64)
                    nsp = 0
                    for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                        _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol_i)
                        with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                            c10 = net.encode_condition(
                                torch.full((K,), aid, dtype=torch.long, device=dev),
                                torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                                torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                                torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                                torch.ones((K,), dtype=torch.float32, device=dev),
                                torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                            )
                            p10 = net.predict_from_graph_tokens(
                                H, av, gm, adj, ae, mret_t, fft_t, fvt_t, c10,
                                torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                            )
                        p10_np = p10.float().cpu().numpy()
                        fg_l = [v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                        for mz, it, prec in spl:
                            for ci in range(K):
                                if fn_l[ci] == 0:
                                    continue
                                _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                                    mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, : fn_l[ci], :],
                                    ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                                )
                                sc_tot[ci] += c75
                            nsp += 1
                    if nsp > 0:
                        d = acc.setdefault(mid, {})
                        for i, s in enumerate(cs):
                            if vg[i]:
                                d[s] = d.get(s, 0.0) + float(sc_tot[i] / nsp) / len(ckpts)
        return acc

    v10_ckpts = [v10_hits[0]] + ([v10_cv[0]] if v10_cv else [])
    return {"v10": _run_model_v10(v10_ckpts)}


def main() -> None:
    for cohort in ("np_c3",):
        w = ROOT / "experiments" / "phase4_runs" / f"{cohort}_0531"
        gt_df = pd.read_parquet(ROOT / "data" / "phase4_np_lockbox" / cohort / "ground_truth.parquet")
        gt_map = dict(zip(gt_df["molecule_id"].astype(str), gt_df["canon_ik14"].astype(str)))
        sub_df = pd.read_csv(w / "submission.csv", dtype=str, keep_default_na=False)
        lists = {str(m): [t for t in s.split(";") if t] for m, s in zip(sub_df["molecule_id"], sub_df["smiles"])}
        ev_df = pd.read_parquet(w / "frozen_candidate_evidence.parquet")
        lib_max = {str(k): float(v) for k, v in ev_df.groupby("molecule_id")["library_max"].max().items()}
        eng = json.loads((w / "eng_lists.json").read_text())
        an = json.loads((w / "analog_cands.json").read_text())

        pool_by_mid = {}
        extra_src = {}
        for mid, L in lists.items():
            if lib_max.get(mid, 0.0) >= 0.825:
                continue
            seen_ik = {canon_info(s)[0] for s in L[:25] if canon_info(s)[0]}
            extras = []
            for s in (eng.get(mid, {}).get("smiles") or []):
                k = canon_info(s)[0]
                if k and k not in seen_ik:
                    seen_ik.add(k)
                    extras.append((s, "eng"))
            an_e = an.get(mid, {})
            an_cands = sorted((an_e.get("cands") or {}).items(), key=lambda kv: -kv[1])
            for ka, _ in an_cands[:3]:
                sa = (an_e.get("smiles") or {}).get(ka)
                if sa:
                    k = canon_info(sa)[0]
                    if k and k not in seen_ik:
                        seen_ik.add(k)
                        extras.append((sa, "analog"))
            if extras:
                pool_by_mid[mid] = L[:25] + [s for s, _ in extras]
                extra_src[mid] = {s: src for s, src in extras}

        scores = score_extra_neural(cohort, pool_by_mid)["v10"]
        for mid in ["NPLB_NP_C3_RIMDDIPKIZTBHU", "NPLB_NP_C3_FYTGEKJFCXSGKK", "NPLB_NP_C3_KLXHCGFNNUQTEY", "NPLB_NP_C3_AFYDAFXMWIUNQY", "NPLB_NP_C3_CLBIEZBAENPDFY"]:
            cs = pool_by_mid.get(mid, [])
            sc = scores.get(mid, {})
            gk = gt_map[mid]
            ranked = sorted(cs, key=lambda s: -sc.get(s, -1e9))
            gt_pos = next((i + 1 for i, s in enumerate(ranked) if canon_info(s)[0] == gk), None)
            print(f"{mid}: pool_len={len(cs)}, V10_rank={gt_pos}/{len(cs)}")


if __name__ == "__main__":
    main()
