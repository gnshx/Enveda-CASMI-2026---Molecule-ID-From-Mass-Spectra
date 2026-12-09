#!/usr/bin/env python3
"""Score all expanded union candidates with V10, V9, CrossPhys (CP), and V11 (fold-safe checkpoints)
and update v61_expanded_pool.parquet with full neural coverage.
"""
from __future__ import annotations

import glob
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def score_full_neural(cohort: str, cands_by_mid: dict[str, list[str]]) -> dict[str, dict[str, dict[str, float]]]:
    wdir = ROOT / "experiments/phase4_runs" / f"{cohort}_0531"
    cache_p = wdir / "v61_neural_union_full.pkl"
    if cache_p.is_file():
        return pickle.loads(cache_p.read_bytes())

    # Reuse V10 if already scored
    v10_prev = {}
    v10_p = wdir / "v61_neural_union.pkl"
    if v10_p.is_file():
        v10_prev = pickle.loads(v10_p.read_bytes()).get("v10", {})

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

    import magma_v2_kit as mk  # type: ignore
    import v6_phys_kit as v6k  # type: ignore
    import v7_crossphys_kit as v7c  # type: ignore
    import v7_xinst_kit as v7k  # type: ignore
    import v9_fwdfrag_kit as v9k  # type: ignore
    import v10_fwdfrag_kit as v10k  # type: ignore
    import v11_isomer_crossphys_kit as v11k  # type: ignore

    test_df = pd.read_parquet(local_input / "enveda-CASMI26-molecule-id-mass-spectra" / "test.parquet")
    qrows: dict[str, list] = {}
    for r in test_df.itertuples(index=False):
        qrows.setdefault(str(r.molecule_id), []).append(r)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    dtype = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)

    gcache, fcache, fcache256, fcache191, ftcache = {}, {}, {}, {}, {}
    fm_cache: dict[str, str] = {}
    for cs in cands_by_mid.values():
        for s in cs:
            if s not in fcache:
                fcache[s] = mk.enumerate_cleavage_v2(str(s), return_masks=True)
            if s not in gcache:
                gcache[s] = v6k.smiles_to_graph(str(s), max_atoms=96)
            if s not in fm_cache:
                m = Chem.MolFromSmiles(str(s))
                fm_cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""

    # 1. V9
    v9_out: dict[str, dict[str, float]] = {}
    v9ck = torch.load(v9_hits[0], map_location=dev, weights_only=False)
    v9net = v9k.V9TimsFwdFrag(v9ck["cfg"]).to(dev)
    v9net.load_state_dict(v9ck["state_dict"], strict=True)
    v9net.eval()
    with torch.inference_mode():
        for mid, cs in cands_by_mid.items():
            rows = qrows.get(mid, [])[:32]
            if not rows or len(cs) < 2:
                continue
            gs = [gcache.get(s) or dummy_g for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            K = len(cs)
            gb = v6k.collate_graphs(gs, torch.device(dev))
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                H9, av9, gm9, adj9 = v9net.encode_graphs(gb, edge_drop=0.0)
            Ag9 = H9.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s in cs:
                fi9 = fcache.get(s)
                if fi9 is not None and len(fi9["mass"]) > 256:
                    fi9 = fcache256.setdefault(s, mk.enumerate_cleavage_v2(str(s), max_frags_out=256, return_masks=True))
                mr, ff, fm, fn = v9k.build_frag_tensors_from_finfo(fi9, max_atoms=Ag9, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag9), dtype=torch.float32, device=dev)
            fft_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=dev)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
            for ci, fn in enumerate(fn_l):
                if fn > 0:
                    mret_t[ci, :fn, :Ag9] = torch.from_numpy(mr_l[ci][:, :Ag9]).to(dev)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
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
                    cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
                except Exception:
                    continue
            if not cgroups:
                continue
            sc9 = np.zeros(K, dtype=np.float64)
            nsp9 = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v9k.get_ion_channel_offsets(ad, pol_i)
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                    c9 = v9net.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=dev),
                        torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                        torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                        torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                        torch.ones((K,), dtype=torch.float32, device=dev),
                        torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                    )
                    p9 = v9net.predict_from_graph_tokens(
                        H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                        torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                    )
                p9_np = p9.float().cpu().numpy()
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0:
                            continue
                        c75, _, _ = v9k.score_forward_merged_stein_scott(
                            mz, it, prec, pol_i, ad, fm_l[ci], p9_np[ci, : fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                        )
                        sc9[ci] += c75
                    nsp9 += 1
            if nsp9 > 0:
                v9_out[mid] = {s: float(sc9[i] / nsp9) for i, s in enumerate(cs) if vg[i]}
    del v9net, v9ck
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 2. CrossPhys (CP)
    cp_out: dict[str, dict[str, float]] = {}
    gck = torch.load(v7g_hits[0], map_location=dev, weights_only=True)
    gnet = v7k.V7GraphXInst(gck["cfg"]).to(dev)
    gnet.load_state_dict(gck["state_dict"], strict=True)
    gnet.eval()
    cpck = torch.load(cp_hits[0], map_location=dev, weights_only=False)
    cphead = v7c.V7CrossPhysHead(**cpck["cfg"]).to(dev)
    cphead.load_state_dict(cpck["state_dict"], strict=True)
    cphead.eval()
    P_CP = 48
    with torch.inference_mode():
        for mid, cs in cands_by_mid.items():
            rows = qrows.get(mid, [])[:32]
            if not rows or len(cs) < 2:
                continue
            vrecs48 = []
            for r in rows:
                try:
                    prec = float(r.precursor_mz)
                    mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                    it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                    if len(mz) != len(it) or len(mz) < 3:
                        continue
                    add = str(getattr(r, "adduct", "") or "")
                    pol_f = v6k.parse_pol(getattr(r, "ionization_mode", ""), add)
                    pol_i = 1 if pol_f >= 0.0 else -1
                    cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                    meta4 = v6k.build_meta_v4(prec, cev, cek, pol_f)
                    aid = v6k.adduct_to_index(add)
                    m48, i48 = mz, it
                    if len(m48) > P_CP:
                        top = np.argsort(-i48)[:P_CP]
                        top.sort()
                        m48, i48 = m48[top], i48[top]
                    L48 = len(m48)
                    pk48 = np.zeros((P_CP, 4), dtype=np.float32)
                    if L48 > 0:
                        pk48[:L48, 0] = (m48 / 1000.0).astype(np.float32)
                        pk48[:L48, 1] = np.sqrt(np.clip(i48, 0.0, 1.0)).astype(np.float32)
                        pk48[:L48, 2] = (np.log1p(100.0 * np.clip(i48, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
                        pk48[:L48, 3] = (np.maximum(0.0, prec - m48) / 1000.0).astype(np.float32)
                    vrecs48.append((pk48, L48, meta4, aid, m48, i48, prec, pol_i, add))
                    if len(vrecs48) >= 16:
                        break
                except Exception:
                    continue
            if not vrecs48:
                continue
            gs = [gcache.get(s) or dummy_g for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            gb = v6k.collate_graphs(gs, torch.device(dev))
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                ha, av, _, _, _ = v7c.extract_v7g_graph_tokens(gnet, gb)
            ha_f = ha.float()
            K = len(cs)
            Ag = ha_f.shape[1]
            unseen_f = [s for s in cs if s not in ftcache]
            if unseen_f:
                ft_arr, _ = v6k.parse_formula_targets([fm_cache[s] for s in unseen_f])
                for si, ss in enumerate(unseen_f):
                    ftcache[ss] = ft_arr[si]
            ft_c = torch.from_numpy(np.stack([ftcache[s] for s in cs], axis=0)).to(dev, dtype=torch.float32)
            x4 = torch.from_numpy(np.stack([v[0] for v in vrecs48])).to(dev)
            l4 = torch.tensor([v[1] for v in vrecs48], device=dev, dtype=torch.long)
            m4 = torch.from_numpy(np.stack([v[2] for v in vrecs48])).to(dev)
            a4 = torch.tensor([v[3] for v in vrecs48], device=dev, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                hp_b, pv_b, _, _, _, fp_b, ql_b = v7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
            wq4 = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
            sccp = np.zeros(K, dtype=np.float64)
            for bi, (pk48, L48, meta4, aid, m48, i48, prec, pol_i, add) in enumerate(vrecs48):
                fl1 = (fp_b[bi : bi + 1].float() - ft_c).abs().mean(dim=-1)
                pf_np = np.zeros((K, P_CP, Ag, 6), dtype=np.float32)
                pp_np = np.zeros((K, P_CP, 4), dtype=np.float32)
                ms_np = np.zeros((K, 4), dtype=np.float32)
                cm_np = np.zeros((K, 3), dtype=np.float32)
                for ci, s in enumerate(cs):
                    fi = fcache.get(s)
                    na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                    cal, raw_m, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, add, fi, ppm_sigma=7.0)
                    ms_np[ci] = [cal, raw_m, cov1, fexp]
                    nf = float(len(fi["mass"])) if fi is not None else 0.0
                    nr = float(fi["n_rings"]) if fi is not None else 0.0
                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                    if L48 > 0 and na > 0:
                        pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pol_i, add, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                        pf_np[ci, :L48, :na, :] = pf[:, :na, :]
                        pp_np[ci, :L48, :] = pp
                ms_t = torch.from_numpy(ms_np).to(dev)
                cm_t = torch.from_numpy(cm_np).to(dev)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                hp_r = hp_b[bi : bi + 1].float().expand(K, P_CP, -1)
                pv_r = pv_b[bi : bi + 1].expand(K, P_CP)
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                    scc, _ = cphead(hp_r, pv_r, ha_f, av, torch.from_numpy(pf_np).to(dev), torch.from_numpy(pp_np).to(dev), cphys, ms_t[:, 0])
                sccp += float(wq4[bi]) * scc.float().cpu().numpy()
            cp_out[mid] = {s: float(sccp[i]) for i, s in enumerate(cs) if vg[i]}
    del gnet, gck, cphead, cpck
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 3. V11 (0.60*CV + 0.40*FINAL)
    v11_ckpts = [(v11_cv[0], 0.60), (v11_fn[0], 0.40)]
    v11_sum: dict[str, dict[str, float]] = {}
    v11_wsum: dict[str, dict[str, float]] = {}
    for v11_p, v11_w in v11_ckpts:
        v11ck = torch.load(v11_p, map_location=dev, weights_only=False)
        v11net = v11k.V11MultiSpecIsomerCrossPhys(v11ck["cfg"]).to(dev)
        v11net.load_state_dict(v11ck["state_dict"], strict=True)
        v11net.eval()
        with torch.inference_mode():
            for mid, cs in cands_by_mid.items():
                rows = qrows.get(mid, [])[:32]
                if not rows or len(cs) < 2:
                    continue
                aids, pols, ces, ceks, precs, mzs, its = [], [], [], [], [], [], []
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
                        aids.append(aid); pols.append(pol_i); ces.append(cev); ceks.append(cek)
                        precs.append(prec); mzs.append(mz); its.append(it)
                    except Exception:
                        continue
                if not aids:
                    continue
                gs = [gcache.get(s) or dummy_g for s in cs]
                vg = [gcache.get(s) is not None for s in cs]
                K = len(cs)
                sel = v11k.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
                sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
                pk = v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
                mpl = max(int(pk["pk_valid"].sum()), 1)
                sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0).to(dev) for k, v in pk.items()}
                gb = v6k.collate_graphs(gs, torch.device(dev))
                frags = []
                for s in cs:
                    fi11 = fcache.get(s)
                    if fi11 is not None and len(fi11["mass"]) > 191:
                        fi11 = fcache191.setdefault(s, mk.enumerate_cleavage_v2(str(s), max_frags_out=191, return_masks=True))
                    frags.append(v11k.build_v11_frag_arrays(fi11, max_atoms=96, max_frags=192))
                mf = max(max(f[4] for f in frags), 1)
                mr = torch.zeros((K, mf, 96), dtype=torch.float32, device=dev)
                fm = torch.zeros((K, mf), dtype=torch.float32, device=dev)
                fc = torch.zeros((K, mf), dtype=torch.float32, device=dev)
                fd = torch.zeros((K, mf), dtype=torch.uint8, device=dev)
                fv = torch.zeros((K, mf), dtype=torch.bool, device=dev)
                for ci, (a, b, c, d, fn) in enumerate(frags):
                    if fn > 0:
                        mr[ci, :fn] = torch.from_numpy(a).to(dev)
                        fm[ci, :fn] = torch.from_numpy(b).to(dev)
                        fc[ci, :fn] = torch.from_numpy(c).to(dev)
                        fd[ci, :fn] = torch.from_numpy(d).to(dev)
                        fv[ci, :fn] = True
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                    lg11, _, _ = v11net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
                sc11 = lg11[0].float().cpu().numpy()
                acc = v11_sum.setdefault(mid, {})
                wcc = v11_wsum.setdefault(mid, {})
                for i, s in enumerate(cs):
                    if vg[i] and math.isfinite(float(sc11[i])):
                        acc[s] = acc.get(s, 0.0) + float(v11_w) * float(sc11[i])
                        wcc[s] = wcc.get(s, 0.0) + float(v11_w)
        del v11net, v11ck
        if dev == "cuda":
            torch.cuda.empty_cache()

    v11_out = {m: {s: d[s] / v11_wsum[m][s] for s in d if v11_wsum[m][s] > 0} for m, d in v11_sum.items()}
    res = {"v10": v10_prev, "v9": v9_out, "cp": cp_out, "v11": v11_out}
    cache_p.write_bytes(pickle.dumps(res))
    return res


def main() -> None:
    for cohort in ("np_c1", "np_c2", "np_c3"):
        t0 = time.time()
        wdir = ROOT / "experiments/phase4_runs" / f"{cohort}_0531"
        pq = wdir / "v61_expanded_pool.parquet"
        df = pd.read_parquet(pq)
        cands_by_mid = {str(m): grp["smiles"].tolist() for m, grp in df.groupby("molecule_id", sort=False)}
        res = score_full_neural(cohort, cands_by_mid)
        state = pickle.loads((wdir / "c2_e160_state.pkl").read_bytes())

        for key, st_key, col in [
            ("v10", "_v10_out", "s_v10"),
            ("v9", "_v9_out", "s_v9"),
            ("cp", "_cp_out", "s_cp"),
            ("v11", "_v11_out", "s_v11"),
        ]:
            st_map = state.get(st_key) or {}
            res_map = res.get(key) or {}
            vals = []
            for m, s in zip(df["molecule_id"].astype(str), df["smiles"].astype(str)):
                v = (st_map.get(m) or {}).get(s)
                if v is None:
                    v = (res_map.get(m) or {}).get(s)
                vals.append(float(v) if (v is not None and np.isfinite(float(v))) else np.nan)
            df[col] = vals

        df.to_parquet(pq, index=False)
        cov = {k: round(float(df[k].notna().mean()), 3) for k in ("s_v10", "s_v9", "s_cp", "s_v11", "s_ice", "s_gl", "s_frag")}
        print(f"[{cohort}] Updated {pq} in {time.time() - t0:.1f}s | cov={cov}", flush=True)


if __name__ == "__main__":
    main()
