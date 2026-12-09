#!/usr/bin/env python3
"""Phase 2: Build deduplicated expanded candidate pool and score all models (V10, V9, CP, V11, ICE, GL, Frag, Lib).

Usage:
  .venv_v42/bin/python -u scripts/build_v61_expanded_pool.py --cohorts np_c1 np_c2 np_c3
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import canon_info  # noqa: E402
from test_v60_rescue_pool import score_extra_neural  # noqa: E402


def read_sub_map(p: Path) -> dict[str, list[str]]:
    if not p.is_file():
        return {}
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {
        str(m): [t.strip() for t in s.split(";") if t.strip()]
        for m, s in zip(df["molecule_id"], df["smiles"])
    }


def score_ice_gl_union(
    cohort: str,
    wdir: Path,
    cands_by_mid: dict[str, list[str]],
    base_ice: dict[str, dict[str, float]],
    base_gl: dict[str, dict[str, float]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Score missing union candidates with ICEBERG 2.1 + GLACIER using existing ice_site."""
    ice_cache_p = wdir / "v61_ice_out.json"
    gl_cache_p = wdir / "v61_gl_out.json"
    if ice_cache_p.is_file() and gl_cache_p.is_file():
        return json.loads(ice_cache_p.read_text()), json.loads(gl_cache_p.read_text())

    # Identify missing candidates per molecule
    miss_by_mid: dict[str, list[str]] = {}
    for mid, cs in cands_by_mid.items():
        di = base_ice.get(mid) or {}
        dg = base_gl.get(mid) or {}
        need = [s for s in cs if (s not in di or s not in dg)]
        if need:
            miss_by_mid[mid] = need

    ice_merged = {m: dict(v) for m, v in base_ice.items()}
    gl_merged = {m: dict(v) for m, v in base_gl.items()}

    if not miss_by_mid:
        ice_cache_p.write_text(json.dumps(ice_merged))
        gl_cache_p.write_text(json.dumps(gl_merged))
        return ice_merged, gl_merged

    # Load fuse / gl_fuse from datasets/kaggle_cache/v4g_assets
    v4g_code = ROOT / "datasets/kaggle_cache/v4g_assets"
    for pkg_dir in (v4g_code / "casmi26-iceberg", v4g_code / "casmi26-glacier"):
        if str(pkg_dir) not in sys.path:
            sys.path.insert(0, str(pkg_dir))
    import fuse as _ice_fuse  # type: ignore
    import gl_fuse as _gl_fuse  # type: ignore

    local_input = ROOT / "datasets/local_kaggle_input" / f"{cohort}_0531"
    test_df = pd.read_parquet(local_input / "enveda-CASMI26-molecule-id-mass-spectra/test.parquet")
    ice_pkg = str(local_input / "casmi26-iceberg")
    gl_pkg = str(local_input / "casmi26-glacier")
    site_dir = str(wdir / "ice_site")
    if not (Path(site_dir) / ".ice_site_ok").is_file():
        # Fallback to 0524 ice_site if needed
        alt_site = ROOT / "experiments/phase4_runs" / f"{cohort}_0524" / "ice_site"
        if (alt_site / ".ice_site_ok").is_file():
            site_dir = str(alt_site)

    # Filter test_df to molecules in miss_by_mid
    ice_cands_by_mid = {}
    for mid, cs in miss_by_mid.items():
        fms = [canon_info(s)[1] or "" for s in cs]
        ic = _ice_fuse.ice_candidates(cs, fms, top_n=len(cs))
        if ic:
            ice_cands_by_mid[mid] = ic

    if ice_cands_by_mid:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        items = _ice_fuse.build_ice_input(test_df, ice_cands_by_mid, covered_only=True)
        items_all = _ice_fuse.build_ice_input(test_df, ice_cands_by_mid, covered_only=False)
        # H1N1 proxy policy: use items_all for GLACIER when covered_only drops spectra
        gl_items = items_all if len(items_all) >= len(items) else items

        ice_work = wdir / "v61_ice_work"
        gl_work = wdir / "v61_gl_work"
        ice_work.mkdir(exist_ok=True)
        gl_work.mkdir(exist_ok=True)

        print(f"  [{cohort}] running ICEBERG on {len(items)} items ({dev})...", flush=True)
        ice_new = _ice_fuse.run_ice(ice_pkg, items, workdir=str(ice_work), device=dev, budget_s=600.0, site=site_dir)
        print(f"  [{cohort}] running GLACIER on {len(gl_items)} items ({dev})...", flush=True)
        gl_new = _gl_fuse.run_gl(gl_pkg, gl_items, workdir=str(gl_work), device=dev, budget_s=600.0, site=site_dir, wheels=str(Path(ice_pkg) / "wheels"))

        for mid, d in (ice_new or {}).items():
            if isinstance(d, dict):
                ice_merged.setdefault(mid, {}).update(d)
        for mid, d in (gl_new or {}).items():
            if isinstance(d, dict):
                gl_merged.setdefault(mid, {}).update(d)

    ice_cache_p.write_text(json.dumps(ice_merged))
    gl_cache_p.write_text(json.dumps(gl_merged))
    return ice_merged, gl_merged


def score_frag_union(wdir: Path, cands_by_mid: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    """Score diagnostic fragment matching via frag_rescore.py."""
    frag_dir = ROOT / "experiments/phase4_runs/np_c3_0524"
    if (wdir / "frag_rescore.py").is_file():
        frag_dir = wdir
    if str(frag_dir) not in sys.path:
        sys.path.insert(0, str(frag_dir))
    import frag_rescore  # type: ignore

    frag_rescore.warmup()
    cfg = frag_rescore.resolve_cfg(None)
    spec_df = pd.read_parquet(wdir / "effective_query_spectra.parquet")

    spec_by_mid: dict[str, list[dict]] = {}
    for mid, grp in spec_df.groupby("molecule_id", sort=False):
        lst = []
        for r in grp.itertuples(index=False):
            lst.append({
                "mz": np.asarray(r.ms2_mzs, dtype=np.float64),
                "it": np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
                "adduct": str(r.adduct),
                "prec": float(r.precursor_mz),
                "mode": 1 if "pos" in str(r.ionization_mode).lower() else -1,
            })
        spec_by_mid[str(mid)] = lst

    out: dict[str, dict[str, float]] = {}
    fcache: dict = {}
    for mid, cs in cands_by_mid.items():
        sp = spec_by_mid.get(mid, [])
        if not sp or not cs:
            out[mid] = {}
            continue
        sc = frag_rescore.score_molecule(sp, cs, cfg=cfg, cache=fcache)
        out[mid] = {s: float(v) if (v is not None and np.isfinite(v)) else np.nan for s, v in zip(cs, sc)}
    return out


def build_cohort_pool(cohort: str) -> Path:
    t0 = time.time()
    wdir = ROOT / "experiments/phase4_runs" / f"{cohort}_0531"
    gt_path = ROOT / f"data/phase4_np_lockbox/{cohort}/ground_truth.parquet"
    gt_df = pd.read_parquet(gt_path)
    gt_map = {str(r.molecule_id): str(r.canon_ik14) for r in gt_df.itertuples(index=False)}
    gt_fm_map = {str(r.molecule_id): str(r.formula) for r in gt_df.itertuples(index=False)}

    sub_0531 = read_sub_map(wdir / "submission.csv")
    sub_pre_ov = read_sub_map(wdir / "submission_pre_overlay.csv")
    sub_bvt = read_sub_map(wdir / "submission_before_vt.csv")
    sub_pre_ext = read_sub_map(wdir / "submission_pre_apex_extlib.csv")
    sub_bagr = read_sub_map(wdir / "submission_before_agree.csv")
    eng = json.loads((wdir / "eng_lists.json").read_text()) if (wdir / "eng_lists.json").is_file() else {}
    ana = json.loads((wdir / "analog_cands.json").read_text()) if (wdir / "analog_cands.json").is_file() else {}

    # 1. Deduplicated union by canon_ik14
    union_by_mid: dict[str, list[str]] = {}
    meta_by_mid_smi: dict[tuple[str, str], dict] = {}

    for mid in sorted(gt_map.keys()):
        seen_ik: dict[str, str] = {}
        r_0531 = {canon_info(s)[0]: i + 1 for i, s in enumerate(sub_0531.get(mid, [])[:25]) if canon_info(s)[0]}
        r_pre_ov = {canon_info(s)[0]: i + 1 for i, s in enumerate(sub_pre_ov.get(mid, [])[:25]) if canon_info(s)[0]}
        r_bvt = {canon_info(s)[0]: i + 1 for i, s in enumerate(sub_bvt.get(mid, [])[:25]) if canon_info(s)[0]}
        r_pre_ext = {canon_info(s)[0]: i + 1 for i, s in enumerate(sub_pre_ext.get(mid, [])[:25]) if canon_info(s)[0]}
        r_bagr = {canon_info(s)[0]: i + 1 for i, s in enumerate(sub_bagr.get(mid, [])[:25]) if canon_info(s)[0]}

        eng_smis = (eng.get(mid) or {}).get("smiles") or []
        eng_iks = {canon_info(s)[0]: i + 1 for i, s in enumerate(eng_smis) if canon_info(s)[0]}

        ac = ana.get(mid, [])
        if isinstance(ac, dict):
            ac = ac.get("cands", [])
        ana_smis = [c["smiles"] if isinstance(c, dict) else str(c) for c in ac]
        ana_iks = {canon_info(s)[0]: i + 1 for i, s in enumerate(ana_smis) if canon_info(s)[0]}

        def _add(s: str) -> None:
            ik, fm = canon_info(s)
            if ik and ik not in seen_ik:
                seen_ik[ik] = s
                meta_by_mid_smi[(mid, s)] = {
                    "ik14": ik,
                    "formula": fm or "",
                    "r_0531": r_0531.get(ik, 99),
                    "r_pre_ov": r_pre_ov.get(ik, 99),
                    "r_bvt": r_bvt.get(ik, 99),
                    "r_pre_ext": r_pre_ext.get(ik, 99),
                    "r_bagr": r_bagr.get(ik, 99),
                    "r_eng": eng_iks.get(ik, 999),
                    "r_analog": ana_iks.get(ik, 99),
                }

        for src in (sub_0531.get(mid, []), sub_pre_ov.get(mid, []), sub_bvt.get(mid, []),
                    sub_pre_ext.get(mid, []), sub_bagr.get(mid, []), eng_smis, ana_smis):
            for s in src:
                _add(s)

        union_by_mid[mid] = list(seen_ik.values())

    # 2. Load cached _C2_E160_STATE and score missing candidates with V10, V9, CP, V11
    state = pickle.loads((wdir / "c2_e160_state.pkl").read_bytes())
    v10_base = state.get("_v10_out") or {}
    v9_base = state.get("_v9_out") or {}
    cp_base = state.get("_cp_out") or {}
    v11_base = state.get("_v11_out") or {}
    ice_base = state.get("_ice_out") or {}
    gl_base = state.get("_gl_out") or {}

    neural_cache_p = wdir / "v61_neural_union.pkl"
    if neural_cache_p.is_file():
        neural_all = pickle.loads(neural_cache_p.read_bytes())
    else:
        print(f"[{cohort}] Scoring {sum(len(v) for v in union_by_mid.values())} union candidates with V10/V9/CP/V11...", flush=True)
        neural_all = score_extra_neural(cohort, union_by_mid)
        neural_cache_p.write_bytes(pickle.dumps(neural_all))

    # Merge: prefer exact state score when present, else neural_all
    v10_out = {m: {**neural_all.get("v10", {}).get(m, {}), **v10_base.get(m, {})} for m in union_by_mid}
    v9_out = {m: {**neural_all.get("v9", {}).get(m, {}), **v9_base.get(m, {})} for m in union_by_mid}
    cp_out = {m: {**neural_all.get("cp", {}).get(m, {}), **cp_base.get(m, {})} for m in union_by_mid}
    v11_out = {m: {**neural_all.get("v11", {}).get(m, {}), **v11_base.get(m, {})} for m in union_by_mid}

    # 3. Score missing ICEBERG + GLACIER
    ice_out, gl_out = score_ice_gl_union(cohort, wdir, union_by_mid, ice_base, gl_base)

    # 4. Score diagnostic fragments
    frag_out = score_frag_union(wdir, union_by_mid)

    # 5. Candidate-specific frozen evidence
    ev_df = pd.read_parquet(wdir / "frozen_candidate_evidence.parquet")
    ev_by_mk: dict[str, dict[str, dict]] = {}
    for mid, grp in ev_df.groupby("molecule_id", sort=False):
        ms = str(mid)
        ev_by_mk[ms] = {}
        for _, r in grp.iterrows():
            ev_by_mk[ms][str(r["metric_key"])] = {
                "library_max": float(r["library_max"]) if pd.notna(r["library_max"]) else 0.0,
                "engine2_rank": float(r["engine2_rank"]) if pd.notna(r["engine2_rank"]) and r["engine2_rank"] > 0 else 99.0,
                "main_rank": float(r["main_rank"]) if pd.notna(r["main_rank"]) and r["main_rank"] > 0 else 99.0,
                "pubchem_rank": float(r["pubchem_rank"]) if pd.notna(r["pubchem_rank"]) and r["pubchem_rank"] > 0 else 99.0,
            }

    # 6. Assemble flat dataframe
    rows = []
    for mid, cs in union_by_mid.items():
        gik = gt_map[mid]
        q_fm = gt_fm_map[mid]
        ev_m = ev_by_mk.get(mid, {})
        di, dg, dfg = ice_out.get(mid, {}), gl_out.get(mid, {}), frag_out.get(mid, {})
        dv10, dv9, dcp, dv11 = v10_out.get(mid, {}), v9_out.get(mid, {}), cp_out.get(mid, {}), v11_out.get(mid, {})
        for smi in cs:
            mt = meta_by_mid_smi[(mid, smi)]
            ik14 = mt["ik14"]
            ev_r = ev_m.get(ik14, {})
            rows.append({
                "cohort": cohort,
                "molecule_id": mid,
                "smiles": smi,
                "ik14": ik14,
                "formula": mt["formula"],
                "same_query_fm": int(bool(mt["formula"] and q_fm and mt["formula"] == q_fm)),
                "is_gt": int(ik14 == gik),
                "r_0531": mt["r_0531"],
                "r_pre_ov": mt["r_pre_ov"],
                "r_bvt": mt["r_bvt"],
                "r_pre_ext": mt["r_pre_ext"],
                "r_bagr": mt["r_bagr"],
                "r_eng": mt["r_eng"],
                "r_analog": mt["r_analog"],
                "cand_lib_max": ev_r.get("library_max", 0.0),
                "engine2_rank": ev_r.get("engine2_rank", 99.0),
                "main_rank": ev_r.get("main_rank", 99.0),
                "pubchem_rank": ev_r.get("pubchem_rank", 99.0),
                "s_v10": float(dv10[smi]) if (smi in dv10 and dv10[smi] is not None) else np.nan,
                "s_v9": float(dv9[smi]) if (smi in dv9 and dv9[smi] is not None) else np.nan,
                "s_cp": float(dcp[smi]) if (smi in dcp and dcp[smi] is not None) else np.nan,
                "s_v11": float(dv11[smi]) if (smi in dv11 and dv11[smi] is not None) else np.nan,
                "s_ice": float(di[smi]) if (smi in di and di[smi] is not None) else np.nan,
                "s_gl": float(dg[smi]) if (smi in dg and dg[smi] is not None) else np.nan,
                "s_frag": float(dfg[smi]) if (smi in dfg and dfg[smi] is not None) else np.nan,
            })

    out_df = pd.DataFrame(rows)
    out_p = wdir / "v61_expanded_pool.parquet"
    out_df.to_parquet(out_p, index=False)
    print(f"[{cohort}] Saved {out_p} ({len(out_df)} rows, {out_df['is_gt'].sum()}/{len(gt_map)} GT hits) in {time.time() - t0:.1f}s", flush=True)
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["np_c1", "np_c2", "np_c3"])
    args = ap.parse_args()
    for c in args.cohorts:
        build_cohort_pool(c)


if __name__ == "__main__":
    main()
