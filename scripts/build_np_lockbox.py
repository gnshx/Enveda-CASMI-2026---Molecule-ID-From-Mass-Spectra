#!/usr/bin/env python3
"""Build Fresh 3-Regime Pure Natural-Product Lockbox (np_c1=40, np_c2=40, np_c3=40; zero enveda-180)."""
from __future__ import annotations

import gc
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
KC = ROOT / "datasets" / "kaggle_cache"
V4G = KC / "v4g_assets"
OUT = ROOT / "data" / "phase4_np_lockbox"
DB_OUT = OUT / "np_c3_blind_db"

TEST_ADDUCTS = {"[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+HCOO]-", "[M-H2O+H]+", "[M-2H2O+H]+"}
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(32); _TAUT.SetMaxTransforms(64)
_IK_CACHE: dict[str, str | None] = {}


def canon_ik14_from_smi(smi: str, allowed_formulas: set[str] | None = None) -> str | None:
    if smi in _IK_CACHE:
        return _IK_CACHE[smi]
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            _IK_CACHE[smi] = None; return None
        if allowed_formulas is not None and rdMolDescriptors.CalcMolFormula(m) not in allowed_formulas:
            _IK_CACHE[smi] = None; return None
        Chem.RemoveStereochemistry(m)
        ik_raw = Chem.MolToInchiKey(m)
        m = _TAUT.Canonicalize(m)
        ik = Chem.MolToInchiKey(m)
        res = ik[:14] if ik else (ik_raw[:14] if ik_raw else None)
    except Exception:
        res = None
    _IK_CACHE[smi] = res
    return res


def save_masked_npy_chunked(src_path: Path, dst_path: Path, keep_mask: np.ndarray, chunk_rows: int = 50_000) -> None:
    src = np.load(src_path, mmap_mode="r")
    keep_idx = np.flatnonzero(keep_mask)
    out = np.lib.format.open_memmap(dst_path, mode="w+", dtype=src.dtype, shape=(len(keep_idx),) + src.shape[1:])
    for s in range(0, len(keep_idx), chunk_rows):
        e = min(s + chunk_rows, len(keep_idx))
        out[s:e] = src[keep_idx[s:e]]
    out.flush()
    del out, src


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for c in ("np_c1", "np_c2", "np_c3"):
        (OUT / c).mkdir(parents=True, exist_ok=True)

    v43 = pd.read_parquet(ROOT / "data/validation_folds/v43_molecules.parquet")
    smis_to_canon = dict(zip(v43["normalized_smiles"].astype(str), v43["canon_ik14"].astype(str)))

    mols_saner = pd.read_parquet(ROOT / "datasets/saner_model/casmi_spectrum_model_v1/molecules.parquet")
    val_saner = set(mols_saner.loc[mols_saner["split"] == "validation", "key"].astype(str))

    used_iks, used_clusters = set(), set()
    for p in [
        ROOT / "data/phase2_cohort/dev_400/ground_truth.parquet",
        ROOT / "data/phase2_cohort/lockbox/ground_truth.parquet",
        ROOT / "data/phase3_cohort/class1_dev/ground_truth.parquet",
        ROOT / "data/phase3_cohort/class3_dev/ground_truth.parquet",
    ]:
        g = pd.read_parquet(p)
        used_iks |= set(g["canon_ik14"].astype(str))
        if "analogue_cluster" in g.columns:
            used_clusters |= set(g["analogue_cluster"])

    d_folds = KC / "np_panel" / "casmi26-identity-disjoint-validation-folds"
    st = pd.read_parquet(d_folds / "structures.parquet")
    ss = pd.read_parquet(d_folds / "structure_splits.parquet")
    nat = pd.read_parquet(KC / "np_knowledge" / "natural_products.parquet", columns=["ik14", "np_pathway", "in_casmi_pool", "in_casmi_train"])
    nat_iks = set(nat["ik14"].dropna().astype(str))
    pw_map = dict(zip(nat["ik14"].dropna().astype(str), nat["np_pathway"].astype(str)))

    m = st.merge(ss[["structure_row", "fold_analogue", "analogue_cluster"]], left_index=True, right_on="structure_row")
    m = m.merge(
        v43[["normalized_smiles", "canon_ik14", "has_timstof", "in_enveda_180", "in_enveda_np", "n_test_adduct_spectra"]],
        left_on="smiles", right_on="normalized_smiles", how="left",
    )
    m["in_nat"] = m["canon_ik14"].isin(nat_iks) | m["inchikey14"].isin(nat_iks)
    m["in_enveda_180"] = m["in_enveda_180"].fillna(False)
    m["n_test_adduct_spectra"] = m["n_test_adduct_spectra"].fillna(0).astype(int)
    m["in_saner_val"] = m["canon_ik14"].isin(val_saner) | m["scorer_key"].isin(val_saner)

    # Pure NP candidates completely unseen in training & dev/old-lockbox!
    pool_keys = set(pd.read_parquet(V4G / "casmi26-v2-pool" / "pool_meta.parquet", columns=["key"])["key"].astype(str))
    cand = m[
        m["in_saner_val"] & m["in_nat"] & (~m["in_enveda_180"])
        & (m["n_test_adduct_spectra"] >= 1)
        & (~m["canon_ik14"].isin(used_iks))
        & (~m["analogue_cluster"].isin(used_clusters))
        & (m["canon_ik14"].isin(pool_keys))
    ].dropna(subset=["canon_ik14"]).drop_duplicates("canon_ik14").copy()
    cand["np_pathway"] = cand["canon_ik14"].map(lambda k: pw_map.get(k, "Unknown"))

    # Sample 120 cluster-disjoint molecules (40 np_c1, 40 np_c2, 40 np_c3) stratified by np_pathway
    rng = np.random.default_rng(20261206)
    cand = cand.sample(frac=1.0, random_state=20261206).drop_duplicates("analogue_cluster").reset_index(drop=True)
    print(f"[np_lockbox] Eligible unique cluster-disjoint pure-NP val pool: {len(cand)}", flush=True)
    sel = cand.iloc[:120].copy()
    sel["regime"] = ["np_c1"] * 40 + ["np_c2"] * 40 + ["np_c3"] * 40
    sel["molecule_id"] = [f"NPLB_{reg.upper()}_{k}" for reg, k in zip(sel["regime"], sel["canon_ik14"])]
    print("[np_lockbox] Pathway counts across 120 selected:", sel["np_pathway"].value_counts().to_dict(), flush=True)

    ik_to_mid = dict(zip(sel["canon_ik14"].astype(str), sel["molecule_id"].astype(str)))
    ik_to_reg = dict(zip(sel["canon_ik14"].astype(str), sel["regime"].astype(str)))
    all_sel_iks = set(ik_to_mid.keys())

    # Scan raw data/train.parquet for query spectra (np_c1, np_c2, np_c3); reuse class3_train_ref (already excludes all val_iks) for np_c2/np_c3 and class1_train_ref for np_c1!
    pf = pq.ParquetFile(ROOT / "data/train.parquet")
    test_schema = pq.read_schema(ROOT / "data/test.parquet").names
    c3_iks = set(sel.loc[sel["regime"] == "np_c3", "canon_ik14"].astype(str))
    c3_raw_iks = set(sel.loc[sel["regime"] == "np_c3", "inchikey14"].dropna().astype(str))
    ik_col = "raw_ik14" if "raw_ik14" in v43.columns else "inchikey14"
    c3_extra = set(v43[v43["canon_ik14"].astype(str).isin(c3_iks)][ik_col].dropna().astype(str)) if ik_col in v43.columns else set()
    c3_target_iks = c3_iks | c3_raw_iks | c3_extra

    test_rows = {"np_c1": [], "np_c2": [], "np_c3": []}
    for batch in pf.iter_batches(batch_size=150_000):
        dfb = batch.to_pandas()
        canon = dfb["normalized_smiles"].map(smis_to_canon).fillna(dfb["inchikey14"].astype(str))
        q_mask = canon.isin(all_sel_iks) & dfb["adduct"].isin(TEST_ADDUCTS) & (dfb["num_peaks"] >= 3)
        if q_mask.any():
            qdf = dfb.loc[q_mask].copy()
            q_can = canon.loc[q_mask]
            qdf["molecule_id"] = q_can.map(ik_to_mid)
            qdf["spectrum_id"] = ""
            for reg, grp in qdf.groupby(q_can.map(ik_to_reg)):
                test_rows[reg].append(grp)
            for ik_raw in qdf.loc[q_can.isin(c3_iks), "inchikey14"].dropna().astype(str):
                c3_target_iks.add(ik_raw)
        del dfb, batch
    print(f"[np_lockbox] Scanned data/train.parquet queries in {time.time()-t0:.1f}s", flush=True)

    gt_cols = ["molecule_id", "canon_ik14", "smiles", "formula", "mono_mass", "np_pathway", "fold_analogue", "analogue_cluster", "in_enveda_180", "in_enveda_np"]
    for reg in ("np_c1", "np_c2", "np_c3"):
        tdf = pd.concat(test_rows[reg], ignore_index=True)
        tdf["is_tt"] = tdf["instrument_type"].astype(str).str.contains("timsTOF", case=False, na=False).astype(int)
        tdf = tdf.sort_values(["molecule_id", "is_tt", "num_peaks"], ascending=[True, False, False]).groupby("molecule_id", sort=False).head(6).reset_index(drop=True)
        tdf["spectrum_id"] = [f"{reg.upper()}_S{i:04d}" for i in range(len(tdf))]
        tdf[test_schema].to_parquet(OUT / reg / "test.parquet", index=False)
        mids = sorted(tdf["molecule_id"].unique())
        gdf = sel[(sel["regime"] == reg) & sel["molecule_id"].isin(mids)].copy().reset_index(drop=True)
        gdf["cohort_stratum"] = reg
        gdf[gt_cols + ["cohort_stratum"]].to_parquet(OUT / reg / "ground_truth.parquet", index=False)
        pd.DataFrame({"molecule_id": mids, "smiles": ["CCO"] * len(mids)}).to_csv(OUT / reg / "sample_submission.csv", index=False)
        print(f"  {reg}: {len(gdf)} molecules, {len(tdf)} spectra", flush=True)

    # Build in-place blinded DB for np_c3!
    c3_gt = pd.read_parquet(OUT / "np_c3/ground_truth.parquet")
    c3_masses = set(c3_gt["mono_mass"].astype(float))
    c3_forms = set(c3_gt["formula"].dropna().astype(str))
    if DB_OUT.exists():
        shutil.rmtree(DB_OUT)
    DB_OUT.mkdir(parents=True, exist_ok=True)

    # 1. In-place mask casmi26-v2-pool preserving 710,701 pool & 275,810 train indices!
    pool_src = V4G / "casmi26-v2-pool"
    pool_dst = DB_OUT / "casmi26-v2-pool"
    pool_dst.mkdir(parents=True, exist_ok=True)
    pm = pd.read_parquet(pool_src / "pool_meta.parquet")
    pm_mask = pm["key"].astype(str).isin(c3_target_iks).to_numpy()
    near = np.zeros(len(pm), dtype=bool)
    for m0 in c3_masses: near |= (np.abs(pm["mass"].to_numpy() - m0) < 0.002)
    for idx in np.where(near & ~pm_mask)[0]:
        if canon_ik14_from_smi(pm["smiles"].iat[idx], c3_forms) in c3_target_iks:
            pm_mask[idx] = True
    n_p_masked = int(pm_mask.sum())
    pm.loc[pm_mask, "key"] = [f"MASKED_C3_{i}" for i in range(n_p_masked)]
    pm.loc[pm_mask, "smiles"] = "C"
    pm.loc[pm_mask, "formula"] = "CH4"
    pm.loc[pm_mask, "mass"] = -1.0
    pm.loc[pm_mask, "train_sid"] = -1
    pm.to_parquet(pool_dst / "pool_meta.parquet", index=False)

    pfp_src = np.load(pool_src / "pool_fp.npy", mmap_mode="r")
    pfp_out = np.lib.format.open_memmap(pool_dst / "pool_fp.npy", mode="w+", dtype=pfp_src.dtype, shape=pfp_src.shape)
    for s in range(0, len(pm), 100_000):
        e = min(s + 100_000, len(pm))
        blk = np.array(pfp_src[s:e])
        blk[pm_mask[s:e]] = 0
        pfp_out[s:e] = blk
    pfp_out.flush(); del pfp_out, pfp_src, pm

    ts = pd.read_parquet(pool_src / "train_structs.parquet")
    ts_mask = ts["key"].astype(str).isin(c3_target_iks).to_numpy()
    near_t = np.zeros(len(ts), dtype=bool)
    for m0 in c3_masses: near_t |= (np.abs(ts["mass"].to_numpy() - m0) < 0.002)
    for idx in np.where(near_t & ~ts_mask)[0]:
        if canon_ik14_from_smi(ts["smiles"].iat[idx], c3_forms) in c3_target_iks:
            ts_mask[idx] = True
    n_t_masked = int(ts_mask.sum())
    ts.loc[ts_mask, "key"] = [f"MASKED_C3_T_{i}" for i in range(n_t_masked)]
    ts.loc[ts_mask, "smiles"] = "C"
    ts.loc[ts_mask, "mass"] = -1.0
    ts.to_parquet(pool_dst / "train_structs.parquet", index=False)

    tfp_src = np.load(pool_src / "train_fp_sel.npy", mmap_mode="r")
    tfp_out = np.lib.format.open_memmap(pool_dst / "train_fp_sel.npy", mode="w+", dtype=tfp_src.dtype, shape=tfp_src.shape)
    for s in range(0, len(ts), 100_000):
        e = min(s + 100_000, len(ts))
        blk = np.array(tfp_src[s:e])
        blk[ts_mask[s:e]] = 0
        tfp_out[s:e] = blk
    tfp_out.flush(); del tfp_out, tfp_src, ts

    for fn in ("pool_frag_off.npy", "pool_frag_mass.npy", "fp_bits.npy", "stats.json", "ATTRIBUTION.md"):
        if (pool_src / fn).is_file():
            shutil.copy2(pool_src / fn, pool_dst / fn)
    print(f"  in-place pool masked: {n_p_masked}, train_structs masked: {n_t_masked}", flush=True)

    # 2. Reuse sanitized big auxiliary pools where targets are already filtered (and filter np_c3 targets out too)
    c3_base = ROOT / "data/phase3_cohort/class3_blind_db"
    for sub in ("casmi26-pubchemlite-cc0-candidate-fingerprints", "casmi-chebi-lmsd-structures", "coconut-casmi26-candidates", "vt0", "vtlp"):
        # Symlink untouched where target overlap impossible or filter cleanly:
        shutil.copytree(c3_base / sub, DB_OUT / sub, symlinks=True)

    # Mask gnps_full, massbank, np_knowledge, pubchem_prior against c3_target_iks
    em = pd.read_parquet(c3_base / "ext_meta.parquet")
    em_keep = ~em["inchikey14"].astype(str).isin(c3_target_iks).to_numpy()
    em.loc[em_keep].to_parquet(DB_OUT / "ext_meta.parquet", index=False)
    save_masked_npy_chunked(c3_base / "ext_mz.npy", DB_OUT / "ext_mz.npy", em_keep)
    save_masked_npy_chunked(c3_base / "ext_in.npy", DB_OUT / "ext_in.npy", em_keep)

    mb = pd.read_parquet(c3_base / "massbank_spectra.parquet")
    mb.loc[~mb["inchikey"].fillna("").astype(str).str[:14].isin(c3_target_iks)].to_parquet(DB_OUT / "massbank_spectra.parquet", index=False)
    mbs = pd.read_parquet(c3_base / "structures_with_fingerprints.parquet")
    mbs.loc[~mbs["inchikey"].fillna("").astype(str).str[:14].isin(c3_target_iks)].to_parquet(DB_OUT / "structures_with_fingerprints.parquet", index=False)

    nt = pd.read_parquet(c3_base / "natural_products.parquet")
    nt.loc[~(nt["ik14"].astype(str).isin(c3_target_iks) | nt["scorer_key"].astype(str).isin(c3_target_iks))].to_parquet(DB_OUT / "natural_products.parquet", index=False)
    lt = pd.read_parquet(c3_base / "lotus_structure_genus.parquet")
    lt.loc[~lt["ik14"].astype(str).isin(c3_target_iks)].to_parquet(DB_OUT / "lotus_structure_genus.parquet", index=False)
    shutil.copy2(c3_base / "candidate_joins.parquet", DB_OUT / "candidate_joins.parquet")
    pcl = pd.read_parquet(c3_base / "pubchemlite_annotations.parquet")
    pcl.loc[~pcl["ik14"].astype(str).isin(c3_target_iks)].to_parquet(DB_OUT / "pubchemlite_annotations.parquet", index=False)
    pp = pd.read_csv(c3_base / "pool_popularity.csv")
    pp.loc[~pp["inchikey14"].astype(str).isin(c3_target_iks)].to_csv(DB_OUT / "pool_popularity.csv", index=False)

    # Also mask vt0_keys & vt0_smiles / mass in-place or mask keys in DB_OUT/vt0 so VT0 cannot hit c3_target_iks!
    vt_src = c3_base / "vt0"
    for pkl_name in vt_src.glob("*.parquet"):
        dfv = pd.read_parquet(pkl_name)
        if "key" in dfv.columns:
            dfv = dfv[~dfv["key"].astype(str).isin(c3_target_iks)]
        dfv.to_parquet(DB_OUT / "vt0" / pkl_name.name, index=False)

    print(f"[np_lockbox] Complete in {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
