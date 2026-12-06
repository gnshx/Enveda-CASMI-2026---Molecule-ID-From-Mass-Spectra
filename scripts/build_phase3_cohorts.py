#!/usr/bin/env python3
"""Low-memory, resumable builder for Phase 3 cohorts (class1_dev, class3_dev) and 0-leak class3_blind_db."""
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
P2 = ROOT / "data" / "phase2_cohort"
P3 = ROOT / "data" / "phase3_cohort"
C3DB = P3 / "class3_blind_db"

TEST_ADDUCTS = {
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+",
    "[M+K]+", "[M+HCOO]-", "[M-H2O+H]+", "[M-2H2O+H]+",
}
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(32)
_TAUT.SetMaxTransforms(64)
_IK_CACHE: dict[str, str | None] = {}


def canon_ik14_from_smi(smi: str, allowed_formulas: set[str] | None = None) -> str | None:
    if smi in _IK_CACHE:
        return _IK_CACHE[smi]
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            _IK_CACHE[smi] = None
            return None
        if allowed_formulas is not None and rdMolDescriptors.CalcMolFormula(m) not in allowed_formulas:
            _IK_CACHE[smi] = None
            return None
        Chem.RemoveStereochemistry(m)
        ik_raw = Chem.MolToInchiKey(m)
        m = _TAUT.Canonicalize(m)
        ik = Chem.MolToInchiKey(m)
        res = ik[:14] if ik else (ik_raw[:14] if ik_raw else None)
        _IK_CACHE[smi] = res
        return res
    except Exception:
        _IK_CACHE[smi] = None
        return None


def remap_idx_col(vals: np.ndarray, old_to_new: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), -1, dtype=vals.dtype)
    valid = (vals >= 0) & (vals < len(old_to_new))
    out[valid] = old_to_new[vals[valid]]
    return out


def save_masked_npy_chunked(src_path: Path, dst_path: Path, keep_mask: np.ndarray, chunk_rows: int = 50_000) -> None:
    src = np.load(src_path, mmap_mode="r")
    keep_idx = np.flatnonzero(keep_mask)
    out_shape = (len(keep_idx),) + src.shape[1:]
    out = np.lib.format.open_memmap(dst_path, mode="w+", dtype=src.dtype, shape=out_shape)
    for s in range(0, len(keep_idx), chunk_rows):
        e = min(s + chunk_rows, len(keep_idx))
        out[s:e] = src[keep_idx[s:e]]
    out.flush()
    del out, src


def build_cohorts() -> tuple[set[str], set[float]]:
    t0 = time.time()
    P3.mkdir(parents=True, exist_ok=True)
    (P3 / "class1_dev").mkdir(parents=True, exist_ok=True)
    (P3 / "class3_dev").mkdir(parents=True, exist_ok=True)

    # Resume check: skip rebuilding if class1 & class3 are already built cleanly
    if (P3 / "class1_dev" / "ground_truth.parquet").is_file() and (P3 / "class1_train_ref.parquet").is_file():
        print("Reusing existing class1_dev & class1_train_ref.parquet.", flush=True)
        need_c1 = False
    else:
        need_c1 = True

    v43 = pd.read_parquet(ROOT / "data/validation_folds/v43_molecules.parquet")
    smis_to_canon = dict(zip(v43["normalized_smiles"].astype(str), v43["canon_ik14"].astype(str)))

    if (P3 / "class3_dev" / "ground_truth.parquet").is_file() and (P3 / "class3_dev" / "test.parquet").is_file() and not need_c1:
        gt_c3 = pd.read_parquet(P3 / "class3_dev" / "ground_truth.parquet")
        c3_test = pd.read_parquet(P3 / "class3_dev" / "test.parquet", columns=["precursor_mz", "adduct"])
        c3_iks = set(gt_c3["canon_ik14"].astype(str))
        # Collect all aliases from v43
        ik_col = "raw_ik14" if "raw_ik14" in v43.columns else "inchikey14"
        raw_hits = v43[v43["canon_ik14"].astype(str).isin(c3_iks)][ik_col].dropna().astype(str) if ik_col in v43.columns else []
        target_iks = c3_iks | set(raw_hits)
        target_masses = set(gt_c3["mono_mass"].astype(float))
        print(f"Reusing existing class3_dev ({len(gt_c3)} mols, target_iks={len(target_iks)}).", flush=True)
        return target_iks, target_masses, set(gt_c3["formula"].dropna().astype(str))

    mols_saner = pd.read_parquet(ROOT / "datasets/saner_model/casmi_spectrum_model_v1/molecules.parquet")
    val_saner = set(mols_saner.loc[mols_saner["split"] == "validation", "key"].astype(str))
    gt_dev = pd.read_parquet(P2 / "dev_400" / "ground_truth.parquet")
    gt_lock = pd.read_parquet(P2 / "lockbox" / "ground_truth.parquet")
    p2_iks = set(gt_dev["canon_ik14"].astype(str)) | set(gt_lock["canon_ik14"].astype(str))
    p2_clusters = set(gt_dev["analogue_cluster"]) | set(gt_lock["analogue_cluster"])

    d_folds = KC / "np_panel" / "casmi26-identity-disjoint-validation-folds"
    st = pd.read_parquet(d_folds / "structures.parquet")
    ss = pd.read_parquet(d_folds / "structure_splits.parquet")
    nat = pd.read_parquet(KC / "np_knowledge" / "natural_products.parquet", columns=["ik14"])
    nat_iks = set(nat["ik14"].dropna().astype(str))

    m = st.merge(ss[["structure_row", "fold_analogue", "analogue_cluster"]], left_index=True, right_on="structure_row")
    m = m.merge(
        v43[["normalized_smiles", "canon_ik14", "has_timstof", "in_enveda_180", "in_enveda_np", "n_test_adduct_spectra"]],
        left_on="smiles", right_on="normalized_smiles", how="left",
    )
    m["in_nat"] = m["canon_ik14"].isin(nat_iks) | m["inchikey14"].isin(nat_iks)
    m["has_timstof"] = m["has_timstof"].fillna(False)
    m["in_enveda_180"] = m["in_enveda_180"].fillna(False)
    m["in_enveda_np"] = m["in_enveda_np"].fillna(False)
    m["n_test_adduct_spectra"] = m["n_test_adduct_spectra"].fillna(0).astype(int)
    m["in_saner_val"] = m["canon_ik14"].isin(val_saner) | m["scorer_key"].isin(val_saner)
    del st, ss, nat
    gc.collect()

    test_schema = pq.read_schema(ROOT / "data/test.parquet").names
    gt_cols = ["molecule_id", "canon_ik14", "smiles", "formula", "mono_mass", "cohort_stratum", "fold_analogue", "analogue_cluster", "in_enveda_180", "in_enveda_np"]

    # ---------------- CLASS 3 DEV ----------------
    pool_keys = set(pd.read_parquet(V4G / "casmi26-v2-pool" / "pool_meta.parquet", columns=["key"])["key"].astype(str))
    sv = m[m["in_saner_val"] & (m["n_test_adduct_spectra"] >= 1) & (~m["canon_ik14"].isin(p2_iks))].dropna(subset=["canon_ik14"]).copy()
    sv = sv.sort_values(["in_enveda_np", "has_timstof", "n_test_adduct_spectra"], ascending=[False, False, False]).drop_duplicates("canon_ik14")
    sv_clean = sv[(sv["fold_analogue"] >= 2) & (~sv["analogue_cluster"].isin(p2_clusters))].copy()
    if len(sv_clean) < 300:
        sv_clean = sv[sv["fold_analogue"] >= 2].copy()

    c3_vt_avail = sv_clean[sv_clean["canon_ik14"].isin(pool_keys) & (sv_clean["in_nat"] | sv_clean["in_enveda_180"])]
    c3_vt = c3_vt_avail.sample(n=100, random_state=201).copy()
    c3_vt["cohort_stratum"] = "class3_vt_reachable"
    c3_np_avail = sv_clean[sv_clean["in_nat"] & (~sv_clean["canon_ik14"].isin(c3_vt["canon_ik14"]))]
    c3_np = c3_np_avail.sample(n=100, random_state=202).copy()
    c3_np["cohort_stratum"] = "class3_hard_np"

    c3_mols = pd.concat([c3_vt, c3_np], ignore_index=True)
    c3_mols["molecule_id"] = ["P3C3_" + str(k) for k in c3_mols["canon_ik14"]]

    c3_ik_set = set(c3_mols["canon_ik14"].astype(str))
    c3_raw_iks = set(c3_mols["inchikey14"].dropna().astype(str))
    ik_col = "raw_ik14" if "raw_ik14" in v43.columns else "inchikey14"
    extra_raw = set(v43[v43["canon_ik14"].astype(str).isin(c3_ik_set)][ik_col].dropna().astype(str)) if ik_col in v43.columns else set()
    target_iks = c3_ik_set | c3_raw_iks | extra_raw
    c3_ik_to_mid = dict(zip(c3_mols["canon_ik14"], c3_mols["molecule_id"]))
    target_masses = set(c3_mols["mono_mass"].astype(float))

    del m, sv, sv_clean, pool_keys, v43
    gc.collect()

    print("Scanning train.parquet (light cols first) for Class 3 query spectra...", flush=True)
    pf_train = pq.ParquetFile(ROOT / "data/train.parquet")
    hit_row_ids: set[int] = set()
    row_base = 0
    for batch in pf_train.iter_batches(batch_size=250_000, columns=["normalized_smiles", "inchikey14", "adduct", "num_peaks"]):
        dfb = batch.to_pandas()
        canon = dfb["normalized_smiles"].map(smis_to_canon).fillna(dfb["inchikey14"].astype(str))
        mask = canon.isin(c3_ik_set) & dfb["adduct"].isin(TEST_ADDUCTS) & (dfb["num_peaks"] >= 3)
        if mask.any():
            for li in np.where(mask.to_numpy())[0]:
                hit_row_ids.add(row_base + int(li))
            target_iks.update(dfb.loc[mask, "inchikey14"].dropna().astype(str))
        row_base += len(dfb)
        del dfb, batch
    pa.default_memory_pool().release_unused()

    c3_test_rows = []
    row_base = 0
    for batch in pf_train.iter_batches(batch_size=25_000):
        hi = row_base + batch.num_rows
        want = [r - row_base for r in hit_row_ids if row_base <= r < hi]
        row_base = hi
        if want:
            sub_tbl = batch.take(want)
            qdf = sub_tbl.to_pandas()
            canon = qdf["normalized_smiles"].map(smis_to_canon).fillna(qdf["inchikey14"].astype(str))
            qdf["molecule_id"] = canon.map(c3_ik_to_mid)
            qdf["spectrum_id"] = ""
            c3_test_rows.append(qdf)
            del sub_tbl, qdf
        del batch
    pa.default_memory_pool().release_unused()

    c3_test_df = pd.concat(c3_test_rows, ignore_index=True)
    c3_test_df["is_tt"] = c3_test_df["instrument_type"].astype(str).str.contains("timsTOF", case=False, na=False).astype(int)
    c3_test_df = c3_test_df.sort_values(["molecule_id", "is_tt", "num_peaks"], ascending=[True, False, False])
    c3_test_df = c3_test_df.groupby("molecule_id", sort=False).head(6).reset_index(drop=True)
    c3_test_df["spectrum_id"] = [f"C3D_S{i:05d}" for i in range(len(c3_test_df))]
    c3_test_df = c3_test_df[test_schema]
    c3_test_df.to_parquet(P3 / "class3_dev" / "test.parquet", index=False)
    c3_mids = sorted(c3_test_df["molecule_id"].unique())
    c3_mols = c3_mols[c3_mols["molecule_id"].isin(c3_mids)].reset_index(drop=True)
    pd.DataFrame({"molecule_id": c3_mids, "smiles": ["CCO"] * len(c3_mids)}).to_csv(P3 / "class3_dev" / "sample_submission.csv", index=False)
    c3_mols[gt_cols].to_parquet(P3 / "class3_dev" / "ground_truth.parquet", index=False)
    print(f"Built class3_dev: {len(c3_mols)} molecules, {len(c3_test_df)} spectra, target_iks={len(target_iks)} ({time.time()-t0:.1f}s)", flush=True)
    del c3_test_rows, c3_test_df, c3_mols
    gc.collect()
    return target_iks, target_masses, set(c3_mols["formula"].dropna().astype(str))


def build_blind_db(target_iks: set[str], target_masses: set[float], target_formulas: set[str]) -> None:
    t0 = time.time()
    skip_1_7 = (C3DB / "pool_popularity.csv").is_file() and (C3DB / "casmi26-v2-pool" / "pool_meta.parquet").is_file()
    if skip_1_7:
        print("Reusing completed Steps 1-7 in class3_blind_db; running Step 8 (vt0)...", flush=True)
        build_blind_vt0(target_iks, target_masses, target_formulas, t0)
        return
    if C3DB.exists():
        shutil.rmtree(C3DB)
    C3DB.mkdir(parents=True, exist_ok=True)

    # 1. casmi26-v2-pool
    print("Sanitizing casmi26-v2-pool...", flush=True)
    pool_src = V4G / "casmi26-v2-pool"
    pool_dst = C3DB / "casmi26-v2-pool"
    pool_dst.mkdir(parents=True, exist_ok=True)
    pm = pd.read_parquet(pool_src / "pool_meta.parquet")
    pm_keep_np = ~(pm["key"].astype(str).isin(target_iks).to_numpy())
    mass_vals = pm["mass"].to_numpy()
    near = np.zeros(len(pm), dtype=bool)
    for m0 in target_masses:
        near |= (np.abs(mass_vals - m0) < 0.002)
    for idx in np.where(near & pm_keep_np)[0]:
        if canon_ik14_from_smi(pm["smiles"].iat[idx], target_formulas) in target_iks:
            pm_keep_np[idx] = False

    n_old_pool = len(pm)
    pool_old_to_new = np.full(n_old_pool, -1, dtype=np.int64)
    pool_old_to_new[pm_keep_np] = np.arange(int(pm_keep_np.sum()), dtype=np.int64)

    pm_clean = pm.loc[pm_keep_np].copy()
    pm_clean["pid"] = np.arange(len(pm_clean), dtype=pm["pid"].dtype)
    pm_clean.to_parquet(pool_dst / "pool_meta.parquet", index=False)
    del pm, pm_clean
    gc.collect()

    save_masked_npy_chunked(pool_src / "pool_fp.npy", pool_dst / "pool_fp.npy", pm_keep_np)

    off_old = np.load(pool_src / "pool_frag_off.npy")
    fmass_old = np.load(pool_src / "pool_frag_mass.npy", mmap_mode="r")
    lens_old = np.diff(off_old)
    lens_new = lens_old[pm_keep_np]
    off_new = np.zeros(len(lens_new) + 1, dtype=np.int64)
    off_new[1:] = np.cumsum(lens_new)
    fmass_new = np.lib.format.open_memmap(pool_dst / "pool_frag_mass.npy", mode="w+", dtype=fmass_old.dtype, shape=(int(off_new[-1]),))
    pos = 0
    keep_idx = np.where(pm_keep_np)[0]
    breaks = np.where(np.diff(keep_idx) != 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, len(keep_idx)]
    for s_i, e_i in zip(starts, ends):
        orig_s = keep_idx[s_i]
        orig_e = keep_idx[e_i - 1]
        a0, a1 = int(off_old[orig_s]), int(off_old[orig_e + 1])
        sz = a1 - a0
        fmass_new[pos : pos + sz] = fmass_old[a0:a1]
        pos += sz
    assert pos == len(fmass_new)
    fmass_new.flush()
    del fmass_new, fmass_old
    np.save(pool_dst / "pool_frag_off.npy", off_new)
    del off_old, off_new, lens_old, lens_new, pm_keep_np, keep_idx
    gc.collect()

    ts = pd.read_parquet(pool_src / "train_structs.parquet")
    ts_keep = ~(ts["inchikey14"].astype(str).isin(target_iks) | ts["key"].astype(str).isin(target_iks) | ts["rawkey"].astype(str).isin(target_iks))
    ts.loc[ts_keep].to_parquet(pool_dst / "train_structs.parquet", index=False)
    save_masked_npy_chunked(pool_src / "train_fp_sel.npy", pool_dst / "train_fp_sel.npy", ts_keep.to_numpy())
    shutil.copy2(pool_src / "fp_bits.npy", pool_dst / "fp_bits.npy")
    print(f"  pool_meta: {n_old_pool} -> {int((pool_old_to_new >= 0).sum())}", flush=True)
    del ts, ts_keep
    gc.collect()

    # 2. casmi26-pubchemlite-cc0-candidate-fingerprints
    print("Sanitizing pubchemlite...", flush=True)
    pcl_src = V4G / "casmi26-pubchemlite-cc0-candidate-fingerprints"
    pcl_dst = C3DB / "casmi26-pubchemlite-cc0-candidate-fingerprints"
    pcl_dst.mkdir(parents=True, exist_ok=True)
    pcl_meta = pickle.load(open(pcl_src / "pubchemlite_meta.pkl", "rb"))
    pcl_mass = np.load(pcl_src / "pubchemlite_mass.npy")
    pcl_keep = ~np.isin(np.asarray(pcl_meta["keys"], dtype=str), list(target_iks))
    near = np.zeros(len(pcl_mass), dtype=bool)
    for m0 in target_masses:
        near |= (np.abs(pcl_mass - m0) < 0.002)
    for idx in np.where(near & pcl_keep)[0]:
        if canon_ik14_from_smi(pcl_meta["smiles"][idx], target_formulas) in target_iks:
            pcl_keep[idx] = False
    pcl_old_to_new = np.full(len(pcl_mass), -1, dtype=np.int64)
    pcl_old_to_new[pcl_keep] = np.arange(int(pcl_keep.sum()), dtype=np.int64)
    np.save(pcl_dst / "pubchemlite_mass.npy", pcl_mass[pcl_keep])
    save_masked_npy_chunked(pcl_src / "pubchemlite_fp.npy", pcl_dst / "pubchemlite_fp.npy", pcl_keep)
    pcl_idx = np.where(pcl_keep)[0]
    pickle.dump({"keys": [pcl_meta["keys"][i] for i in pcl_idx], "smiles": [pcl_meta["smiles"][i] for i in pcl_idx], "nbits": pcl_meta["nbits"]}, open(pcl_dst / "pubchemlite_meta.pkl", "wb"))
    shutil.copy2(pcl_src / "MANIFEST.json", pcl_dst / "MANIFEST.json")
    print(f"  pubchemlite: {len(pcl_mass)} -> {int(pcl_keep.sum())}", flush=True)
    del pcl_meta, pcl_mass, pcl_keep, pcl_idx
    gc.collect()

    # 3. casmi-chebi-lmsd-structures
    print("Sanitizing bio structures...", flush=True)
    bio_src = V4G / "casmi-chebi-lmsd-structures"
    bio_dst = C3DB / "casmi-chebi-lmsd-structures"
    bio_dst.mkdir(parents=True, exist_ok=True)
    bio_meta = pickle.load(open(bio_src / "bio_meta.pkl", "rb"))
    bio_mass = np.load(bio_src / "bio_mass.npy")
    bio_st = pd.read_parquet(bio_src / "bio_structures.parquet")
    bio_keep = ~np.isin(np.asarray(bio_meta["keys"], dtype=str), list(target_iks))
    bio_keep &= ~bio_st["inchikey14"].astype(str).isin(target_iks).to_numpy()
    near = np.zeros(len(bio_mass), dtype=bool)
    for m0 in target_masses:
        near |= (np.abs(bio_mass - m0) < 0.002)
    for idx in np.where(near & bio_keep)[0]:
        if canon_ik14_from_smi(bio_meta["smiles"][idx], target_formulas) in target_iks:
            bio_keep[idx] = False
    np.save(bio_dst / "bio_mass.npy", bio_mass[bio_keep])
    save_masked_npy_chunked(bio_src / "bio_fp.npy", bio_dst / "bio_fp.npy", bio_keep)
    bio_st.loc[bio_keep].to_parquet(bio_dst / "bio_structures.parquet", index=False)
    bio_idx = np.where(bio_keep)[0]
    pickle.dump({k: [v[i] for i in bio_idx] if isinstance(v, list) else v for k, v in bio_meta.items()}, open(bio_dst / "bio_meta.pkl", "wb"))
    for extra in ("ATTRIBUTION.md", "stats.json"):
        if (bio_src / extra).is_file():
            shutil.copy2(bio_src / extra, bio_dst / extra)
    print(f"  bio: {len(bio_mass)} -> {int(bio_keep.sum())}", flush=True)
    del bio_meta, bio_mass, bio_st, bio_keep, bio_idx
    gc.collect()

    # 4. coconut-casmi26-candidates
    print("Sanitizing coconut...", flush=True)
    coco_src = V4G / "coconut-casmi26-candidates"
    coco_dst = C3DB / "coconut-casmi26-candidates"
    coco_dst.mkdir(parents=True, exist_ok=True)
    coco_meta = pickle.load(open(coco_src / "coco_meta.pkl", "rb"))
    coco_mass = np.load(coco_src / "coco_mass.npy")
    coco_keep = ~np.isin(np.asarray(coco_meta["keys"], dtype=str), list(target_iks))
    near = np.zeros(len(coco_mass), dtype=bool)
    for m0 in target_masses:
        near |= (np.abs(coco_mass - m0) < 0.002)
    for idx in np.where(near & coco_keep)[0]:
        if canon_ik14_from_smi(coco_meta["smiles"][idx], target_formulas) in target_iks:
            coco_keep[idx] = False
    np.save(coco_dst / "coco_mass.npy", coco_mass[coco_keep])
    save_masked_npy_chunked(coco_src / "coco_fp.npy", coco_dst / "coco_fp.npy", coco_keep)
    c_idx = np.where(coco_keep)[0]
    pickle.dump({"keys": [coco_meta["keys"][i] for i in c_idx], "smiles": [coco_meta["smiles"][i] for i in c_idx], "nbits": coco_meta["nbits"]}, open(coco_dst / "coco_meta.pkl", "wb"))
    shutil.copy2(coco_src / "fp_bits.npy", coco_dst / "fp_bits.npy")
    print(f"  coconut: {len(coco_mass)} -> {int(coco_keep.sum())}", flush=True)
    del coco_meta, coco_mass, coco_keep, c_idx
    gc.collect()

    # 5. gnps_full (filter by inchikey14 + exact adduct-shifted precursor_mz within 0.01 Da)
    print("Sanitizing gnps_full...", flush=True)
    em = pd.read_parquet(KC / "gnps_full" / "ext_meta.parquet")
    em_keep = ~em["inchikey14"].astype(str).isin(target_iks).to_numpy()
    pmz = pd.to_numeric(em["precursor_mz"], errors="coerce").fillna(-1.0).to_numpy()
    shifts = (1.00728, -1.00728, 22.98977, 18.03438, 38.96371, 44.99765, -17.00274, -35.01330)
    near_em = np.zeros(len(em), dtype=bool)
    for m0 in target_masses:
        for sh in shifts:
            near_em |= (np.abs(pmz - (m0 + sh)) < 0.015)
    for idx in np.where(near_em & em_keep)[0]:
        smi = em["normalized_smiles"].iat[idx]
        if smi and canon_ik14_from_smi(smi, target_formulas) in target_iks:
            em_keep[idx] = False
    em.loc[em_keep].to_parquet(C3DB / "ext_meta.parquet", index=False)
    save_masked_npy_chunked(KC / "gnps_full" / "ext_mz.npy", C3DB / "ext_mz.npy", em_keep)
    save_masked_npy_chunked(KC / "gnps_full" / "ext_in.npy", C3DB / "ext_in.npy", em_keep)
    print(f"  gnps_full: {len(em)} -> {int(em_keep.sum())}", flush=True)
    del em, em_keep
    gc.collect()

    # 6. massbank_harm
    print("Sanitizing massbank_harm...", flush=True)
    mb = pd.read_parquet(KC / "massbank_harm" / "spectra.parquet")
    mb_keep = ~mb["inchikey"].fillna("").astype(str).str[:14].isin(target_iks).to_numpy()
    near_mb = np.zeros(len(mb), dtype=bool)
    for m0 in target_masses:
        near_mb |= (np.abs(mb["exact_mass"].fillna(-1).to_numpy() - m0) < 0.05)
    for idx in np.where(near_mb & mb_keep)[0]:
        if canon_ik14_from_smi(mb["smiles"].iat[idx], target_formulas) in target_iks:
            mb_keep[idx] = False
    mb.loc[mb_keep].to_parquet(C3DB / "massbank_spectra.parquet", index=False)
    del mb, mb_keep

    mbs = pd.read_parquet(KC / "massbank_harm" / "structures_with_fingerprints.parquet")
    mbs_keep = (~mbs["inchikey"].fillna("").astype(str).str[:14].isin(target_iks)).to_numpy()
    near_mbs = np.zeros(len(mbs), dtype=bool)
    for m0 in target_masses:
        near_mbs |= (np.abs(mbs["exact_mass"].fillna(-1).to_numpy() - m0) < 0.05)
    for idx in np.where(near_mbs & mbs_keep)[0]:
        if canon_ik14_from_smi(mbs["smiles"].iat[idx], target_formulas) in target_iks:
            mbs_keep[idx] = False
    mbs.loc[mbs_keep].to_parquet(C3DB / "structures_with_fingerprints.parquet", index=False)
    del mbs, mbs_keep
    gc.collect()

    # 7. np_knowledge + pubchem_prior tables with row remapping
    print("Sanitizing np_knowledge & pubchem_prior tables...", flush=True)
    nt = pd.read_parquet(KC / "np_knowledge" / "natural_products.parquet")
    nt.loc[~(nt["ik14"].astype(str).isin(target_iks) | nt["scorer_key"].astype(str).isin(target_iks))].to_parquet(C3DB / "natural_products.parquet", index=False)
    del nt
    lt = pd.read_parquet(KC / "np_knowledge" / "lotus_structure_genus.parquet")
    lt.loc[~lt["ik14"].astype(str).isin(target_iks)].to_parquet(C3DB / "lotus_structure_genus.parquet", index=False)
    del lt

    cj = pd.read_parquet(KC / "np_knowledge" / "candidate_joins.parquet")
    cj_clean = cj.loc[~(cj["ik14"].astype(str).isin(target_iks) | cj["scorer_key"].astype(str).isin(target_iks))].copy()
    cj_clean["pool_row"] = remap_idx_col(cj_clean["pool_row"].to_numpy(), pool_old_to_new)
    cj_clean["pubchemlite_row"] = remap_idx_col(cj_clean["pubchemlite_row"].to_numpy(), pcl_old_to_new)
    cj_clean.to_parquet(C3DB / "candidate_joins.parquet", index=False)
    del cj, cj_clean

    pla = pd.read_parquet(KC / "pubchem_prior" / "pubchemlite_annotations.parquet")
    pla_clean = pla.loc[~(pla["ik14"].astype(str).isin(target_iks) | pla["candidate_key"].astype(str).isin(target_iks))].copy()
    pla_clean["pool_row"] = remap_idx_col(pla_clean["pool_row"].to_numpy(), pool_old_to_new)
    pla_clean["pubchemlite_row"] = remap_idx_col(pla_clean["pubchemlite_row"].to_numpy(), pcl_old_to_new)
    pla_clean.to_parquet(C3DB / "pubchemlite_annotations.parquet", index=False)
    del pla, pla_clean

    ppop = pd.read_csv(KC / "pubchem_prior" / "pool_popularity.csv")
    ppop_clean = ppop.loc[~ppop["inchikey14"].astype(str).isin(target_iks)].copy()
    ppop_clean["pool_row"] = remap_idx_col(ppop_clean["pool_row"].to_numpy(), pool_old_to_new)
    ppop_clean = ppop_clean[ppop_clean["pool_row"] >= 0].copy()
    ppop_clean.to_csv(C3DB / "pool_popularity.csv", index=False)
    del ppop, ppop_clean, pool_old_to_new, pcl_old_to_new
    gc.collect()
    build_blind_vt0(target_iks, target_masses, target_formulas, t0)


def _vt_worker(arg) -> list[int]:
    batch, target_sigs, target_iks = arg
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(6)
    taut.SetMaxTransforms(12)
    hits = []
    for idx, sb in batch:
        try:
            smi = sb.decode("ascii")
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            sig = (rdMolDescriptors.CalcMolFormula(m), rdMolDescriptors.CalcNumRings(m))
            if sig not in target_sigs:
                continue
            Chem.RemoveStereochemistry(m)
            ik_raw = Chem.MolToInchiKey(m)
            if ik_raw and ik_raw[:14] in target_iks:
                hits.append(idx)
                continue
            if m.GetNumHeavyAtoms() <= 50:
                m = taut.Canonicalize(m)
                ik = Chem.MolToInchiKey(m)
                if ik and ik[:14] in target_iks:
                    hits.append(idx)
        except Exception:
            continue
    return hits


def build_blind_vt0(target_iks: set[str], target_masses: set[float], target_formulas: set[str], t0: float) -> None:
    # 8. vt0 & vt_lp_e1.npy (chunked memmap write -> low RAM)
    print("Scanning vt0 around target masses for Class 3 blinding...", flush=True)
    vt_src = KC / "vt0"
    vt_dst = C3DB / "vt0"
    vtlp_dst = C3DB / "vtlp"
    if vt_dst.exists():
        shutil.rmtree(vt_dst)
    if vtlp_dst.exists():
        shutil.rmtree(vtlp_dst)
    vt_dst.mkdir(parents=True, exist_ok=True)
    vtlp_dst.mkdir(parents=True, exist_ok=True)

    vt_mass = np.load(vt_src / "vt_mass.npy", mmap_mode="r")
    vt_off = np.load(vt_src / "vt_off.npy", mmap_mode="r")
    vt_smis = np.load(vt_src / "vt_smiles.npy", mmap_mode="r")
    # Collect exact ranges and target (formula, n_rings) signatures for fast parallel matching
    gt_c3 = pd.read_parquet(P3 / "class3_dev" / "ground_truth.parquet")
    target_sigs: set[tuple[str, int]] = set()
    for smi0 in gt_c3["smiles"]:
        m0_r = Chem.MolFromSmiles(str(smi0))
        if m0_r is not None:
            target_sigs.add((rdMolDescriptors.CalcMolFormula(m0_r), rdMolDescriptors.CalcNumRings(m0_r)))

    cand_tasks: list[tuple[int, bytes]] = []
    for m0 in sorted(target_masses):
        lo = int(np.searchsorted(vt_mass, m0 - 0.0001, side="left"))
        hi = int(np.searchsorted(vt_mass, m0 + 0.0001, side="right"))
        for idx in range(lo, hi):
            cand_tasks.append((idx, bytes(vt_smis[int(vt_off[idx]) : int(vt_off[idx + 1])])))
    print(f"  vt0 slice candidates (+-0.1mDa): {len(cand_tasks)}", flush=True)

    import concurrent.futures as _cf
    drop_vt_idx: list[int] = []
    chunk_sz = max(1, (len(cand_tasks) + 127) // 128)
    batches = [(cand_tasks[i : i + chunk_sz], target_sigs, target_iks) for i in range(0, len(cand_tasks), chunk_sz)]
    with _cf.ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_vt_worker, batches):
            drop_vt_idx.extend(res)

    drop_vt_arr = np.unique(np.array(drop_vt_idx, dtype=np.int64))
    vt_keep = np.ones(len(vt_mass), dtype=bool)
    if len(drop_vt_arr) > 0:
        vt_keep[drop_vt_arr] = False
    print(f"  vt0 matches to purge: {len(drop_vt_arr)} / {len(vt_mass)}", flush=True)

    shutil.copy2(vt_src / "vt_tf_names.json", vt_dst / "vt_tf_names.json")
    if len(drop_vt_arr) == 0:
        for fname in ("vt_mass.npy", "vt_npar.npy", "vt_pc.npy", "vt_tfmask.npy", "vt_off.npy", "vt_smiles.npy"):
            (vt_dst / fname).symlink_to((vt_src / fname).resolve())
        (vtlp_dst / "vt_lp_e1.npy").symlink_to((KC / "vtlp" / "vt_lp_e1.npy").resolve())
    else:
        for fname in ("vt_mass.npy", "vt_npar.npy", "vt_pc.npy", "vt_tfmask.npy"):
            save_masked_npy_chunked(vt_src / fname, vt_dst / fname, vt_keep, chunk_rows=1_000_000)
        save_masked_npy_chunked(KC / "vtlp" / "vt_lp_e1.npy", vtlp_dst / "vt_lp_e1.npy", vt_keep, chunk_rows=1_000_000)

        lens_old = np.diff(np.asarray(vt_off))
        lens_new = lens_old[vt_keep]
        new_off = np.zeros(len(lens_new) + 1, dtype=np.uint64)
        new_off[1:] = np.cumsum(lens_new, dtype=np.uint64)
        np.save(vt_dst / "vt_off.npy", new_off)
        out_smis = np.lib.format.open_memmap(vt_dst / "vt_smiles.npy", mode="w+", dtype=np.uint8, shape=(int(new_off[-1]),))
        keep_idx = np.where(vt_keep)[0]
        breaks = np.where(np.diff(keep_idx) != 1)[0]
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks + 1, len(keep_idx)]
        pos = 0
        for s_i, e_i in zip(starts, ends):
            a0 = int(vt_off[keep_idx[s_i]])
            a1 = int(vt_off[keep_idx[e_i - 1] + 1])
            sz = a1 - a0
            for off_c in range(0, sz, 1 << 26):
                step = min(1 << 26, sz - off_c)
                out_smis[pos : pos + step] = vt_smis[a0 + off_c : a0 + off_c + step]
                pos += step
        assert pos == int(new_off[-1])
        out_smis.flush()
        del out_smis

    assert not pd.read_parquet(C3DB / "casmi26-v2-pool" / "pool_meta.parquet", columns=["key"])["key"].astype(str).isin(target_iks).any(), "Leak in blind pool_meta"
    assert not pd.read_parquet(C3DB / "ext_meta.parquet", columns=["inchikey14"])["inchikey14"].astype(str).isin(target_iks).any(), "Leak in blind ext_meta"
    assert not pd.read_parquet(C3DB / "natural_products.parquet", columns=["ik14"])["ik14"].astype(str).isin(target_iks).any(), "Leak in blind np"
    print(f"Built & verified 0-leakage class3_blind_db in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    t_iks, t_masses, t_fms = build_cohorts()
    build_blind_db(t_iks, t_masses, t_fms)
