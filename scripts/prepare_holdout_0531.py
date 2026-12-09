#!/usr/bin/env python3
"""Prepare untouched 60-molecule Pure-NP holdout (data/phase4_np_holdout) for Phase 6 evaluation."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import canon_info  # noqa: E402
from stage_local_kaggle_input import ensure_symlink, stage_real_dir_tree  # noqa: E402


def main() -> None:
    hdir = ROOT / "data/phase4_np_holdout"
    manifest = pd.read_parquet(hdir / "holdout_manifest.parquet")
    hold_iks = set(manifest["inchikey14"].astype(str))

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(ROOT / "data/train.parquet")
    chunks = []
    for batch in pf.iter_batches(batch_size=50_000):
        bdf = batch.to_pandas()
        m = bdf["inchikey14"].isin(hold_iks) & (bdf["ingest_lib"] != "enveda-180") & (bdf["ingest_lib"] != "drug_plus")
        if m.any():
            chunks.append(bdf[m])
    sub = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    sub = sub[sub["adduct"].isin({"[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+HCOO]-", "[M-H2O+H]+", "[M-2H2O+H]+"})].copy()

    # Map inchikey14 -> molecule_id
    ik_to_mid = {}
    gt_rows = []
    for ik in sorted(hold_iks):
        grp = sub[sub["inchikey14"] == ik]
        if grp.empty:
            continue
        smi = str(grp["normalized_smiles"].iloc[0])
        cik, fm = canon_info(smi)
        if not cik:
            continue
        mid = f"NPLB_HO_{cik}"
        ik_to_mid[ik] = mid
        m = Chem.MolFromSmiles(smi)
        gt_rows.append({
            "molecule_id": mid,
            "canon_ik14": cik,
            "smiles": smi,
            "formula": fm or str(grp["molecular_formula"].iloc[0]),
            "mono_mass": float(rdMolDescriptors.CalcExactMolWt(m)) if m else 0.0,
            "np_pathway": "Unknown",
            "fold_analogue": 0,
            "analogue_cluster": 0,
            "in_enveda_180": False,
            "in_enveda_np": False,
            "cohort_stratum": str(grp["ingest_lib"].iloc[0]),
        })

    sub["molecule_id"] = sub["inchikey14"].map(ik_to_mid)
    sub = sub.dropna(subset=["molecule_id"]).copy()
    sub["spectrum_id"] = [f"HO_SPEC_{i:05d}" for i in range(len(sub))]
    test_cols = [
        "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
        "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
        "precursor_mz", "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units",
    ]
    test_df = sub[test_cols].reset_index(drop=True)
    gt_df = pd.DataFrame(gt_rows)
    ss_df = pd.DataFrame({"molecule_id": gt_df["molecule_id"], "smiles": ["C"] * len(gt_df)})

    test_df.to_parquet(hdir / "test.parquet", index=False)
    gt_df.to_parquet(hdir / "ground_truth.parquet", index=False)
    ss_df.to_csv(hdir / "sample_submission.csv", index=False)
    print(f"Prepared holdout: {len(gt_df)} molecules, {len(test_df)} spectra")

    # Stage local_kaggle_input/np_holdout_0514 reusing np_c2_0514 structure
    src_lki = ROOT / "datasets/local_kaggle_input/np_c2_0514"
    dst_lki = ROOT / "datasets/local_kaggle_input/np_holdout_0514"
    if dst_lki.exists():
        shutil.rmtree(dst_lki)
    dst_lki.mkdir(parents=True, exist_ok=True)
    for item in src_lki.iterdir():
        if item.name == "enveda-CASMI26-molecule-id-mass-spectra":
            continue
        if item.is_dir():
            stage_real_dir_tree(item, dst_lki / item.name)
        else:
            ensure_symlink(item, dst_lki / item.name)
    comp = dst_lki / "enveda-CASMI26-molecule-id-mass-spectra"
    comp.mkdir(parents=True, exist_ok=True)
    ensure_symlink(ROOT / "data/phase4_np_lockbox/np_c1_train_ref.parquet", comp / "train.parquet")
    ensure_symlink(hdir / "test.parquet", comp / "test.parquet")
    ensure_symlink(hdir / "sample_submission.csv", comp / "sample_submission.csv")
    print(f"Staged {dst_lki}")


if __name__ == "__main__":
    main()
