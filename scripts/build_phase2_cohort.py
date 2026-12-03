#!/usr/bin/env python3
"""
Build leak-free Phase 2 validation cohort (400 molecules) and untouched lockbox (400 molecules)
from `saner_val` (27,383 identities unseen by best_validation_model.pt) intersected with
Tanimoto-0.7 analogue-disjoint folds (`fold_analogue` 0 for dev, 1 for lockbox),
and export reference-excluded `train_ref_excluded.parquet` removing all `saner_val` identities.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "phase2_cohort"
OUT.mkdir(parents=True, exist_ok=True)

TEST_ADDUCTS = {"[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+HCOO]-", "[M-H2O+H]+", "[M-2H2O+H]+"}

def main():
    mols_saner = pd.read_parquet(ROOT / "datasets/saner_model/casmi_spectrum_model_v1/molecules.parquet")
    val_saner = set(mols_saner.loc[mols_saner["split"] == "validation", "key"].astype(str))

    v43 = pd.read_parquet(ROOT / "data/validation_folds/v43_molecules.parquet")
    d_folds = ROOT / "datasets/kaggle_cache/np_panel/casmi26-identity-disjoint-validation-folds"
    st = pd.read_parquet(d_folds / "structures.parquet")
    ss = pd.read_parquet(d_folds / "structure_splits.parquet")
    nat = pd.read_parquet(ROOT / "datasets/kaggle_cache/np_knowledge/natural_products.parquet", columns=["ik14", "np_pathway"])
    nat_iks = set(nat["ik14"].dropna().astype(str))

    m = st.merge(ss[["structure_row", "fold_analogue", "analogue_cluster"]], left_index=True, right_on="structure_row")
    m = m.merge(
        v43[["normalized_smiles", "canon_ik14", "has_timstof", "in_enveda_180", "in_enveda_np", "n_test_adduct_spectra"]],
        left_on="smiles", right_on="normalized_smiles", how="left"
    )
    m["in_saner_val"] = m["canon_ik14"].isin(val_saner) | m["scorer_key"].isin(val_saner)
    m["in_nat"] = m["canon_ik14"].isin(nat_iks) | m["inchikey14"].isin(nat_iks)
    m["has_timstof"] = m["has_timstof"].fillna(False)
    m["in_enveda_180"] = m["in_enveda_180"].fillna(False)
    m["in_enveda_np"] = m["in_enveda_np"].fillna(False)
    m["n_test_adduct_spectra"] = m["n_test_adduct_spectra"].fillna(0).astype(int)

    # Deduplicate by canon_ik14 (one structure per canonical tautomer identity)
    sv = m[m["in_saner_val"] & (m["n_test_adduct_spectra"] >= 1)].dropna(subset=["canon_ik14"]).copy()
    sv = sv.sort_values(["in_enveda_np", "has_timstof", "n_test_adduct_spectra"], ascending=[False, False, False])
    sv = sv.drop_duplicates("canon_ik14", keep="first").reset_index(drop=True)

    # Dev cohort from fold_analogue == 0 (plus all 18 sv enveda-np-examples)
    dev_np_e = sv[sv["in_enveda_np"]].copy()
    dev_np_other = sv[(sv["fold_analogue"] == 0) & sv["in_nat"] & (~sv["in_enveda_180"]) & (~sv["canon_ik14"].isin(dev_np_e["canon_ik14"]))].copy()
    dev_np = pd.concat([dev_np_e, dev_np_other], ignore_index=True).head(200)
    dev_np["cohort_stratum"] = np.where(dev_np["in_enveda_np"], "enveda_np_timstof", "np_public_libs")

    dev_e180 = sv[(sv["fold_analogue"] == 0) & sv["has_timstof"] & sv["in_enveda_180"] & (~sv["canon_ik14"].isin(dev_np["canon_ik14"]))].sample(n=200, random_state=42).copy()
    dev_e180["cohort_stratum"] = "enveda180_timstof"

    dev_mols = pd.concat([dev_np, dev_e180], ignore_index=True)
    dev_mols["split"] = "dev_400"

    # Untouched lockbox from fold_analogue == 1
    used_iks = set(dev_mols["canon_ik14"])
    used_clusters = set(dev_mols["analogue_cluster"])
    lock_pool = sv[(sv["fold_analogue"] == 1) & (~sv["canon_ik14"].isin(used_iks)) & (~sv["analogue_cluster"].isin(used_clusters))].copy()
    lock_np = lock_pool[lock_pool["in_nat"] & (~lock_pool["in_enveda_180"])].head(200).copy()
    lock_np["cohort_stratum"] = "np_public_libs"
    lock_e180 = lock_pool[lock_pool["has_timstof"] & lock_pool["in_enveda_180"]].sample(n=200, random_state=43).copy()
    lock_e180["cohort_stratum"] = "enveda180_timstof"
    lock_mols = pd.concat([lock_np, lock_e180], ignore_index=True)
    lock_mols["split"] = "lockbox"

    all_cohort = pd.concat([dev_mols, lock_mols], ignore_index=True)
    all_cohort["molecule_id"] = ["P2_" + str(k) for k in all_cohort["canon_ik14"]]

    # Map canon_ik14 -> molecule_id and true_smiles
    ik_to_mid = dict(zip(all_cohort["canon_ik14"], all_cohort["molecule_id"]))
    ik_to_split = dict(zip(all_cohort["canon_ik14"], all_cohort["split"]))

    # Also collect ALL raw_ik14s + canon_ik14s in saner_val to exclude from reference train.parquet
    exclude_iks = set(val_saner) | set(sv["inchikey14"].dropna().astype(str)) | set(sv["canon_ik14"].dropna().astype(str))
    smis_to_canon = dict(zip(v43["normalized_smiles"].astype(str), v43["canon_ik14"].astype(str)))

    # Stream train.parquet once to:
    #   1) write dev_400/test.parquet & lockbox/test.parquet in exact test.parquet schema
    #   2) write train_ref_excluded.parquet (excluding ALL saner_val identities)
    pf = pq.ParquetFile(ROOT / "data/train.parquet")
    test_schema_names = pq.read_schema(ROOT / "data/test.parquet").names
    print("test.parquet schema:", test_schema_names)

    ref_writer = None
    dev_rows = []
    lock_rows = []
    n_total = 0
    n_excluded = 0
    n_kept = 0

    for batch in pf.iter_batches(batch_size=200_000):
        df_b = batch.to_pandas()
        n_total += len(df_b)
        canon = df_b["normalized_smiles"].map(smis_to_canon).fillna(df_b["inchikey14"].astype(str))

        # Extract query spectra for dev_400 & lockbox (capped at <= 6 spectra/molecule to match test.parquet ~3 spectra/mol)
        hit_mask = canon.isin(ik_to_mid) & df_b["adduct"].isin(TEST_ADDUCTS) & (df_b["num_peaks"] >= 3)
        if hit_mask.any():
            sub = df_b.loc[hit_mask].copy()
            sub["canon_ik14"] = canon.loc[hit_mask].values
            sub["molecule_id"] = sub["canon_ik14"].map(ik_to_mid)
            sub["split"] = sub["canon_ik14"].map(ik_to_split)
            for sp_name, bucket in [("dev_400", dev_rows), ("lockbox", lock_rows)]:
                sp_df = sub[sub["split"] == sp_name]
                if len(sp_df):
                    bucket.append(sp_df)

        keep_mask = ~(canon.isin(exclude_iks) | df_b["inchikey14"].astype(str).isin(exclude_iks))
        n_excluded += int((~keep_mask).sum())
        n_kept += int(keep_mask.sum())
        kept_tbl = pa.Table.from_pandas(df_b.loc[keep_mask], schema=pf.schema_arrow, preserve_index=False)
        if ref_writer is None:
            ref_writer = pq.ParquetWriter(OUT / "train_ref_excluded.parquet", pf.schema_arrow, compression="zstd")
        ref_writer.write_table(kept_tbl)

    if ref_writer is not None:
        ref_writer.close()

    def finalize_queries(chunks, name):
        q = pd.concat(chunks, ignore_index=True)
        # Keep up to 6 diverse spectra per molecule (preferring timsTOF and varied adducts/CE)
        q["is_tt"] = q["instrument_type"].astype(str).str.contains("timsTOF", case=False, na=False).astype(int)
        q = q.sort_values(["molecule_id", "is_tt", "num_peaks"], ascending=[True, False, False])
        q = q.groupby("molecule_id", sort=False).head(6).reset_index(drop=True)
        q["spectrum_id"] = [f"{name}_S{i:05d}" for i in range(len(q))]
        out_dir = OUT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        q_out = q[test_schema_names].copy()
        q_out.to_parquet(out_dir / "test.parquet", index=False)
        mids = sorted(q_out["molecule_id"].unique())
        pd.DataFrame({"molecule_id": mids, "smiles": ["CCO"] * len(mids)}).to_csv(out_dir / "sample_submission.csv", index=False)
        gt = all_cohort[all_cohort["molecule_id"].isin(mids)][["molecule_id", "canon_ik14", "smiles", "formula", "mono_mass", "cohort_stratum", "fold_analogue", "analogue_cluster", "in_enveda_180", "in_enveda_np"]].copy()
        gt.to_parquet(out_dir / "ground_truth.parquet", index=False)
        return len(mids), len(q_out), gt["cohort_stratum"].value_counts().to_dict()

    d_m, d_s, d_st = finalize_queries(dev_rows, "dev_400")
    l_m, l_s, l_st = finalize_queries(lock_rows, "lockbox")

    summary = {
        "total_train_rows": n_total,
        "excluded_reference_rows": n_excluded,
        "kept_reference_rows": n_kept,
        "excluded_unique_identities": len(exclude_iks),
        "dev_400": {"molecules": d_m, "spectra": d_s, "strata": d_st},
        "lockbox": {"molecules": l_m, "spectra": l_s, "strata": l_st},
    }
    (OUT / "cohort_summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
