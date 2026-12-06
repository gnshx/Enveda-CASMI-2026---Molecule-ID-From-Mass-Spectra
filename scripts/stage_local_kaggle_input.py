#!/usr/bin/env python3
"""Stage non-destructive, leak-free /kaggle/input symlink trees for local Phase 2/3/4 evaluation."""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KC = ROOT / "datasets" / "kaggle_cache"
COHORT_ROOT = ROOT / "data" / "phase2_cohort"
OUT_ROOT = ROOT / "datasets" / "local_kaggle_input"


def ensure_symlink(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing source for symlink: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.symlink_to(src.resolve())


def stage_real_dir_tree(src_dir: Path, dst_dir: Path, exclude_names: set[str] | None = None) -> None:
    """Create real directories recursively and symlink leaf files so Path.rglob traverses everything."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing source dir: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if exclude_names and item.name in exclude_names:
            continue
        if item.name == "__pycache__":
            continue
        dst_item = dst_dir / item.name
        if item.is_dir():
            stage_real_dir_tree(item, dst_item, exclude_names=exclude_names)
        else:
            ensure_symlink(item, dst_item)


def stage_comp(base: Path, cohort: str, cohort_root: Path = COHORT_ROOT, train_path: Path | None = None) -> None:
    comp = base / "enveda-CASMI26-molecule-id-mass-spectra"
    comp.mkdir(parents=True, exist_ok=True)
    ensure_symlink(train_path or (cohort_root / "train_ref_excluded.parquet"), comp / "train.parquet")
    ensure_symlink(cohort_root / cohort / "test.parquet", comp / "test.parquet")
    ensure_symlink(cohort_root / cohort / "sample_submission.csv", comp / "sample_submission.csv")


def stage_saner_v1(base: Path) -> None:
    src_dir = ROOT / "datasets" / "saner_model" / "casmi_spectrum_model_v1"
    dst_dir = base / "casmi-spectrum-model-v1" / "casmi_spectrum_model_v1"
    stage_real_dir_tree(src_dir, dst_dir, exclude_names={"final_model.pt"})
    ensure_symlink(src_dir / "best_validation_model.pt", dst_dir / "final_model.pt")


def stage_scorer_v2(base: Path) -> None:
    dst_dir = base / "casmi26-scorer-v2-model"
    stage_real_dir_tree(ROOT / "datasets" / "scorer_v2", dst_dir, exclude_names={"final_model.pt"})
    v80_best = KC / "popwenman_v80" / "casmi_spectrum_model_ours_v80" / "best_validation_model.pt"
    ensure_symlink(v80_best, dst_dir / "final_model.pt")


def stage_popwenman_v80(base: Path) -> None:
    src_dir = KC / "popwenman_v80" / "casmi_spectrum_model_ours_v80"
    dst_dir = base / "casmi26-scorer-train-v80" / "casmi_spectrum_model_ours_v80"
    stage_real_dir_tree(src_dir, dst_dir, exclude_names={"final_model.pt"})
    ensure_symlink(src_dir / "best_validation_model.pt", dst_dir / "final_model.pt")


def stage_pubchem_tier(base: Path) -> None:
    dst_dir = base / "casmi26-pubchem-tier"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy"):
        ensure_symlink(KC / "v4g_assets" / f"pubchem_tier__{name}", dst_dir / name)


def stage_common(base: Path, cohort: str, cohort_root: Path = COHORT_ROOT, train_path: Path | None = None) -> None:
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True, exist_ok=True)
    stage_comp(base, cohort, cohort_root=cohort_root, train_path=train_path)
    stage_saner_v1(base)
    stage_scorer_v2(base)
    stage_pubchem_tier(base)
    common_dirs = {
        "casmi26-attributed-v4g-reproduction-assets": KC / "v4g_assets",
        "casmi26-pubchem-popularity-prior": KC / "pubchem_prior",
        "casmi26-fold-safe-fpnet": KC / "fold_safe_fpnet",
        "casmi26-natural-product-knowledge-table": KC / "np_knowledge",
        "casmi26-natural-product-panel-benchmark": KC / "np_panel",
        "catalogue-experiment-saner": ROOT / "datasets" / "catalogue_saner",
        "rdkit-2026-3-3-wheel": KC / "rdkit_wheel",
    }
    for name, src in common_dirs.items():
        stage_real_dir_tree(src, base / name)


def apply_class3_blind_overrides(base: Path, c3db: Path | None = None) -> None:
    """Replace all pool, external library, NP table, and VT0 files with Class-3 target-excluded equivalents."""
    c3db = c3db or (ROOT / "data" / "phase3_cohort" / "class3_blind_db")
    v4g_dst = base / "casmi26-attributed-v4g-reproduction-assets"
    for sub in (
        "casmi26-v2-pool",
        "casmi26-pubchemlite-cc0-candidate-fingerprints",
        "casmi-chebi-lmsd-structures",
        "coconut-casmi26-candidates",
    ):
        if (v4g_dst / sub).exists():
            shutil.rmtree(v4g_dst / sub)
        stage_real_dir_tree(c3db / sub, v4g_dst / sub)

    for top_dir, src_dir in [("casmi26-vt0", c3db / "vt0"), ("casmi26-vtlp", c3db / "vtlp")]:
        if (base / top_dir).exists():
            shutil.rmtree(base / top_dir)
        if top_dir == "casmi26-vtlp":
            stage_real_dir_tree(KC / "vtlp", base / top_dir, exclude_names={"vt_lp_e1.npy"})
            ensure_symlink(src_dir / "vt_lp_e1.npy", base / top_dir / "vt_lp_e1.npy")
        else:
            stage_real_dir_tree(src_dir, base / top_dir)

    ensure_symlink(c3db / "ext_meta.parquet", base / "casmi26-extlib-gnps-full" / "ext_meta.parquet")
    ensure_symlink(c3db / "ext_mz.npy", base / "casmi26-extlib-gnps-full" / "ext_mz.npy")
    ensure_symlink(c3db / "ext_in.npy", base / "casmi26-extlib-gnps-full" / "ext_in.npy")
    ensure_symlink(c3db / "massbank_spectra.parquet", base / "casmi-2026-spectral-library-massbankharmonized" / "spectra.parquet")
    if (c3db / "structures_with_fingerprints.parquet").is_file():
        ensure_symlink(c3db / "structures_with_fingerprints.parquet", base / "casmi-2026-spectral-library-massbankharmonized" / "structures_with_fingerprints.parquet")
    ensure_symlink(c3db / "natural_products.parquet", base / "casmi26-natural-product-knowledge-table" / "natural_products.parquet")
    ensure_symlink(c3db / "lotus_structure_genus.parquet", base / "casmi26-natural-product-knowledge-table" / "lotus_structure_genus.parquet")
    ensure_symlink(c3db / "candidate_joins.parquet", base / "casmi26-natural-product-knowledge-table" / "candidate_joins.parquet")
    ensure_symlink(c3db / "pubchemlite_annotations.parquet", base / "casmi26-pubchem-popularity-prior" / "pubchemlite_annotations.parquet")
    ensure_symlink(c3db / "pool_popularity.csv", base / "casmi26-pubchem-popularity-prior" / "pool_popularity.csv")


def stage_cohort(cohort: str, cohort_root: Path = COHORT_ROOT, train_path: Path | None = None, class3_blind: bool = False, blind_db: Path | None = None) -> None:
    v42_dir = OUT_ROOT / f"{cohort}_v42"
    stage_common(v42_dir, cohort, cohort_root=cohort_root, train_path=train_path)
    if class3_blind:
        apply_class3_blind_overrides(v42_dir, c3db=blind_db)

    for suffix, with_icegl in [("pub0511", False), ("0514", True)]:
        d = OUT_ROOT / f"{cohort}_{suffix}"
        stage_common(d, cohort, cohort_root=cohort_root, train_path=train_path)
        stage_popwenman_v80(d)
        extra_dirs = {
            "casmi-scorer-x1full": KC / "x1full",
            "casmi26-fr3to25-clean": KC / "fr3to25",
            "casmi26-extlib-gnps-full": KC / "gnps_full",
            "casmi-2026-spectral-library-massbankharmonized": KC / "massbank_harm",
            "casmi26-vt0": KC / "vt0",
            "casmi26-vtlp": KC / "vtlp",
            "casmi26-vtpid": KC / "vtpid",
        }
        if with_icegl:
            extra_dirs["casmi26-iceberg"] = KC / "iceberg_0514"
            extra_dirs["casmi26-glacier"] = KC / "glacier_0514"
        for name, src in extra_dirs.items():
            stage_real_dir_tree(src, d / name)
        if class3_blind:
            apply_class3_blind_overrides(d, c3db=blind_db)


if __name__ == "__main__":
    for c in ("dev_400", "lockbox"):
        stage_cohort(c)
        print(f"Staged {c}_v42, {c}_pub0511, and {c}_0514 under {OUT_ROOT}")
    p3_root = ROOT / "data" / "phase3_cohort"
    if (p3_root / "class1_dev" / "test.parquet").is_file():
        stage_cohort("class1_dev", cohort_root=p3_root, train_path=p3_root / "class1_train_ref.parquet", class3_blind=False)
        print(f"Staged class1_dev_v42, class1_dev_pub0511, and class1_dev_0514 under {OUT_ROOT}")
    if (p3_root / "class3_dev" / "test.parquet").is_file():
        stage_cohort("class3_dev", cohort_root=p3_root, train_path=p3_root / "class3_train_ref.parquet", class3_blind=True)
        print(f"Staged class3_dev_v42, class3_dev_pub0511, and class3_dev_0514 under {OUT_ROOT}")
    p4_root = ROOT / "data" / "phase4_np_lockbox"
    if (p4_root / "np_c1" / "test.parquet").is_file():
        stage_cohort("np_c1", cohort_root=p4_root, train_path=p4_root / "np_c1_train_ref.parquet", class3_blind=False)
        stage_cohort("np_c2", cohort_root=p4_root, train_path=p3_root / "class3_train_ref.parquet", class3_blind=False)
        stage_cohort("np_c3", cohort_root=p4_root, train_path=p3_root / "class3_train_ref.parquet", class3_blind=True, blind_db=p4_root / "np_c3_blind_db")
        print(f"Staged Fresh Pure-NP Lockbox (np_c1, np_c2, np_c3) under {OUT_ROOT}")
