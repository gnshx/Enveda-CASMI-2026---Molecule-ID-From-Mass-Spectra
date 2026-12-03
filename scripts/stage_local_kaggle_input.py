#!/usr/bin/env python3
"""Stage non-destructive, leak-free /kaggle/input symlink trees for local Phase 2/3/4 evaluation.

Creates:
  datasets/local_kaggle_input/<cohort>_v42/
  datasets/local_kaggle_input/<cohort>_pub0511/
where <cohort> in ('dev_400', 'lockbox'):
  - competition data uses data/phase2_cohort/train_ref_excluded.parquet + <cohort>/{test.parquet,sample_submission.csv}
  - casmi-spectrum-model-v1, casmi26-scorer-train-v80, and casmi26-scorer-v2-model
    point `final_model.pt` to `best_validation_model.pt` (no saner_val refit leakage).
  - casmi26-pubchem-tier exposes pc_smiles.npy, pc_off.npy, pc_mass.npy from v4g_assets.
"""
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


def stage_comp(base: Path, cohort: str) -> None:
    comp = base / "enveda-CASMI26-molecule-id-mass-spectra"
    comp.mkdir(parents=True, exist_ok=True)
    ensure_symlink(COHORT_ROOT / "train_ref_excluded.parquet", comp / "train.parquet")
    ensure_symlink(COHORT_ROOT / cohort / "test.parquet", comp / "test.parquet")
    ensure_symlink(COHORT_ROOT / cohort / "sample_submission.csv", comp / "sample_submission.csv")


def stage_saner_v1(base: Path) -> None:
    src_dir = ROOT / "datasets" / "saner_model" / "casmi_spectrum_model_v1"
    dst_dir = base / "casmi-spectrum-model-v1" / "casmi_spectrum_model_v1"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.name in ("__pycache__", "final_model.pt"):
            continue
        ensure_symlink(f, dst_dir / f.name)
    # Leak-free holdout checkpoint (never refitted on saner_val = dev_400 + lockbox)
    ensure_symlink(src_dir / "best_validation_model.pt", dst_dir / "final_model.pt")


def stage_scorer_v2(base: Path) -> None:
    dst_dir = base / "casmi26-scorer-v2-model"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "datasets" / "scorer_v2").iterdir():
        if f.name == "final_model.pt":
            continue
        ensure_symlink(f, dst_dir / f.name)
    # scorer_v2 final_model.pt is byte-identical to popwenman_v80/final_model.pt (refitted on all train);
    # use popwenman_v80 best_validation_model.pt for leak-free saner_val evaluation.
    v80_best = KC / "popwenman_v80" / "casmi_spectrum_model_ours_v80" / "best_validation_model.pt"
    ensure_symlink(v80_best, dst_dir / "final_model.pt")


def stage_popwenman_v80(base: Path) -> None:
    src_dir = KC / "popwenman_v80" / "casmi_spectrum_model_ours_v80"
    dst_dir = base / "casmi26-scorer-train-v80" / "casmi_spectrum_model_ours_v80"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.name == "final_model.pt":
            continue
        ensure_symlink(f, dst_dir / f.name)
    ensure_symlink(src_dir / "best_validation_model.pt", dst_dir / "final_model.pt")


def stage_pubchem_tier(base: Path) -> None:
    dst_dir = base / "casmi26-pubchem-tier"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy"):
        ensure_symlink(KC / "v4g_assets" / f"pubchem_tier__{name}", dst_dir / name)


def stage_common(base: Path, cohort: str) -> None:
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True, exist_ok=True)
    stage_comp(base, cohort)
    stage_saner_v1(base)
    stage_scorer_v2(base)
    stage_pubchem_tier(base)
    common_links = {
        "casmi26-attributed-v4g-reproduction-assets": KC / "v4g_assets",
        "casmi26-pubchem-popularity-prior": KC / "pubchem_prior",
        "casmi26-fold-safe-fpnet": KC / "fold_safe_fpnet",
        "casmi26-natural-product-knowledge-table": KC / "np_knowledge",
        "casmi26-natural-product-panel-benchmark": KC / "np_panel",
        "catalogue-experiment-saner": ROOT / "datasets" / "catalogue_saner",
        "rdkit-2026-3-3-wheel": KC / "rdkit_wheel",
    }
    for name, src in common_links.items():
        ensure_symlink(src, base / name)


def stage_cohort(cohort: str) -> None:
    v42_dir = OUT_ROOT / f"{cohort}_v42"
    stage_common(v42_dir, cohort)

    p511_dir = OUT_ROOT / f"{cohort}_pub0511"
    stage_common(p511_dir, cohort)
    stage_popwenman_v80(p511_dir)
    extra_links = {
        "casmi-scorer-x1full": KC / "x1full",
        "casmi26-fr3to25-clean": KC / "fr3to25",
        "casmi26-extlib-gnps-full": KC / "gnps_full",
        "casmi-2026-spectral-library-massbankharmonized": KC / "massbank_harm",
        "casmi26-vt0": KC / "vt0",
        "casmi26-vtlp": KC / "vtlp",
    }
    for name, src in extra_links.items():
        ensure_symlink(src, p511_dir / name)


if __name__ == "__main__":
    for c in ("dev_400", "lockbox"):
        stage_cohort(c)
        print(f"Staged {c}_v42 and {c}_pub0511 under {OUT_ROOT}")
