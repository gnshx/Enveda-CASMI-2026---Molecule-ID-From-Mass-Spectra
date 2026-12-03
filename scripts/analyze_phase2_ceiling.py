#!/usr/bin/env python3
"""Phase 2 Headroom, Stage-by-Stage Ablation, Oracle Ceiling, and Error-Diversity Audit.

Evaluates V42 (0.480 PB control) and PUB0511 (ozertuu_peaks 0.511 baseline) on a leak-free
molecule/analogue-disjoint cohort (dev_400 or lockbox), using canon_ik14 metric identity.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from validation.metrics import mrr_at_25, paired_bootstrap_ci, recall_at_k, normalize_to_inchikey14

_TAUT = rdMolStandardize.TautomerEnumerator()
_FORMULA_CACHE: Dict[str, Optional[str]] = {}


def smiles_to_formula(smi: str) -> Optional[str]:
    if not isinstance(smi, str) or not smi.strip():
        return None
    if smi in _FORMULA_CACHE:
        return _FORMULA_CACHE[smi]
    try:
        m = Chem.MolFromSmiles(smi.strip())
        if m is None:
            _FORMULA_CACHE[smi] = None
        else:
            Chem.RemoveStereochemistry(m)
            m = _TAUT.Canonicalize(m)
            _FORMULA_CACHE[smi] = rdMolDescriptors.CalcMolFormula(m)
    except Exception:
        _FORMULA_CACHE[smi] = None
    return _FORMULA_CACHE[smi]


def load_submission_csv(path: Path) -> Dict[str, List[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out: Dict[str, List[str]] = {}
    for mid, smis in zip(df["molecule_id"], df["smiles"]):
        out[str(mid)] = [s for s in str(smis).split(";") if s][:25]
    return out


def eval_preds(
    preds: Dict[str, List[str]],
    gt_map: Dict[str, str],
    gt_df: pd.DataFrame,
    strata: Optional[List[str]] = None,
) -> Dict[str, object]:
    res = {
        "n": len(gt_map),
        "mrr25": round(mrr_at_25(preds, gt_map), 5),
        "r1": round(recall_at_k(preds, gt_map, 1), 5),
        "r5": round(recall_at_k(preds, gt_map, 5), 5),
        "r10": round(recall_at_k(preds, gt_map, 10), 5),
        "r25": round(recall_at_k(preds, gt_map, 25), 5),
        "by_stratum": {},
    }
    if strata is None:
        strata = sorted(gt_df["cohort_stratum"].unique().tolist())
    for st in strata:
        sub_gt = {
            r.molecule_id: r.canon_ik14
            for r in gt_df[gt_df["cohort_stratum"] == st].itertuples()
        }
        if not sub_gt:
            continue
        res["by_stratum"][st] = {
            "n": len(sub_gt),
            "mrr25": round(mrr_at_25(preds, sub_gt), 5),
            "r1": round(recall_at_k(preds, sub_gt, 1), 5),
            "r5": round(recall_at_k(preds, sub_gt, 5), 5),
            "r25": round(recall_at_k(preds, sub_gt, 25), 5),
        }
    return res


def compute_db_coverage(gt_df: pd.DataFrame, train_ref_path: Path) -> pd.DataFrame:
    kc = ROOT / "datasets" / "kaggle_cache"
    train_ik = set(
        pd.read_parquet(train_ref_path, columns=["inchikey14"])["inchikey14"].dropna().astype(str)
    )
    pool_ik = set(
        pd.read_parquet(kc / "v4g_assets" / "casmi26-v2-pool" / "pool_meta.parquet", columns=["key"])["key"].dropna().astype(str)
    )
    np_ik = set(
        pd.read_parquet(kc / "np_knowledge" / "natural_products.parquet", columns=["ik14"])["ik14"].dropna().astype(str)
    )

    gnps_df = pd.read_parquet(kc / "gnps_full" / "ext_meta.parquet")
    gnps_col = next((c for c in ("ik14", "inchikey14", "metric_key", "key") if c in gnps_df.columns), None)
    gnps_ik = set(gnps_df[gnps_col].dropna().astype(str)) if gnps_col else {
        k for s in gnps_df["smiles"].dropna().astype(str) if (k := normalize_to_inchikey14(s))
    }

    mb_df = pd.read_parquet(kc / "massbank_harm" / "structures_with_fingerprints.parquet")
    mb_col = next((c for c in ("inchikey14", "ik14", "metric_key", "key") if c in mb_df.columns), None)
    mb_ik = set(mb_df[mb_col].dropna().astype(str)) if mb_col else {
        k for s in mb_df["smiles"].dropna().astype(str) if (k := normalize_to_inchikey14(s))
    }

    pc_mass = np.load(kc / "v4g_assets" / "pubchem_tier__pc_mass.npy", mmap_mode="r")
    pc_ik14 = np.load(kc / "pubchem_prior" / "pc_ik14.npy", mmap_mode="r")
    dpc_mass = np.load(kc / "pubchem_prior" / "delta_pc_mass.npy", mmap_mode="r")
    dpc_ik14 = np.load(kc / "pubchem_prior" / "delta_pc_ik14.npy", mmap_mode="r")
    gpc_mass = np.load(kc / "pubchem_prior" / "growth_pc_mass.npy", mmap_mode="r")
    gpc_ik14 = np.load(kc / "pubchem_prior" / "growth_pc_ik14.npy", mmap_mode="r")

    vt_mass = np.load(kc / "vt0" / "vt_mass.npy", mmap_mode="r")
    vt_off = np.load(kc / "vt0" / "vt_off.npy", mmap_mode="r")
    vt_smis = np.load(kc / "vt0" / "vt_smiles.npy", mmap_mode="r")

    def mass_win_has(mass_arr, ik_arr, m, ppm=10.0, is_bytes=True):
        tol = m * ppm * 1e-6
        a = int(np.searchsorted(mass_arr, m - tol, "left"))
        b = int(np.searchsorted(mass_arr, m + tol, "right"))
        if b <= a:
            return False, 0
        slice_ik = ik_arr[a:b]
        if is_bytes:
            return slice_ik, b - a
        return slice_ik, b - a

    rows = []
    for r in gt_df.itertuples():
        ik = str(r.canon_ik14)
        ik_b = ik.encode("ascii")
        m = float(r.mono_mass)

        in_train = ik in train_ik
        in_pool = ik in pool_ik
        in_np = ik in np_ik
        in_gnps = ik in gnps_ik
        in_mb = ik in mb_ik

        pc_hit = False
        pc_n = 0
        for ma, ia in ((pc_mass, pc_ik14), (dpc_mass, dpc_ik14), (gpc_mass, gpc_ik14)):
            tol = m * 10e-6
            a = int(np.searchsorted(ma, m - tol, "left"))
            b = int(np.searchsorted(ma, m + tol, "right"))
            pc_n += (b - a)
            if not pc_hit and b > a:
                arr = np.asarray(ia[a:b])
                if arr.dtype.kind == "S":
                    pc_hit = bool(np.any(arr == ik_b))
                else:
                    pc_hit = ik in set(str(x) for x in arr)

        # Check vt0 window [-3.0, +4.6] ppm
        va = int(np.searchsorted(vt_mass, m / (1.0 + 4.6e-6), "left"))
        vb = int(np.searchsorted(vt_mass, m / (1.0 - 3.0e-6), "right"))
        vt_n = max(0, vb - va)
        vt_hit = False
        if vb > va and not (in_pool or pc_hit):
            # Only parse vt0 SMILES when not already covered by pool/PubChem (fast path; exact coverage)
            off = np.asarray(vt_off[va : vb + 1], dtype=np.int64)
            raw = bytes(vt_smis[off[0] : off[-1]])
            base = off[0]
            for i in range(vb - va):
                smi = raw[off[i] - base : off[i + 1] - base].decode("ascii")
                if normalize_to_inchikey14(smi) == ik:
                    vt_hit = True
                    break
        elif vb > va:
            # Also check exact vt_hit for all molecules if window <= 5000 rows
            if vt_n <= 5000:
                off = np.asarray(vt_off[va : vb + 1], dtype=np.int64)
                raw = bytes(vt_smis[off[0] : off[-1]])
                base = off[0]
                for i in range(vb - va):
                    smi = raw[off[i] - base : off[i + 1] - base].decode("ascii")
                    if normalize_to_inchikey14(smi) == ik:
                        vt_hit = True
                        break

        if in_train:
            cls = "Class1_in_train_ref"
        elif in_pool or pc_hit or in_gnps or in_mb or in_np:
            cls = "Class2_known_db_no_train_spec"
        elif vt_hit:
            cls = "Class3_vt0_single_step"
        else:
            cls = "Class3_unreached_denovo"

        rows.append(
            {
                "molecule_id": r.molecule_id,
                "cohort_stratum": r.cohort_stratum,
                "canon_ik14": ik,
                "formula": r.formula,
                "mono_mass": m,
                "in_train_ref": in_train,
                "in_pool": in_pool,
                "in_pubchem_10ppm": pc_hit,
                "pc_window_size": pc_n,
                "in_np_table": in_np,
                "in_gnps_ext": in_gnps,
                "in_massbank_harm": in_mb,
                "in_vt0_window": vt_hit,
                "vt_window_size": vt_n,
                "discovery_class": cls,
            }
        )
    return pd.DataFrame(rows)


def collect_pre_pruning_sets(run_dir: Path) -> Dict[str, Dict[str, set]]:
    """Collect per-molecule canon_ik14 sets at every upstream retrieval / candidate pool stage."""
    stages: Dict[str, Dict[str, set]] = {}

    def add_key(stage: str, mid: str, key: Optional[str]) -> None:
        if key:
            stages.setdefault(stage, {}).setdefault(mid, set()).add(key)

    ev_p = run_dir / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        df = pd.read_parquet(ev_p)
        kcol = "metric_key" if "metric_key" in df.columns else None
        for r in df.itertuples():
            mid = str(r.molecule_id)
            k = str(getattr(r, kcol)) if kcol and getattr(r, kcol) else normalize_to_inchikey14(str(r.smiles))
            add_key("frozen_evidence_all", mid, k)
            if float(getattr(r, "library_max", 0.0) or 0.0) > 0:
                add_key("frozen_library_hits", mid, k)

    out_p = run_dir / "outsider_evidence.parquet"
    if out_p.is_file():
        df = pd.read_parquet(out_p)
        kcol = "metric_key" if "metric_key" in df.columns else None
        for r in df.itertuples():
            mid = str(r.molecule_id)
            k = str(getattr(r, kcol)) if kcol and getattr(r, kcol) else normalize_to_inchikey14(str(r.smiles))
            add_key("outsiders_all", mid, k)

    for json_name, stage_name in (("eng_lists.json", "eng2_all"), ("pc_lists.json", "pubchem_all"), ("vt_lists.json", "vt_all")):
        jp = run_dir / json_name
        if not jp.is_file():
            continue
        data = json.loads(jp.read_text())
        for mid, val in data.items():
            smis = []
            if isinstance(val, dict):
                for key_field in ("cands", "smiles", "pc", "smis", "list"):
                    if key_field in val and isinstance(val[key_field], list):
                        smis.extend(val[key_field])
            elif isinstance(val, list):
                smis = val
            for s in smis:
                add_key(stage_name, str(mid), normalize_to_inchikey14(str(s)))

    # Aggregate union inside run_dir
    union: Dict[str, set] = {}
    for st_map in stages.values():
        for mid, ks in st_map.items():
            union.setdefault(mid, set()).update(ks)
    sub_p = run_dir / "submission.csv"
    if sub_p.is_file():
        for mid, smis in load_submission_csv(sub_p).items():
            for s in smis:
                k = normalize_to_inchikey14(s)
                if k:
                    union.setdefault(mid, set()).add(k)
    stages["pipeline_union_all"] = union
    return stages


def rank_of(cands: List[str], true_ik14: str) -> Optional[int]:
    for i, s in enumerate(cands, 1):
        if normalize_to_inchikey14(s) == true_ik14:
            return i
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-dir", default="data/phase2_cohort/dev_400")
    ap.add_argument("--train-ref", default="data/phase2_cohort/train_ref_excluded.parquet")
    ap.add_argument("--v42-dir", default="experiments/phase2_runs/v42_dev400")
    ap.add_argument("--pub0511-dir", default="experiments/phase2_runs/pub0511_dev400")
    ap.add_argument("--coverage-parquet", default="")
    ap.add_argument("--out-json", default="experiments/phase2_ceiling_report.json")
    args = ap.parse_args()

    cohort_dir = ROOT / args.cohort_dir
    gt_df = pd.read_parquet(cohort_dir / "ground_truth.parquet")
    gt_map = {str(r.molecule_id): str(r.canon_ik14) for r in gt_df.itertuples()}
    formula_map = {str(r.molecule_id): str(r.formula) for r in gt_df.itertuples()}

    print("[1/4] Computing candidate DB oracle coverage...", flush=True)
    if args.coverage_parquet and (ROOT / args.coverage_parquet).is_file():
        cov_df = pd.read_parquet(ROOT / args.coverage_parquet)
    else:
        cov_df = compute_db_coverage(gt_df, ROOT / args.train_ref)
    cov_summary = {
        "overall": {
            "n": len(cov_df),
            "in_train_ref": round(float(cov_df["in_train_ref"].mean()), 4),
            "in_pool": round(float(cov_df["in_pool"].mean()), 4),
            "in_pubchem_10ppm": round(float(cov_df["in_pubchem_10ppm"].mean()), 4),
            "in_np_table": round(float(cov_df["in_np_table"].mean()), 4),
            "in_gnps_ext": round(float(cov_df["in_gnps_ext"].mean()), 4),
            "in_massbank_harm": round(float(cov_df["in_massbank_harm"].mean()), 4),
            "in_vt0_window": round(float(cov_df["in_vt0_window"].mean()), 4),
            "class_counts": cov_df["discovery_class"].value_counts().to_dict(),
        },
        "by_stratum": {},
    }
    for st, g in cov_df.groupby("cohort_stratum"):
        cov_summary["by_stratum"][st] = {
            "n": len(g),
            "in_train_ref": round(float(g["in_train_ref"].mean()), 4),
            "in_pool": round(float(g["in_pool"].mean()), 4),
            "in_pubchem_10ppm": round(float(g["in_pubchem_10ppm"].mean()), 4),
            "in_vt0_window": round(float(g["in_vt0_window"].mean()), 4),
            "class_counts": g["discovery_class"].value_counts().to_dict(),
        }

    print("[2/4] Evaluating V42 and PUB0511 checkpoints...", flush=True)
    v42_dir = ROOT / args.v42_dir
    p511_dir = ROOT / args.pub0511_dir

    stage_files = [
        "submission_baseline0465.csv",
        "variants/submission_V1.csv",
        "variants/submission_V2.csv",
        "variants/submission_CUSTOM.csv",
        "submission_physical0472_control.csv",
        "submission_before_mass_lead.csv",
        "submission_before_rr8.csv",
        "submission_pre_n035net.csv",
        "submission_pre_apex_extlib.csv",
        "submission_pre_p5tail.csv",
        "submission_pre_fr3to25.csv",
        "submission_pre_aprior.csv",
        "submission_pre_uniq.csv",
        "submission_pre_npx.csv",
        "submission_pre_npf.csv",
        "submission_pre_e180x.csv",
        "submission_before_vt.csv",
        "submission.csv",
    ]

    v42_stages = {}
    for rel in stage_files:
        p = v42_dir / rel
        if p.is_file():
            v42_stages[rel] = eval_preds(load_submission_csv(p), gt_map, gt_df)

    p511_stages = {}
    for rel in stage_files:
        p = p511_dir / rel
        if p.is_file():
            p511_stages[rel] = eval_preds(load_submission_csv(p), gt_map, gt_df)
    for d, out_dict in ((v42_dir, v42_stages), (p511_dir, p511_stages)):
        snap_d = d / "stage_submissions"
        if snap_d.is_dir():
            for sp in sorted(snap_d.glob("after_cell_*.csv")):
                out_dict["snap/" + sp.name] = eval_preds(load_submission_csv(sp), gt_map, gt_df)

    v42_final = load_submission_csv(v42_dir / "submission.csv")
    p511_final = load_submission_csv(p511_dir / "submission.csv")
    boot_p511_vs_v42 = paired_bootstrap_ci(v42_final, p511_final, gt_map, n_bootstrap=2000, seed=42)

    print("[3/4] Measuring pre-pruning / candidate-union survival & oracle ceilings...", flush=True)
    v42_pools = collect_pre_pruning_sets(v42_dir)
    p511_pools = collect_pre_pruning_sets(p511_dir)

    combined_pool: Dict[str, set] = {}
    for src_map in (v42_pools["pipeline_union_all"], p511_pools["pipeline_union_all"]):
        for mid, ks in src_map.items():
            combined_pool.setdefault(mid, set()).update(ks)

    def pool_recall(pool_map: Dict[str, set], mids: Optional[List[str]] = None) -> float:
        mids = mids or list(gt_map.keys())
        hits = sum(1 for m in mids if gt_map[m] in pool_map.get(m, set()))
        return round(hits / len(mids), 5)

    survival = {
        "v42": {st: pool_recall(mp) for st, mp in v42_pools.items()},
        "pub0511": {st: pool_recall(mp) for st, mp in p511_pools.items()},
        "combined_v42_plus_pub0511_pool_recall": pool_recall(combined_pool),
        "final_top25_union_recall": round(
            sum(
                1
                for m, ik in gt_map.items()
                if rank_of(v42_final.get(m, []), ik) is not None
                or rank_of(p511_final.get(m, []), ik) is not None
            )
            / len(gt_map),
            5,
        ),
        "best_of_both_final_mrr25_oracle": round(
            float(
                np.mean(
                    [
                        max(
                            [1.0 / r for r in [rank_of(v42_final.get(m, []), ik)] if r is not None]
                            + [1.0 / r for r in [rank_of(p511_final.get(m, []), ik)] if r is not None]
                            + [0.0]
                        )
                        for m, ik in gt_map.items()
                    ]
                )
            ),
            5,
        ),
    }

    print("[4/4] Error & diversity audit (isomer vs retrieval vs coverage)...", flush=True)
    v42_only_r1 = p511_only_r1 = both_r1 = neither_r1 = 0
    v42_only_r25 = p511_only_r25 = both_r25 = neither_r25 = 0
    p511_err_in_top25 = p511_err_in_pool_not_top25 = p511_err_not_in_pool = 0
    p511_top1_same_formula_when_in_top25 = 0
    p511_top1_diff_formula_when_in_top25 = 0
    p511_top1_same_formula_overall_err = 0
    per_mol_rows = []

    cov_idx = cov_df.set_index("molecule_id")
    for m, ik in gt_map.items():
        r_v42 = rank_of(v42_final.get(m, []), ik)
        r_511 = rank_of(p511_final.get(m, []), ik)
        if r_v42 == 1 and r_511 == 1:
            both_r1 += 1
        elif r_v42 == 1:
            v42_only_r1 += 1
        elif r_511 == 1:
            p511_only_r1 += 1
        else:
            neither_r1 += 1

        if r_v42 is not None and r_511 is not None:
            both_r25 += 1
        elif r_v42 is not None:
            v42_only_r25 += 1
        elif r_511 is not None:
            p511_only_r25 += 1
        else:
            neither_r25 += 1

        in_comb_pool = ik in combined_pool.get(m, set())
        pred1 = p511_final.get(m, [""])[0] if p511_final.get(m) else ""
        true_f = formula_map[m]
        pred1_f = smiles_to_formula(pred1)
        same_f = (pred1_f == true_f) if pred1_f and true_f else False

        if r_511 != 1:
            if same_f:
                p511_top1_same_formula_overall_err += 1
            if r_511 is not None:
                p511_err_in_top25 += 1
                if same_f:
                    p511_top1_same_formula_when_in_top25 += 1
                else:
                    p511_top1_diff_formula_when_in_top25 += 1
            elif in_comb_pool:
                p511_err_in_pool_not_top25 += 1
            else:
                p511_err_not_in_pool += 1

        per_mol_rows.append(
            {
                "molecule_id": m,
                "cohort_stratum": str(cov_idx.loc[m, "cohort_stratum"]),
                "discovery_class": str(cov_idx.loc[m, "discovery_class"]),
                "rank_v42": r_v42,
                "rank_pub0511": r_511,
                "in_combined_pool": in_comb_pool,
                "pred1_same_formula": same_f,
            }
        )

    diversity = {
        "rank1_overlap": {
            "both": both_r1,
            "v42_only": v42_only_r1,
            "pub0511_only": p511_only_r1,
            "neither": neither_r1,
        },
        "top25_overlap": {
            "both": both_r25,
            "v42_only": v42_only_r25,
            "pub0511_only": p511_only_r25,
            "neither": neither_r25,
        },
        "pub0511_rank1_errors": {
            "total_errors": len(gt_map) - (both_r1 + p511_only_r1),
            "truth_in_top25_ranks_2_25": p511_err_in_top25,
            "truth_in_pool_dropped_from_top25": p511_err_in_pool_not_top25,
            "truth_never_in_pipeline_pool": p511_err_not_in_pool,
            "top1_wrong_is_same_formula_overall": p511_top1_same_formula_overall_err,
            "top1_wrong_in_top25_same_formula": p511_top1_same_formula_when_in_top25,
            "top1_wrong_in_top25_diff_formula": p511_top1_diff_formula_when_in_top25,
        },
    }

    report = {
        "cohort_dir": args.cohort_dir,
        "db_coverage": cov_summary,
        "v42_stages": v42_stages,
        "pub0511_stages": p511_stages,
        "paired_bootstrap_pub0511_vs_v42": boot_p511_vs_v42,
        "survival_and_ceilings": survival,
        "error_diversity": diversity,
    }
    out_p = ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(per_mol_rows).to_parquet(out_p.with_suffix(".per_molecule.parquet"), index=False)
    cov_df.to_parquet(out_p.with_suffix(".coverage.parquet"), index=False)
    print(f"Saved Phase 2 ceiling report -> {out_p}")
    print(json.dumps({"v42_final": v42_stages.get("submission.csv"), "pub0511_final": p511_stages.get("submission.csv"), "boot": boot_p511_vs_v42, "diversity": diversity, "survival": survival}, indent=2))


if __name__ == "__main__":
    main()
