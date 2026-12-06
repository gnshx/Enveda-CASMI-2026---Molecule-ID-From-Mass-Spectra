#!/usr/bin/env python3
"""Exact CASMI Phase 3 evaluator across single cohorts, stage snapshots, and 3-class mixtures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
COHORTS = {
    "dev_400": ROOT / "data" / "phase2_cohort" / "dev_400" / "ground_truth.parquet",
    "lockbox": ROOT / "data" / "phase2_cohort" / "lockbox" / "ground_truth.parquet",
    "class1_dev": ROOT / "data" / "phase3_cohort" / "class1_dev" / "ground_truth.parquet",
    "class3_dev": ROOT / "data" / "phase3_cohort" / "class3_dev" / "ground_truth.parquet",
}

_TAUT = rdMolStandardize.TautomerEnumerator()
_IK_CACHE: dict[str, tuple[str | None, str | None]] = {}


def canon_info(smi: str) -> tuple[str | None, str | None]:
    if smi in _IK_CACHE:
        return _IK_CACHE[smi]
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            _IK_CACHE[smi] = (None, None)
            return None, None
        Chem.RemoveStereochemistry(m)
        m = _TAUT.Canonicalize(m)
        ik = Chem.MolToInchiKey(m)
        fm = rdMolDescriptors.CalcMolFormula(m)
        res = (ik[:14] if ik else None, fm)
        _IK_CACHE[smi] = res
        return res
    except Exception:
        _IK_CACHE[smi] = (None, None)
        return None, None


def score_submission(sub_path: Path, gt_df: pd.DataFrame) -> dict:
    df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    sub_map = {str(m): [t.strip() for t in s.split(";") if t.strip()][:25] for m, s in zip(df.molecule_id, df.smiles)}

    rrs, r1s, r5s, r25s, same_fm_err, strata = [], [], [], [], [], []
    per_mol = {}
    for row in gt_df.itertuples(index=False):
        mid = str(row.molecule_id)
        gt_ik = str(row.canon_ik14)
        gt_fm = str(row.formula)
        cands = sub_map.get(mid, [])
        hit_rank = None
        seen_keys = set()
        dedup_rank = 0
        top1_fm = None
        any_same_fm = False
        for c in cands:
            ik, fm = canon_info(c)
            if ik is None or ik in seen_keys:
                continue
            seen_keys.add(ik)
            dedup_rank += 1
            if dedup_rank > 25:
                break
            if dedup_rank == 1:
                top1_fm = fm
            if fm == gt_fm:
                any_same_fm = True
            if ik == gt_ik and hit_rank is None:
                hit_rank = dedup_rank
        rr = 1.0 / hit_rank if hit_rank is not None else 0.0
        rrs.append(rr)
        r1s.append(1.0 if hit_rank == 1 else 0.0)
        r5s.append(1.0 if (hit_rank is not None and hit_rank <= 5) else 0.0)
        r25s.append(1.0 if hit_rank is not None else 0.0)
        same_fm_err.append(1.0 if (hit_rank is not None and hit_rank > 1 and top1_fm == gt_fm) else 0.0)
        strata.append(str(getattr(row, "cohort_stratum", "all")))
        per_mol[mid] = {"rr": rr, "rank": hit_rank, "stratum": strata[-1], "top1_same_fm": top1_fm == gt_fm, "any_same_fm": any_same_fm}

    rrs_a = np.asarray(rrs, dtype=np.float64)
    summary = {
        "n": len(rrs_a),
        "mrr25": round(float(rrs_a.mean()), 6),
        "r1": round(float(np.mean(r1s)), 6),
        "r5": round(float(np.mean(r5s)), 6),
        "r25": round(float(np.mean(r25s)), 6),
        "same_fm_miss_of_top25_hits": int(sum(same_fm_err)),
        "total_top25_miss_of_hits": int(sum(1 for r, r25 in zip(r1s, r25s) if r25 > 0 and r == 0)),
        "strata": {},
        "per_mol": per_mol,
    }
    strata_a = np.asarray(strata)
    for st in sorted(set(strata)):
        m = strata_a == st
        summary["strata"][st] = {
            "n": int(m.sum()),
            "mrr25": round(float(rrs_a[m].mean()), 6),
            "r1": round(float(np.asarray(r1s)[m].mean()), 6),
            "r5": round(float(np.asarray(r5s)[m].mean()), 6),
            "r25": round(float(np.asarray(r25s)[m].mean()), 6),
        }
    return summary


def paired_bootstrap(base_per_mol: dict, cand_per_mol: dict, n_boot: int = 2000, seed: int = 42) -> dict:
    mids = sorted(base_per_mol.keys())
    b = np.array([base_per_mol[m]["rr"] for m in mids], dtype=np.float64)
    c = np.array([cand_per_mol[m]["rr"] for m in mids], dtype=np.float64)
    diff = c - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(mids), size=(n_boot, len(mids)))
    bmeans = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    improved = int((diff > 1e-12).sum())
    regressed = int((diff < -1e-12).sum())
    return {
        "delta_mrr": round(float(diff.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "p_win": round(float((bmeans > 0).mean()), 4),
        "improved_mols": improved,
        "regressed_mols": regressed,
        "unchanged_mols": len(mids) - improved - regressed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=sorted(COHORTS))
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--stages", action="store_true")
    ap.add_argument("--baseline-csv", default=None)
    ap.add_argument("--save-json", default=None)
    args = ap.parse_args()

    gt = pd.read_parquet(COHORTS[args.cohort])
    wdir = Path(args.workdir)
    if not wdir.is_absolute():
        wdir = ROOT / wdir

    base_res = None
    if args.baseline_csv:
        bp = Path(args.baseline_csv)
        if not bp.is_absolute():
            bp = ROOT / bp
        base_res = score_submission(bp, gt)

    out = {"cohort": args.cohort, "workdir": str(wdir), "stages": []}
    targets = []
    if args.stages:
        for p in sorted((wdir / "stage_submissions").glob("after_cell_*.csv")):
            targets.append((p.stem, p))
    targets.append(("final_submission", wdir / "submission.csv"))

    for label, p in targets:
        if not p.is_file():
            continue
        res = score_submission(p, gt)
        row = {k: v for k, v in res.items() if k != "per_mol"}
        row["stage"] = label
        if base_res is not None:
            row["vs_baseline"] = paired_bootstrap(base_res["per_mol"], res["per_mol"])
        out["stages"].append(row)
        if label == "final_submission":
            out["final_per_mol"] = res["per_mol"]
        n, mrr, r1, r5, r25 = res["n"], res["mrr25"], res["r1"], res["r5"], res["r25"]
        sfe, tot = res["same_fm_miss_of_top25_hits"], res["total_top25_miss_of_hits"]
        line = f"{label:20s} n={n} MRR={mrr:.5f} R@1={r1:.4f} R@5={r5:.4f} R@25={r25:.4f} sf_err={sfe}/{tot}"
        if "vs_baseline" in row:
            vb = row["vs_baseline"]
            dm, ci95, imp, reg = vb["delta_mrr"], vb["ci95"], vb["improved_mols"], vb["regressed_mols"]
            line += f"  delta={dm:+.5f} CI={ci95} (+{imp}/-{reg})"
        print(line)
        for st, sv in res["strata"].items():
            sn, smrr, sr1, sr5, sr25 = sv["n"], sv["mrr25"], sv["r1"], sv["r5"], sv["r25"]
            print(f"    [{st:22s}] n={sn:3d} MRR={smrr:.5f} R@1={sr1:.4f} R@5={sr5:.4f} R@25={sr25:.4f}")

    if args.save_json:
        sp = Path(args.save_json)
        if not sp.is_absolute():
            sp = ROOT / sp
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
