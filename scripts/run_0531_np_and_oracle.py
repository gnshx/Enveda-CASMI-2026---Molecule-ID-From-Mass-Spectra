#!/usr/bin/env python3
"""Run sanpier 0.531 late stages (Cells 36-41) on Pure-NP cohorts (np_c1, np_c2, np_c3)
starting from the exact pre-overlay state of np_c{1,2,3}_0524, then evaluate all stages
and save per-candidate model scores (_C2_E160_STATE) for V60 oracle headroom analysis.
"""
from __future__ import annotations

import base64
import json
import os
import pickle
import shutil
import sys
import time
import zlib
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import score_submission  # noqa: E402
from stage_local_kaggle_input import stage_real_dir_tree  # noqa: E402

NB_PATH = ROOT / "baselines" / "sanpier_0531" / "casmi26-lb-0-531-neural-rank-1-swap.ipynb"
KC = ROOT / "datasets" / "kaggle_cache"
LKI = ROOT / "datasets" / "local_kaggle_input"

JNLIANG_DATASETS = [
    "casmi26-scorer-v10-fwdfrag",
    "casmi26-scorer-v11-isomercross",
    "casmi26-scorer-v7-crossphys",
    "casmi26-scorer-v7-xinst",
    "casmi26-scorer-v9-fwdfrag",
]

PRE_OVERLAY_FILES = [
    "submission_pre_overlay.csv",
    "frozen_candidate_evidence.parquet",
    "analog_cands.json",
    "effective_query_spectra.parquet",
    "eng_lists.json",
    "submission_before_agree.csv",
    "submission_before_vt.csv",
    "submission_pre_uniq.csv",
    "submission_pre_apex_extlib.csv",
    "e004_candidate_inputs.json",
    "candidate_audit.csv",
    "candidate_audit.json",
]

PRE_OVERLAY_DIRS = [
    "eng",
    "ice_site",
    "ice_work",
    "gl_work",
    "work",
    "stage_submissions",
]


def stage_0531_input(cohort: str) -> Path:
    src_base = LKI / f"{cohort}_0514"
    dst_base = LKI / f"{cohort}_0531"
    if not src_base.is_dir():
        raise FileNotFoundError(f"Missing {src_base}")
    if dst_base.exists():
        shutil.rmtree(dst_base)
    dst_base.mkdir(parents=True, exist_ok=True)
    for item in src_base.iterdir():
        if item.is_dir():
            stage_real_dir_tree(item, dst_base / item.name)
        else:
            (dst_base / item.name).symlink_to(item.resolve())
    for ds in JNLIANG_DATASETS:
        ds_src = KC / ds
        if not ds_src.is_dir():
            raise FileNotFoundError(f"Missing {ds_src}")
        stage_real_dir_tree(ds_src, dst_base / ds)
    return dst_base


def stage_0531_workdir(cohort: str) -> Path:
    src_w = ROOT / "experiments" / "phase4_runs" / f"{cohort}_0524"
    dst_w = ROOT / "experiments" / "phase4_runs" / f"{cohort}_0531"
    if dst_w.exists():
        shutil.rmtree(dst_w)
    dst_w.mkdir(parents=True, exist_ok=True)

    for fname in PRE_OVERLAY_FILES:
        sp = src_w / fname
        if sp.is_file():
            shutil.copy2(sp, dst_w / fname)

    pre_ov = dst_w / "submission_pre_overlay.csv"
    if not pre_ov.is_file():
        raise FileNotFoundError(f"Missing {pre_ov}")
    shutil.copy2(pre_ov, dst_w / "submission.csv")

    for dname in PRE_OVERLAY_DIRS:
        sd = src_w / dname
        if sd.is_dir():
            shutil.copytree(sd, dst_w / dname, symlinks=True)

    return dst_w


def rewrite(s: str, local_input: Path, workdir: Path) -> str:
    return s.replace("/kaggle/input", str(local_input)).replace("/kaggle/working", str(workdir))


def run_cohort(cohort: str) -> dict:
    print(f"\n==================== {cohort} ====================", flush=True)
    local_input = stage_0531_input(cohort)
    workdir = stage_0531_workdir(cohort)
    gt_path = ROOT / "data" / "phase4_np_lockbox" / cohort / "ground_truth.parquet"
    gt = pd.read_parquet(gt_path)

    nb = nbformat.read(NB_PATH, as_version=4)

    # Extract Cell 37 decompressed source
    c37_src = nb.cells[37].source
    z = c37_src.split("_E160_CELL35_Z = '")[1].split("'")[0]
    c37_code = zlib.decompress(base64.b64decode(z)).decode("utf-8")

    ns: dict = {
        "__name__": "__main__",
        "ROOT": workdir,
        "COMP": local_input / "enveda-CASMI26-molecule-id-mass-spectra",
        "IS_RERUN": True,
        "NB_T0": time.time(),
    }

    # Cell 36: snapshot pre_overlay (already copied, but run for parity)
    exec(compile(rewrite(nb.cells[36].source, local_input, workdir), "cell_36.py", "exec"), ns)

    # Cell 37: e160_0524_strat_k1_6p_h1n1
    t0 = time.time()
    exec(compile(rewrite(c37_code, local_input, workdir), "cell_37_e160.py", "exec"), ns)
    print(f"[{cohort}] Cell 37 done in {time.time() - t0:.1f}s", flush=True)
    shutil.copy2(workdir / "submission.csv", workdir / "submission_after_cell37_e160.csv")

    # Save _C2_E160_STATE for oracle analysis
    state = ns.get("_C2_E160_STATE")
    assert state and state.get("_audit", {}).get("status") == "applied", f"[{cohort}] Cell 37 failed: {state and state.get('_audit')}"
    with open(workdir / "c2_e160_state.pkl", "wb") as f:
        pickle.dump(state, f)

    # Cell 38 & 39: _weak_group + STRAT
    exec(compile(rewrite(nb.cells[38].source, local_input, workdir), "cell_38.py", "exec"), ns)
    exec(compile(rewrite(nb.cells[39].source, local_input, workdir), "cell_39.py", "exec"), ns)
    shutil.copy2(workdir / "submission.csv", workdir / "submission_after_cell39_strat.csv")

    # Cell 41: Neural Rank-1 Swap (IS_RERUN=True -> real 0.531 behavior)
    exec(compile(rewrite(nb.cells[41].source, local_input, workdir), "cell_41.py", "exec"), ns)

    stages = {
        "pre_overlay": workdir / "submission_pre_overlay.csv",
        "after_e160": workdir / "submission_after_cell37_e160.csv",
        "after_strat": workdir / "submission_after_cell39_strat.csv",
        "final_0531": workdir / "submission.csv",
    }
    res_summary = {}
    for name, path in stages.items():
        r = score_submission(path, gt)
        res_summary[name] = r
        print(
            f"[{cohort}] {name:12s}: MRR@25={r['mrr25']:.6f} R@1={r['r1']:.4f} R@5={r['r5']:.4f} R@25={r['r25']:.4f}",
            flush=True,
        )
    return res_summary


def main() -> None:
    all_res = {}
    for cohort in ("np_c1", "np_c2", "np_c3"):
        all_res[cohort] = run_cohort(cohort)

    print("\n=== EQUAL-CLASS MEAN SUMMARY (0.531) ===")
    for stage in ("pre_overlay", "after_e160", "after_strat", "final_0531"):
        mrr = sum(all_res[c][stage]["mrr25"] for c in all_res) / 3.0
        r1 = sum(all_res[c][stage]["r1"] for c in all_res) / 3.0
        r25 = sum(all_res[c][stage]["r25"] for c in all_res) / 3.0
        print(f"  {stage:12s}: mean_MRR@25={mrr:.6f}  mean_R@1={r1:.4f}  mean_R@25={r25:.4f}")

    out_json = ROOT / "experiments" / "phase4_runs" / "np_0531_summary.json"
    out_json.write_text(json.dumps(all_res, indent=2))
    print(f"Saved summary: {out_json}")


if __name__ == "__main__":
    main()
