#!/usr/bin/env python3
"""Diagnose C2 Arm B, library_max>=0.825 protection, and candidate-level feature signal
on the exact 0.531 state across np_c1, np_c2, np_c3.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import canon_info, score_submission  # noqa: E402


def zscore(L: list[str], d: dict) -> dict[str, float]:
    vals = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L])
    ok = np.isfinite(vals)
    if ok.sum() < 2:
        return {s: np.nan for s in L}
    sd = float(np.std(vals[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else np.nan) for s, o in zip(L, ok)}
    mu = float(np.mean(vals[ok]))
    return {s: ((float(v) - mu) / sd if o else np.nan) for s, v, o in zip(L, vals, ok)}


def test_c2_arms_on_cohort(cohort: str) -> None:
    w = ROOT / "experiments" / "phase4_runs" / f"{cohort}_0531"
    gt_df = pd.read_parquet(ROOT / "data" / "phase4_np_lockbox" / cohort / "ground_truth.parquet")
    gt_map = dict(zip(gt_df["molecule_id"].astype(str), gt_df["canon_ik14"].astype(str)))

    sub_df = pd.read_csv(w / "submission.csv", dtype=str, keep_default_na=False)
    lists = {str(m): [t for t in s.split(";") if t] for m, s in zip(sub_df["molecule_id"], sub_df["smiles"])}

    ev_df = pd.read_parquet(w / "frozen_candidate_evidence.parquet")
    lib_max = {str(k): float(v) for k, v in ev_df.groupby("molecule_id")["library_max"].max().items()}

    state = pickle.loads((w / "c2_e160_state.pkl").read_bytes())
    ice_out = state.get("_ice_out") or {}
    gl_out = state.get("_gl_out") or {}
    v10_out = state.get("_v10_out") or {}
    v9_out = state.get("_v9_out") or {}
    cp_out = state.get("_cp_out") or {}
    v11_out = state.get("_v11_out") or {}

    base_res = score_submission(w / "submission.csv", gt_df)
    print(f"\n=== {cohort}: baseline 0.531 MRR={base_res['mrr25']:.6f} ===")

    # Test Arm B (ICE-covered, all 4 neural models > leader & fused > 0)
    lams_6 = (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)
    lams_5 = (0.34, 0.26, 0.14, 0.14, 0.12)

    arm_b_cands = []
    for mid, L0 in lists.items():
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or lib_max.get(mid, 0.0) >= 0.825:
            continue
        di, dg = ice_out.get(mid) or {}, gl_out.get(mid) or {}
        has_i = any(v is not None for v in di.values())
        has_g = any(v is not None for v in dg.values())
        if not (has_i or has_g):
            continue
        N4 = [d.get(mid) or {} for d in (v10_out, v9_out, cp_out, v11_out)]
        if not all(N4):
            continue
        lead = L[0]
        fl, kl = canon_info(lead)[1], canon_info(lead)[0]
        if not fl or not kl:
            continue
        same = [s for s in L[1:] if canon_info(s)[1] == fl and canon_info(s)[0] != kl]
        if not same:
            continue
        M = ([di, dg] + N4) if (has_i and has_g) else ([di if has_i else dg] + N4)
        lams = lams_6 if (has_i and has_g) else lams_5
        Z = [zscore(L, d) for d in M]
        Zn = Z[len(M) - 4:]
        rl = [float(d[lead]) if lead in d and d[lead] is not None else np.nan for d in N4]
        if not all(math.isfinite(x) for x in rl):
            continue
        best = None
        for c in same:
            rc = [float(d[c]) if c in d and d[c] is not None else np.nan for d in N4]
            if not all(math.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            agreed = min(z[c] - z[lead] for z in Zn)
            fused = sum(l * ((z[c] if math.isfinite(z[c]) else 0.0) - (z[lead] if math.isfinite(z[lead]) else 0.0)) for l, z in zip(lams, Z))
            if fused > 0 and (best is None or fused > best[0]):
                best = (fused, agreed, c)
        if best is not None:
            fused, agreed, c = best
            gt_k = gt_map[mid]
            lead_ok = (kl == gt_k)
            chal_ok = (canon_info(c)[0] == gt_k)
            rank_c = L.index(c) + 1
            arm_b_cands.append((fused, agreed, mid, rank_c, lead_ok, chal_ok))

    arm_b_cands.sort(reverse=True)
    print(f"  Arm B eligible: {len(arm_b_cands)}")
    delta_rr = 0.0
    for fused, agreed, mid, rank_c, lead_ok, chal_ok in arm_b_cands:
        d_rr = (1.0 - 1.0 / rank_c) if chal_ok else (-(1.0 - 1.0 / rank_c) if lead_ok else 0.0)
        delta_rr += d_rr
        tag = "WIN" if chal_ok else ("LOSS" if lead_ok else "NEUTRAL")
        print(f"    {mid}: fused={fused:.3f} min_n={agreed:.3f} rank={rank_c} -> {tag} (dRR={d_rr:+.3f})")
    print(f"  Arm B total MRR delta (all): {delta_rr / len(lists):+.6f}")


if __name__ == "__main__":
    for c in ("np_c1", "np_c2", "np_c3"):
        test_c2_arms_on_cohort(c)
