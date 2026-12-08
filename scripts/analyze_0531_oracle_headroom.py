#!/usr/bin/env python3
"""V60 Mandatory Oracle Headroom Analysis on Pure-NP cohorts (np_c1, np_c2, np_c3)
for the sanpier 0.531 baseline.

Computes:
- 0.531 baseline MRR@25, R@1, R@5, R@25
- Oracle@25 (perfect reranking of 0.531 top-25)
- Oracle across pre_overlay, before_vt, pre_apex_extlib, eng_lists, analog_cands
- Oracle union (ceiling across all available candidate sources)
- Oracle protected leaders (preserving library_max >= 0.825 and/or e2_rank == 1)
- Exact rank-1 error taxonomy (Rank 1, Rank 2-5, Rank 6-25, Pruned/Recoverable, Truly Missing)
- Breakdown by library_max >= 0.825 vs < 0.825 and ICE-covered vs ICE-blind
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import canon_info, score_submission  # noqa: E402


def canon_ik14_from_smiles(s: str) -> str | None:
    return canon_info(s)[0]


def read_sub_map(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [t.strip() for t in s.split(";") if t.strip()] for m, s in zip(df["molecule_id"], df["smiles"])}


def ik14_set(smiles_list: list[str], cache: dict[str, str | None]) -> set[str]:
    out = set()
    for s in smiles_list:
        if s not in cache:
            cache[s] = canon_ik14_from_smiles(s)
        k = cache[s]
        if k:
            out.add(k)
    return out


def analyze_cohort(cohort: str, smi_cache: dict[str, str | None]) -> dict:
    w = ROOT / "experiments" / "phase4_runs" / f"{cohort}_0531"
    gt_df = pd.read_parquet(ROOT / "data" / "phase4_np_lockbox" / cohort / "ground_truth.parquet")
    gt_map = dict(zip(gt_df["molecule_id"].astype(str), gt_df["canon_ik14"].astype(str)))

    sub_0531 = read_sub_map(w / "submission.csv")
    sub_pre_ov = read_sub_map(w / "submission_pre_overlay.csv")
    sub_bvt = read_sub_map(w / "submission_before_vt.csv")
    sub_pre_ext = read_sub_map(w / "submission_pre_apex_extlib.csv")
    sub_bagr = read_sub_map(w / "submission_before_agree.csv")

    eng = json.loads((w / "eng_lists.json").read_text()) if (w / "eng_lists.json").is_file() else {}
    analog = json.loads((w / "analog_cands.json").read_text()) if (w / "analog_cands.json").is_file() else {}

    ev_df = pd.read_parquet(w / "frozen_candidate_evidence.parquet")
    lib_max = {str(k): float(v) for k, v in ev_df.groupby("molecule_id")["library_max"].max().items()}
    e2_min = {}
    for mid, grp in ev_df.groupby("molecule_id"):
        e2 = grp["engine2_rank"].dropna()
        e2_min[str(mid)] = int(e2.min()) if len(e2) else 999

    state_p = w / "c2_e160_state.pkl"
    state = pickle.loads(state_p.read_bytes()) if state_p.is_file() else {}
    ice_out = state.get("_ice_out") or {}
    gl_out = state.get("_gl_out") or {}

    base_res = score_submission(w / "submission.csv", gt_df)

    n = len(gt_map)
    counts = {
        "n": n,
        "r1": 0,
        "r2_5": 0,
        "r6_25": 0,
        "missing_top25_but_in_union": 0,
        "truly_missing": 0,
        "in_pre_ov": 0,
        "in_bvt": 0,
        "in_pre_ext": 0,
        "in_eng": 0,
        "in_analog": 0,
        "in_union": 0,
    }
    rr_0531 = 0.0
    rr_oracle25 = 0.0
    rr_oracle_union = 0.0
    rr_oracle_prot_lib = 0.0
    rr_oracle_prot_lib_e2 = 0.0
    gap_r2_5 = 0.0
    gap_r6_25 = 0.0
    gap_pruned = 0.0

    subgroups = {"lib_ge_0825": [], "lib_lt_0825_ice": [], "lib_lt_0825_blind": []}

    for mid, gt_k in gt_map.items():
        top25 = sub_0531.get(mid, [])[:25]
        keys25 = []
        seen = set()
        for s in top25:
            if s not in smi_cache:
                smi_cache[s] = canon_ik14_from_smiles(s)
            k = smi_cache[s]
            if k and k not in seen:
                seen.add(k)
                keys25.append(k)

        rank = (keys25.index(gt_k) + 1) if gt_k in keys25 else None
        rr = (1.0 / rank) if rank is not None else 0.0
        rr_0531 += rr

        in_top25 = rank is not None
        if in_top25:
            rr_oracle25 += 1.0
        if rank == 1:
            counts["r1"] += 1
        elif rank is not None and 2 <= rank <= 5:
            counts["r2_5"] += 1
            gap_r2_5 += 1.0 - rr
        elif rank is not None and 6 <= rank <= 25:
            counts["r6_25"] += 1
            gap_r6_25 += 1.0 - rr

        k_pre_ov = ik14_set(sub_pre_ov.get(mid, []), smi_cache)
        k_bvt = ik14_set(sub_bvt.get(mid, []), smi_cache)
        k_pre_ext = ik14_set(sub_pre_ext.get(mid, []), smi_cache)
        k_bagr = ik14_set(sub_bagr.get(mid, []), smi_cache)
        k_eng = set(str(x) for x in (eng.get(mid, {}).get("keys") or [])) | ik14_set(eng.get(mid, {}).get("smiles") or [], smi_cache)
        an_entry = analog.get(mid, {})
        k_an = set(str(x) for x in (an_entry.get("cands") or {}).keys()) | ik14_set(list((an_entry.get("smiles") or {}).values()), smi_cache)

        k_union = seen | k_pre_ov | k_bvt | k_pre_ext | k_bagr | k_eng | k_an

        if gt_k in k_pre_ov:
            counts["in_pre_ov"] += 1
        if gt_k in k_bvt:
            counts["in_bvt"] += 1
        if gt_k in k_pre_ext:
            counts["in_pre_ext"] += 1
        if gt_k in k_eng:
            counts["in_eng"] += 1
        if gt_k in k_an:
            counts["in_analog"] += 1
        if gt_k in k_union:
            counts["in_union"] += 1
            rr_oracle_union += 1.0

        if not in_top25:
            if gt_k in k_union:
                counts["missing_top25_but_in_union"] += 1
                gap_pruned += 1.0
            else:
                counts["truly_missing"] += 1

        lm = lib_max.get(mid, 0.0)
        e2 = e2_min.get(mid, 999)
        if lm >= 0.825:
            rr_oracle_prot_lib += rr
            rr_oracle_prot_lib_e2 += rr
        else:
            rr_oracle_prot_lib += 1.0 if gt_k in k_union else 0.0
            if e2 == 1:
                rr_oracle_prot_lib_e2 += rr
            else:
                rr_oracle_prot_lib_e2 += 1.0 if gt_k in k_union else 0.0

        has_ice_gl = any(v is not None for v in (ice_out.get(mid) or {}).values()) or any(v is not None for v in (gl_out.get(mid) or {}).values())
        sg = "lib_ge_0825" if lm >= 0.825 else ("lib_lt_0825_ice" if has_ice_gl else "lib_lt_0825_blind")
        subgroups[sg].append({"rr": rr, "rank": rank, "in_union": gt_k in k_union})

    sg_summary = {}
    for k, items in subgroups.items():
        if items:
            sg_summary[k] = {
                "n": len(items),
                "mrr_0531": round(sum(x["rr"] for x in items) / len(items), 6),
                "r1": round(sum(1 for x in items if x["rank"] == 1) / len(items), 4),
                "oracle25": round(sum(1 for x in items if x["rank"] is not None) / len(items), 4),
                "oracle_union": round(sum(1 for x in items if x["in_union"]) / len(items), 4),
            }

    return {
        "cohort": cohort,
        "baseline_0531": base_res,
        "counts": counts,
        "mrr_0531_check": round(rr_0531 / n, 6),
        "oracle_25": round(rr_oracle25 / n, 6),
        "oracle_union": round(rr_oracle_union / n, 6),
        "oracle_protected_lib": round(rr_oracle_prot_lib / n, 6),
        "oracle_protected_lib_e2": round(rr_oracle_prot_lib_e2 / n, 6),
        "headroom_mrr": {
            "from_r2_5": round(gap_r2_5 / n, 6),
            "from_r6_25": round(gap_r6_25 / n, 6),
            "from_pruned_union": round(gap_pruned / n, 6),
            "total_union_gap": round((rr_oracle_union - rr_0531) / n, 6),
        },
        "subgroups": sg_summary,
    }


def main() -> None:
    smi_cache: dict[str, str | None] = {}
    all_res = {}
    for c in ("np_c1", "np_c2", "np_c3"):
        r = analyze_cohort(c, smi_cache)
        all_res[c] = r
        print(f"\n=== {c} (n={r['counts']['n']}) ===")
        print(f"  0.531 MRR@25       : {r['mrr_0531_check']:.6f} (R@1={r['baseline_0531']['r1']:.4f}, R@25={r['baseline_0531']['r25']:.4f})")
        print(f"  Oracle@25          : {r['oracle_25']:.6f}")
        print(f"  Oracle Union       : {r['oracle_union']:.6f}")
        print(f"  Oracle Prot (lib)  : {r['oracle_protected_lib']:.6f}")
        print(f"  Oracle Prot (l+e2) : {r['oracle_protected_lib_e2']:.6f}")
        print(f"  Counts             : {r['counts']}")
        print(f"  Headroom MRR       : {r['headroom_mrr']}")
        print(f"  Subgroups          : {r['subgroups']}")

    print("\n=== EQUAL-CLASS MEAN ORACLE CEILINGS ===")
    for k in ("mrr_0531_check", "oracle_25", "oracle_union", "oracle_protected_lib", "oracle_protected_lib_e2"):
        val = sum(all_res[c][k] for c in all_res) / 3.0
        print(f"  {k:24s}: {val:.6f}")

    out_p = ROOT / "experiments" / "phase4_runs" / "np_0531_oracle_headroom.json"
    out_p.write_text(json.dumps(all_res, indent=2))
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
