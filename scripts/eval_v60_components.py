#!/usr/bin/env python3
"""Evaluate V60 components across np_c1, np_c2, np_c3:
1. Lib >= 0.825 Rank-1 Protection
2. Unified Pool Tail Rescue (V10-scored eng_lists + top-3 analog_cands inserted at rank 15 if z_v10 >= tau)
3. 5-fold Stratified Molecule-Disjoint CV Expected-MRR Rank-1 Swap (and High-Precision Arm B)
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import canon_info, paired_bootstrap, score_submission  # noqa: E402
from test_v60_rescue_pool import score_extra_neural  # noqa: E402
from v60_expected_mrr_cv import FEATS, build_cohort_table  # noqa: E402


def eval_rescue_pool() -> dict[str, dict[str, list[tuple[str, float, int]]]]:
    """Score unified pool (top25 + eng_lists + top-3 analog_cands) with V10 across np_c1, np_c2, np_c3."""
    out = {}
    for cohort in ("np_c1", "np_c2", "np_c3"):
        w = ROOT / "experiments" / "phase4_runs" / f"{cohort}_0531"
        sub_df = pd.read_csv(w / "submission.csv", dtype=str, keep_default_na=False)
        lists = {str(m): [t for t in s.split(";") if t] for m, s in zip(sub_df["molecule_id"], sub_df["smiles"])}
        ev_df = pd.read_parquet(w / "frozen_candidate_evidence.parquet")
        lib_max = {str(k): float(v) for k, v in ev_df.groupby("molecule_id")["library_max"].max().items()}
        eng = json.loads((w / "eng_lists.json").read_text())
        an = json.loads((w / "analog_cands.json").read_text())

        pool_by_mid = {}
        extras_by_mid = {}
        for mid, L in lists.items():
            if lib_max.get(mid, 0.0) >= 0.825:
                continue
            seen_ik = {canon_info(s)[0] for s in L[:25] if canon_info(s)[0]}
            extras = []
            for s in (eng.get(mid, {}).get("smiles") or []):
                k = canon_info(s)[0]
                if k and k not in seen_ik:
                    seen_ik.add(k)
                    extras.append(s)
            an_e = an.get(mid, {})
            an_cands = sorted((an_e.get("cands") or {}).items(), key=lambda kv: -kv[1])
            for ka, _ in an_cands[:3]:
                sa = (an_e.get("smiles") or {}).get(ka)
                if sa:
                    k = canon_info(sa)[0]
                    if k and k not in seen_ik:
                        seen_ik.add(k)
                        extras.append(sa)
            if extras:
                pool_by_mid[mid] = L[:25] + extras
                extras_by_mid[mid] = extras

        v10_scores = score_extra_neural(cohort, pool_by_mid)["v10"]
        cand_info = {}
        for mid, extras in extras_by_mid.items():
            sc = v10_scores.get(mid, {})
            top25 = lists[mid][:25]
            base_vals = [sc[s] for s in top25 if s in sc]
            if len(base_vals) < 2:
                continue
            mu, sd = float(np.mean(base_vals)), max(float(np.std(base_vals)), 1e-9)
            ranked = sorted(pool_by_mid[mid], key=lambda s: -sc.get(s, -1e9))
            scored_ex = []
            for s in extras:
                if s in sc:
                    z = (sc[s] - mu) / sd
                    r_pool = ranked.index(s) + 1
                    scored_ex.append((s, z, r_pool))
            scored_ex.sort(key=lambda t: -t[1])
            cand_info[mid] = scored_ex
        out[cohort] = cand_info
    return out


def main() -> None:
    cohorts = ("np_c1", "np_c2", "np_c3")
    dfs, gts, base_lists = {}, {}, {}
    for c in cohorts:
        dfs[c], gts[c], base_lists[c] = build_cohort_table(c)

    print("=== 1. Scoring Unified Pool extras with V10 ===")
    rescue_info = eval_rescue_pool()

    for z_tau, ins_pos in [(1.0, 15), (1.5, 15), (1.5, 10), (2.0, 15), (2.0, 10)]:
        mrrs = {}
        n_ins = 0
        for c in cohorts:
            w = ROOT / "experiments" / "phase4_runs" / f"{c}_0531"
            rows = []
            for mid, L in base_lists[c].items():
                L_new = list(L[:25])
                ex = [t for t in rescue_info[c].get(mid, []) if t[1] >= z_tau]
                if ex:
                    s_add = ex[0][0]
                    if s_add not in L_new:
                        L_new.insert(min(ins_pos - 1, len(L_new)), s_add)
                        L_new = L_new[:25]
                        n_ins += 1
                rows.append({"molecule_id": mid, "smiles": ";".join(L_new)})
            p = w / "tmp_rescue.csv"
            pd.DataFrame(rows).to_csv(p, index=False)
            mrrs[c] = score_submission(p, gts[c])["mrr25"]
        print(
            f"  Rescue z_v10>={z_tau:.1f} @ pos={ins_pos:2d} | inserted={n_ins:2d} | "
            f"mean={sum(mrrs.values())/3:.6f} (c1={mrrs['np_c1']:.4f}, c2={mrrs['np_c2']:.4f}, c3={mrrs['np_c3']:.4f})"
        )

    print("\n=== 2. 5-Fold Stratified Molecule-Disjoint CV (Expected-MRR on lib_max < 0.825) ===")
    full_df = pd.concat(dfs.values(), ignore_index=True)
    mol_df = full_df.groupby(["cohort", "molecule_id"], as_index=False)["lib_max"].first()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    mol_fold = {}
    for fold, (_, va_idx) in enumerate(skf.split(mol_df, mol_df["cohort"])):
        for mid in mol_df.iloc[va_idx]["molecule_id"]:
            mol_fold[mid] = fold

    full_df["fold"] = full_df["molecule_id"].map(mol_fold)
    oof_p = np.zeros(len(full_df), dtype=np.float64)
    for fold in range(5):
        tr_m = (full_df["fold"] != fold) & (full_df["lib_max"] < 0.825)
        va_m = full_df["fold"] == fold
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(full_df.loc[tr_m, FEATS].to_numpy())
        y_tr = full_df.loc[tr_m, "is_gt"].to_numpy()
        clf = LogisticRegression(C=0.25, max_iter=1000)
        clf.fit(X_tr, y_tr)
        oof_p[va_m] = clf.predict_proba(scaler.transform(full_df.loc[va_m, FEATS].to_numpy()))[:, 1]
    full_df["p_gt_oof"] = oof_p

    for margin in (0.05, 0.10, 0.15, 0.20, 0.25):
        mrrs = {}
        swaps = 0
        for c in cohorts:
            w = ROOT / "experiments" / "phase4_runs" / f"{c}_0531"
            sub_df = full_df[full_df["cohort"] == c]
            rows = []
            for mid, L in base_lists[c].items():
                m_df = sub_df[sub_df["molecule_id"] == mid]
                lm = float(m_df["lib_max"].iloc[0])
                pre_r1 = str(m_df["pre_r1"].iloc[0])
                L_new = list(L[:25])
                if lm >= 0.825:
                    if pre_r1 in L_new and L_new[0] != pre_r1:
                        L_new.remove(pre_r1)
                        L_new.insert(0, pre_r1)
                else:
                    p_map = dict(zip(m_df["smiles"], m_df["p_gt_oof"]))
                    p_lead = p_map.get(L_new[0], 0.0)
                    best_d, best_c = margin, None
                    for idx, csmi in enumerate(L_new[1:25], start=2):
                        d = (p_map.get(csmi, 0.0) - p_lead) * (1.0 - 1.0 / idx)
                        if d > best_d:
                            best_d, best_c = d, csmi
                    if best_c is not None:
                        L_new.remove(best_c)
                        L_new.insert(0, best_c)
                        swaps += 1
                rows.append({"molecule_id": mid, "smiles": ";".join(L_new)})
            p = w / "tmp_oof_swap.csv"
            pd.DataFrame(rows).to_csv(p, index=False)
            mrrs[c] = score_submission(p, gts[c])["mrr25"]
        print(
            f"  5-fold OOF Swap margin={margin:.2f} | swaps={swaps:2d} | "
            f"mean={sum(mrrs.values())/3:.6f} (c1={mrrs['np_c1']:.4f}, c2={mrrs['np_c2']:.4f}, c3={mrrs['np_c3']:.4f})"
        )


if __name__ == "__main__":
    main()
