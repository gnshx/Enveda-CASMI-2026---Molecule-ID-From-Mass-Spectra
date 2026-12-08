#!/usr/bin/env python3
"""V60 Expected-MRR Calibrated Decision Layer — Leave-One-Cohort-Out (LOCO) CV
across Pure-NP cohorts (np_c1, np_c2, np_c3).

Tests:
1. Library >= 0.825 Rank-1 protection (restores pre_overlay Rank-1 if moved by e160)
2. Calibrated Logistic Regression predicting p(candidate is GT) out-of-fold (LOCO)
3. Rank-1 Swap with Expected-MRR safety margin:
     delta = (p_chal - p_lead) * (1 - 1 / rank_chal) > margin
4. Full Top-25 Expected-MRR reranking (for lib < 0.825) vs Rank-1-only swap
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import canon_info, paired_bootstrap, score_submission  # noqa: E402


def zscore_list(L: list[str], d: dict) -> dict[str, float]:
    vals = np.array(
        [float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L],
        dtype=np.float64,
    )
    ok = np.isfinite(vals)
    if ok.sum() < 2:
        return {s: 0.0 for s in L}
    sd = float(np.std(vals[ok]))
    if sd < 1e-9:
        return {s: 0.0 for s in L}
    mu = float(np.mean(vals[ok]))
    return {s: (float(v - mu) / sd if o else 0.0) for s, v, o in zip(L, vals, ok)}


def build_cohort_table(cohort: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    w = ROOT / "experiments" / "phase4_runs" / f"{cohort}_0531"
    gt_df = pd.read_parquet(ROOT / "data" / "phase4_np_lockbox" / cohort / "ground_truth.parquet")
    gt_map = dict(zip(gt_df["molecule_id"].astype(str), gt_df["canon_ik14"].astype(str)))

    sub_df = pd.read_csv(w / "submission.csv", dtype=str, keep_default_na=False)
    lists_0531 = {str(m): [t for t in s.split(";") if t] for m, s in zip(sub_df["molecule_id"], sub_df["smiles"])}

    pre_df = pd.read_csv(w / "submission_pre_overlay.csv", dtype=str, keep_default_na=False)
    lists_pre = {str(m): [t for t in s.split(";") if t] for m, s in zip(pre_df["molecule_id"], pre_df["smiles"])}

    ev_df = pd.read_parquet(w / "frozen_candidate_evidence.parquet")
    ev_by_mk = {}
    lib_max = {}
    for mid, grp in ev_df.groupby("molecule_id"):
        mid_s = str(mid)
        lib_max[mid_s] = float(grp["library_max"].max())
        ev_by_mk[mid_s] = {
            str(r["metric_key"]): r
            for _, r in grp.iterrows()
        }

    state = pickle.loads((w / "c2_e160_state.pkl").read_bytes())
    ice_out = state.get("_ice_out") or {}
    gl_out = state.get("_gl_out") or {}
    v10_out = state.get("_v10_out") or {}
    v9_out = state.get("_v9_out") or {}
    cp_out = state.get("_cp_out") or {}
    v11_out = state.get("_v11_out") or {}

    rows = []
    for mid, L0 in lists_0531.items():
        L = L0[:25]
        if not L:
            continue
        lm = lib_max.get(mid, 0.0)
        pre_r1 = lists_pre.get(mid, [L[0]])[0]
        di, dg = ice_out.get(mid) or {}, gl_out.get(mid) or {}
        dv10, dv9, dcp, dv11 = v10_out.get(mid) or {}, v9_out.get(mid) or {}, cp_out.get(mid) or {}, v11_out.get(mid) or {}

        zv10 = zscore_list(L, dv10)
        zv9 = zscore_list(L, dv9)
        zcp = zscore_list(L, dcp)
        zv11 = zscore_list(L, dv11)
        zice = zscore_list(L, di)
        zgl = zscore_list(L, dg)

        has_ice = float(any(v is not None for v in di.values()))
        has_gl = float(any(v is not None for v in dg.values()))
        lead = L[0]
        _, lead_fm = canon_info(lead)
        gt_k = gt_map[mid]
        ev_m = ev_by_mk.get(mid, {})

        for idx, smi in enumerate(L):
            r = idx + 1
            ik14, fm = canon_info(smi)
            ev_r = ev_m.get(ik14 or "", None)
            e2_r = float(ev_r["engine2_rank"]) if (ev_r is not None and pd.notna(ev_r["engine2_rank"]) and ev_r["engine2_rank"] > 0) else 99.0
            main_r = float(ev_r["main_rank"]) if (ev_r is not None and pd.notna(ev_r["main_rank"]) and ev_r["main_rank"] > 0) else 99.0

            n_vals = [zv10[smi], zv9[smi], zcp[smi], zv11[smi]]
            n_gt_r1 = sum(
                1.0
                for d in (dv10, dv9, dcp, dv11)
                if smi in d and lead in d and d[smi] is not None and d[lead] is not None and float(d[smi]) > float(d[lead])
            )
            fwd_vals = []
            if has_ice:
                fwd_vals.append(zice[smi])
            if has_gl:
                fwd_vals.append(zgl[smi])
            fwd_mean = float(np.mean(fwd_vals)) if fwd_vals else 0.0

            rows.append({
                "cohort": cohort,
                "molecule_id": mid,
                "smiles": smi,
                "ik14": ik14 or "",
                "rank": r,
                "is_gt": int(ik14 == gt_k),
                "lib_max": lm,
                "pre_r1": pre_r1,
                "inv_rank": 1.0 / r,
                "log_rank": math.log1p(r - 1),
                "is_r1": float(r == 1),
                "z_v10": zv10[smi],
                "z_v9": zv9[smi],
                "z_cp": zcp[smi],
                "z_v11": zv11[smi],
                "z_ice": zice[smi],
                "z_gl": zgl[smi],
                "has_ice": has_ice,
                "has_gl": has_gl,
                "neural_mean": float(np.mean(n_vals)),
                "neural_min": float(np.min(n_vals)),
                "fwd_mean": fwd_mean,
                "n_gt_r1": float(n_gt_r1) / 4.0,
                "same_fm_r1": float(bool(fm and lead_fm and fm == lead_fm)),
                "inv_e2": 1.0 / e2_r if e2_r < 99.0 else 0.0,
                "inv_main": 1.0 / main_r if main_r < 99.0 else 0.0,
            })

    return pd.DataFrame(rows), gt_df, lists_0531


FEATS = [
    "inv_rank",
    "log_rank",
    "is_r1",
    "lib_max",
    "z_v10",
    "z_v9",
    "z_cp",
    "z_v11",
    "z_ice",
    "z_gl",
    "has_ice",
    "has_gl",
    "neural_mean",
    "neural_min",
    "fwd_mean",
    "n_gt_r1",
    "same_fm_r1",
    "inv_e2",
    "inv_main",
]


def main() -> None:
    cohorts = ("np_c1", "np_c2", "np_c3")
    dfs, gts, base_lists = {}, {}, {}
    for c in cohorts:
        dfs[c], gts[c], base_lists[c] = build_cohort_table(c)

    full_df = pd.concat(dfs.values(), ignore_index=True)

    # Step 1: Lib >= 0.825 Rank-1 protection
    print("=== STEP 1: Lib >= 0.825 Rank-1 Protection ===")
    prot_mrrs = {}
    for c in cohorts:
        w = ROOT / "experiments" / "phase4_runs" / f"{c}_0531"
        sub_df = dfs[c]
        out_rows = []
        n_fixed = 0
        for mid, L in base_lists[c].items():
            m_df = sub_df[sub_df["molecule_id"] == mid]
            lm = float(m_df["lib_max"].iloc[0])
            pre_r1 = str(m_df["pre_r1"].iloc[0])
            L_new = list(L)
            if lm >= 0.825 and pre_r1 in L_new and L_new[0] != pre_r1:
                L_new.remove(pre_r1)
                L_new.insert(0, pre_r1)
                n_fixed += 1
            out_rows.append({"molecule_id": mid, "smiles": ";".join(L_new[:25])})
        tmp_p = w / "submission_v60_step1.csv"
        pd.DataFrame(out_rows).to_csv(tmp_p, index=False)
        r_base = score_submission(w / "submission.csv", gts[c])
        r_prot = score_submission(tmp_p, gts[c])
        prot_mrrs[c] = r_prot["mrr25"]
        print(f"  {c}: 0.531={r_base['mrr25']:.6f} -> lib_prot={r_prot['mrr25']:.6f} (delta={r_prot['mrr25']-r_base['mrr25']:+.6f}, fixed={n_fixed})")
    print(f"  Equal-class mean: {sum(prot_mrrs.values())/3:.6f}")

    # Step 2: LOCO CV Expected-MRR Rank-1 Swap & Full Rerank (on lib_max < 0.825)
    print("\n=== STEP 2: LOCO CV Expected-MRR (lib_max < 0.825) ===")
    for margin in (0.00, 0.05, 0.10, 0.15, 0.20):
        swap_mrrs = {}
        rerank_mrrs = {}
        total_swaps = 0
        for val_c in cohorts:
            tr_df = full_df[(full_df["cohort"] != val_c) & (full_df["lib_max"] < 0.825)]
            va_df = full_df[full_df["cohort"] == val_c].copy()

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(tr_df[FEATS].to_numpy())
            y_tr = tr_df["is_gt"].to_numpy()
            clf = LogisticRegression(C=0.25, max_iter=1000)
            clf.fit(X_tr, y_tr)

            X_va = scaler.transform(va_df[FEATS].to_numpy())
            va_df["p_gt"] = clf.predict_proba(X_va)[:, 1]

            w = ROOT / "experiments" / "phase4_runs" / f"{val_c}_0531"
            swap_rows, rerank_rows = [], []
            c_swaps = 0
            for mid, L in base_lists[val_c].items():
                m_df = va_df[va_df["molecule_id"] == mid]
                lm = float(m_df["lib_max"].iloc[0])
                pre_r1 = str(m_df["pre_r1"].iloc[0])
                L_new = list(L)
                if lm >= 0.825:
                    if pre_r1 in L_new and L_new[0] != pre_r1:
                        L_new.remove(pre_r1)
                        L_new.insert(0, pre_r1)
                    swap_rows.append({"molecule_id": mid, "smiles": ";".join(L_new[:25])})
                    rerank_rows.append({"molecule_id": mid, "smiles": ";".join(L_new[:25])})
                    continue

                p_map = dict(zip(m_df["smiles"], m_df["p_gt"]))
                p_lead = p_map.get(L_new[0], 0.0)
                best_delta = margin
                best_c = None
                for idx, c_smi in enumerate(L_new[1:25], start=2):
                    delta = (p_map.get(c_smi, 0.0) - p_lead) * (1.0 - 1.0 / idx)
                    if delta > best_delta:
                        best_delta = delta
                        best_c = c_smi
                L_swap = list(L_new)
                if best_c is not None:
                    L_swap.remove(best_c)
                    L_swap.insert(0, best_c)
                    c_swaps += 1
                swap_rows.append({"molecule_id": mid, "smiles": ";".join(L_swap[:25])})

                # Full rerank of top25 (with R1 protected unless delta > margin)
                L_rr = list(L_new[:25])
                r1 = L_swap[0]
                rest = [s for s in L_rr if s != r1]
                rest.sort(key=lambda s: -p_map.get(s, 0.0))
                rerank_rows.append({"molecule_id": mid, "smiles": ";".join([r1] + rest + L_new[25:])[:25] if False else ";".join(([r1] + rest)[:25])})

            p_sw = w / f"submission_v60_swap_m{margin:.2f}.csv"
            p_rr = w / f"submission_v60_rr_m{margin:.2f}.csv"
            pd.DataFrame(swap_rows).to_csv(p_sw, index=False)
            pd.DataFrame(rerank_rows).to_csv(p_rr, index=False)
            swap_mrrs[val_c] = score_submission(p_sw, gts[val_c])["mrr25"]
            rerank_mrrs[val_c] = score_submission(p_rr, gts[val_c])["mrr25"]
            total_swaps += c_swaps

        mean_sw = sum(swap_mrrs.values()) / 3
        mean_rr = sum(rerank_mrrs.values()) / 3
        print(
            f"  margin={margin:.2f} | swaps={total_swaps:2d} | "
            f"Swap MRR={mean_sw:.6f} (c1={swap_mrrs['np_c1']:.4f}, c2={swap_mrrs['np_c2']:.4f}, c3={swap_mrrs['np_c3']:.4f}) | "
            f"Rerank MRR={mean_rr:.6f} (c1={rerank_mrrs['np_c1']:.4f}, c2={rerank_mrrs['np_c2']:.4f}, c3={rerank_mrrs['np_c3']:.4f})"
        )


if __name__ == "__main__":
    main()
