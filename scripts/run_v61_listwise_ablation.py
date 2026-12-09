#!/usr/bin/env python3
"""Phases 3, 4, 5: V61 Listwise Correctness Model (with explicit no-correct-candidate logit),
Exact Expected-MRR Optimization, and 4-Arm Controlled Ablation (A / B / C / D).

Uses 5-fold Murcko-scaffold GroupKFold across the 117 Pure-NP molecules (np_c1, np_c2, np_c3).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import paired_bootstrap, score_submission  # noqa: E402

CAND_FEATS = [
    "z_v10", "z_v9", "z_cp", "z_v11", "z_ice", "z_gl", "z_frag",
    "has_v10", "has_v9", "has_cp", "has_v11", "has_ice", "has_gl",
    "neural_mean", "neural_min", "fwd_mean", "n_models_avail",
    "cand_lib_max", "cand_lib_ge825", "inv_e2", "inv_main", "inv_pc",
    "inv_r0531", "in_0531", "is_r1_0531",
    "inv_pre_ov", "is_r1_pre_ov", "inv_bvt", "inv_pre_ext", "inv_bagr",
    "in_eng", "in_analog", "same_fm_as_r1",
]

QUERY_FEATS = [
    "q_max_lib", "q_has_ice", "q_has_gl", "q_log_k", "q_top_neural",
]


def _zscore_arr(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(vals)
    z = np.zeros_like(vals, dtype=np.float64)
    if ok.sum() >= 2:
        sd = float(np.std(vals[ok]))
        if sd > 1e-9:
            z[ok] = (vals[ok] - float(np.mean(vals[ok]))) / sd
    return z, ok.astype(np.float64)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute within-expanded-pool normalized features without any GT leakage."""
    rows = []
    for mid, grp in df.groupby("molecule_id", sort=False):
        g = grp.copy().reset_index(drop=True)
        # Identify 0.531 Rank-1 formula for inference-safe same_fm_as_r1
        r1_rows = g[g["r_0531"] == 1]
        r1_fm = str(r1_rows["formula"].iloc[0]) if len(r1_rows) else ""

        z_v10, h_v10 = _zscore_arr(g["s_v10"].to_numpy(dtype=np.float64))
        z_v9, h_v9 = _zscore_arr(g["s_v9"].to_numpy(dtype=np.float64))
        z_cp, h_cp = _zscore_arr(g["s_cp"].to_numpy(dtype=np.float64))
        z_v11, h_v11 = _zscore_arr(g["s_v11"].to_numpy(dtype=np.float64))
        z_ice, h_ice = _zscore_arr(g["s_ice"].to_numpy(dtype=np.float64))
        z_gl, h_gl = _zscore_arr(g["s_gl"].to_numpy(dtype=np.float64))
        z_frag, _ = _zscore_arr(g["s_frag"].to_numpy(dtype=np.float64))

        g["z_v10"], g["has_v10"] = z_v10, h_v10
        g["z_v9"], g["has_v9"] = z_v9, h_v9
        g["z_cp"], g["has_cp"] = z_cp, h_cp
        g["z_v11"], g["has_v11"] = z_v11, h_v11
        g["z_ice"], g["has_ice"] = z_ice, h_ice
        g["z_gl"], g["has_gl"] = z_gl, h_gl
        g["z_frag"] = z_frag

        n_stack = np.stack([z_v10, z_v9, z_cp, z_v11], axis=1)
        h_stack = np.stack([h_v10, h_v9, h_cp, h_v11], axis=1)
        n_cnt = np.maximum(h_stack.sum(axis=1), 1.0)
        g["neural_mean"] = (n_stack * h_stack).sum(axis=1) / n_cnt
        n_masked = np.where(h_stack > 0.5, n_stack, np.inf)
        n_min = np.min(n_masked, axis=1)
        g["neural_min"] = np.where(np.isfinite(n_min), n_min, 0.0)

        f_stack = np.stack([z_ice, z_gl], axis=1)
        fh_stack = np.stack([h_ice, h_gl], axis=1)
        f_cnt = np.maximum(fh_stack.sum(axis=1), 1.0)
        g["fwd_mean"] = (f_stack * fh_stack).sum(axis=1) / f_cnt
        g["n_models_avail"] = (h_v10 + h_v9 + h_cp + h_v11 + h_ice + h_gl) / 6.0

        g["cand_lib_ge825"] = (g["cand_lib_max"] >= 0.825).astype(np.float64)
        g["inv_e2"] = np.where(g["engine2_rank"] < 99.0, 1.0 / g["engine2_rank"], 0.0)
        g["inv_main"] = np.where(g["main_rank"] < 99.0, 1.0 / g["main_rank"], 0.0)
        g["inv_pc"] = np.where(g["pubchem_rank"] < 99.0, 1.0 / g["pubchem_rank"], 0.0)

        g["inv_r0531"] = np.where(g["r_0531"] <= 25, 1.0 / g["r_0531"], 0.0)
        g["in_0531"] = (g["r_0531"] <= 25).astype(np.float64)
        g["is_r1_0531"] = (g["r_0531"] == 1).astype(np.float64)
        g["inv_pre_ov"] = np.where(g["r_pre_ov"] <= 25, 1.0 / g["r_pre_ov"], 0.0)
        g["is_r1_pre_ov"] = (g["r_pre_ov"] == 1).astype(np.float64)
        g["inv_bvt"] = np.where(g["r_bvt"] <= 25, 1.0 / g["r_bvt"], 0.0)
        g["inv_pre_ext"] = np.where(g["r_pre_ext"] <= 25, 1.0 / g["r_pre_ext"], 0.0)
        g["inv_bagr"] = np.where(g["r_bagr"] <= 25, 1.0 / g["r_bagr"], 0.0)
        g["in_eng"] = (g["r_eng"] < 999).astype(np.float64)
        g["in_analog"] = (g["r_analog"] < 99).astype(np.float64)
        g["same_fm_as_r1"] = [1.0 if (r1_fm and str(f) == r1_fm) else 0.0 for f in g["formula"]]

        g["q_max_lib"] = float(g["cand_lib_max"].max())
        g["q_has_ice"] = float(h_ice.max() > 0.5)
        g["q_has_gl"] = float(h_gl.max() > 0.5)
        g["q_log_k"] = math.log1p(len(g))
        g["q_top_neural"] = float(g["neural_mean"].max())
        rows.append(g)

    out = pd.concat(rows, ignore_index=True)
    return out, out[CAND_FEATS].to_numpy(dtype=np.float64), out[QUERY_FEATS].to_numpy(dtype=np.float64)


def fit_listwise(
    queries: list[tuple[np.ndarray, np.ndarray, int]],
    l2_reg: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit linear listwise softmax with explicit no-correct-candidate logit s0 = w0 @ q + b0."""
    D = queries[0][0].shape[1]
    Q = queries[0][1].shape[0]

    # Standardize candidate features on training queries
    X_all = np.vstack([x for x, _, _ in queries])
    mu = X_all.mean(axis=0)
    sd = np.where(X_all.std(axis=0) > 1e-9, X_all.std(axis=0), 1.0)
    Q_all = np.vstack([q for _, q, _ in queries])
    q_mu = Q_all.mean(axis=0)
    q_sd = np.where(Q_all.std(axis=0) > 1e-9, Q_all.std(axis=0), 1.0)

    std_queries = [((x - mu) / sd, (q - q_mu) / q_sd, gt_idx) for x, q, gt_idx in queries]

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:D]
        b = theta[D]
        w0 = theta[D + 1 : D + 1 + Q]
        b0 = theta[D + 1 + Q]

        total_loss = 0.0
        gw = np.zeros(D, dtype=np.float64)
        gb = 0.0
        gw0 = np.zeros(Q, dtype=np.float64)
        gb0 = 0.0

        for x, q, gt_idx in std_queries:
            sc = x @ w + b
            s0 = float(q @ w0 + b0)
            m = max(s0, float(np.max(sc)))
            ec = np.exp(sc - m)
            e0 = math.exp(s0 - m)
            denom = e0 + float(ec.sum())
            pc = ec / denom
            p0 = e0 / denom

            if gt_idx >= 0:
                total_loss -= math.log(max(float(pc[gt_idx]), 1e-15))
                diff_c = pc.copy()
                diff_c[gt_idx] -= 1.0
                diff_0 = p0
            else:
                total_loss -= math.log(max(p0, 1e-15))
                diff_c = pc
                diff_0 = p0 - 1.0

            gw += x.T @ diff_c
            gb += float(diff_c.sum())
            gw0 += diff_0 * q
            gb0 += diff_0

        n_q = float(len(std_queries))
        total_loss = total_loss / n_q + 0.5 * (l2_reg / n_q) * (float(np.sum(w * w)) + float(np.sum(w0 * w0)))
        gw = gw / n_q + (l2_reg / n_q) * w
        gb = gb / n_q
        gw0 = gw0 / n_q + (l2_reg / n_q) * w0
        gb0 = gb0 / n_q
        return total_loss, np.concatenate([gw, [gb], gw0, [gb0]])

    theta0 = np.zeros(D + 1 + Q + 1, dtype=np.float64)
    res = minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    return res.x, (mu, sd), (q_mu, q_sd)


def predict_listwise(
    theta: np.ndarray,
    c_norm: tuple[np.ndarray, np.ndarray],
    q_norm: tuple[np.ndarray, np.ndarray],
    x: np.ndarray,
    q: np.ndarray,
) -> tuple[np.ndarray, float]:
    D = x.shape[1]
    Q = q.shape[0]
    w, b = theta[:D], theta[D]
    w0, b0 = theta[D + 1 : D + 1 + Q], theta[D + 1 + Q]
    mu, sd = c_norm
    q_mu, q_sd = q_norm
    xs = (x - mu) / sd
    qs = (q - q_mu) / q_sd
    sc = xs @ w + b
    s0 = float(qs @ w0 + b0)
    m = max(s0, float(np.max(sc)))
    ec = np.exp(sc - m)
    e0 = math.exp(s0 - m)
    denom = e0 + float(ec.sum())
    return ec / denom, e0 / denom


def expected_rr(candidates: list[str], probs: dict[str, float]) -> float:
    return sum(probs.get(c, 0.0) / r for r, c in enumerate(candidates[:25], start=1))


def generate_proposals_top25(baseline: list[str], probs: dict[str, float]) -> list[list[str]]:
    """Arm B: true pairwise swaps, move-to-front, and full probability-sorted top-25."""
    proposals = []
    n = len(baseline)
    # Pairwise swaps with rank 1
    for j in range(1, n):
        p = list(baseline)
        p[0], p[j] = p[j], p[0]
        proposals.append(p)
    # Move-to-front
    for j in range(1, n):
        p = list(baseline)
        c = p.pop(j)
        p.insert(0, c)
        proposals.append(p)
    # Full probability sort
    proposals.append(sorted(baseline, key=lambda c: probs.get(c, 0.0), reverse=True))
    return proposals


def generate_proposals_expanded(baseline: list[str], pool: list[str], probs: dict[str, float]) -> list[list[str]]:
    """Arm C/D: top-25 proposals + recovered candidate insertions + full union probability sort."""
    proposals = generate_proposals_top25(baseline, probs)
    base_set = set(baseline)
    extras = sorted([c for c in pool if c not in base_set], key=lambda c: probs.get(c, 0.0), reverse=True)[:10]
    for ex in extras:
        for pos in (0, 1, 2, 4, 9, 14):
            if pos < len(baseline):
                p = ([ex] + baseline)[:25] if pos == 0 else (baseline[:pos] + [ex] + baseline[pos:])[:25]
                proposals.append(p)
    # Full union sort
    proposals.append(sorted(pool, key=lambda c: probs.get(c, 0.0), reverse=True)[:25])
    return proposals


def murcko_scaffold_group(smi: str) -> str:
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return smi
        sc = MurckoScaffold.GetScaffoldForMol(m)
        s = Chem.MolToSmiles(sc, isomericSmiles=False)
        return s if s else Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return smi


def main() -> None:
    t0 = time.time()
    dfs, gts = [], {}
    for cohort in ("np_c1", "np_c2", "np_c3"):
        wdir = ROOT / "experiments/phase4_runs" / f"{cohort}_0531"
        df = pd.read_parquet(wdir / "v61_expanded_pool.parquet")
        dfs.append(df)
        gts[cohort] = pd.read_parquet(ROOT / f"data/phase4_np_lockbox/{cohort}/ground_truth.parquet")

    full_df = pd.concat(dfs, ignore_index=True)
    feat_df, X_all, Q_all = build_features(full_df)

    # Build query objects and Murcko-scaffold groups
    queries = []
    meta = []
    groups = []
    gt_smi_map = {}
    for cohort, gt in gts.items():
        for r in gt.itertuples(index=False):
            gt_smi_map[str(r.molecule_id)] = str(r.smiles)

    for (cohort, mid), grp in feat_df.groupby(["cohort", "molecule_id"], sort=False):
        idx = grp.index.to_numpy()
        xq = X_all[idx]
        qq = Q_all[idx[0]]
        gt_hits = np.flatnonzero(grp["is_gt"].to_numpy() == 1)
        gt_idx = int(gt_hits[0]) if len(gt_hits) else -1
        queries.append((xq, qq, gt_idx))
        meta.append((cohort, str(mid), grp.copy()))
        groups.append(murcko_scaffold_group(gt_smi_map.get(str(mid), grp["smiles"].iloc[0])))

    # 5-fold scaffold-grouped OOF predictions
    gkf = GroupKFold(n_splits=5)
    oof_probs: list[dict[str, float]] = [{} for _ in range(len(queries))]
    oof_p0: list[float] = [0.0] * len(queries)
    nll_list = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(len(queries)), groups=groups)):
        tr_q = [queries[i] for i in tr_idx]
        theta, c_norm, q_norm = fit_listwise(tr_q, l2_reg=8.0)
        for i in va_idx:
            xq, qq, gt_idx = queries[i]
            pc, p0 = predict_listwise(theta, c_norm, q_norm, xq, qq)
            smis = meta[i][2]["smiles"].tolist()
            oof_probs[i] = {s: float(p) for s, p in zip(smis, pc)}
            oof_p0[i] = float(p0)
            p_true = float(pc[gt_idx]) if gt_idx >= 0 else float(p0)
            nll_list.append(-math.log(max(p_true, 1e-15)))

    print(f"[Phase 3] 5-fold scaffold-grouped OOF NLL = {np.mean(nll_list):.4f} (n={len(queries)}, unique_scaffolds={len(set(groups))})")

    # Fit full model on all 117 for inspection & Phase 6 saving
    theta_full, c_norm_full, q_norm_full = fit_listwise(queries, l2_reg=8.0)

    # Evaluate 4 Arms: A (0.531), B (Listwise Top-25), C (Listwise Expanded), D (Expanded + Lib>=0.825 Protection + Margin)
    for margin in (0.00, 0.02, 0.05):
        arm_preds = {arm: {"np_c1": [], "np_c2": [], "np_c3": []} for arm in ("A", "B", "C", "D")}
        for i, (cohort, mid, grp) in enumerate(meta):
            probs = oof_probs[i]
            # Reconstruct exact 0.531 top-25 order
            b_df = grp[grp["r_0531"] <= 25].sort_values("r_0531")
            baseline = b_df["smiles"].tolist()
            pool = grp["smiles"].tolist()

            # Arm A: immutable 0.531
            arm_preds["A"][cohort].append({"molecule_id": mid, "smiles": ";".join(baseline)})

            # Arm B: Listwise top-25
            best_b = baseline
            best_sb = expected_rr(baseline, probs)
            for prop in generate_proposals_top25(baseline, probs):
                sc = expected_rr(prop, probs)
                if sc > best_sb + margin:
                    best_b, best_sb = prop, sc
            arm_preds["B"][cohort].append({"molecule_id": mid, "smiles": ";".join(best_b)})

            # Arm C: Listwise expanded
            best_c = baseline
            best_sc = expected_rr(baseline, probs)
            for prop in generate_proposals_expanded(baseline, pool, probs):
                sc = expected_rr(prop, probs)
                if sc > best_sc + margin:
                    best_c, best_sc = prop, sc
            arm_preds["C"][cohort].append({"molecule_id": mid, "smiles": ";".join(best_c)})

            # Arm D: Expanded + candidate-specific lib>=0.825 protection
            lib_cands = grp[grp["cand_lib_max"] >= 0.825].sort_values(["cand_lib_max", "r_pre_ov"], ascending=[False, True])
            if len(lib_cands) > 0:
                prot_s = str(lib_cands["smiles"].iloc[0])
                if prot_s in baseline:
                    best_d = [prot_s] + [s for s in baseline if s != prot_s]
                else:
                    best_d = ([prot_s] + baseline)[:25]
            else:
                best_d = best_c
            arm_preds["D"][cohort].append({"molecule_id": mid, "smiles": ";".join(best_d)})

        print(f"\n=== 4-Arm Controlled Ablation (margin={margin:.2f}) ===")
        for arm in ("A", "B", "C", "D"):
            mrrs, r1s, r5s, r25s = [], [], [], []
            per_mol_all = {}
            base_pm_all = {}
            for cohort in ("np_c1", "np_c2", "np_c3"):
                tmp_p = ROOT / f"experiments/phase4_runs/{cohort}_0531/_tmp_v61_{arm}.csv"
                pd.DataFrame(arm_preds[arm][cohort]).to_csv(tmp_p, index=False)
                res = score_submission(tmp_p, gts[cohort])
                tmp_p.unlink(missing_ok=True)
                mrrs.append(res["mrr25"]); r1s.append(res["r1"]); r5s.append(res["r5"]); r25s.append(res["r25"])
                for m, v in res["per_mol"].items():
                    per_mol_all[m] = v
                if arm == "A":
                    for m, v in res["per_mol"].items():
                        base_pm_all[m] = v
            if arm == "A":
                globals()["_ARM_A_PM"] = per_mol_all
            else:
                base_pm_all = globals()["_ARM_A_PM"]
            boot = paired_bootstrap(base_pm_all, per_mol_all)
            prom = sum(1 for m in base_pm_all if per_mol_all[m]["rank"] == 1 and base_pm_all[m]["rank"] != 1)
            demo = sum(1 for m in base_pm_all if base_pm_all[m]["rank"] == 1 and per_mol_all[m]["rank"] != 1)
            print(
                f"  Arm {arm}: c1={mrrs[0]:.6f} c2={mrrs[1]:.6f} c3={mrrs[2]:.6f} | "
                f"Mean={np.mean(mrrs):.6f} ({boot['delta_mrr']:+.6f}, CI={boot['ci95']}) | "
                f"R@1={np.mean(r1s):.4f} R@5={np.mean(r5s):.4f} R@25={np.mean(r25s):.4f} | prom={prom} demo={demo}"
            )

    # Save frozen full model JSON for Phase 6 evaluation
    model_out = {
        "cand_feats": CAND_FEATS,
        "query_feats": QUERY_FEATS,
        "theta": theta_full.tolist(),
        "c_mu": c_norm_full[0].tolist(),
        "c_sd": c_norm_full[1].tolist(),
        "q_mu": q_norm_full[0].tolist(),
        "q_sd": q_norm_full[1].tolist(),
        "l2_reg": 8.0,
        "oof_nll": float(np.mean(nll_list)),
    }
    out_p = ROOT / "experiments/phase4_runs/v61_listwise_model.json"
    out_p.write_text(json.dumps(model_out, indent=2))
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
