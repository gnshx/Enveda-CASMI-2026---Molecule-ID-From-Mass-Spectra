#!/usr/bin/env python3
"""Phase C (V53): Full 3-class causal ablation & nested-CV Adaptive VT0 Gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datasets/kaggle_cache/glacier_0514"))
sys.path.insert(0, str(ROOT / "experiments/phase3_runs/p0514_dev400/vt_channel"))
sys.path.insert(0, str(ROOT / "scripts"))

import gl_fuse
import vt_core
from eval_phase3_cohorts import canon_info, paired_bootstrap, score_submission

COHORT_CFGS = {
    "class1": (
        ROOT / "experiments/phase3_runs/p0514_class1",
        ROOT / "data/phase3_cohort/class1_dev/ground_truth.parquet",
    ),
    "class2": (
        ROOT / "experiments/phase3_runs/p0514_dev400",
        ROOT / "data/phase2_cohort/dev_400/ground_truth.parquet",
    ),
    "class3": (
        ROOT / "experiments/phase3_runs/p0514_class3",
        ROOT / "data/phase3_cohort/class3_dev/ground_truth.parquet",
    ),
}

MIXTURES = {
    "25_40_35": {"class1": 0.25, "class2": 0.40, "class3": 0.35},
    "20_50_30": {"class1": 0.20, "class2": 0.50, "class3": 0.30},
    "30_45_25": {"class1": 0.30, "class2": 0.45, "class3": 0.25},
}

RULE_38 = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "fill": [3, 8]}
RULE_814 = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "fill": [8, 14]}
RULE_SCORE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1}


def read_sub(p: Path):
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    return list(df.molecule_id), {
        str(m): [t.strip() for t in s.split(";") if t.strip()][:25]
        for m, s in zip(df.molecule_id, df.smiles)
    }


def load_cohort_data(w: Path, gt_p: Path):
    gt = pd.read_parquet(gt_p)
    mids, c26 = read_sub(w / "stage_submissions/after_cell_26.csv")
    _, c29 = read_sub(w / "stage_submissions/after_cell_29.csv")
    vt_path = w / "vt_lists.json"
    if not vt_path.is_file():
        vt_path = w / "vt_channel" / "vt_out.json"
    vt_R = json.load(open(vt_path)) if vt_path.is_file() else {}
    ice = json.load(open(w / "ice_work/ice_out.json"))
    gl = json.load(open(w / "gl_work/gl_out.json"))
    ev = pd.read_parquet(w / "frozen_candidate_evidence.parquet")
    lm = ev.groupby("molecule_id")["library_max"].max().to_dict()
    te = pd.read_parquet(w / "work/test.parquet", columns=["molecule_id", "ionization_mode"]) if (w / "work/test.parquet").is_file() else pd.read_parquet(w / "effective_query_spectra.parquet", columns=["molecule_id", "ionization_mode"])
    po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith("pos")).groupby("molecule_id").p.all().to_dict()
    pre_ext = dict(pd.read_csv(w / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False).values) if (w / "submission_pre_apex_extlib.csv").is_file() else {}
    pre_unq = dict(pd.read_csv(w / "submission_pre_uniq.csv", dtype=str, keep_default_na=False).values) if (w / "submission_pre_uniq.csv").is_file() else {}
    strat_notrestpos = {
        str(m) for m in mids
        if lm.get(m, 0.0) >= 0.825
        or pre_ext.get(m, ";".join(c26[m])).split(";")[0] != pre_unq.get(m, ";".join(c26[m])).split(";")[0]
        or not bool(po.get(m, False))
    }
    return {
        "workdir": w, "gt": gt, "mids": mids, "c26": c26, "c29": c29,
        "vt_R": vt_R, "ice": ice, "gl": gl, "lm": lm, "strat": strat_notrestpos,
    }


def apply_icegl(mids, sub_dict, ice, gl):
    out = {}
    for mid in mids:
        smis = sub_dict[mid][:25]
        if len(smis) < 2:
            out[mid] = smis
            continue
        keys = [canon_info(s)[0] or s for s in smis]
        fms = [canon_info(s)[1] or s for s in smis]
        scores = [1.0 / (i + 1) for i in range(len(smis))]
        order = gl_fuse.rerank_multi(
            smis, keys, scores, fms, [ice.get(mid, {}), gl.get(mid, {})], [0.5, 0.5], top_n=25, min_covered=2
        )
        out[mid] = [smis[i] for i in order]
    return out


def eval_variant(data: dict, sub_dict: dict, tag: str) -> dict:
    p = data["workdir"] / f"_v53_{tag}.csv"
    mids = data["mids"]
    pd.DataFrame({"molecule_id": mids, "smiles": [";".join(sub_dict[m][:25]) for m in mids]}).to_csv(p, index=False)
    return score_submission(p, data["gt"])


def extract_gate_features(data: dict) -> pd.DataFrame:
    rows = []
    for r in data["gt"].itertuples():
        mid = str(r.molecule_id)
        d = data["vt_R"].get(mid)
        lm_v = float(data["lm"].get(mid, 0.0) or 0.0)
        if d is None or not d.get("scores"):
            rows.append({
                "molecule_id": mid, "cluster": str(r.analogue_cluster),
                "lib_max": lm_v, "vt_has": 0.0, "vt_top1": 0.0, "vt_margin12": 0.0,
                "vt_n": 0.0, "vt_has_nb": 0.0, "c26_len": float(len(data["c26"].get(mid, []))),
            })
        else:
            sc = sorted([float(x) for x in d["scores"]], reverse=True)
            nb = [float(x) for x in (d.get("nb") or [])]
            rows.append({
                "molecule_id": mid, "cluster": str(r.analogue_cluster),
                "lib_max": lm_v, "vt_has": 1.0, "vt_top1": sc[0],
                "vt_margin12": (sc[0] - sc[1]) if len(sc) >= 2 else sc[0],
                "vt_n": float(len(sc)), "vt_has_nb": 1.0 if any(v > 0 for v in nb) else 0.0,
                "c26_len": float(len(data["c26"].get(mid, []))),
            })
    return pd.DataFrame(rows)


def main() -> None:
    cohorts = {k: load_cohort_data(w, gt_p) for k, (w, gt_p) in COHORT_CFGS.items()}

    arms_cfg = {
        "V53-0_noVT0": None,
        "V53-A_3_8_ctrl": RULE_38,
        "V53-B_8_14": RULE_814,
        "V53-S_score_only": RULE_SCORE,
    }

    results = {}
    arm_preds = {}
    for arm_name, rule in arms_cfg.items():
        results[arm_name] = {}
        arm_preds[arm_name] = {}
        for cname, data in cohorts.items():
            mids = data["mids"]
            if rule is None:
                vt_sub = data["c26"]
            else:
                vt_sub = {
                    m: (vt_core.merge(data["c26"][m], data["vt_R"][m], rule)
                        if (m in data["strat"] and data["vt_R"].get(m) is not None)
                        else data["c26"][m])
                    for m in mids
                }
            final_sub = apply_icegl(mids, vt_sub, data["ice"], data["gl"])
            arm_preds[arm_name][cname] = final_sub
            results[arm_name][cname] = eval_variant(data, final_sub, arm_name)

    # Compare against saved after_cell_29.csv (true 0.514 control)
    ctrl_scores = {cname: eval_variant(data, data["c29"], "ctrl0514") for cname, data in cohorts.items()}

    # Build V53-C Nested-CV Adaptive Gate (selects best per-molecule rule among {noVT0, 8_14, score_only, 3_8})
    all_rows = []
    arm_names = ["V53-0_noVT0", "V53-B_8_14", "V53-S_score_only", "V53-A_3_8_ctrl"]
    for cname, data in cohorts.items():
        feats = extract_gate_features(data)
        feats["cohort"] = cname
        for aname in arm_names:
            pm = results[aname][cname]["per_mol"]
            feats[f"rr_{aname}"] = [pm[m]["rr"] for m in feats["molecule_id"]]
        all_rows.append(feats)
    df_all = pd.concat(all_rows, ignore_index=True)

    fcols = ["lib_max", "vt_has", "vt_top1", "vt_margin12", "vt_n", "vt_has_nb", "c26_len"]
    X = df_all[fcols].to_numpy(dtype=np.float64)
    clusters = df_all["cluster"].to_numpy()
    rr_mat = df_all[[f"rr_{a}" for a in arm_names]].to_numpy(dtype=np.float64)

    # Oracle class when arms disagree
    diff = rr_mat.max(axis=1) - rr_mat.min(axis=1)
    best_arm = rr_mat.argmax(axis=1)
    oof_arm = np.full(len(df_all), 3, dtype=int)  # default 3_8

    for fold, (tr, va) in enumerate(GroupKFold(5).split(X, best_arm, clusters)):
        # Expected-MRR-weighted utility per arm via binary or multinomial LR on distinguishing samples
        tr_diff = tr[diff[tr] > 1e-6]
        if len(np.unique(best_arm[tr_diff])) < 2:
            continue
        sc = StandardScaler()
        clf = LogisticRegression(C=0.25, max_iter=500, class_weight="balanced")
        clf.fit(sc.fit_transform(X[tr_diff]), best_arm[tr_diff], sample_weight=diff[tr_diff])
        probs = clf.predict_proba(sc.transform(X[va]))
        # Choose arm maximizing predicted utility weighted across fold classes
        oof_arm[va] = clf.classes_[probs.argmax(axis=1)]

    # Assemble V53-C OOF submissions & score
    results["V53-C_adaptive_CV"] = {}
    for cname, data in cohorts.items():
        sub_c = {}
        df_c = df_all[df_all["cohort"] == cname]
        for idx, m in enumerate(df_c["molecule_id"]):
            chosen = arm_names[int(oof_arm[df_c.index[idx]])]
            sub_c[m] = arm_preds[chosen][cname][m]
        results["V53-C_adaptive_CV"][cname] = eval_variant(data, sub_c, "V53-C_adaptive_CV")

    print("\n=== V53 CAUSAL 3-CLASS ABLATION SUMMARY ===")
    for name in ["ctrl0514"] + arm_names + ["V53-C_adaptive_CV"]:
        sc_dict = ctrl_scores if name == "ctrl0514" else results[name]
        parts = [f"{c}:{sc_dict[c]['mrr25']:.5f}(R1={sc_dict[c]['r1']:.3f})" for c in ("class1", "class2", "class3")]
        mix_s = " | ".join(f"{mk}:{sum(mw[c]*sc_dict[c]['mrr25'] for c in mw):.5f}" for mk, mw in MIXTURES.items())
        print(f"{name:20s} | {'  '.join(parts)} || {mix_s}")

    out_json = ROOT / "experiments/phase3_runs/v53_ablation_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Strip per_mol before json dump for readability
    compact = {k: {c: {kk: vv for kk, vv in d.items() if kk != "per_mol"} for c, d in cd.items()} for k, cd in results.items()}
    compact["ctrl0514"] = {c: {kk: vv for kk, vv in d.items() if kk != "per_mol"} for c, d in ctrl_scores.items()}
    out_json.write_text(json.dumps(compact, indent=2))
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
