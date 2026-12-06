#!/usr/bin/env python3
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datasets/kaggle_cache/glacier_0514"))
sys.path.insert(0, str(ROOT / "experiments/phase3_runs/p0514_dev400/vt_channel"))
sys.path.insert(0, str(ROOT / "scripts"))

import gl_fuse
import vt_core
from eval_phase3_cohorts import score_submission, canon_info

w = ROOT / "experiments/phase3_runs/p0514_dev400"
gt = pd.read_parquet(ROOT / "data/phase2_cohort/dev_400/ground_truth.parquet")
vt_R = json.load(open(w / "vt_lists.json"))
ice = json.load(open(w / "ice_work/ice_out.json"))
gl = json.load(open(w / "gl_work/gl_out.json"))


def read_sub(p):
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    return list(df.molecule_id), {
        str(m): [t.strip() for t in s.split(";") if t.strip()][:25]
        for m, s in zip(df.molecule_id, df.smiles)
    }


mids, c21 = read_sub(w / "stage_submissions/after_cell_21.csv")
_, c26 = read_sub(w / "stage_submissions/after_cell_26.csv")
_, c27 = read_sub(w / "stage_submissions/after_cell_27.csv")
_, c29 = read_sub(w / "stage_submissions/after_cell_29.csv")


def apply_icegl(sub_dict):
    out = {}
    for mid in mids:
        smis = sub_dict[mid][:25]
        keys = [canon_info(s)[0] or s for s in smis]
        fms = [canon_info(s)[1] or s for s in smis]
        scores = [1.0 / (i + 1) for i in range(len(smis))]
        order = gl_fuse.rerank_multi(
            smis, keys, scores, fms, [ice.get(mid, {}), gl.get(mid, {})], [0.5, 0.5], top_n=25, min_covered=2
        )
        out[mid] = [smis[i] for i in order]
    return out


def write_and_score(name, sub_dict):
    tmp = Path("/tmp/v53_test.csv")
    pd.DataFrame({"molecule_id": mids, "smiles": [";".join(sub_dict[m][:25]) for m in mids]}).to_csv(tmp, index=False)
    r = score_submission(tmp, gt)
    print(f"{name:40s} MRR={r['mrr25']:.5f} R@1={r['r1']:.4f} R@5={r['r5']:.4f} R@25={r['r25']:.4f} sf_err={r['same_fm_miss_of_top25_hits']}")


def apply_vt(sub_dict, rule):
    out = {}
    for m in mids:
        d = vt_R.get(m)
        out[m] = vt_core.merge(sub_dict[m], d, rule) if d is not None else sub_dict[m]
    return out


def stage_fuse(l_a, l_b):
    out = {}
    for m in mids:
        scores, rep = {}, {}
        for lst, wgt in ((l_a[m][:25], 0.5), (l_b[m][:25], 0.5)):
            for r, smi in enumerate(lst, 1):
                k = canon_info(smi)[0]
                if not k:
                    continue
                rep.setdefault(k, smi)
                scores[k] = scores.get(k, 0.0) + wgt / (6.0 + r)
        ranked = [rep[k] for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])]
        if l_b[m]:
            k1 = canon_info(l_b[m][0])[0]
            if k1:
                ranked = [l_b[m][0]] + [s for s in ranked if canon_info(s)[0] != k1]
        out[m] = ranked[:25]
    return out


r_38 = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "fill": [3, 8]}
r_814 = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "fill": [8, 14]}
r_score = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1}

c21_26 = stage_fuse(c21, c26)
write_and_score("c26 (before VT0)", c26)
write_and_score("c26 + ICEGL2 (no VT0)", apply_icegl(c26))
write_and_score("c26 + VT0[3,8] (c27)", c27)
write_and_score("c26 + VT0[3,8] + ICEGL2 (0.514)", c29)
write_and_score("c26 + VT0[8,14] + ICEGL2", apply_icegl(apply_vt(c26, r_814)))
write_and_score("c26 + VT0[score_only] + ICEGL2", apply_icegl(apply_vt(c26, r_score)))
write_and_score("V52_fuse(c21+c26) + VT0[3,8] + ICEGL2", apply_icegl(apply_vt(c21_26, r_38)))
write_and_score("V52_fuse(c21+c26) + VT0[8,14] + ICEGL2", apply_icegl(apply_vt(c21_26, r_814)))
write_and_score("V52_fuse(c21+c26) + score_only + ICEGL2", apply_icegl(apply_vt(c21_26, r_score)))
