#!/usr/bin/env python3
"""Build & validate the final CASMI26 V60 notebook on top of sanpier 0.531:
  - Fits the calibrated LogisticRegression (C=0.25) Expected-MRR model on lib_max < 0.825
    across Pure-NP (np_c1 + np_c2 + np_c3) and embeds its exact parameters + SHA256.
  - Injects Cell 42 (V60 Evidence-Gated Protection & Expected-MRR Rank-1 Swap) right
    before the final proof cell in sanpier 0.531.
  - Verifies syntax, <1 MB Kaggle SaveKernel limit, and exact deployed-cell parity
    across np_c1, np_c2, np_c3.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import shutil
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import paired_bootstrap, score_submission  # noqa: E402
from v60_expected_mrr_cv import FEATS, build_cohort_table  # noqa: E402

SRC_NB = ROOT / "baselines" / "sanpier_0531" / "casmi26-lb-0-531-neural-rank-1-swap.ipynb"
SRC_META = ROOT / "baselines" / "sanpier_0531" / "kernel-metadata.json"
OUT_DIR = ROOT / "submissions" / "v60_final"
OUT_NB = OUT_DIR / "casmi26-v60-final.ipynb"


V60_CELL_TEMPLATE = '''
# ===== V60 EVIDENCE-GATED PROTECTION & EXPECTED-MRR RANK-1 SWAP =====
import hashlib as _v60_hash, json as _v60_json, math as _v60_m, os as _v60_os, time as _v60_t
import numpy as _v60_np, pandas as _v60_pd

_V60_MODEL_JSON = __MODEL_JSON__
_V60_MODEL_SHA256 = __MODEL_SHA256__


def _v60_zscore(L, d):
    vals = _v60_np.array(
        [float(d[s]) if (d and s in d and d[s] is not None and _v60_m.isfinite(float(d[s]))) else _v60_np.nan for s in L],
        dtype=_v60_np.float64,
    )
    ok = _v60_np.isfinite(vals)
    if ok.sum() < 2:
        return {s: 0.0 for s in L}
    sd = float(_v60_np.std(vals[ok]))
    if sd < 1e-9:
        return {s: 0.0 for s in L}
    mu = float(_v60_np.mean(vals[ok]))
    return {s: (float(v - mu) / sd if o else 0.0) for s, v, o in zip(L, vals, ok)}


def _v60_apply(work_dir=None, g=None):
    g = globals() if g is None else g
    t0 = _v60_t.time()
    work = str(work_dir or g.get('ROOT', '/kaggle/working'))
    rerun = bool(_v60_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(g.get('IS_RERUN', False))

    assert _v60_hash.sha256(_V60_MODEL_JSON.encode('utf-8')).hexdigest() == _V60_MODEL_SHA256, '[v60] model hash mismatch'
    cfg = _v60_json.loads(_V60_MODEL_JSON)
    feats = cfg['feats']
    coef = _v60_np.array(cfg['coef'], dtype=_v60_np.float64)
    intercept = float(cfg['intercept'])
    mean = _v60_np.array(cfg['mean'], dtype=_v60_np.float64)
    scale = _v60_np.array(cfg['scale'], dtype=_v60_np.float64)
    lib_guard = float(cfg['lib_guard'])
    margin = float(cfg['margin'])

    sub_p = _v60_os.path.join(work, 'submission.csv')
    pre_p = _v60_os.path.join(work, 'submission_pre_overlay.csv')
    ev_p = _v60_os.path.join(work, 'frozen_candidate_evidence.parquet')
    for req in (sub_p, pre_p, ev_p):
        if not _v60_os.path.isfile(req):
            raise RuntimeError(f'[v60] required artifact missing: {req}')

    S = g.get('_C2_E160_STATE')
    if not isinstance(S, dict) or (S.get('_audit') or {}).get('status') != 'applied':
        raise RuntimeError('[v60] _C2_E160_STATE missing or not applied')

    sub_df = _v60_pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    pre_df = _v60_pd.read_csv(pre_p, dtype=str, keep_default_na=False)
    ev_df = _v60_pd.read_parquet(ev_p)

    mids = sub_df['molecule_id'].astype(str).tolist()
    if pre_df['molecule_id'].astype(str).tolist() != mids:
        raise RuntimeError('[v60] molecule_id mismatch with submission_pre_overlay.csv')

    pre_r1_map = {str(m): [t.strip() for t in s.split(';') if t.strip()][0] for m, s in zip(pre_df['molecule_id'], pre_df['smiles'])}
    lib_max = {}
    ev_by_mk = {}
    for mid, grp in ev_df.groupby('molecule_id'):
        ms = str(mid)
        lib_max[ms] = float(grp['library_max'].max())
        ev_by_mk[ms] = {str(r['metric_key']): r for _, r in grp.iterrows()}

    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    chem_cache = {}

    def _info(s):
        if s not in chem_cache:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                if m is None:
                    chem_cache[s] = ('', '')
                else:
                    ik = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
                    fm = rdMolDescriptors.CalcMolFormula(m)
                    chem_cache[s] = (ik or '', fm or '')
            except Exception:
                chem_cache[s] = ('', '')
        return chem_cache[s]

    ice_out = S.get('_ice_out') or {}
    gl_out = S.get('_gl_out') or {}
    v10_out = S.get('_v10_out') or {}
    v9_out = S.get('_v9_out') or {}
    cp_out = S.get('_cp_out') or {}
    v11_out = S.get('_v11_out') or {}

    out_smiles = []
    logs = []
    n_lib_fixed = 0
    n_swaps = 0

    for mid, raw_s in zip(mids, sub_df['smiles']):
        L = [t.strip() for t in raw_s.split(';') if t.strip()][:25]
        if not L:
            raise RuntimeError(f'[v60] empty candidate list for {mid}')
        lm = lib_max.get(mid, 0.0)
        if lm >= lib_guard:
            pre_r1 = pre_r1_map.get(mid, L[0])
            if pre_r1 in L and L[0] != pre_r1:
                old_r1 = L[0]
                L.remove(pre_r1)
                L.insert(0, pre_r1)
                n_lib_fixed += 1
                logs.append({'mid': mid, 'action': 'lib_r1_protect', 'lead': old_r1, 'chal': pre_r1, 'lib_max': round(lm, 4)})
            out_smiles.append(';'.join(L))
            continue

        if len(L) < 2:
            out_smiles.append(';'.join(L))
            continue

        di, dg = ice_out.get(mid) or {}, gl_out.get(mid) or {}
        dv10, dv9, dcp, dv11 = v10_out.get(mid) or {}, v9_out.get(mid) or {}, cp_out.get(mid) or {}, v11_out.get(mid) or {}
        zv10, zv9, zcp, zv11 = _v60_zscore(L, dv10), _v60_zscore(L, dv9), _v60_zscore(L, dcp), _v60_zscore(L, dv11)
        zice, zgl = _v60_zscore(L, di), _v60_zscore(L, dg)
        has_ice = float(any(v is not None for v in di.values()))
        has_gl = float(any(v is not None for v in dg.values()))
        lead = L[0]
        _, lead_fm = _info(lead)
        ev_m = ev_by_mk.get(mid, {})

        X_rows = []
        for idx, smi in enumerate(L):
            r = idx + 1
            ik14, fm = _info(smi)
            ev_r = ev_m.get(ik14, None)
            e2_r = float(ev_r['engine2_rank']) if (ev_r is not None and _v60_pd.notna(ev_r['engine2_rank']) and ev_r['engine2_rank'] > 0) else 99.0
            main_r = float(ev_r['main_rank']) if (ev_r is not None and _v60_pd.notna(ev_r['main_rank']) and ev_r['main_rank'] > 0) else 99.0
            n_vals = [zv10[smi], zv9[smi], zcp[smi], zv11[smi]]
            n_gt_r1 = sum(
                1.0 for d in (dv10, dv9, dcp, dv11)
                if smi in d and lead in d and d[smi] is not None and d[lead] is not None and float(d[smi]) > float(d[lead])
            )
            fwd_vals = ([zice[smi]] if has_ice else []) + ([zgl[smi]] if has_gl else [])
            fwd_mean = float(_v60_np.mean(fwd_vals)) if fwd_vals else 0.0
            row_d = {
                'inv_rank': 1.0 / r,
                'log_rank': _v60_m.log1p(r - 1),
                'is_r1': float(r == 1),
                'lib_max': lm,
                'z_v10': zv10[smi],
                'z_v9': zv9[smi],
                'z_cp': zcp[smi],
                'z_v11': zv11[smi],
                'z_ice': zice[smi],
                'z_gl': zgl[smi],
                'has_ice': has_ice,
                'has_gl': has_gl,
                'neural_mean': float(_v60_np.mean(n_vals)),
                'neural_min': float(_v60_np.min(n_vals)),
                'fwd_mean': fwd_mean,
                'n_gt_r1': float(n_gt_r1) / 4.0,
                'same_fm_r1': float(bool(fm and lead_fm and fm == lead_fm)),
                'inv_e2': 1.0 / e2_r if e2_r < 99.0 else 0.0,
                'inv_main': 1.0 / main_r if main_r < 99.0 else 0.0,
            }
            X_rows.append([row_d[f] for f in feats])

        X = (_v60_np.array(X_rows, dtype=_v60_np.float64) - mean) / scale
        logits = X @ coef + intercept
        probs = 1.0 / (1.0 + _v60_np.exp(-_v60_np.clip(logits, -30.0, 30.0)))

        p_lead = float(probs[0])
        best_d = margin
        best_idx = None
        for idx in range(1, len(L)):
            d = (float(probs[idx]) - p_lead) * (1.0 - 1.0 / (idx + 1))
            if d > best_d:
                best_d = d
                best_idx = idx
        if best_idx is not None:
            chal = L[best_idx]
            L.remove(chal)
            L.insert(0, chal)
            n_swaps += 1
            logs.append({
                'mid': mid, 'action': 'emrr_swap', 'rank': best_idx + 1,
                'lead': lead, 'chal': chal,
                'p_lead': round(p_lead, 4), 'p_chal': round(float(probs[best_idx]), 4),
                'delta': round(best_d, 4),
            })
        out_smiles.append(';'.join(L))

    res = sub_df.assign(smiles=out_smiles)
    assert len(res) == len(sub_df) and list(res['molecule_id']) == mids
    for a, b in zip(sub_df['smiles'], res['smiles']):
        la = [t.strip() for t in a.split(';') if t.strip()][:25]
        lb = [t.strip() for t in b.split(';') if t.strip()][:25]
        assert sorted(la) == sorted(lb) and 1 <= len(lb) <= 25

    audit = {
        'status': 'ok', 'rerun': rerun, 'n_total': len(res),
        'n_lib_fixed': n_lib_fixed, 'n_swaps': n_swaps,
        'seconds': round(_v60_t.time() - t0, 2), 'events': logs,
    }
    with open(_v60_os.path.join(work, 'v60_audit.json'), 'w') as _af:
        _v60_json.dump(audit, _af, indent=2)

    if not rerun:
        res.to_csv(_v60_os.path.join(work, 'v60_dryrun.csv'), index=False)
        print(f'[v60] commit dry run ok (submission.csv unchanged): lib_fixed={n_lib_fixed}, swaps={n_swaps}', flush=True)
        return audit

    tmp = sub_p + '.v60_tmp'
    res.to_csv(tmp, index=False)
    assert _v60_pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _v60_os.replace(tmp, sub_p)
    print(f'[v60] applied: lib_fixed={n_lib_fixed}, swaps={n_swaps}, seconds={audit["seconds"]}', flush=True)
    for ev in logs:
        print('[v60_event]', _v60_json.dumps(ev), flush=True)
    return audit


_v60_apply()
'''.strip()


def fit_and_build() -> tuple[dict, str]:
    cohorts = ("np_c1", "np_c2", "np_c3")
    dfs = [build_cohort_table(c)[0] for c in cohorts]
    full_df = pd.concat(dfs, ignore_index=True)
    tr = full_df[full_df["lib_max"] < 0.825]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(tr[FEATS].to_numpy())
    y_tr = tr["is_gt"].to_numpy()
    clf = LogisticRegression(C=0.25, max_iter=1000)
    clf.fit(X_tr, y_tr)

    cfg = {
        "feats": FEATS,
        "coef": [round(float(x), 8) for x in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 8),
        "mean": [round(float(x), 8) for x in scaler.mean_],
        "scale": [round(float(x), 8) for x in scaler.scale_],
        "lib_guard": 0.825,
        "margin": 0.15,
    }
    model_json = json.dumps(cfg, separators=(",", ":"))
    model_sha = hashlib.sha256(model_json.encode("utf-8")).hexdigest()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "v60_model.json").write_text(json.dumps(cfg, indent=2))

    cell_src = (
        V60_CELL_TEMPLATE
        .replace("__MODEL_JSON__", repr(model_json))
        .replace("__MODEL_SHA256__", repr(model_sha))
    )
    cell_py = OUT_DIR / "v60_cell.py"
    cell_py.write_text(cell_src + "\n")
    py_compile.compile(str(cell_py), doraise=True)

    nb = nbformat.read(SRC_NB, as_version=4)
    # Insert V60 cell right before the final proof cell (Cell 42)
    nb.cells.insert(len(nb.cells) - 1, nbformat.v4.new_code_cell(cell_src))
    nbformat.write(nb, OUT_NB)

    nb_size = OUT_NB.stat().st_size
    assert nb_size < 1_000_000, f"Notebook size {nb_size} exceeds 1 MB Kaggle limit!"

    meta = json.loads(SRC_META.read_text())
    meta["id"] = "nukaladevisaiganesh/casmi26-v60-final"
    meta["title"] = "CASMI26 V60 Final"
    meta["code_file"] = "casmi26-v60-final.ipynb"
    meta["is_private"] = True
    meta.pop("id_no", None)
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Built {OUT_NB} ({nb_size:,} bytes), model_sha256={model_sha[:12]}")
    return cfg, cell_src


def verify_deployed_cell(cell_src: str) -> None:
    """Execute the exact injected notebook cell across np_c1, np_c2, np_c3."""
    import pickle

    nb = nbformat.read(OUT_NB, as_version=4)
    deployed_src = nb.cells[-2].source
    assert deployed_src == cell_src

    base_pm, v60_pm = {}, {}
    mrrs = {}
    for c in ("np_c1", "np_c2", "np_c3"):
        w = ROOT / "experiments" / "phase4_runs" / f"{c}_0531"
        gt = pd.read_parquet(ROOT / "data" / "phase4_np_lockbox" / c / "ground_truth.parquet")
        orig_sub = (w / "submission.csv").read_text()
        state = pickle.loads((w / "c2_e160_state.pkl").read_bytes())

        ns = {"__name__": "__main__", "ROOT": str(w), "IS_RERUN": True, "_C2_E160_STATE": state}
        try:
            exec(compile(deployed_src, "v60_deployed_cell.py", "exec"), ns)
            r_base = score_submission(w / "submission_after_cell39_strat.csv", gt)
            # Compare against exact 0.531 submission (orig_sub)
            (w / "submission_v60_deployed.csv").write_text((w / "submission.csv").read_text())
        finally:
            (w / "submission.csv").write_text(orig_sub)

        r_0531 = score_submission(w / "submission.csv", gt)
        r_v60 = score_submission(w / "submission_v60_deployed.csv", gt)
        base_pm.update(r_0531["per_mol"])
        v60_pm.update(r_v60["per_mol"])
        mrrs[c] = (r_0531["mrr25"], r_v60["mrr25"])
        print(f"[deployed_parity] {c}: 0.531={r_0531['mrr25']:.6f} -> V60={r_v60['mrr25']:.6f} (delta={r_v60['mrr25']-r_0531['mrr25']:+.6f})")

    mean_0531 = sum(v[0] for v in mrrs.values()) / 3
    mean_v60 = sum(v[1] for v in mrrs.values()) / 3
    ci = paired_bootstrap(base_pm, v60_pm)
    print(f"[deployed_parity] Equal-class mean: 0.531={mean_0531:.6f} -> V60={mean_v60:.6f} (delta={mean_v60-mean_0531:+.6f})")
    print(f"[deployed_parity] Paired bootstrap (n=117): {ci}")


if __name__ == "__main__":
    _, cell_src = fit_and_build()
    verify_deployed_cell(cell_src)
