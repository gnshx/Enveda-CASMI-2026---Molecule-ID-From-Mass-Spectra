# ===== V60 EVIDENCE-GATED PROTECTION & EXPECTED-MRR RANK-1 SWAP =====
import hashlib as _v60_hash, json as _v60_json, math as _v60_m, os as _v60_os, time as _v60_t
import numpy as _v60_np, pandas as _v60_pd

_V60_MODEL_JSON = '{"feats":["inv_rank","log_rank","is_r1","lib_max","z_v10","z_v9","z_cp","z_v11","z_ice","z_gl","has_ice","has_gl","neural_mean","neural_min","fwd_mean","n_gt_r1","same_fm_r1","inv_e2","inv_main"],"coef":[0.21007001,-0.00298652,0.37628638,-0.01871154,0.44749214,0.20244812,0.24396437,-0.08378862,-0.11226251,0.07455634,-0.12552108,-0.0717434,0.24758999,0.16037677,0.02990964,0.39678406,0.29687249,0.30105028,0.37547738],"intercept":-5.24338335,"mean":[0.15715063,2.30005881,0.04298643,0.36986569,-0.0,-0.0,-0.0,0.0,-0.0,-0.0,0.8800905,0.82861991,-0.0,-0.58515476,-0.0,0.27276584,0.82409502,0.1118551,0.12008328],"scale":[0.20803453,0.82875001,0.20282651,0.26772129,0.99858497,0.99858497,0.99971715,0.99971715,0.92048089,0.89493295,0.32485568,0.37684076,0.81702719,0.89585846,0.86593733,0.32805402,0.3807393,0.21451832,0.21513766],"lib_guard":0.825,"margin":0.15}'
_V60_MODEL_SHA256 = '93dc9324ddc883dc5578d0520afe14339c1ed9bb26724c849df3c27fe30c9d95'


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
