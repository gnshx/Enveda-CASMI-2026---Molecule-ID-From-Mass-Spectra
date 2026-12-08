# ==============================================================================
# Cell 35: e143_specfc_5p_v10_h1n1 — Virtual-Aware Spectral-FC (V10+V9+CP)
#          + 5-Paradigm H1N1 Forward MS/MS Isomer Fusion (Strict sum_lam=1.00)
# ==============================================================================
import glob as _ig_glob, importlib.util as _ig_ilu, json as _ig_json, math as _ig_math
import os as _ig_os, re as _ig_re, shutil as _ig_shutil, sys as _ig_sys, time as _ig_time
from collections import Counter as _ig_Counter, defaultdict as _ig_dd
from functools import lru_cache as _ig_lru
from pathlib import Path as _ig_Path
from tempfile import TemporaryDirectory as _ig_TD
import numpy as _ig_np, pandas as _ig_pd, torch as _ig_torch
from rdkit import Chem as _ig_Chem, RDLogger as _ig_RDLogger
from rdkit.Chem import rdMolDescriptors as _ig_rdmd
_ig_RDLogger.DisableLog("rdApp.*")

_TAG = 'e160_0524_strat_k1_6p_h1n1'
_W_SPEC_FC = 0.35
_FC_SCALE = 1.35
_LIB_GUARD = 0.825
_FORCE_LOCK_R1 = False
_FW_PROTON, _FW_NH4, _FW_H2O, _FW_CUT = 1.007276, 18.033823, 18.010565, 1.5
_FC_MASSES = dict(C=12., H=1.00782503223, N=14.00307400443, O=15.99491461957,
                  S=31.9720711744, P=30.97376199842, F=18.99840316273,
                  Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535)


def _fc_formula_mass(formula):
    parts = _ig_re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or "".join(a + b for a, b in parts) != formula or any(a not in _FC_MASSES for a, b in parts):
        return None
    return sum(_FC_MASSES[a] * int(b or 1) for a, b in parts)


def _fc_evidence_order(rows, neutral, z_spec, lock_r1=False, is_virt=None, w_spec=_W_SPEC_FC, scale=_FC_SCALE):
    formulas = _ig_Counter()
    for i, row in enumerate(rows[:10]):
        if row[0]:
            formulas[row[0]] += 1.0 / _ig_math.sqrt(1 + i)
    tot_f = sum(formulas.values())
    raw_docs = []
    for _, lsid, lpmid, lotus, npflags, src in rows:
        citation = min(1.0, lpmid / 3.0)
        origin = min(1.0, _ig_math.log1p(lotus) / 2.0)
        breadth = min(1.0, int(src).bit_count() / 4.0)
        raw_docs.append(0.46 * citation + 0.31 * origin + 0.13 * min(1.0, lsid / 5.0) + 0.10 * breadth)
    if is_virt is not None and any(is_virt):
        real_top5 = [raw_docs[i] for i in range(min(5, len(rows))) if not is_virt[i]]
        virt_docs = 0.50 * float(_ig_np.median(real_top5)) if real_top5 else 0.0
    else:
        virt_docs = 0.0
    scores = []
    for i, (formula, lsid, lpmid, lotus, npflags, src) in enumerate(rows):
        mass = _fc_formula_mass(formula)
        ppm = abs(mass - neutral) / neutral * 1e6 if neutral and mass else None
        mass_score = _ig_math.exp(-0.5 * (ppm / 5.0) ** 2) if ppm is not None else 0.5
        docs = virt_docs if (is_virt is not None and i < len(is_virt) and is_virt[i]) else raw_docs[i]
        consensus = formulas[formula] / tot_f if formulas and formula else 0.0
        sig = 0.75 * mass_score + 0.50 * consensus + 1.10 * docs
        zs = float(z_spec[i]) if (z_spec is not None and i < len(z_spec) and _ig_math.isfinite(z_spec[i])) else 0.0
        scores.append(-_ig_math.log1p(i) + scale * sig + w_spec * zs)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    if len(order) > 1 and order[0] != 0:
        if lock_r1 or order[0] > 3:
            order.remove(0)
            order.insert(0, 0)
    return order


def _fc_catalogue(pool_file, annotation_file, wanted):
    cols = ["lsid", "lpmid", "lotus_refs", "np", "src_mask"]
    pool = _ig_pd.read_parquet(pool_file, columns=["key"])
    mask = pool.key.isin(wanted).to_numpy()
    ix = _ig_np.flatnonzero(mask)
    nums = [_ig_np.load(_ig_Path(annotation_file).parent / ("pool_" + c + ".npy"), mmap_mode="r")[ix] for c in cols]
    result = dict(zip(pool.key[mask], zip(*nums)))
    lite = _ig_pd.read_parquet(annotation_file, columns=["ik14", *cols])
    for key, *vals in lite[lite.ik14.isin(wanted)].itertuples(index=False, name=None):
        old = result.get(key, (0, 0, 0, 0, 0))
        result[key] = tuple(max(a, b) for a, b in zip(old[:3], vals[:3])) + (int(old[3]) | int(vals[3]), int(old[4]) | int(vals[4]))
    return result


def _fw_keep_below(sp, cut):
    keep = [(float(m), float(i)) for m, i in zip(sp.get('mz') or [], sp.get('it') or []) if float(m) < cut]
    if not keep or not any(i > 0 for _, i in keep):
        return None
    return [m for m, _ in keep], [i for _, i in keep]


def _fw_proxy(sp):
    if not isinstance(sp, dict) or sp.get('mode') != 'positive':
        return None
    try:
        prec = float(sp['prec'])
    except Exception:
        return None
    if not _ig_math.isfinite(prec):
        return None
    ad = sp.get('adduct')
    if ad == '[M+NH4]+':
        M = prec - _FW_NH4
        cut = M + _FW_PROTON - _FW_CUT
    elif ad == '[M-H2O+H]+':
        M = prec + _FW_H2O - _FW_PROTON
        cut = prec - _FW_CUT
    else:
        return None
    k = _fw_keep_below(sp, cut)
    if k is None:
        return None
    out = dict(sp)
    out.update(mz=k[0], it=k[1], prec=M + _FW_PROTON, adduct='[M+H]+', mode='positive')
    return out


def _fw_gl_items_h1n1(items_cov, items_all):
    out, st = [], dict(h_only=0, na_dropped=0, proxy_mols=0, proxy_spectra=0)
    for ic, ia in zip(items_cov, items_all):
        assert ic['mid'] == ia['mid'], 'item order'
        sp = list(ic['spectra'])
        real_h = [s for s in ia['spectra'] if s.get('mode') == 'positive' and s.get('adduct') == '[M+H]+']
        prox = [p for p in (_fw_proxy(s) for s in ia['spectra']) if p is not None]
        if real_h:
            st['na_dropped'] += len(sp) - len(real_h)
            st['h_only'] += int(len(sp) != len(real_h))
            sp = real_h
        else:
            sp = prox
            if prox:
                st['proxy_mols'] += 1
                st['proxy_spectra'] += len(prox)
        out.append(dict(ic, spectra=sp))
    return out, st


def _e143_selftest():
    nh4 = dict(mz=[100.0, 250.0, 281.0, 281.6, 300.0], it=[0.2, 1.0, 0.5, 0.4, 0.9], prec=300.0, adduct='[M+NH4]+', mode='positive')
    p = _fw_proxy(nh4)
    assert p and p['adduct'] == '[M+H]+' and abs(p['prec'] - (300.0 - _FW_NH4 + _FW_PROTON)) < 1e-9
    assert p['mz'] == [100.0, 250.0, 281.0]
    wl = dict(mz=[90.0, 180.0, 199.0], it=[1.0, 0.5, 0.3], prec=200.0, adduct='[M-H2O+H]+', mode='positive')
    q = _fw_proxy(wl)
    assert q and abs(q['prec'] - (200.0 + _FW_H2O)) < 1e-9 and q['mz'] == [90.0, 180.0]
    rows = [('C10H12O4', 0, 0, 0, 0, 0), ('C10H12O4', 4, 3, 5, 1, 7), ('C11H16O3', 1, 0, 0, 0, 1)]
    o_unlk = _fc_evidence_order(rows, _fc_formula_mass('C10H12O4'), [0.0, 0.5, -0.5], lock_r1=False)
    o_lock = _fc_evidence_order(rows, _fc_formula_mass('C10H12O4'), [0.0, 0.5, -0.5], lock_r1=True)
    o_virt = _fc_evidence_order(rows, _fc_formula_mass('C10H12O4'), [1.5, 0.0, -0.5], lock_r1=False, is_virt=[True, False, False])
    assert o_unlk[0] == 1 and o_lock[0] == 0 and o_virt[0] == 0 and sorted(o_unlk) == [0, 1, 2]
    assert abs(sum([0.25, 0.25, 0.22, 0.10, 0.10, 0.08]) - 1.0) < 1e-9
    assert abs(sum([0.34, 0.26, 0.14, 0.14, 0.12]) - 1.0) < 1e-9
    assert abs(sum([0.48, 0.22, 0.16, 0.14]) - 1.0) < 1e-9


def _v9_stage_ice_pkg(pkg_dir, staging, kaggle_input):
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    supported = set(sys_tags())
    pkg = _ig_Path(pkg_dir); stg = _ig_Path(staging)
    whls = stg / 'wheels'; whls.mkdir(parents=True, exist_ok=True)
    for entry in pkg.iterdir():
        if entry.name != 'wheels':
            (stg / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    def winfo(p):
        return parse_wheel_filename(p.name[:-4] if p.name.endswith('.ice') else p.name)
    has_rd = False
    for w in sorted((pkg / 'wheels').glob('*.whl*')):
        nm, _, _, tags = winfo(w)
        if not supported.isdisjoint(tags):
            (whls / w.name).symlink_to(w)
            has_rd |= (nm == 'rdkit')
    if has_rd:
        return ()
    for w in sorted(_ig_Path(kaggle_input).rglob('rdkit-2026.3.3-*.whl')):
        if 'rdkit-2026-3-3-wheel' in w.parts and not supported.isdisjoint(winfo(w)[3]):
            (whls / w.name).symlink_to(w)
            print(f'[{_TAG}] ICE+GL staging compatible RDKit wheel: {w.name}', flush=True)
            return ('--any-rdkit',)
    return ('--any-rdkit',)


def _zscore_dict(smis, d):
    arr = _ig_np.array([float(d[s]) if (d and s in d and d[s] is not None and _ig_math.isfinite(d[s])) else _ig_np.nan for s in smis], dtype=_ig_np.float64)
    ok = _ig_np.isfinite(arr)
    if ok.sum() < 2:
        return _ig_np.zeros(len(smis), dtype=_ig_np.float64)
    sd = float(_ig_np.std(arr[ok]))
    if sd < 1e-9:
        return _ig_np.zeros(len(smis), dtype=_ig_np.float64)
    return _ig_np.where(ok, (arr - float(_ig_np.mean(arr[ok]))) / sd, 0.0)


def _run_e143():
    _t0 = _ig_time.time()
    _e143_selftest()
    _is_rerun = bool(_ig_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
    _root = _ig_Path(str(globals().get('ROOT', '/kaggle/working')))
    _sub_path = _root / 'submission.csv'
    _assets = _ig_Path('/kaggle/input')
    _audit = {
        'tag': _TAG, 'status': 'init', 'is_rerun': _is_rerun, 'w_spec_fc': 0.0, 'vanilla_fc': True, 'strat_0524': True,
        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True,
        'pos_lams': [0.25, 0.25, 0.22, 0.10, 0.10, 0.08], 'neg_lams': [0.48, 0.22, 0.16, 0.14], 'gl_policy': 'H1N1',
        'n_total': 0, 'n_lib_protected': 0, 'n_v10_scored': 0, 'n_v9_scored': 0, 'n_cp_scored': 0, 'n_v11_scored': 0,
        'n_virt_imputed': 0, 'fc_changed': 0, 'fc_r1_moved': 0, 'n_ice_scored': 0, 'n_gl_scored': 0,
        'n_5p_reranked': 0, 'n_5p_r1_moved': 0, 'n_pos_fused': 0, 'n_neg_fused': 0, 'errors': 0,
    }
    try:
        _nb_t0 = globals().get('NB_T0', None)
        _left_s = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0
        _audit['session_left_s'] = round(_left_s, 1)
        if _left_s < 240.0 and _is_rerun:
            _audit['status'] = 'skipped_session_guard'
            return

        # 1. Resolve checkpoints, kits, and metadata tables
        _v10_hits = sorted(_ig_glob.glob('/kaggle/input/**/final_v10_fwdfrag.pt', recursive=True))
        _v10_cv_hits = sorted(_ig_glob.glob('/kaggle/input/**/best_validation_v10_fwdfrag.pt', recursive=True))
        _v9_hits = sorted(_ig_glob.glob('/kaggle/input/**/final_v9_fwdfrag.pt', recursive=True))
        _cp_hits = sorted(_ig_glob.glob('/kaggle/input/**/final_crossphys.pt', recursive=True))
        _v7g_hits = sorted(_ig_glob.glob('/kaggle/input/**/v7_g_xinst_final/final_model.pt', recursive=True))
        _v11_cv_hits = sorted(_ig_glob.glob('/kaggle/input/**/best_validation_v11_isomercross.pt', recursive=True))
        _v11_fn_hits = sorted(_ig_glob.glob('/kaggle/input/**/final_v11_isomercross.pt', recursive=True))
        assert _v10_hits and _v9_hits and _cp_hits and _v7g_hits and _v11_cv_hits
        _v10_ckpts = [_v10_hits[0]] + ([_v10_cv_hits[0]] if _v10_cv_hits else [])
        _v11_ckpts = [(_v11_cv_hits[0], 0.60), (_v11_fn_hits[0], 0.40)] if _v11_fn_hits else [(_v11_cv_hits[0], 1.0)]
        _audit['n_v10_seeds'] = len(_v10_ckpts)
        _audit['n_v11_seeds'] = len(_v11_ckpts)
        for _p in (str(_ig_Path(_v11_cv_hits[0]).parent), str(_ig_Path(_v10_hits[0]).parent),
                   str(_ig_Path(_v9_hits[0]).parent), str(_ig_Path(_cp_hits[0]).parent),
                   str(_ig_Path(_v7g_hits[0]).parent.parent)):
            if _p not in _ig_sys.path:
                _ig_sys.path.insert(0, _p)
        import magma_v2_kit as _mk, v6_phys_kit as _v6k, v7_xinst_kit as _v7k
        import v7_crossphys_kit as _v7c, v9_fwdfrag_kit as _v9k, v10_fwdfrag_kit as _v10k, v11_isomer_crossphys_kit as _v11k

        _gl_hits = sorted([p for p in _assets.rglob('gl_runner.py') if 'glacier' in str(p).lower()], key=lambda p: len(str(p)))
        _ice_hits = sorted([p for p in _assets.rglob('fuse.py') if 'iceberg' in str(p).lower()], key=lambda p: len(str(p)))
        assert _gl_hits and _ice_hits
        _gl_pkg, _ice_pkg = str(_gl_hits[0].parent), str(_ice_hits[0].parent)
        for _p in (_gl_pkg, _ice_pkg):
            if _p not in _ig_sys.path: _ig_sys.path.insert(0, _p)
        import gl_fuse as _gl_fuse, fuse as _ice_fuse

        _pool_p, = _assets.rglob('casmi26-v2-pool/pool_meta.parquet')
        _annot_p, = [p for p in _assets.rglob('pubchemlite_annotations.parquet')
                     if 'casmi26-pubchem-popularity-prior' in str(p) and (p.parent / 'pool_lsid.npy').is_file()]
        _chem_p, = _assets.rglob('casmi26-v4b-models/code/casmi/chem.py')
        _spec = _ig_ilu.spec_from_file_location('casmi_mass_conv_e143', str(_chem_p))
        _mass_mod = _ig_ilu.module_from_spec(_spec); _spec.loader.exec_module(_mass_mod)

        _comp = globals().get('COMP', None)
        _test_pq = str(_ig_Path(str(_comp)) / 'test.parquet') if (_comp is not None and (_ig_Path(str(_comp)) / 'test.parquet').is_file()) else str(
            sorted([p for p in _assets.rglob('test.parquet') if 'sample_submission' not in str(p)],
                   key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))[0])
        _test_df = _ig_pd.read_parquet(_test_pq)
        _sub_orig = _ig_pd.read_csv(_sub_path, dtype=str, keep_default_na=False)
        _col = 'smiles' if 'smiles' in _sub_orig.columns else 'predicted_smiles'
        _audit['n_total'] = len(_sub_orig)

        _lm = {}
        _evp = _root / 'frozen_candidate_evidence.parquet'
        if _evp.is_file():
            _evdf = _ig_pd.read_parquet(_evp, columns=['molecule_id', 'library_max'])
            _lm = {str(k): float(v) for k, v in _evdf.groupby('molecule_id')['library_max'].max().items()}
        _lm_g = globals().get('LIB_MAX', None)
        if isinstance(_lm_g, dict):
            for _k, _v in _lm_g.items(): _lm[str(_k)] = max(_lm.get(str(_k), 0.0), float(_v))

        _qrows = {}
        for _r in _test_df.itertuples(index=False):
            _qrows.setdefault(str(_r.molecule_id), []).append(_r)
        _sp_mass = _test_df[['molecule_id', 'adduct', 'precursor_mz']].copy()
        _sp_mass['neutral'] = _mass_mod.neutral_mass(_sp_mass.precursor_mz, _sp_mass.adduct)
        _neutral_masses = {str(k): float(v) for k, v in _sp_mass.groupby('molecule_id').neutral.median().dropna().to_dict().items()}

        @_ig_lru(maxsize=None)
        def _identify(smi):
            m = _ig_Chem.MolFromSmiles(smi) if smi else None
            if m is None: return '', ''
            k = _mass_mod.score_key(smi) or _ig_Chem.MolToInchiKey(m)[:14]
            return k, _ig_rdmd.CalcMolFormula(m)

        # 2. Collect ALL Top-25 candidates + shared molecule/graph/cleavage/elem caches
        _all_cands_by_mid, _seps_by_mid, _top25_by_mid = {}, {}, {}
        _lib_protected_mids = set()
        for _row in _sub_orig.itertuples(index=False):
            _mid = str(_row.molecule_id)
            _raw = str(getattr(_row, _col))
            _sep = ';' if ';' in _raw else ' '
            _seps_by_mid[_mid] = _sep
            _cands = [s.strip() for s in _raw.split(_sep) if s.strip()]
            _all_cands_by_mid[_mid] = _cands
            if _lm.get(_mid, 0.0) >= _LIB_GUARD:
                _lib_protected_mids.add(_mid)
                _audit['n_lib_protected'] += 1
            if len(_cands) >= 2 and _mid in _qrows:
                _top25_by_mid[_mid] = _cands[:25]
        if not _is_rerun and len(_top25_by_mid) > 12:
            _smoke_mids = [m for m, cs in _top25_by_mid.items() if len(set(cs)) >= 2 and cs[0] != 'C']
            _top25_by_mid = {m: _top25_by_mid[m] for m in (_smoke_mids[:12] if _smoke_mids else list(_top25_by_mid.keys())[:12])}

        # 2B. Pre-select N34-A AN2 Rank-2 Insert analog SMILES (koushikrudra 0.521) & include in Steps 3A-3D scoring pool
        # Note: _all_cands_by_mid stays 100% untouched for Step 4 SpecFC; AN2 inserts AFTER SpecFC and BEFORE 6P AS355!
        _an2_chosen = {}
        _an2_audit = {'eligible': 0, 'chosen': 0, 'inserted': 0, 'moved': 0, 'already_top': 0, 'no_smiles': 0, 'error': 0, 'live': bool(_is_rerun)}
        _an2_p = _root / 'analog_cands.json'
        if _an2_p.is_file():
            try:
                _an2_A = _ig_json.loads(_an2_p.read_text(encoding='utf-8'))
                _an2_tau = 0.80 if _is_rerun else 2.0
                _an2_elig = []
                for _mid_a in _sub_orig['molecule_id'].astype(str):
                    _a = _an2_A.get(_mid_a)
                    if not _a or float(_a.get('direct', 1.0)) >= _an2_tau or not _a.get('cands'):
                        continue
                    _ka, _pra = max(_a['cands'].items(), key=lambda kv: kv[1])
                    _sa = (_a.get('smiles') or {}).get(_ka)
                    if not _sa or ';' in str(_sa):
                        _an2_audit['no_smiles'] += 1; continue
                    if float(_pra) >= -0.5:
                        _an2_elig.append((float(_pra), _mid_a, str(_ka), str(_sa)))
                _an2_audit['eligible'] = len(_an2_elig)
                _an2_elig.sort(reverse=True)
                for _pra, _mid_a, _ka, _sa in _an2_elig[:int(round(0.5 * len(_an2_elig)))]:
                    _an2_chosen[_mid_a] = (_ka, _sa, _pra)
                _an2_audit['chosen'] = len(_an2_chosen)
                if _is_rerun:
                    for _mid_a, (_ka, _sa, _pra) in _an2_chosen.items():
                        if _mid_a in _top25_by_mid and _sa not in _top25_by_mid[_mid_a]:
                            _top25_by_mid[_mid_a] = list(_top25_by_mid[_mid_a]) + [_sa]
            except Exception as _an2_e:
                _an2_audit['load_error'] = repr(_an2_e)
                _an2_chosen = {}

        _dev = 'cuda' if _ig_torch.cuda.is_available() else 'cpu'
        _v7_amp = (_dev == 'cuda')
        _v7_dtype = _ig_torch.bfloat16 if (_v7_amp and _ig_torch.cuda.is_bf16_supported()) else _ig_torch.float16
        _dummy_g = _v6k.smiles_to_graph('C', max_atoms=96)
        _gcache, _fcache, _fcache255, _fcache256, _elcache, _ftcache = {}, {}, {}, {}, {}, {}
        for _cs in _top25_by_mid.values():
            for _s in _cs:
                if _s not in _fcache:
                    _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
                    _fcache[_s] = _fi
                    _mol = _ig_Chem.MolFromSmiles(str(_s))
                    if _fi is not None and _mol is not None:
                        _elcache[_s] = _ig_np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=_ig_np.uint8)
                    else:
                        _elcache[_s] = _ig_np.zeros(1, dtype=_ig_np.uint8)
                if _s not in _gcache:
                    _gcache[_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)

        # 3A. Score ALL Top-25 candidates with 2-Seed V10-TIMS-FwdFrag-GPS-Rearrange (FINAL + CV Ep20, 14-ch atom-gated)
        _v10_out, _v9_out, _cp_out = {}, {}, {}
        _v10_accum = {}
        for _v10_p in _v10_ckpts:
            _v10ck = _ig_torch.load(_v10_p, map_location=_dev, weights_only=False)
            _v10net = _v10k.V10TimsFwdFragGPS(_v10ck['cfg']).to(_dev)
            _v10net.load_state_dict(_v10ck['state_dict'], strict=True); _v10net.eval()
            with _ig_torch.inference_mode():
                for _mid, _cs in _top25_by_mid.items():
                    _rows = _qrows.get(_mid, [])[:32]
                    if not _rows: continue
                    _gs, _vg = [], []
                    for _s in _cs:
                        _g = _gcache.get(_s)
                        if _g is None: _gs.append(_dummy_g); _vg.append(False)
                        else: _gs.append(_g); _vg.append(True)
                    if sum(_vg) < 2: continue
                    _K = len(_cs)
                    _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _H10, _av10, _gm10, _adj10, _ae10 = _v10net.encode_graphs(_gb, edge_drop=0.0)
                    _Ag10 = _H10.shape[1]
                    _mr_l, _ff_l, _fm_l, _el_l, _fn_l = [], [], [], [], []
                    for _s in _cs:
                        _fi10 = _fcache.get(_s)
                        if _fi10 is not None and len(_fi10['mass']) > 255:
                            if _s not in _fcache255:
                                _fcache255[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                            _fi10 = _fcache255[_s]
                        _mr, _ff, _fm, _fn = _v10k.build_frag_tensors_v10(_fi10, max_atoms=_Ag10, max_frags=256)
                        _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _el_l.append(_elcache[_s]); _fn_l.append(_fn)
                    _max_k = max(max(_fn_l), 1)
                    _mret_t = _ig_torch.zeros((_K, _max_k, _Ag10), dtype=_ig_torch.float32, device=_dev)
                    _fft_t = _ig_torch.zeros((_K, _max_k, 11), dtype=_ig_torch.float32, device=_dev)
                    _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
                    for _ci in range(_K):
                        _fn = _fn_l[_ci]
                        if _fn > 0:
                            _mret_t[_ci, :_fn, :_Ag10] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag10]).to(_dev)
                            _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                            _fvt_t[_ci, :_fn] = True
                    _cgroups = _ig_dd(list)
                    for _r in _rows:
                        try:
                            _prec = float(_r.precursor_mz)
                            if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                            _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                            _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                            if len(_mz) != len(_it) or len(_mz) < 2: continue
                            _ad = str(getattr(_r, 'adduct', '') or '')
                            _aid = _v6k.adduct_to_index(_ad)
                            _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                            _pol_i = 1 if _pol_f >= 0.0 else -1
                            _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                            _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                        except Exception:
                            continue
                    if not _cgroups: continue
                    _sc10_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp10 = 0
                    for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                        _, _ch_act = _v10k.get_ion_channel_offsets_v10(_ad, _pol_i)
                        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                            _c10 = _v10net.encode_condition(
                                _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                                _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                                _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                                _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                                _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                                _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                            )
                            _p10 = _v10net.predict_from_graph_tokens(
                                _H10, _av10, _gm10, _adj10, _ae10, _mret_t, _fft_t, _fvt_t, _c10,
                                _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                        _p10_np = _p10.float().cpu().numpy()
                        _fg_l = [_v10k.compute_frag_channel_gate(_mr_l[_ci], _el_l[_ci], _ch_act)[0] if _fn_l[_ci] > 0 else None for _ci in range(_K)]
                        for _mz, _it, _prec in _spl:
                            for _ci in range(_K):
                                if _fn_l[_ci] == 0: continue
                                _, _c75, _, _ = _v10k.score_forward_v10_multi_metric(
                                    _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _fg_l[_ci], _p10_np[_ci, :_fn_l[_ci], :],
                                    ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                                _sc10_tot[_ci] += _c75
                            _nsp10 += 1
                    if _nsp10 > 0:
                        _acc = _v10_accum.setdefault(_mid, {})
                        for _i, _s in enumerate(_cs):
                            if _vg[_i]:
                                _acc[_s] = _acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(_v10_ckpts)
                            elif _s not in _acc:
                                _acc[_s] = None
            del _v10net, _v10ck
            if _dev == 'cuda': _ig_torch.cuda.empty_cache()
        _v10_out = _v10_accum
        _audit['n_v10_scored'] = len(_v10_out)

        # 3B. Score ALL Top-25 candidates with V9-TIMS-FwdFrag-Coalesced (+0.004 causal Public LB proof!)
        _v9ck = _ig_torch.load(_v9_hits[0], map_location=_dev, weights_only=False)
        _v9net = _v9k.V9TimsFwdFrag(_v9ck['cfg']).to(_dev)
        _v9net.load_state_dict(_v9ck['state_dict'], strict=True); _v9net.eval()
        with _ig_torch.inference_mode():
            for _mid, _cs in _top25_by_mid.items():
                _rows = _qrows.get(_mid, [])[:32]
                if not _rows: continue
                _gs, _vg = [], []
                for _s in _cs:
                    _g = _gcache.get(_s)
                    if _g is None: _gs.append(_dummy_g); _vg.append(False)
                    else: _gs.append(_g); _vg.append(True)
                if sum(_vg) < 2: continue
                _K = len(_cs)
                _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _H9, _av9, _gm9, _adj9 = _v9net.encode_graphs(_gb, edge_drop=0.0)
                _Ag9 = _H9.shape[1]
                _mr_l, _ff_l, _fm_l, _fn_l = [], [], [], []
                for _s in _cs:
                    _fi9 = _fcache.get(_s)
                    if _fi9 is not None and len(_fi9['mass']) > 256:
                        if _s not in _fcache256:
                            _fcache256[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=256, return_masks=True)
                        _fi9 = _fcache256[_s]
                    _mr, _ff, _fm, _fn = _v9k.build_frag_tensors_from_finfo(_fi9, max_atoms=_Ag9, max_frags=256)
                    _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _fn_l.append(_fn)
                _max_k = max(max(_fn_l), 1)
                _mret_t = _ig_torch.zeros((_K, _max_k, _Ag9), dtype=_ig_torch.float32, device=_dev)
                _fft_t = _ig_torch.zeros((_K, _max_k, 10), dtype=_ig_torch.float32, device=_dev)
                _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
                for _ci in range(_K):
                    _fn = _fn_l[_ci]
                    if _fn > 0:
                        _mret_t[_ci, :_fn, :_Ag9] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag9]).to(_dev)
                        _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                        _fvt_t[_ci, :_fn] = True
                _cgroups = _ig_dd(list)
                for _r in _rows:
                    try:
                        _prec = float(_r.precursor_mz)
                        if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                        _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                        _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                        if len(_mz) != len(_it) or len(_mz) < 2: continue
                        _ad = str(getattr(_r, 'adduct', '') or '')
                        _aid = _v6k.adduct_to_index(_ad)
                        _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                        _pol_i = 1 if _pol_f >= 0.0 else -1
                        _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                        _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                    except Exception:
                        continue
                if not _cgroups: continue
                _sc9_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp9 = 0
                for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                    _, _ch_act = _v9k.get_ion_channel_offsets(_ad, _pol_i)
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _c9 = _v9net.encode_condition(
                            _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                            _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                            _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                        )
                        _p9 = _v9net.predict_from_graph_tokens(_H9, _av9, _gm9, _adj9, _mret_t, _fft_t, _fvt_t, _c9,
                                                               _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                    _p9_np = _p9.float().cpu().numpy()
                    for _mz, _it, _prec in _spl:
                        for _ci in range(_K):
                            if _fn_l[_ci] == 0: continue
                            _c75, _, _ = _v9k.score_forward_merged_stein_scott(
                                _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _p9_np[_ci, :_fn_l[_ci], :],
                                ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                            _sc9_tot[_ci] += _c75
                        _nsp9 += 1
                if _nsp9 > 0:
                    _v9_out[_mid] = {_s: (float(_sc9_tot[_i] / _nsp9) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
        del _v9net, _v9ck
        if _dev == 'cuda': _ig_torch.cuda.empty_cache()
        _audit['n_v9_scored'] = len(_v9_out)

        # 3C. Score ALL Top-25 candidates with V7-CrossPhys (Peak-Atom Cleavage Cross-Attention)
        _gck = _ig_torch.load(_v7g_hits[0], map_location=_dev, weights_only=True)
        _gnet = _v7k.V7GraphXInst(_gck['cfg']).to(_dev); _gnet.load_state_dict(_gck['state_dict'], strict=True); _gnet.eval()
        _cpck = _ig_torch.load(_cp_hits[0], map_location=_dev, weights_only=False)
        _cphead = _v7c.V7CrossPhysHead(**_cpck['cfg']).to(_dev); _cphead.load_state_dict(_cpck['state_dict'], strict=True); _cphead.eval()
        _P_CP = 48
        with _ig_torch.inference_mode():
            for _mid, _cs in _top25_by_mid.items():
                _rows = _qrows.get(_mid, [])[:32]
                if not _rows: continue
                _vrecs48 = []
                for _r in _rows:
                    try:
                        _prec = float(_r.precursor_mz)
                        if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                        _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                        _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                        if len(_mz) != len(_it) or len(_mz) < 3: continue
                        _add = str(getattr(_r, 'adduct', '') or '')
                        _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _add)
                        _pol_i = 1 if _pol_f >= 0.0 else -1
                        _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                        _meta4 = _v6k.build_meta_v4(_prec, _cev, _cek, _pol_f)
                        _aid = _v6k.adduct_to_index(_add)
                        _m48, _i48 = _mz, _it
                        if len(_m48) > _P_CP:
                            _top = _ig_np.argsort(-_i48)[:_P_CP]; _top.sort()
                            _m48, _i48 = _m48[_top], _i48[_top]
                        _L48 = len(_m48); _pk48 = _ig_np.zeros((_P_CP, 4), dtype=_ig_np.float32)
                        if _L48 > 0:
                            _pk48[:_L48, 0] = (_m48 / 1000.0).astype(_ig_np.float32)
                            _pk48[:_L48, 1] = _ig_np.sqrt(_ig_np.clip(_i48, 0.0, 1.0)).astype(_ig_np.float32)
                            _pk48[:_L48, 2] = (_ig_np.log1p(100.0 * _ig_np.clip(_i48, 0.0, 1.0)) / _ig_math.log1p(100.0)).astype(_ig_np.float32)
                            _pk48[:_L48, 3] = (_ig_np.maximum(0.0, _prec - _m48) / 1000.0).astype(_ig_np.float32)
                        _vrecs48.append((_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add))
                        if len(_vrecs48) >= 16: break
                    except Exception:
                        continue
                if not _vrecs48: continue
                _gs, _vg = [], []
                for _s in _cs:
                    _g = _gcache.get(_s)
                    if _g is None: _gs.append(_dummy_g); _vg.append(False)
                    else: _gs.append(_g); _vg.append(True)
                if sum(_vg) < 2: continue
                _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _ha, _av, _, _, _ = _v7c.extract_v7g_graph_tokens(_gnet, _gb)
                _ha_f = _ha.float(); _K = len(_cs); _Ag = _ha_f.shape[1]
                _unseen_f = [s for s in _cs if s not in _ftcache]
                if _unseen_f:
                    _ft_arr, _ = _v6k.parse_formula_targets([_identify(s)[1] for s in _unseen_f])
                    for _si, _ss in enumerate(_unseen_f): _ftcache[_ss] = _ft_arr[_si]
                _ft_c = _ig_torch.from_numpy(_ig_np.stack([_ftcache[s] for s in _cs], axis=0)).to(_dev, dtype=_ig_torch.float32)
                _x4 = _ig_torch.from_numpy(_ig_np.stack([v[0] for v in _vrecs48])).to(_dev)
                _l4 = _ig_torch.tensor([v[1] for v in _vrecs48], device=_dev, dtype=_ig_torch.long)
                _m4 = _ig_torch.from_numpy(_ig_np.stack([v[2] for v in _vrecs48])).to(_dev)
                _a4 = _ig_torch.tensor([v[3] for v in _vrecs48], device=_dev, dtype=_ig_torch.long)
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _hp_b, _pv_b, _, _, _, _fp_b, _ql_b = _v7c.extract_v7g_tokens(_gnet, _x4, _l4, _m4, _a4)
                _wq4 = _ig_torch.softmax(_ql_b.float(), dim=0).cpu().numpy()
                _sccp = _ig_np.zeros(_K, dtype=_ig_np.float64)
                for _bi, (_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add) in enumerate(_vrecs48):
                    _fl1 = (_fp_b[_bi:_bi+1].float() - _ft_c).abs().mean(dim=-1)
                    _pf_np = _ig_np.zeros((_K, _P_CP, _Ag, 6), dtype=_ig_np.float32)
                    _pp_np = _ig_np.zeros((_K, _P_CP, 4), dtype=_ig_np.float32)
                    _ms_np = _ig_np.zeros((_K, 4), dtype=_ig_np.float32)
                    _cm_np = _ig_np.zeros((_K, 3), dtype=_ig_np.float32)
                    for _ci, _s in enumerate(_cs):
                        _fi = _fcache.get(_s)
                        _na = min(_Ag, int(_fi['n_atoms'])) if _fi is not None else 0
                        _cal, _raw_m, _cov1, _fexp = _mk.score_spectrum_magma_v2(_m48, _i48, _prec, _pol_i, _add, _fi, ppm_sigma=7.0)
                        _ms_np[_ci] = [_cal, _raw_m, _cov1, _fexp]
                        _nf = float(len(_fi['mass'])) if _fi is not None else 0.0
                        _nr = float(_fi['n_rings']) if _fi is not None else 0.0
                        _cm_np[_ci] = [_ig_math.log1p(max(_na, 1)) / 4.5, _ig_math.log1p(_nr) / 2.5, _ig_math.log1p(_nf / max(_prec - 55.0, 100.0))]
                        if _L48 > 0 and _na > 0:
                            _pf, _pp = _mk.build_peak_atom_cleavage_features(_m48, _prec, _pol_i, _add, _fi, int(_fi['n_atoms']), ppm_sigma=7.0)
                            _pf_np[_ci, :_L48, :_na, :] = _pf[:, :_na, :]; _pp_np[_ci, :_L48, :] = _pp
                    _ms_t = _ig_torch.from_numpy(_ms_np).to(_dev); _cm_t = _ig_torch.from_numpy(_cm_np).to(_dev)
                    _cphys = _ig_torch.cat([_ms_t, (_fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), _cm_t], dim=-1)
                    _hp_r = _hp_b[_bi:_bi+1].float().expand(_K, _P_CP, -1); _pv_r = _pv_b[_bi:_bi+1].expand(_K, _P_CP)
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _scc, _ = _cphead(_hp_r, _pv_r, _ha_f, _av, _ig_torch.from_numpy(_pf_np).to(_dev), _ig_torch.from_numpy(_pp_np).to(_dev), _cphys, _ms_t[:, 0])
                    _sccp += float(_wq4[_bi]) * _scc.float().cpu().numpy()
                _cp_out[_mid] = {_s: (float(_sccp[_i]) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
        del _gnet, _gck, _cphead, _cpck
        if _dev == 'cuda': _ig_torch.cuda.empty_cache()
        _audit['n_cp_scored'] = len(_cp_out)

        # 3D. Score ALL Top-25 candidates with 2-Seed V11-MultiSpec-IsomerCrossPhys-GPS (0.60*CV + 0.40*FINAL)
        # Reuses _gcache & _fcache (only re-runs enumerate_cleavage_v2(..., max_frags_out=191) for >191-frag mols for bit-exact parity!)
        _fcache191 = {}
        _v11_sum, _v11_wsum = {}, {}
        for _v11_p, _v11_w in _v11_ckpts:
            _v11ck = _ig_torch.load(_v11_p, map_location=_dev, weights_only=False)
            _v11net = _v11k.V11MultiSpecIsomerCrossPhys(_v11ck['cfg']).to(_dev)
            _v11net.load_state_dict(_v11ck['state_dict'], strict=True); _v11net.eval()
            with _ig_torch.inference_mode():
                for _mid, _cs in _top25_by_mid.items():
                    _rows = _qrows.get(_mid, [])[:32]
                    if not _rows or len(_cs) < 2: continue
                    _aids, _pols, _ces, _ceks, _precs, _mzs, _its = [], [], [], [], [], [], []
                    for _r in _rows:
                        try:
                            _prec = float(_r.precursor_mz)
                            if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                            _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                            _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                            if len(_mz) != len(_it) or len(_mz) < 2: continue
                            _ad = str(getattr(_r, 'adduct', '') or '')
                            _aid = _v6k.adduct_to_index(_ad)
                            _pol_i = 1 if _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad) >= 0.0 else -1
                            _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                            _aids.append(_aid); _pols.append(_pol_i); _ces.append(_cev); _ceks.append(_cek)
                            _precs.append(_prec); _mzs.append(_mz); _its.append(_it)
                        except Exception:
                            continue
                    if not _aids: continue
                    _gs, _vg = [], []
                    for _s in _cs:
                        _g = _gcache.get(_s)
                        if _g is None: _gs.append(_dummy_g); _vg.append(False)
                        else: _gs.append(_g); _vg.append(True)
                    if sum(_vg) < 2: continue
                    _K = len(_cs)
                    _sel = _v11k.select_diverse_spectra_indices(_aids, _pols, _ces, [1]*len(_aids), max_specs=4, rng=None)
                    _sps = [(_mzs[i], _its[i], _precs[i], _aids[i], _pols[i], _ces[i], _ceks[i], 1.0) for i in _sel]
                    _pk = _v11k.pack_multi_spectra_peaks(_sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
                    _mpl = max(int(_pk['pk_valid'].sum()), 1)
                    _sb = {k: _ig_torch.from_numpy(v[:_mpl]).unsqueeze(0).to(_dev) for k, v in _pk.items()}
                    _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
                    _frags = []
                    for _s in _cs:
                        _fi11 = _fcache.get(_s)
                        if _fi11 is not None and len(_fi11['mass']) > 191:
                            if _s not in _fcache191:
                                _fcache191[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=191, return_masks=True)
                            _fi11 = _fcache191[_s]
                        _frags.append(_v11k.build_v11_frag_arrays(_fi11, max_atoms=96, max_frags=192))
                    _mf = max(max(f[4] for f in _frags), 1)
                    _mr = _ig_torch.zeros((_K, _mf, 96), dtype=_ig_torch.float32, device=_dev)
                    _fm = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.float32, device=_dev)
                    _fc = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.float32, device=_dev)
                    _fd = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.uint8, device=_dev)
                    _fv = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.bool, device=_dev)
                    for _ci, (_a, _b, _c, _d, _fn) in enumerate(_frags):
                        if _fn > 0:
                            _mr[_ci, :_fn] = _ig_torch.from_numpy(_a).to(_dev)
                            _fm[_ci, :_fn] = _ig_torch.from_numpy(_b).to(_dev)
                            _fc[_ci, :_fn] = _ig_torch.from_numpy(_c).to(_dev)
                            _fd[_ci, :_fn] = _ig_torch.from_numpy(_d).to(_dev)
                            _fv[_ci, :_fn] = True
                    with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                        _lg11, _, _ = _v11net.forward_slates(_sb, _gb, _mr, _fm, _fc, _fd, _fv, K=_K, edge_drop=0.0)
                    _sc11 = _lg11[0].float().cpu().numpy()
                    _acc = _v11_sum.setdefault(_mid, {})
                    _wcc = _v11_wsum.setdefault(_mid, {})
                    for _i, _s in enumerate(_cs):
                        if _vg[_i] and _ig_math.isfinite(float(_sc11[_i])):
                            _acc[_s] = _acc.get(_s, 0.0) + float(_v11_w) * float(_sc11[_i])
                            _wcc[_s] = _wcc.get(_s, 0.0) + float(_v11_w)
                        elif _s not in _acc:
                            _acc[_s] = 0.0; _wcc[_s] = 0.0
            del _v11net, _v11ck
            if _dev == 'cuda': _ig_torch.cuda.empty_cache()
        _v11_out = {m: {s: (d[s] / _v11_wsum[m][s] if _v11_wsum[m][s] > 0.0 else None) for s in d} for m, d in _v11_sum.items()}
        _audit['n_v11_scored'] = len(_v11_out)

        # 4. Virtual-Aware Spectral Formula Consensus (+0.35 * (0.40*z_V10 + 0.30*z_V9 + 0.30*z_CP))
        _bvt_keys = {}
        _bvt_p = _root / 'submission_before_vt.csv'
        if _bvt_p.is_file():
            try:
                _bvt_df = _ig_pd.read_csv(_bvt_p, dtype=str, keep_default_na=False)
                _bcol = 'smiles' if 'smiles' in _bvt_df.columns else 'predicted_smiles'
                for _br in _bvt_df.itertuples(index=False):
                    _braw = str(getattr(_br, _bcol))
                    _bsep = ';' if ';' in _braw else ' '
                    _bvt_keys[str(_br.molecule_id)] = {_identify(s.strip())[0] for s in _braw.split(_bsep) if s.strip()} - {''}
            except Exception:
                _bvt_keys = {}
        _keys = {_identify(s)[0] for cs in _all_cands_by_mid.values() for s in cs[:25]} - {''}
        _priors = _fc_catalogue(_pool_p, _annot_p, _keys)
        _fc_cands_by_mid, _fms_by_mid, _ice_cands_by_mid = {}, {}, {}
        for _row in _sub_orig.itertuples(index=False):
            _mid = str(_row.molecule_id)
            _cands = _all_cands_by_mid.get(_mid, [])
            if len(_cands) < 2:
                _fc_cands_by_mid[_mid] = _cands; continue
            _top25 = _cands[:25]
            _bk = _bvt_keys.get(_mid)
            _rows_fc, _is_virt = [], []
            for _s in _top25:
                _k, _fm = _identify(_s)
                _rows_fc.append((_fm, *_priors.get(_k, (0, 0, 0, 0, 0))))
                _is_virt.append(bool(_bk is not None and _k and (_k not in _bk) and (_k not in _priors)))
            if any(_is_virt):
                _audit['n_virt_imputed'] += sum(_is_virt)
            _z_trinity = (0.40 * _zscore_dict(_top25, _v10_out.get(_mid, {}))
                          + 0.30 * _zscore_dict(_top25, _v9_out.get(_mid, {}))
                          + 0.30 * _zscore_dict(_top25, _cp_out.get(_mid, {})))
            # True-Benchmark Verified: 100% exact 0.522/0.524 vanilla formula_consensus (ZERO SpecFC, ZERO virtual imputation!)
            _ord_fc = _fc_evidence_order(_rows_fc, _neutral_masses.get(_mid), None, lock_r1=False, is_virt=None, w_spec=0.0)
            assert sorted(_ord_fc) == list(range(len(_top25)))
            _ranked = [_top25[j] for j in _ord_fc] + _cands[25:]
            if _ranked != _cands:
                _audit['fc_changed'] += 1
                if _ranked[0] != _cands[0]: _audit['fc_r1_moved'] += 1
            # Step 4.5: N34-A AN2 Rank-2 Insert (AFTER SpecFC, BEFORE 6P AS355 fusion; NEVER touches Rank 1!)
            if _mid in _an2_chosen and len(_ranked) >= 2:
                try:
                    _ka, _sa, _ = _an2_chosen[_mid]
                    _ka_can = _identify(_sa)[0] or _ka
                    _lst = list(_ranked[:25])
                    _ks = [_identify(t)[0] for t in _lst]
                    if _ka_can in _ks[:2] or _sa in _lst[:2]:
                        _an2_audit['already_top'] += 1
                    else:
                        if _ka_can in _ks:
                            _jj = _ks.index(_ka_can); _sa_use = _lst.pop(_jj); _ks.pop(_jj)
                            _an2_audit['moved'] += 1
                        elif _sa in _lst:
                            _jj = _lst.index(_sa); _sa_use = _lst.pop(_jj); _ks.pop(_jj)
                            _an2_audit['moved'] += 1
                        else:
                            _sa_use = _sa
                            _an2_audit['inserted'] += 1
                        _an2_out = ([_lst[0], _sa_use] + _lst[1:])[:25]
                        assert _an2_out[0] == _ranked[0] and len(set(_an2_out)) == len(_an2_out) and all(_an2_out) and all(';' not in t for t in _an2_out)
                        if _is_rerun:
                            _ranked = _an2_out + _ranked[25:]
                except Exception:
                    _an2_audit['error'] += 1
            _fc_cands_by_mid[_mid] = _ranked
            _fms = [_identify(s)[1] for s in _ranked[:25]]
            _fms_by_mid[_mid] = _fms
            _ic = _ice_fuse.ice_candidates(_ranked[:25], _fms, top_n=25)
            if _ic and _mid in _qrows:
                _ice_cands_by_mid[_mid] = _ic

        # 5. Run ICEBERG 2.1 + GLACIER (exact H1N1 proxy policy) on same-formula groups of Spectral-FC order
        _ice_out, _gl_out = {}, {}
        if _ice_cands_by_mid:
            _left_now = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0
            _bgt = min(1500.0, max(120.0, (_left_now - 360.0) * 0.45)) if _is_rerun else 240.0
            _site_dir = str(_root / 'ice_site')
            _items = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=True)
            _items_all = _ice_fuse.build_ice_input(_test_df, _ice_cands_by_mid, covered_only=False)
            _gl_items, _audit['gl_h1n1'] = _fw_gl_items_h1n1(_items, _items_all)
            if _ig_os.path.isfile(_ig_os.path.join(_site_dir, '.ice_site_ok')):
                _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir)
                _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'))
            else:
                with _ig_TD(prefix='ice-compat-', dir=str(_root)) as _stg:
                    _xargs = _v9_stage_ice_pkg(_ice_pkg, _stg, '/kaggle/input')
                    _ice_out = _ice_fuse.run_ice(_stg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir, extra_args=_xargs)
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_stg, 'wheels'), extra_args=_xargs)
            _audit['n_ice_scored'] = sum(1 for v in _ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))

        # 6. STRICT sum_lam = 1.00 5-Paradigm Same-Formula Fusion (reusing cached V10, V9, CP!)
        _new_preds = []
        for _row in _sub_orig.itertuples(index=False):
            _mid = str(_row.molecule_id)
            _cands = _fc_cands_by_mid.get(_mid, [])
            _sep = _seps_by_mid.get(_mid, ';')
            if _mid not in _ice_cands_by_mid or len(_cands) < 2:
                _new_preds.append(_sep.join(_cands)); continue
            _top25 = _cands[:25]
            _fms = _fms_by_mid.get(_mid, [''] * len(_top25))
            _bscores = [1.0 / (i + 1) for i in range(len(_top25))]
            _id, _gd = _ice_out.get(_mid, {}), _gl_out.get(_mid, {})
            _v10d, _v9d, _cd, _v11d = _v10_out.get(_mid, {}), _v9_out.get(_mid, {}), _cp_out.get(_mid, {}), _v11_out.get(_mid, {})
            _has_i = any(v is not None for v in _id.values())
            _has_g = any(v is not None for v in _gd.values())
            if _has_i and _has_g:
                _sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]; _audit['n_pos_fused'] += 1
            elif _has_i:
                _sdicts, _lams = [_id, _v10d, _v9d, _cd, _v11d], [0.34, 0.26, 0.14, 0.14, 0.12]; _audit['n_pos_fused'] += 1
            elif _has_g:
                _sdicts, _lams = [_gd, _v10d, _v9d, _cd, _v11d], [0.34, 0.26, 0.14, 0.14, 0.12]; _audit['n_pos_fused'] += 1
            else:
                _sdicts, _lams = [_v10d, _v9d, _cd, _v11d], [0.48, 0.22, 0.16, 0.14]; _audit['n_neg_fused'] += 1

            # True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)
            if len(_top25) > 2:
                _rest = _top25[1:]
                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)
                _reord = [_top25[0]] + [_rest[i] for i in _order]
                assert _reord[0] == _top25[0]
            else:
                _reord = list(_top25)
            assert len(_reord) == len(_top25) and sorted(_reord) == sorted(_top25)
            if _reord != _top25:
                _audit['n_5p_reranked'] += 1
                if _reord[0] != _top25[0]: _audit['n_5p_r1_moved'] += 1
            _new_preds.append(_sep.join(_reord + _cands[25:]))

        _out_df = _sub_orig.copy()
        _out_df[_col] = _new_preds
        assert len(_out_df) == len(_sub_orig) and (_out_df['molecule_id'].values == _sub_orig['molecule_id'].values).all()
        _audit['an2'] = _an2_audit
        for _mid_c, _b2 in zip(_out_df['molecule_id'].astype(str), _out_df[_col]):
            _exp_cs = _fc_cands_by_mid.get(_mid_c, [])
            assert sorted(_exp_cs) == sorted(s for s in _ig_re.split('[; ]', _b2) if s)
        _ig_shutil.copyfile(_sub_path, _root / 'submission_pre_e160.csv')
        _tmp = _root / 'submission.e160_tmp.csv'
        _out_df.to_csv(_tmp, index=False)
        assert _ig_pd.read_csv(_tmp, dtype=str, keep_default_na=False).equals(_out_df)
        _ig_os.replace(_tmp, _sub_path)
        _audit['status'] = 'applied'
        _audit['elapsed_s'] = round(_ig_time.time() - _t0, 2)
        if not _is_rerun:
            assert _audit['n_v10_scored'] >= 1 and _audit['n_v9_scored'] >= 1 and _audit['n_cp_scored'] >= 1 and _audit['n_v11_scored'] >= 1
            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1
    except Exception as _e:
        import traceback as _tb
        _tb.print_exc()
        _audit['status'] = f'error: {repr(_e)}'
        _audit['errors'] += 1
        if not _is_rerun:
            raise
    finally:
        globals()['_C2_E160_STATE'] = dict(filter(lambda _c2kv: _c2kv[0] in ('_is_rerun', '_audit', '_v10_out', '_v9_out', '_cp_out', '_v11_out', '_ice_out', '_gl_out', '_ice_cands_by_mid', '_top25_by_mid'), dict(locals()).items()))  # ours (C2 probe): member scores for the probe cell
        open(str(_root / f'{_TAG}_audit.json'), 'w').write(_ig_json.dumps(_audit, indent=2))
        print(f'[{_TAG}]', _ig_json.dumps(_audit), flush=True)

_run_e143()
