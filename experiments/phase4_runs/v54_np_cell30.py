# ===== V54 CONTRASTIVE SAME-FORMULA ISOMER DISCRIMINATOR =====
import json as _v54_json, math as _v54_math, os as _v54_os, shutil as _v54_sh, sys as _v54_sys, time as _v54_time
from pathlib import Path as _v54_Path
import numpy as _v54_np
import pandas as _v54_pd

_V54_T0 = _v54_time.time()
_V54_STATUS = dict(status="not run", reranked=0, r1_swaps=0)
_V54_LR = {'features': ['z_inv_rank', 'z_ice', 'diff0_ice', 'ice_cov_flag', 'z_gl', 'diff0_gl', 'gl_cov_flag', 'z_ice_gl_prod', 'z_ice_gl_min', 'z_phys', 'excl_gain', 'excl_loss', 'excl_net', 'excl_n_peaks', 'excl_ce_consist', 'excl_pol_agree', 'tan_to_g0', 'z_pub', 'z_pub_cos'], 'mean': [1.2887715884403268e-17, -1.0941133797696525e-17, -0.05601474799361909, 0.7040507859733979, 6.551255574571661e-17, -0.06729563161620965, 0.7368500604594922, 0.38312614532661293, -0.2138906243439055, 8.918030897926136e-16, 0.0267876131258885, 0.05832584723392635, -0.031538234108037855, -0.42751410721483285, -0.14296654574768242, -0.047309552599758165, 0.4162707603125352, 1.3894568687872273e-17, -7.974274203474522e-17], 'scale': [0.9778378537356321, 0.8171750673443471, 0.11426050565835492, 0.45646826477164715, 0.8324763832432721, 0.1409671486031479, 0.4403431035684957, 1.0451398753798047, 0.7804715322185891, 0.9718685178362894, 0.050828936708996415, 0.10497578865674626, 0.11640904870414004, 13.41939126280088, 0.7425399777274152, 0.3358362547874586, 0.2650247727593895, 0.9191960632314619, 0.9191960632314619], 'coef': [1.0548466414111644, 0.1347055400797137, 0.3658134901961458, 0.04417561896445287, -0.02901443252890366, 0.3291426972710937, 0.048006319522042956, 0.03237579888851587, 0.16257919504983018, -0.024665231245924686, -0.12198894422408503, -0.1942881344007747, 0.12194053613721509, 0.0015507781654807318, -0.2005881090391094, 0.015337997511763547, 0.09007317544277943, 0.07457272766660929, 0.07400850478304832], 'intercept': -4.542992975650221, 'train_filter': 'has_gt & (~in_enveda_180)', 'n_rows': 6616, 'n_pos': 290}
_V54_LGB_STR = ''
_V54_W_LR = 0.5

def _v54_apply():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")

    work = _v54_Path("/kaggle/working")
    sub_p = work / "submission.csv"
    if not sub_p.is_file():
        return {"status": "missing submission.csv"}
    sub_orig = _v54_pd.read_csv(sub_p, dtype=str, keep_default_na=False)

    # Read pre-ICEGL list when available (to preserve original rank priors prior to raw linear ICE+GL rerank_multi)
    pre_p = work / "submission_pre_icegl2.csv"
    base_df = _v54_pd.read_csv(pre_p, dtype=str, keep_default_na=False) if pre_p.is_file() else sub_orig
    base_map = {str(m): [t.strip() for t in s.split(";") if t.strip()][:25] for m, s in zip(base_df.molecule_id, base_df.smiles)}
    orig_map = {str(m): [t.strip() for t in s.split(";") if t.strip()][:25] for m, s in zip(sub_orig.molecule_id, sub_orig.smiles)}

    ice = _v54_json.load(open(work / "ice_work/ice_out.json")) if (work / "ice_work/ice_out.json").is_file() else {}
    gl = _v54_json.load(open(work / "gl_work/gl_out.json")) if (work / "gl_work/gl_out.json").is_file() else {}
    if not ice and not gl:
        return {"status": "no forward MS/MS scores; keeping pre-V54 submission unchanged"}

    if str(work) not in _v54_sys.path:
        _v54_sys.path.insert(0, str(work))
    import frag_rescore
    frag_rescore.warmup()
    cfg = frag_rescore.resolve_cfg(None)
    weights = [1.0, float(cfg["w1"]), float(cfg["w2"])][: int(cfg["max_breaks"]) + 1]
    tol = float(cfg["tol"])

    pub_df = _v54_pd.read_parquet(work / "neural_public.parquet") if (work / "neural_public.parquet").is_file() else _v54_pd.DataFrame()
    pub_map = {(str(r.molecule_id), str(r.smiles)): r for r in pub_df.itertuples()} if len(pub_df) else {}
    spec_df = _v54_pd.read_parquet(work / "effective_query_spectra.parquet")

    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    taut = rdMolStandardize.TautomerEnumerator()
    mol_cache = {}
    def m_info(smi):
        if smi in mol_cache:
            return mol_cache[smi]
        try:
            m = Chem.MolFromSmiles(str(smi))
            if m is None:
                mol_cache[smi] = (None, None, None)
                return mol_cache[smi]
            Chem.RemoveStereochemistry(m)
            m = taut.Canonicalize(m)
            res = (Chem.MolToInchiKey(m)[:14], rdMolDescriptors.CalcMolFormula(m), morgan.GetFingerprint(m))
        except Exception:
            res = (None, None, None)
        mol_cache[smi] = res
        return res

    def z_grp(arr):
        out = _v54_np.zeros(len(arr), dtype=_v54_np.float64)
        ok = _v54_np.isfinite(arr)
        if ok.sum() >= 2:
            sd = float(arr[ok].std(ddof=1))
            if sd > 1e-12:
                out[ok] = (arr[ok] - float(arr[ok].mean())) / sd
        return out

    def peak_credit(levels, prep):
        iw, q, ns, npk = prep
        best = _v54_np.zeros(npk, dtype=_v54_np.float64)
        for arr, wt in zip(levels, weights):
            if len(arr) == 0 or wt <= 0: continue
            a = _v54_np.searchsorted(arr, q - tol, "left")
            b = _v54_np.searchsorted(arr, q + tol, "right")
            hit = (b > a).reshape(ns, npk).any(axis=0)
            best = _v54_np.where(hit & (wt > best), wt, best)
        return best

    spec_preps = {}
    spec_modes = {}
    for mid, grp in spec_df.groupby("molecule_id", sort=False):
        preps, mds = [], []
        for r in grp.itertuples():
            sd = dict(mz=_v54_np.asarray(r.ms2_mzs, _v54_np.float64),
                      it=_v54_np.asarray(r.ms2_normalized_intensities, _v54_np.float64),
                      adduct=str(r.adduct), prec=float(r.precursor_mz),
                      mode=1 if "pos" in str(r.ionization_mode).lower() else -1)
            pr = frag_rescore._prep_spectrum(sd, cfg)
            if pr is not None:
                preps.append(pr); mds.append(sd["mode"])
        spec_preps[str(mid)] = preps
        spec_modes[str(mid)] = mds

    lgb_booster = None
    if _V54_LGB_STR and _V54_W_LR < 1.0:
        import lightgbm as _lgb
        lgb_booster = _lgb.Booster(model_str=_V54_LGB_STR)

    f_names = _V54_LR["features"]
    lr_mu = _v54_np.asarray(_V54_LR["mean"], dtype=_v54_np.float64)
    lr_sd = _v54_np.asarray(_V54_LR["scale"], dtype=_v54_np.float64)
    lr_w = _v54_np.asarray(_V54_LR["coef"], dtype=_v54_np.float64)

    frag_cache = {}
    new_preds, reranked, r1_swaps, base_mismatch = [], 0, 0, 0
    for mid in sub_orig.molecule_id.astype(str):
        orig_cands = list(orig_map.get(mid, [])[:25])
        pre_cands = base_map.get(mid)
        if pre_cands is not None and sorted(pre_cands[:25]) == sorted(orig_cands):
            cands = list(pre_cands[:25])
        else:
            if pre_cands is not None:
                base_mismatch += 1
            cands = list(orig_cands)
        if len(cands) < 2:
            new_preds.append(";".join(orig_cands))
            continue
        parsed = [m_info(s) for s in cands]
        fm_groups = {}
        for i, (_, fm, _) in enumerate(parsed):
            if fm: fm_groups.setdefault(fm, []).append(i)
        if not any(len(v) >= 2 for v in fm_groups.values()):
            new_preds.append(";".join(orig_cands))
            continue

        preps = spec_preps.get(mid, [])
        modes_k = spec_modes.get(mid, [])
        cand_credits = []
        cand_phys = _v54_np.full(len(cands), _v54_np.nan, dtype=_v54_np.float64)
        for i, smi in enumerate(cands):
            lv = frag_rescore.candidate_levels(smi, cfg=cfg, cache=frag_cache)
            if lv is None or not preps:
                cand_credits.append([])
                if lv is not None: cand_phys[i] = 0.0
            else:
                vecs = [peak_credit(lv, pr) for pr in preps]
                cand_credits.append(vecs)
                cand_phys[i] = float(_v54_np.mean([float(pr[0] @ v) for pr, v in zip(preps, vecs)]))

        mi, mg = ice.get(mid, {}), gl.get(mid, {})
        order = list(range(len(cands)))
        for fm, g_idxs in fm_groups.items():
            if len(g_idxs) < 2: continue
            g0 = g_idxs[0]; fp0 = parsed[g0][2]
            raw_inv = _v54_np.array([1.0 / (i + 1) for i in g_idxs], dtype=_v54_np.float64)
            raw_ice = _v54_np.array([float(mi[cands[i]]) if mi.get(cands[i]) is not None else _v54_np.nan for i in g_idxs], dtype=_v54_np.float64)
            raw_gl = _v54_np.array([float(mg[cands[i]]) if mg.get(cands[i]) is not None else _v54_np.nan for i in g_idxs], dtype=_v54_np.float64)
            raw_phys = cand_phys[g_idxs]
            raw_pub = _v54_np.array([float(pub_map[(mid, cands[i])].neural_score) if ((mid, cands[i]) in pub_map and pub_map[(mid, cands[i])].neural_ok) else _v54_np.nan for i in g_idxs], dtype=_v54_np.float64)
            raw_pub_cos = _v54_np.array([float(pub_map[(mid, cands[i])].neural_cos) if ((mid, cands[i]) in pub_map and pub_map[(mid, cands[i])].neural_ok) else _v54_np.nan for i in g_idxs], dtype=_v54_np.float64)
            z_inv, z_i, z_g, z_ph = z_grp(raw_inv), z_grp(raw_ice), z_grp(raw_gl), z_grp(raw_phys)
            z_p, z_pc = z_grp(raw_pub), z_grp(raw_pub_cos)
            ice_cov, gl_cov = int(_v54_np.isfinite(raw_ice).sum()), int(_v54_np.isfinite(raw_gl).sum())
            if ice_cov < 2 and gl_cov < 2:
                continue

            X_g = _v54_np.zeros((len(g_idxs), len(f_names)), dtype=_v54_np.float64)
            for k, idx in enumerate(g_idxs):
                fp = parsed[idx][2]
                tan0 = float(DataStructs.TanimotoSimilarity(fp, fp0)) if (fp is not None and fp0 is not None) else 0.0
                eg, el, enp, ece, epol = 0.0, 0.0, 0.0, 0.0, 0.0
                vi_l, v0_l = cand_credits[idx], cand_credits[g0]
                if preps and vi_l and v0_l:
                    gs, ls, ns, sgns, pm_l, nm_l = [], [], [], [], [], []
                    for pr, vi, v0, mdk in zip(preps, vi_l, v0_l, modes_k or [1]*len(preps)):
                        df = vi - v0
                        gv = float(pr[0] @ _v54_np.maximum(0.0, df)); lv2 = float(pr[0] @ _v54_np.maximum(0.0, -df))
                        gs.append(gv); ls.append(lv2)
                        ns.append(int(((vi > 0) & (v0 == 0)).sum()) - int(((v0 > 0) & (vi == 0)).sum()))
                        netm = gv - lv2
                        sgns.append(1.0 if netm > 1e-9 else (-1.0 if netm < -1e-9 else 0.0))
                        (pm_l if mdk == 1 else nm_l).append(netm)
                    eg, el, enp, ece = float(_v54_np.mean(gs)), float(_v54_np.mean(ls)), float(_v54_np.mean(ns)), float(_v54_np.mean(sgns))
                    if pm_l and nm_l:
                        if _v54_np.mean(pm_l) > 1e-9 and _v54_np.mean(nm_l) > 1e-9: epol = 1.0
                        elif _v54_np.mean(pm_l) < -1e-9 and _v54_np.mean(nm_l) < -1e-9: epol = -1.0
                fmap = {
                    "z_inv_rank": float(z_inv[k]),
                    "z_ice": float(z_i[k]),
                    "diff0_ice": float(raw_ice[k] - raw_ice[0]) if (_v54_np.isfinite(raw_ice[k]) and _v54_np.isfinite(raw_ice[0])) else 0.0,
                    "ice_cov_flag": float(_v54_np.isfinite(raw_ice[k])),
                    "z_gl": float(z_g[k]),
                    "diff0_gl": float(raw_gl[k] - raw_gl[0]) if (_v54_np.isfinite(raw_gl[k]) and _v54_np.isfinite(raw_gl[0])) else 0.0,
                    "gl_cov_flag": float(_v54_np.isfinite(raw_gl[k])),
                    "z_ice_gl_prod": float(z_i[k] * z_g[k]),
                    "z_ice_gl_min": float(min(z_i[k], z_g[k])) if (ice_cov >= 2 and gl_cov >= 2) else 0.0,
                    "z_phys": float(z_ph[k]),
                    "excl_gain": eg, "excl_loss": el, "excl_net": eg - el,
                    "excl_n_peaks": enp, "excl_ce_consist": ece, "excl_pol_agree": epol,
                    "tan_to_g0": tan0, "z_pub": float(z_p[k]), "z_pub_cos": float(z_pc[k]),
                }
                for j, fn in enumerate(f_names):
                    X_g[k, j] = fmap.get(fn, 0.0)
            sc_lr = ((X_g - lr_mu) / _v54_np.maximum(lr_sd, 1e-9)) @ lr_w + float(_V54_LR["intercept"])
            if lgb_booster is not None:
                sc_lgb = lgb_booster.predict(X_g)
                scores_g = _V54_W_LR * sc_lr + (1.0 - _V54_W_LR) * sc_lgb
            else:
                scores_g = sc_lr
            new_idxs = [g_idxs[k] for k in sorted(range(len(g_idxs)), key=lambda k: (-float(scores_g[k]), k))]
            for slot, src_i in zip(g_idxs, new_idxs):
                order[slot] = src_i

        reordered = [cands[i] for i in order]
        if sorted(reordered) != sorted(orig_cands):
            reordered = list(orig_cands)
        if reordered != orig_cands:
            reranked += 1
            if reordered and orig_cands and reordered[0] != orig_cands[0]:
                r1_swaps += 1
        new_preds.append(";".join(reordered))

    new_df = sub_orig.copy()
    new_df["smiles"] = new_preds
    assert new_df.molecule_id.tolist() == sub_orig.molecule_id.tolist()
    for a, b in zip(sub_orig.smiles, new_df.smiles):
        assert sorted(t for t in a.split(";") if t) == sorted(t for t in b.split(";") if t)
    tmp = work / "submission.v54.tmp.csv"
    new_df.to_csv(tmp, index=False)
    assert _v54_pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(new_df)
    _v54_sh.copyfile(sub_p, work / "submission_pre_v54.csv")
    _v54_os.replace(tmp, sub_p)
    return dict(status="written", reranked=reranked, r1_swaps=r1_swaps, base_mismatch=base_mismatch, seconds=round(_v54_time.time() - _V54_T0, 1))

try:
    if globals().get("PIPELINE_DONE", True):
        _V54_STATUS = _v54_apply()
    else:
        _V54_STATUS = dict(status="fast commit: skipped")
except Exception as _e:
    _V54_STATUS = dict(status=f"fallback keeping pre-V54 submission: {type(_e).__name__}: {str(_e)[:180]}")
print(f"[v54] {_v54_json.dumps(_V54_STATUS)}", flush=True)
