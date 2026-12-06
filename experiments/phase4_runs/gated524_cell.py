# ===== GATED-0524 FINAL ROUTER (NO SILENT FALLBACK) =====
from pathlib import Path as _G524Path
import json as _g524_json
import pandas as _g524_pd

def _gated524_apply(work_dir: str | None = None) -> dict:
    work = _G524Path(work_dir) if work_dir else (_G524Path(ROOT) if 'ROOT' in globals() else _G524Path('/kaggle/working'))
    c25_p = work / 'submission_c25_snapshot.csv'
    c40_p = work / 'submission_c40_snapshot.csv'
    froz_p = work / 'frozen_candidate_evidence.parquet'
    sub_p = work / 'submission.csv'

    for req in (c25_p, c40_p, froz_p, sub_p):
        if not req.is_file():
            raise RuntimeError(f'[gated524] required artifact missing: {req}')

    c25_df = _g524_pd.read_csv(c25_p, dtype=str, keep_default_na=False)
    c40_df = _g524_pd.read_csv(c40_p, dtype=str, keep_default_na=False)
    sub_df = _g524_pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    froz = _g524_pd.read_parquet(froz_p)

    mids_sub = sub_df['molecule_id'].astype(str).tolist()
    if c25_df['molecule_id'].astype(str).tolist() != mids_sub:
        raise RuntimeError('[gated524] molecule_id mismatch between c25 snapshot and submission.csv')
    if c40_df['molecule_id'].astype(str).tolist() != mids_sub:
        raise RuntimeError('[gated524] molecule_id mismatch between c40 snapshot and submission.csv')

    gate_mids = set()
    for mid, grp in froz.groupby('molecule_id', sort=False):
        e2_min = grp['engine2_rank'].dropna().min() if grp['engine2_rank'].notna().any() else 999
        lib_mx = grp['library_max'].dropna().max() if grp['library_max'].notna().any() else 0.0
        if e2_min == 1 or lib_mx >= 0.62:
            gate_mids.add(str(mid))

    c25_map = dict(zip(c25_df['molecule_id'].astype(str), c25_df['smiles']))
    c40_map = dict(zip(c40_df['molecule_id'].astype(str), c40_df['smiles']))

    out_rows = []
    n_c25, n_c40 = 0, 0
    for mid in mids_sub:
        use_c25 = mid in gate_mids
        smi_str = c25_map[mid] if use_c25 else c40_map[mid]
        toks = [t.strip() for t in smi_str.split(';') if t.strip()][:25]
        if not (1 <= len(toks) <= 25):
            raise RuntimeError(f'[gated524] invalid candidate count {len(toks)} for molecule_id={mid}')
        out_rows.append({'molecule_id': mid, 'smiles': ';'.join(toks)})
        if use_c25:
            n_c25 += 1
        else:
            n_c40 += 1

    out_df = _g524_pd.DataFrame(out_rows)
    out_df.to_csv(sub_p, index=False)
    audit = {'status': 'ok', 'n_total': len(out_df), 'n_c25': n_c25, 'n_c40': n_c40, 'gate': 'e2==1 | lib>=0.62'}
    (work / 'gated524_audit.json').write_text(_g524_json.dumps(audit, indent=2))
    print(f'[gated524] {audit}', flush=True)
    return audit

if __name__ == '__main__' or 'ROOT' in globals() or _G524Path('/kaggle/working/submission.csv').is_file():
    if _G524Path('/kaggle/working/submission_c25_snapshot.csv').is_file():
        _gated524_apply()
