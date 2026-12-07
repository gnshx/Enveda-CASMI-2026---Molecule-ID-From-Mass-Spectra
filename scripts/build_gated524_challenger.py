#!/usr/bin/env python3
"""Package & verify the Gated-0.524 challenger on top of omer_0524_unpacked.ipynb.

Routing rule (measured on Pure-NP Class 1/2/3):
  - If engine2_rank == 1 or library_max >= 0.62 -> use Cell 25 snapshot (pre-VT0/AN2/ICE+GL)
  - Else -> use Cell 40 snapshot (post-H1N1 ICE+GL, pre-AS355)

Strict safety invariants (no silent fallback):
  - Both snapshots (`submission_c25_snapshot.csv`, `submission_c40_snapshot.csv`) and
    `frozen_candidate_evidence.parquet` MUST exist and match `submission.csv` molecule_ids.
  - Every molecule MUST have 1..25 non-empty SMILES.
"""
from __future__ import annotations

import json
import py_compile
import sys
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_phase3_cohorts import score_submission  # noqa: E402

SNAP_C25_CODE = """
# ===== GATED-0524 SNAPSHOT (POST-CELL-25, PRE-VT0/AN2/ICE+GL) =====
from pathlib import Path as _G524Path
import shutil as _g524_sh
_g524_work = _G524Path(ROOT) if 'ROOT' in globals() else _G524Path('/kaggle/working')
_g524_sub = _g524_work / 'submission.csv'
assert _g524_sub.is_file(), f'[gated524] missing {_g524_sub} at Cell 25'
_g524_sh.copy2(_g524_sub, _g524_work / 'submission_c25_snapshot.csv')
print('[gated524] saved submission_c25_snapshot.csv', flush=True)
""".strip()

SNAP_C40_CODE = """
# ===== GATED-0524 SNAPSHOT (POST-CELL-40, PRE-AS355) =====
from pathlib import Path as _G524Path
import shutil as _g524_sh
_g524_work = _G524Path(ROOT) if 'ROOT' in globals() else _G524Path('/kaggle/working')
_g524_sub = _g524_work / 'submission.csv'
assert _g524_sub.is_file(), f'[gated524] missing {_g524_sub} at Cell 40'
_g524_sh.copy2(_g524_sub, _g524_work / 'submission_c40_snapshot.csv')
print('[gated524] saved submission_c40_snapshot.csv', flush=True)
""".strip()

GATED_CELL_CODE = """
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
""".strip()


def build_notebook() -> Path:
    src_nb = ROOT / "public_baselines/omer_0524/casmi26-lb-0-524-rerank-only-where-it-helps.ipynb"
    out_nb = ROOT / "experiments/phase4_runs/gated524_challenger.ipynb"
    cell_py = ROOT / "experiments/phase4_runs/gated524_cell.py"

    cell_py.write_text(GATED_CELL_CODE + "\n")
    py_compile.compile(str(cell_py), doraise=True)

    nb = nbformat.read(src_nb, as_version=4)
    # Append snapshot saves into cells 25 and 40, and add final router cell
    nb.cells[25].source = nb.cells[25].source.rstrip() + "\n\n" + SNAP_C25_CODE + "\n"
    nb.cells[40].source = nb.cells[40].source.rstrip() + "\n\n" + SNAP_C40_CODE + "\n"
    nb.cells.append(nbformat.v4.new_code_cell(GATED_CELL_CODE))
    nbformat.write(nb, out_nb)
    return out_nb


def verify_parity() -> None:
    ns: dict = {}
    exec(compile(GATED_CELL_CODE, "gated524_cell.py", "exec"), ns)
    apply_fn = ns["_gated524_apply"]

    for cohort, w514, w524 in [
        ("np_c1", "experiments/phase4_runs/np_c1_0514", "experiments/phase4_runs/np_c1_0524"),
        ("np_c2", "experiments/phase4_runs/np_c2_0514", "experiments/phase4_runs/np_c2_0524"),
        ("np_c3", "experiments/phase4_runs/np_c3_0514", "experiments/phase4_runs/np_c3_0524"),
    ]:
        w = ROOT / w524
        # Stage snapshots cleanly from existing run artifacts without altering original submission.csv
        c25_src = w / "stage_submissions/after_cell_25.csv"
        c40_src = w / "stage_submissions/after_cell_40.csv"
        if not c40_src.is_file():
            c40_src = w / "submission.csv"
        (w / "submission_c25_snapshot.csv").write_text(c25_src.read_text())
        (w / "submission_c40_snapshot.csv").write_text(c40_src.read_text())
        froz_dst = w / "frozen_candidate_evidence.parquet"
        froz_existed = froz_dst.is_file()
        if not froz_existed:
            froz_dst.write_bytes((ROOT / w514 / "frozen_candidate_evidence.parquet").read_bytes())

        orig_sub = (w / "submission.csv").read_text()
        try:
            audit = apply_fn(str(w))
            gt = pd.read_parquet(ROOT / f"data/phase4_np_lockbox/{cohort}/ground_truth.parquet")
            res = score_submission(w / "submission.csv", gt)
            print(f"[parity] {cohort}: mrr25={res['mrr25']:.6f} r1={res['r1']:.4f} r25={res['r25']:.4f} audit={audit}")
        finally:
            (w / "submission.csv").write_text(orig_sub)
            (w / "submission_c25_snapshot.csv").unlink(missing_ok=True)
            (w / "submission_c40_snapshot.csv").unlink(missing_ok=True)
            (w / "gated524_audit.json").unlink(missing_ok=True)
            if not froz_existed:
                froz_dst.unlink(missing_ok=True)


if __name__ == "__main__":
    out_nb = build_notebook()
    print(f"Built & validated: {out_nb}")
    verify_parity()
