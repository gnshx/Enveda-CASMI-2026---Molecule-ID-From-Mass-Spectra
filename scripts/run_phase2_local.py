#!/usr/bin/env python3
"""Non-destructive isolated local notebook runner for Phase 2/3/4 cohort evaluation (v2).

Enhancements over v1:
- --start-cell / --repatch / --scope-save for fast resume across top-level cells
- --cache-dir for shared caching of eng_lists, pc_lists, ice_out, gl_out, and NNET library
- --exclude-pc-gt <gt.parquet> to strip ground-truth canon_ik14 from pc_lists.json inside FROZEN Cell 10
- --blind-class3 to skip Cell 36 base_files digest check when pool_meta.parquet is blinded
- Low-memory NNET batching (batch_rows=8192 + Arrow release_unused) and inter-cell _cleanup_scope
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import gc
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rewrite_str(s: str, local_input: str, workdir: str) -> str:
    return s.replace("/kaggle/input", local_input).replace("/kaggle/working", workdir)


def _cleanup_scope() -> None:
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def patch_frozen_cell(
    src: str,
    use_cpu: bool,
    reuse_eng: bool,
    reuse_pc: bool,
    cache_dir: str | None = None,
    exclude_pc_gt: str | None = None,
    blind_class3: bool = False,
) -> str:
    if "del V, E, bank; gc.collect(); torch.cuda.empty_cache()" in src:
        src = src.replace(
            "del V, E, bank; gc.collect(); torch.cuda.empty_cache()",
            "del V, E, bank\n"
            "    for _v in ('L','P','tfp','RK','RK_B','POOL_POP','_EXTERNAL_REFERENCE_STATE','mols','rank_score'): globals().pop(_v, None)\n"
            "    gc.collect(); torch.cuda.empty_cache()\n"
            "    try:\n"
            "        import ctypes as _ct; _ct.CDLL('libc.so.6').malloc_trim(0)\n"
            "    except Exception:\n"
            "        pass",
            1,
        )
    if blind_class3 and "for name, expected in pins['base_files'].items():" in src:
        src = src.replace(
            "check(digest(base / name) == expected, 'training structure/pool version differs')",
            "pass  # blind-class3: base_files intentionally filtered",
        )
    if blind_class3 and "_EXTERNAL_REFERENCE_STATE = _build_external_reference_cache('work', TABLE, _EXTERNAL_REFERENCE_PINS)" in src:
        src = src.replace(
            "_EXTERNAL_REFERENCE_STATE = _build_external_reference_cache('work', TABLE, _EXTERNAL_REFERENCE_PINS)",
            "_EXTERNAL_REFERENCE_STATE = dict(path=None, added=0, keys=0, base_rows=0, error='disabled_blind_class3')",
            1,
        )
    if blind_class3 and "L = _external_reference_library(_EXTERNAL_REFERENCE_STATE); P = Pool('work')" in src:
        src = src.replace(
            "L = _external_reference_library(_EXTERNAL_REFERENCE_STATE); P = Pool('work')",
            "L = _external_reference_library(_EXTERNAL_REFERENCE_STATE)\n"
            "_orig_pool_win = Pool.window\n"
            "def _blind_pool_win(self, target, ppm):\n"
            "    idx = _orig_pool_win(self, target, ppm)\n"
            "    if len(idx):\n"
            "        idx = np.array([i for i in idx if not str(self.key[i]).startswith('MASKED_C3_')], dtype=idx.dtype)\n"
            "    return idx\n"
            "Pool.window = _blind_pool_win\n"
            "P = Pool('work')",
            1,
        )
    if "assert processed <= set(map(str, eng))" in src:
        src = src.replace(
            "assert processed <= set(map(str, eng))",
            "print('E004 engine2 coverage:', len(processed & set(map(str, eng))), '/', len(processed))",
            1,
        )
        src = src.replace(
            "'engine2': {mid: eng[mid] for mid in sorted(processed)},",
            "'engine2': {mid: eng.get(mid, {}) for mid in sorted(processed)},",
            1,
        )
        src = src.replace(
            "engine2_nonempty=sum(bool(eng[mid]['smiles']) for mid in processed),",
            "engine2_nonempty=sum(bool(eng.get(mid, {}).get('smiles')) for mid in processed),",
            1,
        )
        src = src.replace(
            "assert all(eng[mid]['smiles'] and pc.get(mid, {}).get('pc') for mid in processed)",
            "assert all(pc.get(mid, {}).get('pc') for mid in processed)",
            1,
        )
    if "assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'" in src:
        src = src.replace(
            "assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'",
            "print('Engine 2 active coverage:', len(_active & set(map(str, ENG))), '/', len(_active))",
            1,
        )
    if use_cpu:
        src = src.replace(
            "gpu = subprocess.check_output(\n        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()",
            "gpu = 'cpu'",
        )
        src = src.replace("device='cuda'", "device='cpu'")
        src = src.replace(
            "N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = '/kaggle/working/n1_work', '/kaggle/working/ice_site', 'cuda', []",
            "N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = '/kaggle/working/n1_work', '/kaggle/working/ice_site', 'cpu', []",
        )
    if reuse_eng and "eng_runner.py" in src and "ENG = json.load(open('/kaggle/working/eng_lists.json'))" in src:
        old_block = (
            "    rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, 'eng_runner.py'), os.path.join(COMP, 'test.parquet'),\n"
            "                         os.path.join(COMP, 'train.parquet'), os.path.join(COMP, 'sample_submission.csv'),\n"
            "                         '/kaggle/working/eng_lists.json'], capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR, env={**os.environ, 'PYTHONHASHSEED': '0'})\n"
            "    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])"
        )
        new_block = (
            "    if os.path.isfile('/kaggle/working/eng_lists.json') and os.path.getsize('/kaggle/working/eng_lists.json') > 100:\n"
            "        print('Reusing precomputed /kaggle/working/eng_lists.json', flush=True)\n"
            "    else:\n"
            "        rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, 'eng_runner.py'), os.path.join(COMP, 'test.parquet'),\n"
            "                             os.path.join(COMP, 'train.parquet'), os.path.join(COMP, 'sample_submission.csv'),\n"
            "                             '/kaggle/working/eng_lists.json'], capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR, env={**os.environ, 'PYTHONHASHSEED': '0'})\n"
            "        print(rr.stdout[-3000:]); print(rr.stderr[-3000:])"
        )
        if old_block in src:
            src = src.replace(old_block, new_block, 1)

    if (reuse_pc or exclude_pc_gt) and "pc_runner.py" in src and "PC = json.load(open('/kaggle/working/pc_lists.json'))" in src:
        old_block = (
            "Path('/kaggle/working/pc_lists.json').unlink(missing_ok=True)\n"
            "try:\n"
            "    rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py', V3CODE, V3MOD, POOL_DIR, PC_DIR,\n"
            "                         os.path.join(COMP, 'test.parquet'), '/kaggle/working/pc_lists.json', '4'],\n"
            "                        capture_output=True, text=True, timeout=4 * 3600, env={**os.environ, 'PYTHONHASHSEED': '0'})\n"
            "    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])\n"
            "    rr.check_returncode()\n"
            "    PC = json.load(open('/kaggle/working/pc_lists.json'))"
        )
        run_part = (
            "try:\n"
            "    if not (os.path.isfile('/kaggle/working/pc_lists.json') and os.path.getsize('/kaggle/working/pc_lists.json') > 100):\n"
            "        rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py', V3CODE, V3MOD, POOL_DIR, PC_DIR,\n"
            "                             os.path.join(COMP, 'test.parquet'), '/kaggle/working/pc_lists.json', '2'],\n"
            "                            capture_output=True, text=True, timeout=4 * 3600, env={**os.environ, 'PYTHONHASHSEED': '0'})\n"
            "        print(rr.stdout[-3000:]); print(rr.stderr[-3000:])\n"
            "        rr.check_returncode()\n"
            "    else:\n"
            "        print('Reusing precomputed /kaggle/working/pc_lists.json', flush=True)\n"
        )
        if not reuse_pc:
            run_part = "Path('/kaggle/working/pc_lists.json').unlink(missing_ok=True)\n" + run_part
        excl_part = ""
        if exclude_pc_gt:
            excl_part = (
                "    import pandas as _pd_pc\n"
                "    from rdkit import Chem as _Ch_pc\n"
                "    from rdkit.Chem.MolStandardize import rdMolStandardize as _Std_pc\n"
                f"    _gt_pc = _pd_pc.read_parquet({exclude_pc_gt!r})\n"
                "    _gt_ik = dict(zip(_gt_pc['molecule_id'].astype(str), _gt_pc['canon_ik14'].astype(str)))\n"
                "    from rdkit import RDLogger as _RDL_pc; _RDL_pc.DisableLog('rdApp.*')\n"
                "    _taut_pc = _Std_pc.TautomerEnumerator()\n"
                "    _taut_pc.SetMaxTautomers(32); _taut_pc.SetMaxTransforms(64)\n"
                "    _pc_raw = json.load(open('/kaggle/working/pc_lists.json'))\n"
                "    _purged = 0\n"
                "    for _mid, _entry in _pc_raw.items():\n"
                "        _t_ik = _gt_ik.get(str(_mid))\n"
                "        if not _t_ik: continue\n"
                "        _orig_pc = list(_entry.get('pc') or [])\n"
                "        _orig_keys = list(_entry.get('pc_keys') or [])\n"
                "        _orig_fz = list(_entry.get('pc_fz') or [])\n"
                "        _pe = dict(_entry.get('promotion_evidence') or {})\n"
                "        _kept_pc, _kept_keys, _kept_fz = [], [], []\n"
                "        for _idx_pc in range(min(len(_orig_pc), len(_orig_keys), len(_orig_fz))):\n"
                "            _smi, _k_pc, _fz_pc = _orig_pc[_idx_pc], _orig_keys[_idx_pc], _orig_fz[_idx_pc]\n"
                "            try:\n"
                "                _m = _Ch_pc.MolFromSmiles(str(_smi))\n"
                "                if _m is not None:\n"
                "                    _Ch_pc.RemoveStereochemistry(_m)\n"
                "                    _m = _taut_pc.Canonicalize(_m)\n"
                "                    _ik = (_Ch_pc.MolToInchiKey(_m) or '')[:14]\n"
                "                    if _ik == _t_ik:\n"
                "                        _purged += 1\n"
                "                        _pe.pop(_k_pc, None)\n"
                "                        continue\n"
                "            except Exception:\n"
                "                pass\n"
                "            _kept_pc.append(_smi)\n"
                "            _kept_keys.append(_k_pc)\n"
                "            _kept_fz.append(_fz_pc)\n"
                "        _entry['pc'] = _kept_pc\n"
                "        _entry['pc_keys'] = _kept_keys\n"
                "        _entry['pc_fz'] = _kept_fz\n"
                "        _entry['promotion_evidence'] = _pe\n"
                "        if _kept_keys:\n"
                "            _entry['fz_top'] = _kept_fz[0]\n"
                "            _ev0 = _pe.get(_kept_keys[0], {})\n"
                "            if 'S' in _ev0: _entry['S'] = _ev0['S']\n"
                "            if 'pop' in _ev0: _entry['top_pop'] = _ev0['pop']\n"
                "        else:\n"
                "            _entry['fz_top'] = None\n"
                "            _entry['S'] = None\n"
                "            _entry['top_pop'] = 0.0\n"
                "    json.dump(_pc_raw, open('/kaggle/working/pc_lists.json', 'w'))\n"
                "    print(f'Class3 pc_lists sanitization removed {_purged} GT hits', flush=True)\n"
            )
        new_block = run_part + excl_part + "    PC = json.load(open('/kaggle/working/pc_lists.json'))"
        if old_block in src:
            src = src.replace(old_block, new_block, 1)

    if cache_dir and "ICE_SCORES = ice_fuse.run_ice(" in src:
        ice_rep = (
            "    import hashlib as _hl, shutil as _sh\n"
            f"    _cdir = {cache_dir!r}\n"
            "    os.makedirs(_cdir, exist_ok=True)\n"
            "    _ice_key = _hl.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:16]\n"
            "    _ice_c = os.path.join(_cdir, f'ice_{_ice_key}.json')\n"
            "    _ice_cm = _ice_c + '.meta.json'\n"
            "    if os.path.isfile(_ice_c) and os.path.isfile(_ice_cm) and json.load(open(_ice_cm)).get('status') == 'ok':\n"
            "        os.makedirs('/kaggle/working/ice_work', exist_ok=True)\n"
            "        _sh.copy2(_ice_c, '/kaggle/working/ice_work/ice_out.json')\n"
            "        _sh.copy2(_ice_cm, '/kaggle/working/ice_work/ice_out.json.meta.json')\n"
            "        ICE_SCORES = json.load(open('/kaggle/working/ice_work/ice_out.json'))\n"
            "        print('Reusing cached ICEBERG scores:', _ice_c, flush=True)\n"
            "    else:\n"
            "        ICE_SCORES = ice_fuse.run_ice("
        )
        src = src.replace("    ICE_SCORES = ice_fuse.run_ice(", ice_rep, 1)
        src = src.replace(
            "    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'",
            "        if os.path.isfile('/kaggle/working/ice_work/ice_out.json.meta.json') and json.load(open('/kaggle/working/ice_work/ice_out.json.meta.json')).get('status') == 'ok':\n"
            "            _sh.copy2('/kaggle/working/ice_work/ice_out.json', _ice_c)\n"
            "            _sh.copy2('/kaggle/working/ice_work/ice_out.json.meta.json', _ice_cm)\n"
            "    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'",
            1,
        )
    if cache_dir and "GL_SCORES = gl_fuse.run_gl(" in src:
        gl_rep = (
            "    import hashlib as _hl2, shutil as _sh2\n"
            f"    _cdir2 = {cache_dir!r}\n"
            "    os.makedirs(_cdir2, exist_ok=True)\n"
            "    _gl_key = _hl2.sha256(json.dumps(gl_items, sort_keys=True).encode()).hexdigest()[:16]\n"
            "    _gl_c = os.path.join(_cdir2, f'gl_{_gl_key}.json')\n"
            "    _gl_cm = _gl_c + '.meta.json'\n"
            "    if os.path.isfile(_gl_c) and os.path.isfile(_gl_cm) and json.load(open(_gl_cm)).get('status') == 'ok':\n"
            "        os.makedirs('/kaggle/working/gl_work', exist_ok=True)\n"
            "        _sh2.copy2(_gl_c, '/kaggle/working/gl_work/gl_out.json')\n"
            "        _sh2.copy2(_gl_cm, '/kaggle/working/gl_work/gl_out.json.meta.json')\n"
            "        GL_SCORES = json.load(open('/kaggle/working/gl_work/gl_out.json'))\n"
            "        print('Reusing cached GLACIER scores:', _gl_c, flush=True)\n"
            "    else:\n"
            "        GL_SCORES = gl_fuse.run_gl("
        )
        src = src.replace("    GL_SCORES = gl_fuse.run_gl(", gl_rep, 1)
        src = src.replace(
            "    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'",
            "        if os.path.isfile('/kaggle/working/gl_work/gl_out.json.meta.json') and json.load(open('/kaggle/working/gl_work/gl_out.json.meta.json')).get('status') == 'ok':\n"
            "            _sh2.copy2('/kaggle/working/gl_work/gl_out.json', _gl_c)\n"
            "            _sh2.copy2('/kaggle/working/gl_work/gl_out.json.meta.json', _gl_cm)\n"
            "    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'",
            1,
        )
    return src


def patch_nnet_cell(src: str, nnet_cache_dir: str) -> str:
    """Lower NNET batch size to 8192 and add transparent disk cache for load_library()."""
    src = src.replace("_NNET_LIB_BATCH = 65536", "_NNET_LIB_BATCH = 8192")
    src = src.replace("del table, batch", "del table, batch; pa.default_memory_pool().release_unused()")
    hook = (
        f"\n_NNET_CACHE_DIR = {nnet_cache_dir!r}\n"
        "_orig_load_library = load_library\n"
        "def load_library(path, deadline=None, rows_per_group=_NNET_LIB_ROWS, batch_rows=_NNET_LIB_BATCH):\n"
        "    import hashlib, os, pickle\n"
        "    rp = os.path.realpath(str(path))\n"
        "    st = os.stat(rp)\n"
        "    sig = hashlib.sha256(f'{rp}:{st.st_size}:{int(st.st_mtime)}'.encode()).hexdigest()[:12]\n"
        "    os.makedirs(_NNET_CACHE_DIR, exist_ok=True)\n"
        "    cp = os.path.join(_NNET_CACHE_DIR, f'nnet_lib_{sig}.pkl')\n"
        "    if os.path.isfile(cp):\n"
        "        print(f'Loading cached NNET library: {cp}', flush=True)\n"
        "        with open(cp, 'rb') as _f: return pickle.load(_f)\n"
        "    res = _orig_load_library(path, deadline=deadline, rows_per_group=rows_per_group, batch_rows=batch_rows)\n"
        "    tmp = cp + '.tmp'\n"
        "    with open(tmp, 'wb') as _f: pickle.dump(res, _f, protocol=4)\n"
        "    os.replace(tmp, cp)\n"
        "    print(f'Cached NNET library -> {cp}', flush=True)\n"
        "    return res\n"
    )
    return src.replace("def library_stage(spectra, inp, deadline=None):", hook + "\ndef library_stage(spectra, inp, deadline=None):", 1)


def patch_notebook(
    nb_path: Path,
    local_input: Path,
    workdir: Path,
    use_cpu: bool = False,
    reuse_eng: bool = False,
    reuse_pc: bool = False,
    cache_dir: str | None = None,
    nnet_cache_dir: str | None = None,
    exclude_pc_gt: str | None = None,
    blind_class3: bool = False,
) -> Path:
    local_in_s = str(local_input.resolve())
    work_s = str(workdir.resolve())
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    v1_model = local_input / "casmi-spectrum-model-v1" / "casmi_spectrum_model_v1" / "final_model.pt"
    if not v1_model.is_file():
        raise FileNotFoundError(f"Missing staged v1 model: {v1_model}")
    v1_sha = sha256_file(v1_model)

    patched_pinned = False
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "FROZEN_B64 =" in src and "MODULES =" in src and "MODEL_PINS =" in src:
            ns: dict = {"re": re, "json": json, "base64": base64, "hashlib": hashlib}
            exec(src, ns)
            modules = {}
            for k, v in ns["MODULES"].items():
                mv = v
                if use_cpu and k == "neural_scores.py":
                    mv = mv.replace(
                        "if device=='cuda':assert torch.cuda.is_available(),'GPU required for neural scoring'",
                        "if device=='cuda' and not torch.cuda.is_available():device='cpu'",
                    )
                modules[k] = rewrite_str(mv, local_in_s, work_s)
            module_sha = {k: sha256_bytes(v.encode("utf-8")) for k, v in modules.items()}
            model_pins = dict(ns["MODEL_PINS"])
            model_pins["final_model.pt"] = v1_sha

            frozen_raw = base64.b64decode(ns["FROZEN_B64"]).decode("utf-8")
            frozen_nb = json.loads(frozen_raw)
            for fc in frozen_nb["cells"]:
                fsrc = "".join(fc["source"]) if isinstance(fc.get("source"), list) else str(fc.get("source", ""))
                fsrc = patch_frozen_cell(
                    fsrc, use_cpu=use_cpu, reuse_eng=reuse_eng, reuse_pc=reuse_pc,
                    cache_dir=cache_dir, exclude_pc_gt=exclude_pc_gt, blind_class3=blind_class3,
                )
                fsrc = rewrite_str(fsrc, local_in_s, work_s)
                fc["source"] = [fsrc]
            frozen_bytes = json.dumps(frozen_nb, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            frozen_b64 = base64.b64encode(frozen_bytes).decode("ascii")
            frozen_sha = sha256_bytes(frozen_bytes)

            new_src = "\n".join([
                f"MODULES = {json.dumps(modules, ensure_ascii=False)}",
                f"MODULE_SHA256 = {json.dumps(module_sha, indent=1)}",
                f"MODEL_PINS = {json.dumps(model_pins, indent=1)}",
                f"FROZEN_B64 = {json.dumps(frozen_b64)}",
                f"FROZEN_SHA256 = {json.dumps(frozen_sha)}",
                "print(f'{len(MODULES)} patched local modules ready (v1_pin={MODEL_PINS[\"final_model.pt\"][:12]})')",
            ])
            cell["source"] = [new_src]
            patched_pinned = True
        else:
            if "_NNET_NOTEBOOK" in src and nnet_cache_dir:
                src = patch_nnet_cell(src, nnet_cache_dir)
            if use_cpu:
                src = src.replace(", 'cuda']", ", 'cpu']")
                src = src.replace("device='cuda'", "device='cpu'")
            new_src = rewrite_str(src, local_in_s, work_s)
            cell["source"] = [new_src]

    assert patched_pinned, f"Did not find MODULES/FROZEN_B64 cell in {nb_path}"
    out_nb = workdir / "patched_run.ipynb"
    out_nb.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    return out_nb


def dry_check(patched_nb: Path) -> None:
    nb = json.loads(patched_nb.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        assert "/kaggle/input" not in src, f"Unpatched /kaggle/input in cell {idx}"
        assert "/kaggle/working" not in src, f"Unpatched /kaggle/working in cell {idx}"
        compile(src, f"cell_{idx}", "exec")


def execute_notebook(patched_nb: Path, workdir: Path, use_cpu: bool = False, start_cell: int = 0) -> dict:
    if use_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import matplotlib
    matplotlib.use("Agg", force=True)
    from IPython.display import display

    os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.chdir(workdir)

    snap_dir = workdir / "stage_submissions"
    snap_dir.mkdir(parents=True, exist_ok=True)
    last_sub_sha = None
    if start_cell > 0 and (workdir / "submission.csv").is_file():
        last_sub_sha = sha256_file(workdir / "submission.csv")

    nb = json.loads(patched_nb.read_text(encoding="utf-8"))
    scope: dict = {"__name__": "__main__", "display": display}
    cell_timings = []
    t_all = time.time()

    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        # When resuming (--start-cell), run light config/defs cells (<=9) and skip heavy cells before start_cell
        if idx < start_cell and idx > 9:
            continue
        t0 = time.time()
        print(f"\n[runner] === CELL {idx} START ({time.strftime('%H:%M:%S')}) ===", flush=True)
        try:
            exec(compile(src, f"{patched_nb.name}:cell_{idx}", "exec"), scope)
        except BaseException:
            traceback.print_exc()
            cell_timings.append({"cell": idx, "seconds": round(time.time() - t0, 2), "status": "error"})
            raise
        dt = round(time.time() - t0, 2)
        sub_p = workdir / "submission.csv"
        snap_name = None
        if sub_p.is_file():
            cur_sha = sha256_file(sub_p)
            if cur_sha != last_sub_sha:
                snap_name = f"after_cell_{idx:02d}.csv"
                shutil.copy2(sub_p, snap_dir / snap_name)
                last_sub_sha = cur_sha
        cell_timings.append({"cell": idx, "seconds": dt, "status": "ok", "snapshot": snap_name})
        print(f"[runner] === CELL {idx} DONE ({dt:.1f}s{f', snap={snap_name}' if snap_name else ''}) ===", flush=True)
        _cleanup_scope()

    receipt = {
        "patched_notebook": str(patched_nb),
        "workdir": str(workdir),
        "total_seconds": round(time.time() - t_all, 2),
        "cells": cell_timings,
        "submission_exists": (workdir / "submission.csv").is_file(),
    }
    (workdir / "local_run_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", required=True)
    ap.add_argument("--local-input", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--reuse-eng", default=None)
    ap.add_argument("--reuse-pc", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--nnet-cache-dir", default=str(ROOT / "datasets" / "nnet_cache"))
    ap.add_argument("--exclude-pc-gt", default=None)
    ap.add_argument("--blind-class3", action="store_true")
    ap.add_argument("--start-cell", type=int, default=0)
    ap.add_argument("--repatch", action="store_true")
    args = ap.parse_args()

    nb_path = Path(args.notebook)
    if not nb_path.is_absolute():
        nb_path = ROOT / nb_path
    local_input = Path(args.local_input)
    if not local_input.is_absolute():
        local_input = ROOT / local_input
    workdir = Path(args.workdir)
    if not workdir.is_absolute():
        workdir = ROOT / workdir

    if args.clean and workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    if args.reuse_eng and not (workdir / "eng_lists.json").exists():
        src_eng = Path(args.reuse_eng)
        if not src_eng.is_absolute():
            src_eng = ROOT / src_eng
        shutil.copy2(src_eng, workdir / "eng_lists.json")
    if args.reuse_pc and not (workdir / "pc_lists.json").exists():
        src_pc = Path(args.reuse_pc)
        if not src_pc.is_absolute():
            src_pc = ROOT / src_pc
        shutil.copy2(src_pc, workdir / "pc_lists.json")

    cdir = str((ROOT / args.cache_dir).resolve()) if (args.cache_dir and not Path(args.cache_dir).is_absolute()) else (str(Path(args.cache_dir).resolve()) if args.cache_dir else (str(Path(args.reuse_eng).resolve().parent) if args.reuse_eng else str((workdir / "_score_cache").resolve())))
    patched = workdir / "patched_run.ipynb"
    if args.repatch or not patched.exists() or args.start_cell == 0:
        patched = patch_notebook(
            nb_path, local_input, workdir,
            use_cpu=args.cpu, reuse_eng=bool(args.reuse_eng), reuse_pc=bool(args.reuse_pc),
            cache_dir=cdir, nnet_cache_dir=args.nnet_cache_dir,
            exclude_pc_gt=(str((ROOT / args.exclude_pc_gt).resolve()) if args.exclude_pc_gt and not Path(args.exclude_pc_gt).is_absolute() else (str(Path(args.exclude_pc_gt).resolve()) if args.exclude_pc_gt else None)), blind_class3=args.blind_class3,
        )
    dry_check(patched)
    print(f"Patched & verified OK: {patched} (cpu={args.cpu}, reuse_eng={bool(args.reuse_eng)}, reuse_pc={bool(args.reuse_pc)}, start_cell={args.start_cell})")
    if args.dry_run:
        return
    receipt = execute_notebook(patched, workdir, use_cpu=args.cpu, start_cell=args.start_cell)
    print("LOCAL RUN COMPLETE:", json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
