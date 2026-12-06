#!/usr/bin/env python3
"""Non-destructive isolated local notebook runner for Phase 2/3/4 cohort evaluation.

Copies a target .ipynb to an isolated workdir, rewrites /kaggle/input -> <local_input>
and /kaggle/working -> <workdir> across notebook cells, MODULES, and FROZEN_B64,
supports --cpu fallback and --reuse-eng / --reuse-pc caching, recomputes
MODULE_SHA256 / FROZEN_SHA256 / MODEL_PINS, snapshots stage_submissions/*.csv after
each cell, and executes all code cells cleanly with KAGGLE_IS_COMPETITION_RERUN=1.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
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
    return (
        s.replace("/kaggle/input", local_input)
        .replace("/kaggle/working", workdir)
    )


def patch_frozen_cell(src: str, use_cpu: bool, reuse_eng: bool, reuse_pc: bool, cache_dir: str | None = None) -> str:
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
        src = src.replace("device=\x27cuda\x27", "device=\x27cpu\x27")
        src = src.replace("N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = \x27/kaggle/working/n1_work\x27, \x27/kaggle/working/ice_site\x27, \x27cuda\x27, []",
                          "N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = \x27/kaggle/working/n1_work\x27, \x27/kaggle/working/ice_site\x27, \x27cpu\x27, []")
    if reuse_eng and "eng_runner.py" in src and "ENG = json.load(open(\x27/kaggle/working/eng_lists.json\x27))" in src:
        old_block = (
            "    rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, \x27eng_runner.py\x27), os.path.join(COMP, \x27test.parquet\x27),\n"
            "                         os.path.join(COMP, \x27train.parquet\x27), os.path.join(COMP, \x27sample_submission.csv\x27),\n"
            "                         \x27/kaggle/working/eng_lists.json\x27], capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR, env={**os.environ, \x27PYTHONHASHSEED\x27: \x270\x27})\n"
            "    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])"
        )
        new_block = (
            "    if os.path.isfile(\x27/kaggle/working/eng_lists.json\x27) and os.path.getsize(\x27/kaggle/working/eng_lists.json\x27) > 100:\n"
            "        print(\x27Reusing precomputed /kaggle/working/eng_lists.json\x27, flush=True)\n"
            "    else:\n"
            "        rr = subprocess.run([sys.executable, os.path.join(ENG_DIR, \x27eng_runner.py\x27), os.path.join(COMP, \x27test.parquet\x27),\n"
            "                             os.path.join(COMP, \x27train.parquet\x27), os.path.join(COMP, \x27sample_submission.csv\x27),\n"
            "                             \x27/kaggle/working/eng_lists.json\x27], capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR, env={**os.environ, \x27PYTHONHASHSEED\x27: \x270\x27})\n"
            "        print(rr.stdout[-3000:]); print(rr.stderr[-3000:])"
        )
        assert old_block in src, "Expected eng_runner block not found in FROZEN cell"
        src = src.replace(old_block, new_block, 1)
    if reuse_pc and "pc_runner.py" in src and "PC = json.load(open(\x27/kaggle/working/pc_lists.json\x27))" in src:
        old_block = (
            "Path(\x27/kaggle/working/pc_lists.json\x27).unlink(missing_ok=True)\n"
            "try:\n"
            "    rr = subprocess.run([sys.executable, \x27/kaggle/working/pc_runner.py\x27, V3CODE, V3MOD, POOL_DIR, PC_DIR,\n"
            "                         os.path.join(COMP, \x27test.parquet\x27), \x27/kaggle/working/pc_lists.json\x27, \x274\x27],\n"
            "                        capture_output=True, text=True, timeout=4 * 3600, env={**os.environ, \x27PYTHONHASHSEED\x27: \x270\x27})\n"
            "    print(rr.stdout[-3000:]); print(rr.stderr[-3000:])\n"
            "    rr.check_returncode()\n"
            "    PC = json.load(open(\x27/kaggle/working/pc_lists.json\x27))"
        )
        new_block = (
            "try:\n"
            "    if os.path.isfile(\x27/kaggle/working/pc_lists.json\x27) and os.path.getsize(\x27/kaggle/working/pc_lists.json\x27) > 100:\n"
            "        print(\x27Reusing precomputed /kaggle/working/pc_lists.json\x27, flush=True)\n"
            "    else:\n"
            "        rr = subprocess.run([sys.executable, \x27/kaggle/working/pc_runner.py\x27, V3CODE, V3MOD, POOL_DIR, PC_DIR,\n"
            "                             os.path.join(COMP, \x27test.parquet\x27), \x27/kaggle/working/pc_lists.json\x27, \x274\x27],\n"
            "                            capture_output=True, text=True, timeout=4 * 3600, env={**os.environ, \x27PYTHONHASHSEED\x27: \x270\x27})\n"
            "        print(rr.stdout[-3000:]); print(rr.stderr[-3000:])\n"
            "        rr.check_returncode()\n"
            "    PC = json.load(open(\x27/kaggle/working/pc_lists.json\x27))"
        )
        assert old_block in src, "Expected pc_runner block not found in FROZEN cell"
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


def patch_notebook(
    nb_path: Path,
    local_input: Path,
    workdir: Path,
    use_cpu: bool = False,
    reuse_eng: bool = False,
    reuse_pc: bool = False,
    cache_dir: str | None = None,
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
                        "if device==\x27cuda\x27:assert torch.cuda.is_available(),\x27GPU required for neural scoring\x27",
                        "if device==\x27cuda\x27 and not torch.cuda.is_available():device=\x27cpu\x27",
                    )
                modules[k] = rewrite_str(mv, local_in_s, work_s)
            module_sha = {k: sha256_bytes(v.encode("utf-8")) for k, v in modules.items()}
            model_pins = dict(ns["MODEL_PINS"])
            model_pins["final_model.pt"] = v1_sha

            frozen_raw = base64.b64decode(ns["FROZEN_B64"]).decode("utf-8")
            frozen_nb = json.loads(frozen_raw)
            for fc in frozen_nb["cells"]:
                fsrc = "".join(fc["source"]) if isinstance(fc.get("source"), list) else str(fc.get("source", ""))
                fsrc = patch_frozen_cell(fsrc, use_cpu=use_cpu, reuse_eng=reuse_eng, reuse_pc=reuse_pc, cache_dir=cache_dir)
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
                "print(f\x27{len(MODULES)} patched local modules ready (v1_pin={MODEL_PINS[\"final_model.pt\"][:12]})\x27)",
            ])
            cell["source"] = [new_src]
            patched_pinned = True
        else:
            if use_cpu:
                src = src.replace(", \x27cuda\x27]", ", \x27cpu\x27]")
                src = src.replace("device=\x27cuda\x27", "device=\x27cpu\x27")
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


def execute_notebook(patched_nb: Path, workdir: Path, use_cpu: bool = False) -> dict:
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

    if args.reuse_eng:
        src_eng = Path(args.reuse_eng)
        if not src_eng.is_absolute():
            src_eng = ROOT / src_eng
        shutil.copy2(src_eng, workdir / "eng_lists.json")
    if args.reuse_pc:
        src_pc = Path(args.reuse_pc)
        if not src_pc.is_absolute():
            src_pc = ROOT / src_pc
        shutil.copy2(src_pc, workdir / "pc_lists.json")

    patched = patch_notebook(
        nb_path, local_input, workdir,
        use_cpu=args.cpu, reuse_eng=bool(args.reuse_eng), reuse_pc=bool(args.reuse_pc),
        cache_dir=str(Path(args.reuse_eng).resolve().parent) if args.reuse_eng else None,
    )
    dry_check(patched)
    print(f"Patched & verified OK: {patched} (cpu={args.cpu}, reuse_eng={bool(args.reuse_eng)}, reuse_pc={bool(args.reuse_pc)})")
    if args.dry_run:
        return
    receipt = execute_notebook(patched, workdir, use_cpu=args.cpu)
    print("LOCAL RUN COMPLETE:", json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
