#!/usr/bin/env python3
"""Package final winning challenger notebook (kozykappa_0514 + V53-S + V54) for lockbox & Kaggle."""
from __future__ import annotations

import argparse
import ast
import base64
import json
import lzma
from pathlib import Path


def make_code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def _compress_literal_assignments(src: str) -> str:
    """Losslessly compress large base64/text literals so total .ipynb stays << 1 MB Kaggle limit."""
    out_lines = []
    for line in src.splitlines():
        if line.startswith("FROZEN_B64 = "):
            orig_b64 = ast.literal_eval(line.split(" = ", 1)[1])
            raw = base64.b64decode(orig_b64)
            comp = base64.b64encode(lzma.compress(raw, preset=9)).decode("ascii")
            rebuilt_expr = f"__import__('base64').b64encode(__import__('lzma').decompress(__import__('base64').b64decode({comp!r}))).decode('ascii')"
            assert eval(rebuilt_expr) == orig_b64
            out_lines.append(f"FROZEN_B64 = {rebuilt_expr}")
        elif line.startswith("_V54_LGB_STR = "):
            orig_str = ast.literal_eval(line.split(" = ", 1)[1])
            comp = base64.b64encode(lzma.compress(orig_str.encode("utf-8"), preset=9)).decode("ascii")
            rebuilt_expr = f"__import__('lzma').decompress(__import__('base64').b64decode({comp!r})).decode('utf-8')"
            assert eval(rebuilt_expr) == orig_str
            out_lines.append(f"_V54_LGB_STR = {rebuilt_expr}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ipynb", required=True)
    ap.add_argument("--base-meta", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--v54-cell-py", default=None)
    ap.add_argument("--v55-cell-py", default=None)
    ap.add_argument("--vt-adaptive-json", default=None)
    ap.add_argument("--vt-score-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(Path(args.base_ipynb).read_text(encoding="utf-8"))

    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        s = "".join(c.get("source", []))
        changed = False
        if "FROZEN_B64 = " in s:
            s = _compress_literal_assignments(s)
            changed = True
        if args.vt_score_only:
            old_vt = "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}"
            new_vt = "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'cmp1': True}  # V53-S score-only"
            if old_vt in s:
                s = s.replace(old_vt, new_vt, 1)
                changed = True
        if changed:
            c["source"] = [line + "\n" for line in s.splitlines()]

    if args.vt_score_only:
        assert any("# V53-S score-only" in "".join(c.get("source", [])) for c in nb["cells"]), "VT_RULE patch missing"
        print("Patched Cell 27 VT_RULE -> V53-S score-only")

    for py_path in (args.v54_cell_py, args.v55_cell_py):
        if py_path and Path(py_path).is_file():
            src = _compress_literal_assignments(Path(py_path).read_text(encoding="utf-8"))
            compile(src, py_path, "exec")
            nb["cells"].append(make_code_cell(src))

    nb_name = f"{args.slug.split('/')[-1]}.ipynb"
    nb_path = out_dir / nb_name
    payload = json.dumps(nb, separators=(",", ":"), ensure_ascii=False)
    nb_path.write_text(payload, encoding="utf-8")
    nb_bytes = nb_path.stat().st_size
    assert nb_bytes < 1_000_000, f"Notebook too large for Kaggle API ({nb_bytes} bytes)"

    meta = json.loads(Path(args.base_meta).read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    meta["id"] = args.slug
    meta["title"] = args.title
    meta["code_file"] = nb_name
    meta["is_private"] = True
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Packaged Kaggle challenger -> {nb_path} ({len(nb['cells'])} cells, {nb_bytes} bytes)")


if __name__ == "__main__":
    main()
