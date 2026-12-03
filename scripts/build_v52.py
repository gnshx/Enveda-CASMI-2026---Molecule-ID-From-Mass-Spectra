#!/usr/bin/env python3
"""Build deploy_kernel_v52 from public_baselines/ozertuu_peaks (0.511).

Adds:
1. Snapshot of cell 19 (FR 3-25) -> submission_c19.csv inside workdir.
2. V52 Complementary Fusion + Class-3-Safe VT0 (fill=[8, 14], kmax=1):
   - Fuses submission_c19.csv (w=0.5) and submission_before_vt.csv (w=0.5) via RRF (k=6.0),
     locking rank 1 of submission_before_vt.csv.
   - Reuses the already-computed vt_lists.json from cell 25 (zero extra VT0 compute!)
     and merges with fill=[8, 14] instead of [3, 8] so Class 3 virtual insertion stays
     active without displacing high-confidence Class 2 ranks 3-7.
   - Fails closed: keeps cell 25's 0.511 submission.csv if any invariant fails.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "public_baselines" / "ozertuu_peaks"
DST_DIR = ROOT / "deploy_kernel_v52"
NB_NAME = "casmi26-v52-complementary-fusion.ipynb"

DST_DIR.mkdir(parents=True, exist_ok=True)
nb = json.loads((SRC_DIR / "casmi26-from-peaks-to-structures.ipynb").read_text(encoding="utf-8"))

# 1. Inject snapshot of cell 19 -> submission_c19.csv at end of cell 19 (FR 3-25)
c19_src = "".join(nb["cells"][19]["source"])
snap_code = (
    "\n# --- V52 hook: preserve FR 3-25 checkpoint for complementary fusion ---\n"
    "import shutil as _v52_shutil, os as _v52_os\n"
    "_v52_sub = _v52_os.path.join('/kaggle/working', 'submission.csv')\n"
    "if _v52_os.path.isfile(_v52_sub):\n"
    "    _v52_shutil.copy2(_v52_sub, _v52_os.path.join('/kaggle/working', 'submission_c19.csv'))\n"
)
nb["cells"][19]["source"] = [c19_src + snap_code]

# 2. Save vt_lists.json cleanly in cell 25 (already saved as vt_lists.json when run, let's ensure R is saved before merge)
c25_src = "".join(nb["cells"][25]["source"])
assert "res.to_csv(sub_path + '.vt_tmp', index=False)" in c25_src, "Expected VT write line not found"
c25_src = c25_src.replace(
    "    sub.to_csv(os.path.join(work, 'submission_before_vt.csv'), index=False)",
    "    sub.to_csv(os.path.join(work, 'submission_before_vt.csv'), index=False)\n"
    "    json.dump(R, open(os.path.join(work, 'v52_vt_cache.json'), 'w'))\n"
    "    json.dump(None if strat is None else sorted(map(str, strat)), open(os.path.join(work, 'v52_vt_strat.json'), 'w'))",
    1,
)
nb["cells"][25]["source"] = [c25_src]

# 3. Append V52 Complementary Fusion + Class-3-Safe VT0 cell
v52_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# ===== CASMI V52: Complementary Stage Fusion (c19+c24) + Class-3-Safe VT0 (fill=[8, 14]) =====\n"
        "def _run_v52_fusion():\n"
        "    import json, os, sys\n"
        "    import pandas as pd\n"
        "    from rdkit import Chem, RDLogger\n"
        "    from rdkit.Chem.MolStandardize import rdMolStandardize\n"
        "    RDLogger.DisableLog('rdApp.*')\n"
        "    work = '/kaggle/working'\n"
        "    sub_path = os.path.join(work, 'submission.csv')\n"
        "    c19_path = os.path.join(work, 'submission_c19.csv')\n"
        "    c24_path = os.path.join(work, 'submission_before_vt.csv')\n"
        "    vt_cache_path = os.path.join(work, 'v52_vt_cache.json')\n"
        "    vt_dir = os.path.join(work, 'vt_channel')\n"
        "    if not (os.path.isfile(c19_path) and os.path.isfile(c24_path) and os.path.isfile(vt_cache_path)):\n"
        "        print('[V52] Missing stage checkpoints; keeping incumbent 0.511 submission.csv', flush=True)\n"
        "        return\n"
        "    if vt_dir not in sys.path:\n"
        "        sys.path.insert(0, vt_dir)\n"
        "    import vt_core\n"
        "    _taut = rdMolStandardize.TautomerEnumerator()\n"
        "    _ik_cache = {}\n"
        "    def ik14(smi):\n"
        "        if smi in _ik_cache:\n"
        "            return _ik_cache[smi]\n"
        "        try:\n"
        "            m = Chem.MolFromSmiles(smi)\n"
        "            if m is None:\n"
        "                _ik_cache[smi] = None\n"
        "                return None\n"
        "            Chem.RemoveStereochemistry(m)\n"
        "            m = _taut.Canonicalize(m)\n"
        "            k = Chem.MolToInchiKey(m)[:14]\n"
        "            _ik_cache[smi] = k\n"
        "            return k\n"
        "        except Exception:\n"
        "            _ik_cache[smi] = None\n"
        "            return None\n"
        "    df19 = pd.read_csv(c19_path, dtype=str, keep_default_na=False)\n"
        "    df24 = pd.read_csv(c24_path, dtype=str, keep_default_na=False)\n"
        "    df_cur = pd.read_csv(sub_path, dtype=str, keep_default_na=False)\n"
        "    m19 = {str(m): [t.strip() for t in s.split(';') if t.strip()] for m, s in zip(df19.molecule_id, df19.smiles)}\n"
        "    m24 = {str(m): [t.strip() for t in s.split(';') if t.strip()] for m, s in zip(df24.molecule_id, df24.smiles)}\n"
        "    vt_R = json.load(open(vt_cache_path))\n"
        "    v52_rule = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [8, 14], 'cmp1': True}\n"
        "    strat_path = os.path.join(work, 'v52_vt_strat.json')\n"
        "    strat_raw = json.load(open(strat_path)) if os.path.isfile(strat_path) else None\n"
        "    strat = None if strat_raw is None else set(map(str, strat_raw))\n"
        "    out_smiles = []\n"
        "    changed_vs_cur = 0\n"
        "    for mid, cur_s in zip(df_cur.molecule_id, df_cur.smiles):\n"
        "        mid_s = str(mid)\n"
        "        l19 = m19.get(mid_s, [])[:25]\n"
        "        l24 = m24.get(mid_s, [])[:25]\n"
        "        scores, rep = {}, {}\n"
        "        for lst, w in ((l19, 0.5), (l24, 0.5)):\n"
        "            for r, smi in enumerate(lst, 1):\n"
        "                k = ik14(smi)\n"
        "                if not k:\n"
        "                    continue\n"
        "                rep.setdefault(k, smi)\n"
        "                scores[k] = scores.get(k, 0.0) + w / (6.0 + r)\n"
        "        ranked = [rep[k] for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])]\n"
        "        if l24:\n"
        "            k1 = ik14(l24[0])\n"
        "            if k1:\n"
        "                ranked = [l24[0]] + [s for s in ranked if ik14(s) != k1]\n"
        "        ranked = ranked[:25]\n"
        "        d = vt_R.get(mid_s)\n"
        "        if (strat is None or mid_s in strat) and d is not None:\n"
        "            try:\n"
        "                M = vt_core.merge(ranked, d, v52_rule)\n"
        "                if 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ';' not in t for t in M):\n"
        "                    ranked = M\n"
        "            except Exception as exc:\n"
        "                print(f'[V52] VT merge skip {mid_s}: {exc!r}', flush=True)\n"
        "        if not ranked:\n"
        "            ranked = [t for t in cur_s.split(';') if t][:25]\n"
        "        final_s = ';'.join(ranked[:25])\n"
        "        if final_s != cur_s:\n"
        "            changed_vs_cur += 1\n"
        "        out_smiles.append(final_s)\n"
        "    res = df_cur.copy()\n"
        "    res['smiles'] = out_smiles\n"
        "    assert len(res) == len(df_cur) and (res.molecule_id == df_cur.molecule_id).all()\n"
        "    assert res.smiles.str.split(';').map(len).between(1, 25).all()\n"
        "    res.to_csv(sub_path + '.v52_tmp', index=False)\n"
        "    os.replace(sub_path + '.v52_tmp', sub_path)\n"
        "    print(f'[V52] Applied complementary fusion + Class-3-safe VT0: {changed_vs_cur}/{len(res)} rows updated', flush=True)\n"
        "\n"
        "try:\n"
        "    _run_v52_fusion()\n"
        "except Exception as _v52_exc:\n"
        "    import traceback\n"
        "    traceback.print_exc()\n"
        "    print(f'[V52] Failed closed, keeping 0.511 submission.csv: {_v52_exc!r}', flush=True)\n"
    ],
}
nb["cells"].append(v52_cell)
(DST_DIR / NB_NAME).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
meta.pop("id_no", None)
meta["id"] = "nukaladevisaiganesh/casmi26-v52-complementary-fusion"
meta["title"] = "casmi26 v52 complementary fusion"
meta["code_file"] = NB_NAME
meta["is_private"] = True
(DST_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(f"Built {DST_DIR / NB_NAME} cleanly ({len(nb['cells'])} cells)")
