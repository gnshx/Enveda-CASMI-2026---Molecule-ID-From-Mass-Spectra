# Phase 1 Audit: 0.511 Public SOTA Baselines vs V42 (0.480 PB) & Winning-Path Roadmap

## 1. Acquired & Pinned Public Notebooks

All target public notebooks were pulled via Kaggle API into `public_baselines/` and hashed in `experiments/public_0511_audit.json`:

| Notebook Slug | Ver | Local Path | SHA-256 (prefix) | Commit Mode | NIST Filter | `KMAX1` | `NPF` | Notes |
|---|---:|---|---|---|---|---|---|---|
| `koushikrudra/lb-0-511-casmi-v80` | v1 | `public_baselines/koushik_v80/lb-0-511-casmi-v80.ipynb` | `461ac0b6...` | `fast` | Yes (`source_library`) | Yes | No | Adds 3rd VT scorer (`popwenman v80`, w=0.15) |
| `ozertuu/casmi26-from-peaks-to-structures` | v145 | `public_baselines/ozertuu_peaks/casmi26-from-peaks-to-structures.ipynb` | `ccb7bdf9...` | `fast` | Yes (`source_library`) | Yes | Yes | `koushik_v80` + `NPF` (Cell 23) |
| `alexchilton/casmi26-0-511-what-moved-the-board-77-arms` | v11 | `public_baselines/alexchilton_77arms/casmi26-0-511-what-moved-the-board-77-arms.ipynb` | `aa7c6ad6...` | `smoke` | Yes (`EXTLIB_NIST_CLEAN=True`) | Yes | Yes | Runs `junlaii/casmi26-v35-kmax1` (verified `0.511`, ref `59029061`) + 77 one-knob arms table |
| `lucifer19/ionwraith-v11-evidence-guided-molecule-id` | v23 | `public_baselines/lucifer_ionwraith/ionwraith-v11-evidence-guided-molecule-id.ipynb` | `9010eb2d...` | `fast` | Yes (drops 117 NIST rows) | Yes | No | Transactional stage runner + 3rd VT scorer (`v80`) |
| `jiyuhao1213/casmi26-v168-kmax1-npf` | v1 | `public_baselines/jiyuhao_v168/casmi26-v168-kmax1-npf.ipynb` | `fdc8b56f...` | `fast` | Yes (`EXTLIB_NIST_CLEAN=True`) | Yes | Yes | Attaches `takumuhata/casmi26-extlib` + `nakhun/casmi26-extlib2` + `_AXV` VT adduct gate |
| `kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt` | v9 | `public_baselines/kozykappa_0511/casmi26-from-0-501-to-0-511-npx-e180x-vt.ipynb` | `1ce6058f...` | `fast` | Yes (`source_library`) | Yes | No | Clean `0.501 -> 0.511` ablation lineage |
| `popwenman/casmi26-scorer-train-v80` | v1 | `public_baselines/popwenman_v80/casmi26-scorer-train-v80.py` | `580e9955...` | — | — | — | — | Trains 80-epoch scorer (`seed=20261023`, early stop ep 52) |

### Key Checksum Discovery (`popwenman v80` == `scorer_v2`)
- `popwenman/casmi26-scorer-train-v80/final_model.pt` SHA-256: `c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46`
- `datasets/scorer_v2/final_model.pt` SHA-256: `c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46`
- They are **byte-for-byte identical**! In `ozertuu_peaks`/`koushik_v80` VT0 (`VT_CFG`), `casmi26-scorer-v2-model` (0.125) and `OURS_BUNDLE` (`popwenman v80`, 0.15) are effectively weighting that same 52-epoch refit model at `0.275` alongside `casmi-scorer-x1full` (`0.375`).
- Importantly, `popwenman_v80` also ships `best_validation_model.pt` (`f7e2383f...`) which **excludes** the `27,383` validation identities in `casmi_spectrum_model_v1/molecules.parquet` (whereas `final_model.pt` refitted on 100% of `train.parquet`).

## 2. Dataset & License Audit (Host Rule 750330 Compliance)

Clean 15-dataset stack shared by `koushik_v80`, `ozertuu_peaks`, `alexchilton_77arms`, `kozykappa_0511`:
- `sanpier/casmi-spectrum-model-v1` (Apache 2.0)
- `samartalwar/casmi-2026-spectral-library-massbankharmonized` (CC BY-NC-SA 4.0)
- `taeyangg4/casmi26-extlib-gnps-full` (CC BY-NC-SA 4.0 — runtime filter drops `source_library` matching `NIST`)
- `taeyangg4/casmi26-fr3to25-clean` (CC BY-NC-SA 4.0)
- `ishankarnick/casmi-scorer-x1full`, `casmi26-vt0`, `casmi26-vtlp` (CC BY-NC-SA 4.0)
- `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` (CC BY-NC-SA 4.0)
- `dmitriigluzdov/casmi26-fold-safe-fpnet`, `casmi26-natural-product-knowledge-table`, `casmi26-natural-product-panel-benchmark`, `casmi26-pubchem-popularity-prior` (Other, competition-attributed)
- `bgunshui/casmi26-scorer-v2-model`, `sanpier/catalogue-experiment-saner`, `metric/rdkit-2026-3-3-wheel` (Unknown / Apache-derived competition kits)
- **Compliance choice:** Avoid `takumuhata/casmi26-extlib` and `nakhun/casmi26-extlib2` unless NIST rows are strictly stripped, or prefer `ozertuu_peaks` / `koushik_v80` / `alexchilton_77arms` which only mount `gnps-full` + `massbankharmonized` and actively drop NIST-derived rows.

## 3. Exact Architectural Delta: V42 (`0.480`) -> Public `0.511`

Our `V42` stops at Stage 5 (`Variant M` + `DocPrior` + `IK14 dedup` + `outsider fill`). The `0.511` stack adds 11 validated layers on top:
1. **`v8 MASS` (`MASS_CENTER=-1.5 ppm`, `MASS_W=0.15`, rank-1 rule > 5 ppm & lib < 0.90)** -> `0.481`
2. **`Dual-Band ExtLib` (`gnps-full` + `massbankharmonized`, NIST-filtered; `TAU=0.80`, `Tier2=0.72`)** -> `0.484-0.487`
3. **`Omni-Adduct N-1c` (`LAM=0.35`) + `D-L1` train anchors + `Dual-Mode Sync`** -> `0.488-0.495`
4. **`P5 Tail` (`transformable first`) + `FR 3-25` (`fr3to25-clean`, `W=3.0`, ranks 3-25)** -> `0.495-0.497`
5. **`APRIOR` (empirical adduct-pattern log-likelihood, `_AP_LAM=0.5`)** + **`UNIQ 1.1` (1-structure-per-molecule uniqueness)** -> `0.498-0.501`
6. **`E180X` (demote `enveda-180` non-NP structures)** + **`NPX` (LightGBM natural-product likeness)** + **`NPF` (biosynthetic pathway family prior on ranks 2-25, `LAM=0.35`, `GAMMA=1.5`)** -> `0.505`
7. **`Virtual NP Tier (casmi26-vt0)` with `KMAX1`**:
   - `VT_RULE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "strat": "notrestpos", "fill": [3, 8], "cmp1": True}`
   - Single-step derivatives of candidate pool structures (`vt_lp_e1.npy`, `W_LP=0.25`) + 3-scorer neural rerank (`scorer_v2` 0.125 + `x1full` 0.375 + `v80` 0.15), capped at **1 score-based virtual insertion per molecule (`kmax=1`)**. -> `0.509-0.511`.

## 4. Lessons from `77-Arms` & Path to 0.550–0.570 (Private 69% Focus)

`alexchilton/casmi26-0-511-what-moved-the-board-77-arms` proves:
- Out of 77 single-knob tweaks on a fixed pipeline, **42 fell** and only 5 gained > `+0.002` (max `+0.006`).
- Tuning scalars on public LB overfits the 31% public split (~124 molecules).
- **Real headroom (>0.511 -> 0.550+)** comes from:
  1. Reproducing both `V42` (`0.480` control) and `ozertuu_peaks` (`0.511` baseline) unchanged on Kaggle.
  2. Running both `V42` and the `0.511` stack on **identical molecule-disjoint & analogue-disjoint validation cohorts** (from `casmi26-identity-disjoint-validation-folds`) with strict reference-library exclusion to measure per-stage recall, same-formula rank errors, and Class 1 / Class 2 / Class 3 bottlenecks.
  3. Attacking genuinely unresolved **Class 2 same-formula isomer discrimination** (learned fragment + entropy + MS2Query-style analog + NP class conditioning) and **Class 3 virtual/de-novo expansion** without breaking private-LB generalization.
