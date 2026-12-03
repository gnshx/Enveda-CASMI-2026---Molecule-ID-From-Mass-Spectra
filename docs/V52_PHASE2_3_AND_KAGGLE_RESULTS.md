# CASMI 2026 — Phase 2/3 Audit, V52 Design, and Kaggle Hidden-Test Results

Updated: 2026-12-03 UTC

## 1. Kaggle Hidden-Test Reproductions (`enveda-CASMI26-molecule-id-mass-spectra`)

All four top public baselines were independently pushed and evaluated on Kaggle hidden-test reruns:

| Pipeline | Kaggle Submission Ref | Status | Public LB |
|---|---:|---|---:|
| `V42` (`deploy_kernel_v42` personal best baseline) | `58466926` / `58464539` | `COMPLETE` | **0.480** |
| `V50` / `V50b` | `59026269` / `59035182` | `COMPLETE` | **0.463** |
| `ozertuu/casmi26-from-peaks-to-structures v145` | `59096726` | `COMPLETE` | **0.511** |
| `jiyuhao1213/casmi26-v168-kmax1-npf v1` | `59261577` | `COMPLETE` | **0.511** |
| `koushikrudra/lb-0-511-casmi-v80 v1` | `59261720` | `COMPLETE` | **0.511** |
| `lucifer19/ionwraith-v11-evidence-guided-molecule-id v23` | `59261883` | `COMPLETE` | **0.510** |
| `V52` v1 (`casmi26-v52-complementary-fusion v1`, fails closed to Cell 25) | `59268394` | `COMPLETE` | **0.511** |
| **`V52` v2 (fixed `v52_vt_strat.json`, `VT0 fill=[8,14]`)** | **`59275064`** | `COMPLETE` | **0.508** |

## 2. Phase 2 `dev_400` Local Validation (394 molecules)

Evaluated via `scripts/run_phase2_local.py` and `scripts/analyze_phase2_ceiling.py`:
- **Cohort coverage (`data/phase2_cohort/dev_400`)**: `394/394` `Class2_known_db_no_train_spec` (`in_train_ref=0.0`, `in_pool=1.0`, `in_vt0_window=0.0`; `199 enveda180_timstof`, `177 np_public_libs`, `18 enveda_np_timstof`).
- **`V42` final (`v42_dev400`)**: `MRR@25 = 0.72907`, `R@1 = 0.57614`, `R@5 = 0.92132`, `R@25 = 0.95178` (`enveda180_timstof`: `0.75638`, `enveda_np_timstof`: `0.97222`, `np_public_libs`: `0.67364`).
- **`pub0511` (`ozertuu_peaks`, `pub0511_dev400`)**:
  - Final (`cell 25`, `VT0 fill=[3,8], kmax=1`): `MRR@25 = 0.73857` (`+0.00949` vs `V42`, 95% CI `[-0.00243, +0.02122]`, `p_win = 0.9455`), `R@1 = 0.60152`, `R@5 = 0.88071`, `R@25 = 0.94924` (`enveda180_timstof`: `0.75387`, `enveda_np_timstof`: `0.97222`, `np_public_libs`: `0.69760`).
  - Pre-VT peak stage (`cell 19`, FR 3-25): `MRR@25 = 0.75010`, `R@1 = 0.60152`, `R@5 = 0.92386`.
  - Pre-VT `cell 20` (`submission_before_vt.csv`): `MRR@25 = 0.74876`, `R@1 = 0.60152`, `R@5 = 0.92132`.
- **`ionwraith_dev400` (`lucifer19/ionwraith-v11`)**: `MRR@25 = 0.74340`, `R@1 = 0.6041`, `R@5 = 0.9213`, `R@25 = 0.9543` (`cell19_parallax = 0.72907`, `cell26 = 0.73210`).
- **3-way oracle / fusion headroom on `dev_400`**:
  - Best-of-3 oracle (`v42`, `pub0511`, `ionwraith`): `MRR@25 = 0.75614`.
  - Offline 3-way RRF (`p511=1.0, iw=0.8, v42=0.3, k=5` + `lock_iw1`): `MRR@25 = 0.74910` (`+0.01053` vs `pub0511`, `p = 0.9980`).

## 3. Held-Out Lockbox Validation (`382` molecules) & V52 Fix

Evaluated cleanly on `data/phase2_cohort/lockbox` (`200 enveda180_timstof`, `182 np_public_libs`) against exact `canon_ik14` using shared cached ENG, PC, ICEBERG (`348/348`), and precomputed GLACIER (`335/335`, `485.44s`):

| Pipeline / Stage | MRR@25 | R@1 | R@5 | R@25 | `enveda180_timstof` | `np_public_libs` |
|---|---:|---:|---:|---:|---:|---:|
| `pub0511` pre-ExtLib (`cell 13`) | 0.66552 | 0.54450 | 0.85602 | 0.88482 | 0.73749 | 0.58644 |
| `pub0511` FR 3-25 (`cell 19`) | 0.67264 | 0.53403 | 0.86126 | 0.88482 | 0.75937 | 0.57733 |
| `pub0511` pre-VT (`cell 20`) | 0.67141 | 0.53403 | 0.85602 | 0.88482 | 0.75997 | 0.57409 |
| `pub0511` final (`cell 25`, `VT0 fill=[3,8]`) | 0.65308 | 0.52618 | 0.79581 | 0.88482 | 0.74102 | 0.55644 |
| **`V52` v2 (`c19+c24 lock1` + `VT0 fill=[8,14]`)** | **0.66627** | **0.52618** | **0.85602** | **0.88220** | **0.75947** | **0.56385** |

- **Paired bootstrap (`V52 v2` vs `pub0511_final`, lockbox, 2000 resamples)**: **`+0.01319` MRR@25**, 95% CI **`[+0.00735, +0.01963]`**, **`p_win = 1.0000`**.
- **On `dev_400` (exact `canon_ik14` check)**: `pub0511_final` `0.72311` (`R@5 = 0.86548`) -> **`V52 v2` `0.73318`** (`+0.01007`, `R@5 = 0.90609`).
- **Lockbox bug catch & fix**: Lockbox execution caught `KeyError: Column not found: pool_only` in `V52` v1 Cell 26 (where `po` had been misread as `pool_only` instead of positive ionization mode); fixed in `scripts/build_v52.py` to persist `v52_vt_strat.json` directly from Cell 25, verified (`[V52] Applied complementary fusion + Class-3-safe VT0: 375/382 rows updated` locally and `12/400 rows updated` on Kaggle commit), and submitted as `V52 v2` (`59275064`).

## 4. Key Diagnosis from `V52 v2` (`0.508` Public LB vs `0.511` Baseline)

1. **Class 2 vs Class 3 trade-off empirically proven**:
   - On `dev_400` (100% Class 2) and `lockbox` (382 held-out molecules, 100% Class 2), `V52 v2` (`fill=[8, 14]`) beat `pub0511` (`fill=[3, 8]`) by **`+0.01007`** on `dev_400` and **`+0.01319`** (`95% CI [+0.00735, +0.01963]`, `p_win = 1.0000`) on `lockbox`.
   - Yet on the live Kaggle Public LB (`59275064`), `V52 v2` scored **`0.508`** (`-0.003` vs `0.511`), whereas `V52 v1` (`59268394`, failing closed to Cell 25 `fill=[3, 8]`) scored **`0.511`**.
   - **Why**: The live hidden test contains real **Class 3** molecules (not in pool, in `VT0`), where moving `VT0` inserts from ranks `[3, 8]` down to `[8, 14]` drops each Class 3 hit from `1/3 = 0.333` to `1/8 = 0.125`.
2. **Next direction (`V53+`)**: Keep `VT0 fill=[3, 8]` for likely Class 3 queries (or condition `fill` on `VT0` vs `best_pool_fz` confidence margin stored in `v52_vt_cache.json`), and focus on **Class 2 same-formula isomer discrimination** (`131/157` of `pub0511` rank-1 errors on `dev_400`) + **3-way multi-pipeline diversity** (`pub0511 + ionwraith + V42`).
