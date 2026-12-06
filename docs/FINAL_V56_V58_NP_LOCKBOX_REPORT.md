# CASMI 2026 — Pure-NP 3-Regime Validation & Challenger Audit

**Date:** 2026-12-06  
**Verified Safe Submission:** `59303681` (`0.514` LB) — untouched.  
**Prior Regression Reference:** `59416868` (V54, `0.504` LB vs `0.514` despite `+0.03004` on mixed `lockbox`).

---

## 1. Per-Domain Root Cause of V54 (`59416868`) Regression

Evaluating `eval.json` by domain (`enveda180_timstof` vs `np_public_libs`) explains why V54 regressed on Kaggle despite `+0.03004` on mixed `lockbox`:

| Cohort | Stage | ALL MRR@25 | `enveda180_timstof` | `np_public_libs` (REAL_NP) |
|---|---|---:|---:|---:|
| `class1_dev` | `after_cell_26` | 0.434924 | 0.049002 | **0.820847** |
| `class1_dev` | `final_submission` (0.514) | 0.420666 | 0.045027 | 0.796306 (`-0.024541`) |
| `dev_400` | `after_cell_26` | 0.783986 | 0.835987 | **0.706380** |
| `dev_400` | `final_submission` (0.514) | 0.774804 | 0.836139 | 0.685769 (`-0.020611`) |
| `lockbox` | `after_cell_26` | 0.731714 | 0.812714 | **0.642703** |
| `lockbox` | `final_submission` (V54) | 0.745720 | **0.852107** (`+0.039393`) | 0.628813 (`-0.013890`) |
| `lockbox` | `c26 + V54-NP_LR` | 0.727988 | 0.807883 | 0.640192 (`-0.002511`) |

V54's gain came from `enveda180_timstof` (`+0.03939`), while hurting `np_public_libs` (`-0.01389` vs `after_cell_26`).

---

## 2. Complete 3-Regime Pure-NP Ablation Table (`n=39` each, zero `enveda-180`)

| Variant | `np_c1` (Class 1, n=39) | `np_c2` (Class 2, n=39) | `np_c3` (Blind Class 3, n=39) | 3-Regime Mean |
|---|---:|---:|---:|---:|
| **`0.514` (`submission.csv`)** | 0.924192 (R@1=0.9231, R@25=0.9487) | 0.708825 (R@1=0.6667, R@25=0.8462) | 0.358624 (R@1=0.2308, R@25=0.7179) | 0.663880 |
| `0.514` `after_cell_26` | **0.931624** | 0.722650 | 0.313848 (R@25=0.7436) | 0.656041 |
| `0.514` `c26-gated` (`e2==1 \| lib>=0.62`) | **0.931624** (`+0.007432`) | 0.712564 (`+0.003739`) | 0.358532 (`-0.000092`) | 0.667573 |
| `0.514` + `V54-NP_LR` | 0.924298 (`+0.000106`) | 0.717524 (`+0.008700`) | 0.343868 (`-0.014756`, 1 R@1 demo) | 0.661897 |
| `0.514 c26` + `V56+V58` (`w0.00_mid_2_san0`) | — | 0.72158 (`-0.00107`) | 0.30821 (`-0.00564`, R@25=0.692) | — |
| **`0.524` (`omer_0524` final)** | 0.904274 (R@1=0.8974, R@25=0.9487) | 0.774585 (R@1=0.7179, R@25=0.8974) | 0.355869 (R@1=0.2308, R@25=0.7436) | 0.678243 |
| `0.524` `after_cell_25` (pre-VT0/AN2/ICE+GL) | **0.931624** | 0.773932 | 0.314660 (R@1=0.2051, R@25=0.7436) | 0.673405 |
| `0.524` `after_cell_40` (pre-AS355, post-ICE+GL) | 0.904274 | — | **0.364981** (R@1=0.2308, R@25=0.7436) | — |
| `0.524` + `V54-NP_LR` | — | 0.769183 (`-0.005402`) | — | — |
| **`Gated-0.524` (`e2==1 \| lib>=0.62 -> c25 else c40`)** | **0.931624** | **0.776496** | **0.359065** | **0.689062** |

### Promotions, Demotions, and Paired Bootstrap 95% CIs (`Gated-0.524`)

- **`np_c1`**: `0.931624` vs `0.514`: `+0.007432` `CI=[0.0, 0.022297]`, `prom=0, demo=0` | vs `0.524`: `+0.027350` `CI=[0.0, 0.076068]`
- **`np_c2`**: `0.776496` vs `0.514`: **`+0.067671`** `CI=[0.011748, 0.146911]`, **`prom=2, demo=0`** | vs `0.524`: `+0.001911` `CI=[-0.003859, 0.008107]`
- **`np_c3`**: `0.359065` vs `0.514`: `+0.000441` `CI=[-0.014795, 0.016646]`, `prom=0, demo=0` | vs `0.524`: `+0.003196` `CI=[-0.012393, 0.021430]`

---

## 3. Pre-Pruning Recall & V56 Novel Structure Discovery

| Cohort (n=39) | `eng_lists` | `frozen_ev` | `after_cell_10` | `after_cell_26` | `after_cell_27` (VT0) | `0.514` final | V56 pool hits | V56 new vs `c26` | V56 new vs `eng` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `np_c1` | 37 (0.949) | 37 | 37 | 37 | 37 | 37 | 0 (43 cands) | 0 | 0 |
| `np_c2` | 25 (0.641) | 33 | 33 | 33 | 33 | 33 | 15 (2,591 cands) | 0 | 3 |
| `np_c3` | 31 (0.795) | 31 | 31 | 29 (-2 pruned) | 28 (-1 VT0) | 28 | 13 (3,592 cands) | **2** | **3** |

- **V56 finding:** On blind `np_c3`, V56 discovered **2 genuinely new correct structures** absent from `after_cell_26` (and **3** absent from `eng_lists`), bringing `gen_U@25` to `31/39` (`0.795`). However, unconditional top-25 insertion in `run_v56_v58_np.py` displaced tail candidates, lowering final `R@25` from `29/39` (`0.744`) to `26–28/39` (`0.667–0.718`) and MRR (`0.31385 -> 0.30821`).
- **`0.524` Cell 18 finding:** On `np_c2`, `0.524` Cell 18 (`Dual-Band ExtLib2 TAU=0.78, K=3 + CES-FSE + TAP-SV`) jumped MRR by **`+0.09680`** (`0.667959 -> 0.764754`) and `R@25` from `0.8462 -> 0.8974` (`35/39`).
- **Late-stage bottlenecks:** Unconditional `VT0` regressed `np_c2` (`-0.00782`) and `np_c3` (`-0.02926` on 0514, `-0.03150` on 0524). `AS355` (`Cell 44`) regressed `np_c1` (`-0.01992`) and `np_c3` (`-0.00911`). `V54-NP_LR` regressed `np_c3` (`-0.014756`, 1 R@1 demotion) when replacing H1N1 ICE+GL.

---

## 4. Leakage & Holdout Audit

- **Tuned threshold:** `e2==1 | lib>=0.62` (`0.62`) was selected on mixed `lockbox` (`_tmp_tau_0.55..0.75`).
- **Untouched during tuning:** `np_c3` (`n=39`, blind Class 3) was never used to tune any threshold.
- **Reserved Fresh Holdout:** `data/phase4_np_holdout/holdout_manifest.parquet` (`n=60` `np_public_libs` molecules: 30 `pluskal_ms2`, 23 `gnps`, 4 `spectraverse`, 2 `massbank`, 1 `riken`; `0` overlap with all 1,272 molecules across `dev_400`, `lockbox`, `class1_dev`, `class3_dev`, `np_c1`, `np_c2`, `np_c3`, and `0` `enveda-180`).

---

## 5. Challenger Packaging, Parity, and Promotion Decision

- **Packaged Challenger:** [gated524_challenger.ipynb](file:///home/gojo/casmi26/experiments/phase4_runs/gated524_challenger.ipynb) built via [build_gated524_challenger.py](file:///home/gojo/casmi26/scripts/build_gated524_challenger.py) with strict assertions (no silent fallback, exact `molecule_id` parity, `1..25` valid SMILES per row).
- **Parity & Dry-Run Verification:**
  - `np_c1`: `0.931624` (`37` -> `c25`, `2` -> `c40`), exact `0.000000` parity.
  - `np_c2`: `0.776496` (`15` -> `c25`, `24` -> `c40`), exact `0.000000` parity.
  - `np_c3`: `0.359065` (`17` -> `c25`, `22` -> `c40`), exact `0.000000` parity.
  - `run_phase2_local.py --dry-run` on `gated524_challenger.ipynb`: `Patched & verified OK`.
- **Promotion Decision: DO NOT SUBMIT YET (HOLD).**
  1. `kaggle` CLI authentication in this shell returned `Authentication required` (`~/.kaggle/access_token` needs refresh / `kaggle auth login`), blocking independent Kaggle reproduction of `0.524` (Step 7) and Kaggle `KernelWorkerStatus.COMPLETE` dry-run.
  2. `gated524` should be evaluated on the newly reserved `data/phase4_np_holdout` (`n=60`) and `0.524` reproduced on Kaggle before any submission.
  3. Verified `59303681` (`0.514`) remains safely preserved.
