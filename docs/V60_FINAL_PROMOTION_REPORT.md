# CASMI26 V60 Final Promotion Report — Evidence-Gated Protection & Expected-MRR Rank-1 Swap

## 1. Immutable Baseline & Deployment Integrity
- **Baseline**: `sanpier/casmi26-lb-0-531-neural-rank-1-swap` (43 cells, `NvidiaTeslaT4`, private repro staged at `submissions/repro_0531/casmi26-0531-repro.ipynb`).
- **Deployment Parity Fixes**: Fixed `scripts/build_gated524_challenger.py` to remove silent snapshot skip and `submission.csv` / `0514` evidence fallback substitutions.
- **V60 Final Notebook**: `submissions/v60_final/casmi26-v60-final.ipynb` (`962,627` bytes, `< 1 MB` Kaggle `SaveKernel` limit), model SHA-256 `93dc9324ddc8...` (`submissions/v60_final/v60_model.json`).

## 2. Oracle Headroom Analysis on `0.531` (117 Pure-NP Molecules)

| Cohort (n=39 each) | `0.531` MRR@25 | `0.531` R@1 | `0.531` R@25 | `Oracle@25` | `Oracle Union` | `Oracle Prot (lib>=0.825)` |
|---|---|---|---|---|---|---|
| `np_c1` (Class 1) | `0.918803` | `0.8974` | `0.9487` | `0.948718` | `0.948718` | `0.918803` |
| `np_c2` (Class 2) | `0.775855` | `0.7179` | `0.8974` | `0.897436` | `0.897436` | `0.876923` |
| `np_c3` (Class 3) | `0.337047` | `0.2051` | `0.7436` | `0.743590` | `0.871795` | `0.839744` |
| **Equal-Class Mean** | **`0.677235`** | `0.6068` | `0.8632` | `0.863248` | `0.905983` | `0.878490` |

### Key Findings
1. **Library >= 0.825 Rank-1 Regression in `0.531`**: In `np_c1`, `NPLB_NP_C1_IYBZQDDSXCKBFQ` (`library_max = 0.998984`) was demoted from Rank 1 to Rank 2 by Cell 37 (`e160`). Restoring `submission_pre_overlay.csv` Rank 1 when `library_max >= 0.825` recovers `+0.012821` MRR on `np_c1` (`0.918803 -> 0.931624`) with zero regressions.
2. **Unified Pool Tail Rescue Rejected**: Scoring extra pruned `eng_lists` + top-3 `analog_cands` with `V10` placed 3 of 5 missing `np_c3` structures at `V10` ranks `4/51`, `5/29`, `11/59`, but inserting at ranks 10–15 (`z_v10 >= 1.0..2.0`) yielded `-0.00002` to `-0.00018` MRR (`0.677235 -> 0.677213`). Rejected per promotion discipline.
3. **Expected-MRR Calibrated Rank-1 Swap (`lib_max < 0.825`)**: A calibrated L2 Logistic Regression (`C=0.25`) over 19 candidate features (`V10, V9, CP, V11, ICE, GL`, rank priors, `n_gt_r1`, `same_fm_r1`, `inv_e2`, `inv_main`) with expected-MRR safety margin `delta = (p_chal - p_lead) * (1 - 1/rank_chal) > 0.15` improves `np_c3` by `+0.025641` MRR in both 5-fold molecule-disjoint OOF CV and exact deployed-cell validation, with **0 regressions** across all 117 molecules.

## 3. Exact Deployed-Cell Parity & Mixture Robustness (`0.531` vs `V60`)

| Evaluation | `0.531` MRR@25 | `V60` MRR@25 | Delta |
|---|---|---|---|
| `np_c1` (deployed cell) | `0.918803` | **`0.931624`** | **`+0.012821`** |
| `np_c2` (deployed cell) | `0.775855` | **`0.775855`** | `0.000000` |
| `np_c3` (deployed cell) | `0.337047` | **`0.362688`** | **`+0.025641`** |
| **Equal (33/33/33)** | `0.677235` | **`0.690056`** | **`+0.012821`** |
| Known-heavy (50/30/20) | `0.759567` | **`0.771106`** | `+0.011539` |
| Balanced (40/35/25) | `0.723332` | **`0.734871`** | `+0.011539` |
| Novel-heavy (20/30/50) | `0.585041` | **`0.600425`** | `+0.015385` |

- **5-Fold Molecule-Disjoint OOF CV (n=117)**: `0.677235 -> 0.690056` (`+0.012821`), Paired Bootstrap 95% CI `[0.0, 0.029915]`, `p_win = 0.9505`, `3 improved / 0 regressed / 114 unchanged`.

## 4. Kaggle Execution Status
- `nukaladevisaiganesh/casmi26-0-531-repro` v1: pushed (`KernelWorkerStatus.QUEUED`).
- `nukaladevisaiganesh/casmi26-v60-final` v1: pushed (`KernelWorkerStatus.QUEUED`).
- Pending: Kaggle GPU completion and competition submission (using 1 submission per user instruction).
