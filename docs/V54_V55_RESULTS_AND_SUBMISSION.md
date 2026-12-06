# CASMI 2026 — V53-S + V54 Challenger Results & Kaggle Submission

## Summary

We built and validated an original challenger on top of the `0.514` public reference (`kozykappa/casmi26-0-514-exp355-ice-gl-guarded-h1n1`, Kaggle submission `59303681`), gated strictly across all three competition molecule classes (`class1_dev`, `dev_400`, blind `class3_dev`) and an untouched `lockbox` (`n=382`).

Selected winning modifications (`submissions/challenger_v54_v53s/casmi26-v54-v53s-challenger.ipynb`):
1. **V53-S (Score-Gated VT0 Only)**: Removes unconditional `'fill': [3, 8]` rank flooding from Cell 27 `VT_RULE`, retaining score-gated insertion (`mode='score', c=1.0, c1=1.5, pmin=1, kmax=1, strat='notrestpos', cmp1=True`).
2. **V54 (`V54_Forward_Phys_Saner_Blend50`, Cell 30)**: Contrastive same-formula isomer discriminator (`0.5 * LogisticRegression + 0.5 * LGBMRanker`, 19 features) re-ranking multi-isomer formula groups using `ICEBERG` + `GLACIER` forward z-scores/gaps/coverage, `frag_rescore` exclusive-peak/CE-consistency/polarity-agreement physics features, Tanimoto-to-leader similarity, `z_inv_rank`, and Saner `z_pub`/`z_pub_cos` priors.
3. **Excluded Negative Result (`V55`)**: Wider analog-conditioned `derive.py` generation (`sim >= 0.20`, `max_steps=2`, `top-16`) regressed `class3_dev` MRR@25 (`0.061775 -> 0.060746`, `delta = -0.001029`, `95% CI [-0.001968, -0.000293]`) and was excluded.

---

## Cross-Class Benchmarks (vs `0.514` Local Reproduction)

| Cohort | Stratum / Scope | n | `0.514` MRR@25 | `V53-S` MRR@25 | `V54` Alone | **`V53-S + V54` Challenger** | Delta vs `0.514` (`95% CI`, `p_win`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `class1_dev` | Overall | 180 | 0.42067 | 0.44355 | 0.43657 | **0.48693** | `+0.06626` (`[0.05056, 0.08265]`, `1.000`, `75+/2-`) |
| `class1_dev` | `np_public_libs` (NP Class 1) | 90 | 0.79631 | 0.80531 | 0.80745 | **0.81222** | `+0.01592` (`R@25 = 0.9000`) |
| `dev_400` (Class 2) | Overall | 394 | 0.77480 | 0.78175 | 0.78590 | **0.78838** | `+0.01358` (`[0.00389, 0.02345]`, `0.998`, `37+/16-`) |
| `class3_dev` (Blind) | Overall | 199 | 0.06177 | 0.06774 | 0.06576 | **0.06769** | `+0.00592` (`[0.00097, 0.01166]`, `0.992`, `16+/6-`) |
| `lockbox` (Untouched) | Overall | 382 | 0.71568 | — | — | **0.74572** | **`+0.03004`** (`[0.01740, 0.04356]`, `1.000`, `45+/17-`) |
| `lockbox` (Untouched) | `enveda180_timstof` | 200 | 0.80069 | — | — | **0.85211** | `+0.05142` (`R@1: 0.700 -> 0.775`) |
| `lockbox` (Untouched) | `np_public_libs` | 182 | 0.62225 | — | — | **0.62881** | `+0.00656` (`R@5: 0.7363 -> 0.7747`) |

---

## Blind Class 3 Integrity & Bug Fixes

To evaluate Class 3 cleanly without data leakage or retrieval misalignment:
- Built `data/phase3_cohort/class3_train_ref.parquet` (`kept=2,280,923`, `dropped=0` target overlap).
- Rebuilt `data/phase3_cohort/class3_blind_db/casmi26-v2-pool/` using in-place masking (`199` pool rows, `204` train spectra rows masked) preserving exact `710,701` and `275,810` row indices for `frag2.py`, `fragnet.py`, and `analog_struct.py`, zeroing corresponding rows in `pool_fp.npy` and `train_fp_sel.npy`.
- Patched `scripts/run_phase2_local.py` to enforce `--blind-class3` filtering in `Pool.window`, disable `_EXTERNAL_REFERENCE_STATE`, and synchronize `--exclude-pc-gt` filtering across all PubChem dicts.

---

## Kaggle Packaging & Submission Status

- Packaging script: `scripts/package_kaggle_challenger.py` (lossless `lzma` + `base64` compression on `FROZEN_B64` and `_V54_LGB_STR`, verified `FROZEN_SHA256`, `671,172` bytes — under Kaggle's 1 MB source limit).
- Private Kaggle kernel: `nukaladevisaiganesh/casmi26-v54-v53s-challenger` (Version 1, `KernelWorkerStatus.COMPLETE`, `400` fast-commit control rows valid, `V53-S` VT overlay & `V54` cell verified).
- Competition submission: `Submission ref: 59416868` (`2026-12-06 01:29:34 UTC`, `SubmissionStatus.PENDING` awaiting hidden-test rerun).
