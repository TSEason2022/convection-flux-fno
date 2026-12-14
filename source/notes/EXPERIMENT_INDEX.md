# Experiment index

> Run `python restore.py` and then `python reproduce.py` from the repository root. Paths under `generated/` refer to local files after these steps.

The study evaluated 51 Fourier neural operators on held-out trajectories. A planned factorial experiment accounted for 24 fits. Follow-up experiments added 18 fits varying the loss weight or the data split and nine fits with a covariance loss. Each comparison matches training seeds 20261116, 20261117 and 20261118 on the same test trajectories within a split.

[Study protocol](../../factorial_study/PROTOCOL.md) · [Supplementary measurements](SUPPLEMENT.md) · [Scores by seed](../../docs/seed_scores.csv)

## Training and evaluation

Job numbers are aliases shared by the analysis and archived records. The public files omit machine paths, accounts and raw scheduler logs. Checksums cover the published copies. Model scores, seeds and times are unchanged. Times below are Pacific.

| Training experiment | Design | Job alias | Completion |
|---|---|---|---|
| Original factorial, 24 models | Four configurations crossed with two grids and three seeds. The primary endpoint was 100-step scaled flux Wasserstein distance on the coarse grid. | 10000010 | November 17, 24/24 tested |
| Coarse λ = 0.1 without mean removal, three models | Same group split, 60,700 updates and field-based checkpoint selection as the original λ = 0 and 0.01 runs. | 10000011 | December 5, 00:26, 3/3 tested |
| Coarse λ = 0.1 with mean removal, three models | Completes the second three-weight curve. | 10000014 | December 5, 01:47, 3/3 tested |
| Alternative noise-group splits, 12 models | Refit the uncorrected λ = 0 and 0.01 models on two splits, recomputing each training scale. | 10000013 (data), 10000015 (test 0/1), 10000016 (test 2/3) | December 5, 05:09 and 05:11, 6/6 tested per split |
| Fluctuating-flux supervision, three models | Change the λ = 0.01 training observable on the original coarse split. Keep velocity feedback uncorrected. Evaluate full flux and the original fields for the same seed and held-out trajectory. | 10000019, 10000020, 10000021 (training), 10000022 (test) | December 5, 16:28, 3/3 tested |
| Fluctuating flux, groups 0, 1 held out | Pair three new fits with the existing field-only and full-flux controls on the same split. | 10000023, 10000024, 10000025 (training), 10000026 (test) | December 6, 00:20, 3/3 tested |
| Fluctuating flux, groups 2, 3 held out | Pair three new fits with the existing field-only and full-flux controls on the same split. | 10000027, 10000028, 10000029 (training), 10000030 (test) | December 6, 00:33, 3/3 tested |

| Evaluation with frozen weights | Scope | Job alias and result |
|---|---|---|
| Official Well checkpoint | One-step field VRMSE using the released FNO on the official test split. | 10000012, 34,240 scored windows in 175 trajectories |
| Rollout and checkpoint sensitivity | Vary the forecast origin or timing of mean removal. Compare the original and final checkpoints using the validation split before evaluating the selected weights on test. | 10000017, 48 rollouts and 24 checkpoint candidates |
| Discrete velocity projection | Apply three inference policies to each of the three coarse-grid full-flux models. Score projected forecasts against the stored reference. | 10000018, nine model–policy combinations |

## Provenance and scope

The November run plan fixed the four-arm experiment and its 5% limit on field-error degradation before the factorial test. The plan's SHA-256 is `c782aaf6a5a6080d54a75f07b7a19c9b7f44b50cf5c692b1dc33a02c2d9f8871`. The 27 later fits followed inspection of the original results. The fluctuating-flux plan identifies each of its six earlier comparators by checkpoint and test-record hash. Its retrieval receipt records the three training jobs, the test job and the transferred files.

- Original plan · `generated/factorial_study/principal_run_plan.json`
- Fluctuating-flux plan · `generated/covariance_flux_0p01/principal_run_plan.json`
- Retrieval receipt · `generated/hpc3_retrieval/covariance_flux_0p01/receipts/20261206T002937Z-2c1d3b26/retrieval.json`

Each three-weight curve uses nine runs. The three test splits cover six of the ten initial noise patterns, with overlap among the training sets. On the two additional splits I trained the field-only and full-flux controls first. Before training the six covariance models, I recorded the comparator hashes and the criterion for improvement within a seed.

- Design and frozen comparator hashes · `generated/covariance_flux_rotations/comparison_design.json`
- New paired comparisons · `generated/covariance_flux_rotations/analysis/paired_scores.csv`
- Weight curves · `generated/robustness_analysis/coarse_weight_response.pdf`
- Group assignments · `generated/robustness_analysis/fold_method.json`
- Fluctuating-flux seed scores · `generated/covariance_flux_0p01/analysis/paired_scores.csv`

## Baseline comparisons at 100 steps

Each entry counts fits with lower error than the stated baseline, matched by grid, split, forecast horizon and Rayleigh number. Rows are cumulative.

| Fits evaluated | Field error vs persistence | Flux error vs persistence | Flux error vs empirical training distribution |
|---|---:|---:|---:|
| 24 · Original factorial | 24 | 5 | 3 |
| 42 · Weight and split follow-ups | 42 | 10 | 8 |
| 45 · Original covariance experiment | 45 | 10 | 8 |
| 51 · Two further covariance splits | 51 | 11 | 9 |

- Historical 42 rows · `generated/robustness_analysis/all_models_baseline_comparison.csv`
- Earlier 45 rows · `generated/report_analysis/final_model_baselines.csv`
- Final 51 rows · `generated/covariance_flux_rotations/analysis/all_model_baselines.csv`

## Compute budget

The scheduler records 28 distinct single-GPU allocations totaling 225,033 seconds (62.51 GPU-hours). The original 24 fits used 29.71 hours. The 16 allocations through the first 42 models totaled 52.68 hours, including pilots, unsuccessful attempts and evaluations. Training and testing three covariance models on the original split added 3.31 hours. The other two splits added 6.52 hours. The ledger sums allocated time for each job, including jobs that ran concurrently.

- Scheduler ledger · `generated/covariance_flux_rotations/analysis/compute.json`

The 128 × 32 pilot compared λ = 0 and 0.1 at one Rayleigh number. A separate 20,000-update validation comparison at λ = 0 and 0.01 produced the initial twofold increase in 100-step flux error. Both pilots preceded the measured three-weight curves.
