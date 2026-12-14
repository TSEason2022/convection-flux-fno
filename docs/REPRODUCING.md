# Reproducing the convection forecasts

[Project overview](../README.md) · [Paper](Report_Shuo_Tan.pdf) · [Run inventory](all_model_baselines.csv) · [Training instructions](#train-from-scratch)

Use the CPU analysis to check the reported scores. Training requires the original simulation fields and substantially more compute. The public checkpoint replay at the end is a separate one-step benchmark.

## Check the archived results

From the root of a fresh clone or an extracted GitHub download, run the following in a Unix shell with Python 3.12. The analysis runs offline after dependency installation. It uses the included per-trajectory forecasts of scalar flux, field errors, spectral and spatial measurements, two small field examples and one-step benchmark scores.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python restore.py
python reproduce.py
```

`restore.py` checks the SHA-256 digest of `measurements.tar.xz` and expands 753 files into `generated/` and `reference/`. Repeating the command preserves your results. Use a fresh checkout for a clean rebuild.

Look for `Verified 48 reference tables.` The rebuild checks row order, labels and numerical values with relative tolerance 1e-10 and absolute tolerance 1e-12. A second calculation recomputes the field and flux scores for 51 fits × 4 horizons × 5 regimes and checks the 100-step baseline counts. Its tolerances are both 1e-12. Nine sets of LaTeX table rows are checked byte for byte, including the seed spreads and the counts of individual forecasts helped by mean flow in Appendix A. See `generated/submission_20261213/audit.json` for the numerical checks and `generated/submission_20261213/*.tex` for the rows.

For the exact NumPy, SciPy and Matplotlib versions used for the submitted report, install the packages listed in `requirements-tested.txt`. The analysis also ran with NumPy 1.26.4, SciPy 1.13.1 and Matplotlib 3.9.4. An optional integrity check before running the code is `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux.

### Find a result

Paths in the table are relative to `generated/` after running `python reproduce.py`.

| Figure or measurement | File |
|---|---|
| 1 · Held-out field example | `report_analysis/flux_example.pdf` |
| 2 · Forecast errors by Rayleigh number | `submission_20261213/regime_effects.pdf` |
| 3 · Loss weights 0, 0.01 and 0.1 | `report_analysis/coarse_weight_response.pdf` |
| 4 · Three objectives across four horizons | `report_analysis/flux_objective_comparison.pdf` |
| 5 · Paired differences on three group splits | `covariance_flux_rotations/analysis/matched_rotations.pdf` |
| 6 · Local transport maps | `submission_20261213/plume_maps.pdf` |
| Spectral diagnostics | `reviewer_diagnostics/cospectrum_diagnostic.pdf` |
| Seed-level factorial results | `factorial_analysis_20261204/factorial_100step_seed_metrics.csv` |
| Within-seed comparisons | `covariance_flux_rotations/analysis/paired_scores.csv` |
| Mean and sample SD over seeds | `covariance_flux_rotations/analysis/arm_summary.csv` |
| Table 7 · variation by regime | `factorial_analysis_20261204/regimes/seed_spread_by_rayleigh.csv` |
| Table 8 · effect of restoring mean flow | `submission_20261213/audit.json` |
| GPU time and win counts | `covariance_flux_rotations/analysis/compute.json` |

Run `python source/submission_20261213/plume_maps.py` to redraw Figure 6 alone. Its input contains the physical buoyancy and vertical velocity for one trajectory at two horizons. The spectral analysis starts from signed contributions by horizontal wavenumber. The spatial summaries use the archived trajectory-level measurements. To rebuild the project overview and its companion CSV, run `python docs/overview.py`. The overview uses one sample SD for its error bars. Figure 4 in the report shows the seed range.

The [experiment index](../source/notes/EXPERIMENT_INDEX.md) and [supplementary measurements](../source/notes/SUPPLEMENT.md) list the paths for individual comparisons.

### Rebuild the PDF

The [report source](../source/submission_20261213/Report_Shuo_Tan.tex) uses the [official NeurIPS 2025 style](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip) in preprint mode. After `python reproduce.py`, download the unmodified style file and build from the repository root with latexmk and pdfLaTeX installed. The output is `source/submission_20261213/build/Report_Shuo_Tan.pdf`. The submitted version used TeX Live 2026. Pages 1–8 contain the main text. References are on page 9 and Appendices A–D are on pages 10–14.

```sh
styles=$(mktemp)
curl -fsSL https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip -o "$styles"
unzip -p "$styles" Styles/neurips_2025.sty > source/submission_20261213/neurips_2025.sty
latexmk -cd -pdf -halt-on-error -outdir=build source/submission_20261213/Report_Shuo_Tan.tex
```

The SHA-256 digest of the style file used in the submission was `67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`.

## Train from scratch

First complete the environment setup and `python restore.py` above. The training driver reads the archived plans and the normalization and split records. You can skip the CPU analysis when training from scratch.

Use a Linux machine with a CUDA-capable PyTorch build for full training. The original jobs ran on NVIDIA A30 GPUs with 24 GB of memory, Python 3.10.2, PyTorch 2.3.0a0+git022cd98 and CUDA 12.2. The original 24 fits cost 29.71 GPU-hours. The complete project, including pilots and evaluations, used 62.51 GPU-hours. A fresh run can differ across hardware and library versions.

In the activated environment, install the training dependencies, check the nine plans and exercise the training and loss functions on synthetic inputs.

```sh
python -m pip install -r requirements-train.txt
python train.py --plan-only
python factorial_study/train_suite.py --self-test
python research_extensions/test_covariance_loss.py
```

### Prepare The Well data

The acquisition programs read the public `rayleigh_benard_uniform` HDF5 files at Prandtl number 1. They infer the ten shared noise groups from the initial buoyancy field and check the assignments across all five amplitudes and five Rayleigh numbers. A one-frame network check is `python long_study/acquire_full.py --smoke`. [Dataset](https://polymathic-ai.org/the_well/datasets/rayleigh_benard_uniform/) · Source rows and hashes in `generated/full_data_manifest.json` · [Data layout](../long_study/DATA_SCHEMA.md)

```sh
python long_study/acquire_full.py --output data_full --workers 4
```

This reads about 52.4 GB of fields and stores 13.1 GB of 2 × 2 block averages. For native-grid training keep the coarse arrays and run the command below. The two grids use about 65.5 GB together, before checkpoints and rerun outputs. Run either acquisition command again to resume it.

```sh
python factorial_study/acquire_native.py --output data_native --workers 4
```

Each trajectory has 200 snapshots with four channels in the order buoyancy, horizontal velocity, vertical velocity and pressure. All ten noise patterns occur in both the original public training and test files at Pr = 1. The project pools the release files and reassigns the trajectories by noise pattern. Each split assigns 150 trajectories to training, 50 to validation and 50 to testing. The trainer checks array hashes and uses the frozen training statistics for frames 20–199. All amplitudes and Rayleigh numbers occur in each split.

| Split | Train groups | Validation | Test |
|---|---|---|---|
| Original | 0–5 | 6, 7 | 8, 9 |
| fold_01 | 2–7 | 8, 9 | 0, 1 |
| fold_23 | 4–9 | 0, 1 | 2, 3 |

### Run the experiments

Start with `python train.py coarse` for the main 12 fits. Each command trains one complete cohort and then scores its validation-selected checkpoints. The four original arms cross field-only or full-flux supervision (λ = 0.01) with horizontal-mean vertical-velocity removal on or off. The [original protocol](../factorial_study/PROTOCOL.md) describes the contrasts.

| Command | Fits | Design |
|---|---:|---|
| `python train.py coarse` | 12 | Four arms, 256 × 64 |
| `python train.py native` | 12 | Four arms, 512 × 128 |
| `python train.py weight` | 3 | Full flux, λ = 0.1, uncorrected |
| `python train.py weight-corrected` | 3 | Full flux, λ = 0.1, corrected |
| `python train.py covariance` | 3 | Fluctuating flux, λ = 0.01, uncorrected |
| `python train.py fold_01` | 6 | Field only and full flux, test groups 0 and 1 |
| `python train.py covariance_01` | 3 | Fluctuating flux, test groups 0 and 1 |
| `python train.py fold_23` | 6 | Field only and full flux, test groups 2 and 3 |
| `python train.py covariance_23` | 3 | Fluctuating flux, test groups 2 and 3 |

The training seeds are 20261116, 20261117 and 20261118. Each model takes four frames and trains through four autoregressive predictions. Adam uses batches of eight for 60,700 updates on the coarse grid and 21,500 on the native grid. Selection minimizes the four-step validation field MSE, including the initial model. Evaluation starts with frames 96–99 and scores steps 1, 10, 50 and 100. Persistence copies frame 99. The empirical baseline uses 30 training fluxes per regime at the same target frame.

`train.py` calls the original `train_run` and `evaluate` functions with the archived update counts and a fresh local clock. The release uses aliases for job numbers and omits the university cluster logs. The historical scheduler launcher is disabled. Use `train.py` to run locally. Each new fit creates `reruns/<cohort>/<run>/best.pt` and `latest.pt`. Repeat the same command to resume. The original course checkpoints can be regenerated with the commands above. Compare fresh results in `reruns/<cohort>/summary.json` and each `test_metrics.json` with the archived records. `reproduce.py` always analyzes the archived measurements.

## Optional public checkpoint replay

The Well's official one-step test uses a separate dataset, model and metric. The CPU command above reaggregates the 34,240 recorded windows. To repeat inference, the staging program downloads and verifies the 35 official test files, weights, configuration and statistics (about 38 GB). [Public checkpoint](https://huggingface.co/polymathic-ai/FNO-rayleigh_benard/tree/9975702db32232c3dce6dd9cfc45dfc049523c39) · [Pinned protocol and data](../official_well_baseline/provenance.md)

```sh
python official_well_baseline/stage.py --root well_replay
python official_well_baseline/evaluate.py --root well_replay --device cuda --microbatch 4 --output reruns/public_replay
```
