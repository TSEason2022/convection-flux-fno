# Supplementary measurements

> Run `python restore.py` and then `python reproduce.py` from the repository root. Paths under `generated/` refer to local files after these steps.

The [coarse-grid experiment](../../factorial_study/PROTOCOL.md) used four training conditions. In C and D, the model subtracts the horizontal mean vertical velocity at each height before scoring the predicted field and feeding it back.

| Velocity feedback | Field loss alone | Field loss plus full-flux penalty (λ = 0.01) |
|---|---|---|
| Uncorrected | A | B |
| Horizontal mean removed | C | D |

For each Rayleigh number, the test set contains ten trajectories, with five perturbation amplitudes for each of two held-out initial-noise patterns. The reported seed spread measures variation across three fits to the same training data, evaluated on the same test trajectories.

## Original test groups 8 and 9

On the original split, I retrained B after replacing full convective flux in its loss with the horizontal covariance of buoyancy and vertical velocity, averaged over height. I made this substitution on both sides of the squared residual. All three covariance models fed their predicted velocity directly into the next step. Within each seed I matched the initialization, training samples, 60,700 updates and checkpoint selection rule. I scored full convective flux on the same 50 test trajectories from groups 8 and 9. [Training objective](../../research_extensions/fluctuating_flux.py)

- Frozen comparisons · `generated/covariance_flux_0p01/principal_run_plan.json`

Flux errors are scaled by the standard deviation of full convective flux for the corresponding training grid, split and Rayleigh number. The Wasserstein distance $W_1$ compares distributions within each regime. Paired MSE retains trajectory identity and squares the scaled flux residual. Both metrics give equal weight to the five regimes. The table reports means across the three training seeds, with sample SD for $W_1$.

| Step | Training objective | Full-flux $W_1$, mean ± SD | Paired full-flux MSE | Field NRMSE |
|---:|---|---:|---:|---:|
| 1 | Field only | 0.04389 ± 0.00622 | 0.00549 | 0.09079 |
| 1 | Field + full flux | 0.02472 ± 0.00315 | 0.00120 | 0.09304 |
| 1 | Field + covariance flux | 0.03309 ± 0.00454 | 0.00329 | 0.09151 |
| 100 | Field only | 0.11061 ± 0.01912 | 0.10736 | 0.56417 |
| 100 | Field + full flux | 0.21079 ± 0.08230 | 0.13869 | 0.58194 |
| 100 | Field + covariance flux | 0.10481 ± 0.01778 | 0.06392 | 0.58579 |

Relative to B, covariance supervision increased one-step $W_1$ and reduced 100-step $W_1$ for each of the three seeds. The 100-step changes in the three-seed mean, ordered by Rayleigh number from $10^6$ to $10^{10}$ in powers of ten, were +0.02361, −0.02734, −0.17370, −0.21891 and −0.13360. At the same horizon, the mean absolute flux carried by the spurious mean vertical velocity fell from 0.25199 to 0.03292 training flux SDs. Relative to A, only one covariance fit reduced 100-step $W_1$, and the median within-seed increase in field NRMSE was 5.27%.

- Per-seed and per-regime scores · `generated/covariance_flux_0p01/analysis/scores.csv`
- Matched contrasts · `generated/covariance_flux_0p01/analysis/paired_summary.csv`

## Repeating the loss comparison on two other splits

I repeated the covariance experiment on two other test splits, matching each fit to the field-only and full-flux models already trained on its split. I fixed the comparisons before training and retained uncorrected velocity feedback, the four-step field-error checkpoint rule and each split's training flux scales. All six new fits had higher one-step $W_1$ than their full-flux counterparts. At 100 steps, five had lower $W_1$. The exception was seed 20261117 on test groups 0 and 1, where $W_1$ increased by 0.01057. On that split, only the regime at $\mathrm{Ra}=10^9$ had a lower mean 100-step error under covariance supervision. On test groups 2 and 3, four of the five regimes improved. Field-only training gave the lowest three-seed mean at 100 steps on each split.

| Test groups | Step | Mean $\Delta W_1$ vs full flux | Seeds below full flux | Mean $\Delta W_1$ vs field only | Seeds below field only |
|---|---:|---:|---:|---:|---:|
| 0, 1 | 1 | +0.01112 | 0/3 | -0.00278 | 2/3 |
| 0, 1 | 100 | -0.01235 | 2/3 | +0.00337 | 1/3 |
| 2, 3 | 1 | +0.01181 | 0/3 | -0.00649 | 3/3 |
| 2, 3 | 100 | -0.06800 | 3/3 | +0.00252 | 1/3 |

Each difference is the covariance model's scaled $W_1$ minus its matched comparator's score. The counts show how many of the three training seeds had a negative difference. The two test sets use different noise patterns. Their training sets share four of six patterns.

- Paired results by seed and regime · `generated/covariance_flux_rotations/analysis/paired_scores.csv`
- Per-arm means and spread · `generated/covariance_flux_rotations/analysis/arm_summary.csv`

## Where the compensating flux appears

Let the overbar denote a horizontal average and a prime the departure from that average. The spatial mean of $b u_y$ splits into mean-flow transport $\langle\bar b\,\bar u_y\rangle_y$ and fluctuation transport $\langle b'u_y'\rangle_{x,y}$. To measure each horizontal wavenumber's contribution, I formed $\mathrm{Re}(\widetilde b_k^*\widetilde u_{y,k})$ from the normalized Fourier coefficients at each height. For real fields, the one-sided sum weights each interior positive wavenumber by two and the zero and Nyquist modes by one. Summing over wavenumber and averaging over height reproduced the spatial-domain flux within $2.1\times10^{-17}$ in physical units across 30 audited models. The height-averaged zero mode is the mean-flow term. The table gives forecast minus reference transport for the three uncorrected coarse-grid models trained with λ = 0.1. Each regime is scaled by its training flux SD before the five regimes and three seeds are averaged.

- Mode sums · `generated/reviewer_diagnostics/cospectrum_bands.csv`
- Full-field Fourier audit · `generated/reviewer_diagnostics/cospectrum_audit.json`

| Step | $k_x=0$ | $1\leq k\leq 15$ | $k=16$ | $k\geq17$ | All nonzero |
|---:|---:|---:|---:|---:|---:|
| 1 | +0.02126 | +0.01498 | −0.00003 | −0.03498 | −0.02003 |
| 100 | +0.58976 | +0.06508 | −0.00098 | −0.03120 | +0.03290 |

At one step, the positive zero-mode bias almost canceled the negative bias of the nonzero modes. By step 100, excess transport at wavenumbers 1–15 outweighed the deficit at wavenumbers 17 and above. The positive zero mode then increased the total bias. The FNO also has pointwise, nonlinear and residual paths. Isolating the effect of spectral truncation would require changing the retained mode count at fixed grid and training budget. [Model implementation](../../factorial_study/models.py)

Does mean-flow transport also reduce error on individual trajectories? For a saved prediction, write $e=(\hat q_{\mathrm f}-q_{\mathrm c})/s_{\mathrm{Ra}}$ for the scaled residual after removing the mean-flow term and $a=\hat m/s_{\mathrm{Ra}}$ for the removed term. Including it changes squared error by $a^2+2ae$. At one step and λ = 0.1, $a^2$ averaged +0.0008055 and $2ae$ averaged −0.0014074. Including mean-flow transport therefore lowered paired MSE from 0.0012081 to 0.0006061. The error fell in 13 of the 15 seed–regime combinations. At step 100 the same calculation raised MSE from 0.07404 to 0.67827. For the field-only controls (λ = 0), including the mean-flow term already raised MSE at one step, from 0.002208 to 0.005489.

- Paired loss decomposition · `generated/reviewer_diagnostics/matched_loss_decomposition.csv`

Holding buoyancy fixed on a grid of $N$ points, the derivative of full convective flux with respect to vertical velocity at point $i$ is $b_i/N$. The horizontal zero mode carries a fraction $\langle\bar b^2\rangle_y/\langle b^2\rangle_{x,y}$ of the squared norm of that gradient. At one step this fraction averaged 97.07% in the λ = 0.1 forecasts and 96.42% in the reference fields. The reference value shows that the background buoyancy profile alone makes the flux sensitive to mean vertical motion. How this sensitivity affects a training update also depends on the network Jacobian, the field loss and feedback through the four training steps.

- Trajectory-level derivatives · `generated/reviewer_diagnostics/flux_gradient_by_trajectory.csv`
- Numerical derivative checks · `generated/reviewer_diagnostics/flux_gradient_verification.json`

## Endpoint flux and plume location

I applied two inference-time corrections to the same three B checkpoints. Mean 100-step $W_1$ was 0.21079 with uncorrected feedback. Removing the mean-flow term only from the endpoint lowered it to 0.12268. Removing the horizontal mean vertical velocity at every forecast step lowered it to 0.10666. The endpoint correction accounted for 84.62% of the reduction achieved by correcting every step, using the three-seed mean scores. The same ratios for the individual seeds were 76.62%, 131.41% and 76.69%. The ratio exceeds 100% for the second seed because its endpoint-only correction gave the lower error.

- Paired timing comparison · `generated/reviewer_diagnostics/matched_timing.csv`

For the stronger penalty (λ = 0.1), I compared the endpoint-corrected forecast with C at the same target time. The first row below compares scalar distributions. The next two rows retain the pairing between each forecast and its own reference. For the profile error, I took a horizontal mean at each of the 64 coarse-grid heights, then averaged the absolute forecast–reference difference over height and trajectory. A heat-balance test would also require diffusive flux and the change in stored buoyancy over a time interval.

- Endpoint profile records · `generated/reviewer_diagnostics/time_transport_endpoint_profile_trajectories.csv`
- Extraction method and checks · `generated/reviewer_diagnostics/time_transport_endpoint_profile.json`

| Step-100 score | λ = 0.1, terminal subtraction | Model C |
|---|---:|---:|
| Scalar flux distribution $W_1$ | 0.09062 | 0.09339 |
| Trajectory-paired scalar flux MAE | 0.21717 | 0.21084 |
| Trajectory-paired profile MAE | 0.38077 | 0.34893 |
| Spatial Pearson correlation of the fluctuation-flux maps | 0.1510 | 0.1883 |

The endpoint correction gave a slightly lower scalar $W_1$ than C, although C had lower absolute error on matched trajectories and profiles. The spatial correlations compare the two-dimensional $b'u_y'$ maps for the same forecast and reference trajectory. For the uncorrected λ = 0.1 model, their mean correlation fell from 0.7952 at one step to 0.1510 at step 100. Subtracting mean velocity at the endpoint leaves $u_y'$ and hence the fluctuation map unchanged. A close match to the scalar distribution can thus coexist with poor plume localization.

- Paired scalar scores · `generated/reviewer_diagnostics/matched_postprocessing.csv`
- Paired maps · `generated/reviewer_diagnostics/plume_matched_trajectories.csv`
- Spatial score summary · `generated/reviewer_diagnostics/spatial_evidence.csv`

## Flux scale, checkpoint selection and grid resolution

With mean-flow correction in both training and rollout, increasing λ from 0 to 0.1 lowered mean 100-step $W_1$ from 0.09339 to 0.08988 on the original scale. Only one seed improved, and field NRMSE rose in all three (median relative increase 8.92%). Among the three seed-mean points, λ = 0 and 0.1 were nondominated. At λ = 0.01, both errors exceeded those at zero weight. The apparent advantage of λ = 0.1 in mean $W_1$ also depended on the flux scale. Keeping the forecasts fixed, I re-estimated the scale from training frames 150–199. The mean difference (0.1 minus 0) changed from −0.00351 to +0.01652. Using frame 199 alone gave +0.02803. Changing the scale alters how strongly each regime's transport error contributes to the average.

- Three-weight results · `generated/robustness_analysis/coarse_weight_response.csv`
- Dominance by seed · `generated/reviewer_diagnostics/matched_pareto.csv`
- Training-only rescoring · `generated/reviewer_diagnostics/flux_scaling_paired_contrasts.csv`

Across three splits, adding the full-flux penalty to field loss with uncorrected feedback lowered one-step $W_1$ in nine of nine pairs. Only one pair improved at 100 steps. Two test trajectories from the original split had contributed to the pilot diagnostic, and the later splits share training noise patterns. On the original coarse split I also used 100-step validation $W_1$ to choose between each run's field-selected checkpoint and its final checkpoint. Six of the twelve selections changed. Under that rule D had lower test $W_1$ than C for all three seeds, compared with one under the original field-error rule. For one seed D's checkpoint stayed the same while the newly selected C had higher error. This checkpoint comparison covers the original split.

- Rotated splits · `generated/robustness_analysis/fold_paired_scores.csv`
- Checkpoint selections · `generated/robustness_analysis/checkpoint_selection/checkpoint_selection_runs.csv`

The native-grid models received 21,500 updates per run and the coarse-grid models 60,700. Both used the same spectral mode counts on the same physical domain, so the grid comparison also changes the optimization budget. Scoring both grids against the same native flux reference and scale gave $W_1=0.0988$ for coarse D and 0.0983 for native D. In a separate check using the coarse B checkpoints, a discrete divergence-free projection at every step gave mean $W_1=0.10060$, compared with 0.10666 for horizontal-mean velocity removal. Field NRMSE rose from 0.57983 to 0.59707. Applying the projection to the stored reference velocities changed them by 1.63% in pooled, volume-weighted relative $L_2$ norm. I scored all forecasts against the original reference velocities.

- Common native reference, coarse forecasts · `generated/factorial_study/phases/fno_coarse/study_summary.json`
- Native forecasts · `generated/factorial_study/phases/fno_native/study_summary.json`
- Projection measurements · `generated/robustness_analysis/velocity_projection_by_seed.csv`
- Reference operator check · `generated/report_analysis/solenoidal_reference_floor.json`

## Replay of the public one-step benchmark

The Well reports a one-step field VRMSE of 0.8395 for its Rayleigh–Bénard FNO. I evaluated the released checkpoint on the official test files using the historical test protocol. Using inputs and targets in physical units gave 0.549173, a difference of −0.290327 from the reported score. In the prespecified second replay, I standardized both inputs and targets using the published field means and SDs. The same weights then scored 0.834874. Persistence, which copies the last input frame, scored 0.198714 on the same 34,240 windows from 35 files. Each replay scored 535 full batches of 64 and dropped the last 60 windows after pooling the files. The public results do not give a checkpoint hash that would link the published 0.8395 to these weights. The course experiments use their own models, test groups and long-horizon flux metric. [Historical protocol and public sources](../../official_well_baseline/provenance.md)

- Replay by field and regime · `generated/robustness_analysis/official_protocol_by_field.csv`
