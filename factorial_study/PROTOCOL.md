# Original study protocol, November 2026

This document records the design before testing. For completed runs and later extensions see [the experiment index](../source/notes/EXPERIMENT_INDEX.md).

## Scientific question and motivation

The primary question is: **Does removing spurious horizontally averaged vertical flow change the effect of an observable loss on finite-time convective-transport forecasts?** The target observable remains raw physical `q_c = mean_xy(u_y b)`. The experiment separates a structural intervention from a loss intervention with a complete 2 × 2 factorial design.

**Computed exploratory motivation:** the earlier pilot contains a substantial mean-flow contribution to forecast flux that is nearly absent from the reference fields. At horizon 10, its mean absolute magnitude was about 0.001127 in the field model and 0.000909 in the flux model, versus 2.63e-11 in reference data. The completed expanded validation trial with lambda 0.01 reduced horizon-1 flux W1 but increased horizon-100 W1 by about 108% relative to lambda 0, while its horizon-100 field NRMSE was about 2.17% lower. Thus a small positive penalty is a useful mechanistic challenge, not an established improvement. The diagnosis was exploratory and informed this amendment; the previously seen pilot test trajectories remain disclosed.

**Suggested hypothesis:** suppressing the spurious mean-flow channel may make the observable penalty more favorable, but the penalty may still harm transport prediction. We will retain harmful, null and heterogeneous effects. This study does not claim a novel FNO architecture, full physical consistency, invariant-measure preservation, or a theorem about chaotic dynamics.

## Fixed data and generalization task

Use the same 250 Pr = 1 trajectories, five Rayleigh numbers from 10^6 to 10^10, five amplitudes and ten reused noise groups, with 200 snapshots and fields `(b, ux, uy, p)`. Native fields have grid 512 × 128; fixed 2 × 2 block averages give 256 × 64. Preserve actual stored coordinates and snapshot times.

Groups 0–5 / 6–7 / 8–9 define 150 / 50 / 50 training / validation / test trajectories across every amplitude and Rayleigh number. Require the completed grouping and native/coarse identity audits. These group IDs are derived fingerprints, not simulator RNG seed labels. Only two independent test noise groups remain; training seeds do not enlarge that physical ensemble. All parameter values occur in training, so this tests unseen noise initializations at observed parameters, not unseen-Rayleigh generalization.

Field means/standard deviations and per-Rayleigh flux standard deviations use only training trajectories and frames 20–199, separately for each representation. No split, normalization, or test target changes are allowed in response to outcomes.

## Complete four-arm matrix

| Arm | Code name | Flux weight | Mean-flow correction |
|---|---|---:|---|
| A | `field` | 0 | Off |
| B | `flux` | 0.01 | Off |
| C | `projected_field` | 0 | On |
| D | `projected_flux` | 0.01 | On |

The primary phase trains all four arms at 256 × 64 using seeds 20261116, 20261117 and 20261118: **12 runs**. The secondary phase repeats exactly the same four arms and seeds at 512 × 128: **12 runs**. There are **24 planned runs**, with no U-Net, one-step variant, or further lambda tuning. Admit the full scope only after budget, data, native throughput and all eight arm/grid GPU checks pass. If feasibility fails before the first test, stop release for an explicit prospective scope decision; never silently drop native results after seeing outcomes.

All models use the same FNO backbone: width 32, four spectral/pointwise blocks, modes 16 × 8, four-frame history, exact y coordinate, and `(log10(Ra)-8)/2` conditioning. Vertical zero padding/cropping is 16 coarse or 32 native cells. Omit fixed x coordinates. Predict normalized increments added to the final observed/predicted frame. Keep parameter count and mode count fixed across grids; the native comparison is compute-matched, not zero-shot super-resolution or an isolated causal grid-resolution comparison.

## Exact correction and what it does not enforce

For C and D, form the complete predicted residual output, invert normalization, and apply at every y:

`u_y_corrected(x,y) = u_y_predicted(x,y) - mean_x(u_y_predicted(x,y))`.

The x direction is tensor axis `-2` for `[batch, channel, x, y]`; `uy` is channel index 2. Return the corrected field to normalized coordinates. Apply this differentiable operation **before loss computation and before autoregressive feedback at every step**, during both training and inference. Do not modify observed history, ground truth, or other output channels. The correction has no trainable parameters. All four arms share the same initial trainable backbone tensors for a given seed/grid; the corrected initial functions can differ by the necessary correction of the observed field's numerical mean-flow residual.

This removes the horizontal-mean vertical velocity, a necessary condition for incompressible periodic flow with impermeable walls. It is **not** a full divergence-free projection, no-slip enforcement, pressure-gauge correction, or PDE solver. Preserve raw ground truth so reference numerical residuals remain measurable. Do not additionally project final test outputs offline or change `q_c` to a different diagnostic when computing the primary metric.

## Matched optimization and selection

Train every arm through four differentiable autoregressive steps. The objective is the mean normalized field MSE plus lambda times squared paired physical-flux error divided by training-only per-Rayleigh flux variance, with scale floor 1e-8. Both losses see the corrected output in C/D. Raw target fields and target fluxes are identical across arms. Gradients pass through the correction and every predicted feedback step.

Use Adam, initial learning rate 0.001, cosine decay to 0.00001, batch size 8, gradient-norm clipping at 1, and float32/complex64 without AMP. No warm start from old tuning or pilot weights. Within each grid and seed, **all four arms** share initial backbone weights, stateless minibatch order, update count, optimizer settings, schedule, training windows and validation schedule. Calibrate all four actual variants, choose the slowest measured effective update cost with safety margin, and freeze their common count before scientific training. Different grids may have different update counts; report both actual counts and elapsed time.

Select each checkpoint by the same minimum four-step validation field MSE over all 50 validation trajectories at first-target indices 40, 80, 120 and 160, every 100 updates, including initialization. Keep raw field/flux validation components. This tests transport at field-selected checkpoints; it does not optimize checkpoint selection for the best transport result. Lambda 0.01 is fixed for B/D, explicitly not a validated optimal weight. There is no new search, fallback selection, or architecture-specific retuning.

## Phase gates and prevention of outcome-driven changes

Before the first test evaluation, freeze **both phases'** model definitions, random seeds, lambda, update budgets, data identities, metrics and contrast rules. Complete all 12 primary runs, lock their selected checkpoints, verify the four-arm matching checks, and then evaluate the primary phase. Native settings cannot change in response to those test results. The native phase has its own gate after all 12 native checkpoints are complete and locked.

Thus failure in a secondary run cannot block already completed primary results. Within an incomplete phase, retain partial status and all planned arm/seed records; never replace a failed seed, silently discard a failed arm, or label 24 planned runs as 24 completed runs. A partial-study rescue that changes these gates requires an explicit dated amendment before inspecting additional test outcomes.

## Evaluation and factorial estimands

Use context frames 96–99, then roll autonomously for 100 steps. Report horizons 1, 10, 50 and 100; the primary endpoint remains 100. For each Ra and training seed, compare the ten predicted flux values (two noise groups × five amplitudes) with the ten corresponding reference values via equal-mass empirical one-dimensional Wasserstein distance. Divide by the declared training-only Ra-specific flux SD and macro-average equally over five Ra values. These are finite-time ensembles, not samples from a stationary invariant distribution.

Let `C_A, C_B, C_C, C_D` denote this lower-is-better cost for the four arms, for each seed. Report the entire arm matrix and all four simple effects:

- Loss effect without correction: `C_B - C_A`.
- Loss effect with correction: `C_D - C_C`.
- Correction effect without flux penalty: `C_C - C_A`.
- Correction effect with flux penalty: `C_D - C_B`.

The factorial interaction is **`I = (C_D - C_C) - (C_B - C_A)`**. A negative value means correction makes the flux-loss effect more favorable on this error scale. It can mean reduced harm while both losses still worsen accuracy; negative interaction alone is not proof that either intervention helps.

Keep two descriptive flags separate: (i) negative interaction in at least two of three seeds and negative median interaction; (ii) useful projected flux loss, requiring D to improve C in W1 in at least two seeds, positive median improvement, and at most 5% median relative field-NRMSE degradation. Apply the same field guardrail separately to B versus A. Show every continuous seed effect and every arm, regardless of flags. These are engineering summaries, not significance tests. If any arm is nonfinite, retain it and mark all affected contrasts invalid/failed; never compute success from a favorable surviving subset.

Always report persistence; field NRMSE/VRMSE; paired flux MAE/bias; kinetic-energy error; horizontal spectra; latency; and nonfinite incidence. Add mean-flow/fluctuating-flux decomposition, horizontal-mean vertical-velocity RMS and same-grid kinematic residuals with reference discretization floors. These diagnostics explain the intervention and cannot replace the declared primary metric. Supplement with predeclared training-only empirical flux-distribution and time/Ra-conditioned mean baselines; these are distribution/scalar diagnostics and do not satisfy a field-prediction guardrail.

Report each Ra, noise group and training seed without favorable subsetting. Three training seeds describe optimization variation; two independent noise groups cannot support reliable population confidence intervals. No stationary, universal stability, or cross-parameter extrapolation claims are permitted.

For native/coarse comparisons, also compare both predictions against native reference flux with the **same native-training flux SD**, and average native predictions 2 × 2 before comparison on the common coarse field grid with **coarse-training channel SDs**. Report own-grid metrics and native/coarse reference discrepancy separately. Keep fixed backbone capacity and actual compute/update counts visible.

## Literature context and evidence labels

FNO and long-horizon statistical objectives are established prior work. The present contribution is a controlled measured mechanism comparison on this data, not a new architecture or theorem. 

1. Li et al., [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895), ICLR 2021.
2. McCabe et al., [Towards Stability of Autoregressive Neural Operators](https://arxiv.org/abs/2306.10619), TMLR 2023.
3. Jiang et al., [Training neural operators to preserve invariant measures of chaotic attractors](https://arxiv.org/abs/2306.01187), NeurIPS 2023.
4. Ohana et al., [The Well](https://arxiv.org/abs/2412.00568), NeurIPS 2024.

The November pilot diagnostics motivated the design. Those preliminary working files are outside this release. The [experiment index](../source/notes/EXPERIMENT_INDEX.md) identifies the measurements from the completed study.
