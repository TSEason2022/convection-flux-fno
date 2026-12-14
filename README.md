# Buoyancy-flux supervision can reward spurious mean flow in convection forecasts

**Shuo Tan** · University of California, Irvine · EECS 195/221, Machine Learning for Science · Fall 2026

[Paper](docs/Report_Shuo_Tan.pdf) · [Slides](docs/Slides_Shuo_Tan.pdf) · [Seed-level results](docs/seed_scores.csv) · [Reproduction guide](docs/REPRODUCING.md) · [Experiment index](source/notes/EXPERIMENT_INDEX.md)

A neural forecast can get the convective heat transport nearly right by moving a whole layer of fluid upward. In the simulated flow, that motion is impossible. How much does it matter when a model uses its own predictions to forecast the next step?

I trained Fourier neural operators on two-dimensional Rayleigh–Bénard convection. With uncorrected velocity, adding a penalty on total buoyancy flux reduced one-step flux distribution error in **all six matched comparisons** across two grids (three seeds per grid, penalty weight 0.01). By step 100, the penalty had increased the error in every pair.

![Flux distribution error at steps 1, 10, 50 and 100, alongside the reference and predicted local buoyancy flux at step 100. The full-flux model goes from the lowest mean error to the highest.](docs/overview.png)

*Left, the three training objectives on the original coarse split. Bars show one sample standard deviation across three training seeds. Right, one forecast at Rayleigh number 10⁸, amplitude 0.6, noise group 8 and seed 20261116. The two maps share a color scale. The forecast overestimates mean flux by 59%. Spurious mean flow accounts for 90.3% of that excess in this example.* [Figure source](docs/overview.py)

## What carries the buoyancy?

The convective flux splits into transport by the horizontal mean flow and transport by fluctuations. A bar denotes a horizontal average, and a prime denotes the deviation from it.

```math
q_{\mathrm c} = \langle b u_y\rangle_{x,y} = \underbrace{\langle \bar b\,\bar u_y\rangle_y}_{\text{mean flow}} + \underbrace{\langle b' u_y'\rangle_{x,y}}_{\text{covariance}}.
```

Incompressibility, horizontal periodicity and impermeable plates force the mean vertical velocity to vanish at every height. A neural forecast can violate that constraint. If the predicted plumes carry too little buoyancy, the mean flow can make up the difference. I tested this explanation by changing the training target to the covariance term while continuing to score the **total** flux.

## What changed after 100 steps?

These results use the 256 × 64 grid, held-out noise groups 8 and 9, and uncorrected velocity feedback. Both flux penalties have weight 0.01. Each entry is the mean ± sample SD over the same three training seeds. Lower is better.

| Training objective | Flux error at step 1 | Flux error at step 100 | Field NRMSE at step 100 |
|:--|--:|--:|--:|
| Field only | 0.0439 ± 0.0062 | 0.1106 ± 0.0191 | **0.5642 ± 0.0161** |
| Field + total flux | **0.0247 ± 0.0031** | 0.2108 ± 0.0823 | 0.5819 ± 0.0218 |
| Field + covariance | 0.0331 ± 0.0045 | **0.1048 ± 0.0178** | 0.5858 ± 0.0211 |

Flux error is the 1-Wasserstein distance between predicted and reference flux distributions, divided by the training flux standard deviation for each Rayleigh number and averaged over the five Rayleigh numbers. Field NRMSE measures pointwise error in the four standardized fields.

Switching from total flux to covariance halved the mean 100-step flux error. **Both simple baselines still beat all three model means** on this metric. Copying the last observed frame scored 0.0931, and using the training flux distribution at the target time scored 0.0888.

On two additional splits, covariance beat total-flux supervision in five of six matched runs and field-only training in two. Each split holds out just two noise patterns. The seed spread describes training variability, and the additional splits reuse patterns from the original training set.

[All 51 models and baselines](docs/all_model_baselines.csv) · [Results by split and Rayleigh number](docs/scores.csv) · [Original study design](factorial_study/PROTOCOL.md)

## Reproduce the results on a CPU

The repository includes the measurements needed to rebuild the paper's tables and figures offline. In a Unix shell with Python 3.12, run

```sh
git clone https://github.com/TSEason2022/convection-flux-fno.git
cd convection-flux-fno
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python restore.py
python reproduce.py
```

The last command checks all four horizons for 51 models and verifies 48 reference tables. To redraw the overview above, run `python docs/overview.py`. The [reproduction guide](docs/REPRODUCING.md) maps each figure to its output and explains how to download the simulations, retrain all nine cohorts and compile the paper.

## Data and attribution

The original experiment comprised 24 fits. The 27 follow-up fits tested a stronger penalty, different group splits and the covariance objective.

The study uses 250 trajectories from [The Well](https://polymathic-ai.org/the_well/datasets/rayleigh_benard_uniform/) at Prandtl number 1. Grouping by the initial noise pattern gives 150 training, 50 validation and 50 test trajectories. All splits cover the same five amplitudes and Rayleigh numbers from 10⁶ to 10¹⁰.

The [MIT License](LICENSE) covers the original code and software documentation. See [attribution and reuse](NOTICE.md) for the data, third-party code, paper and figures. [Citation metadata](CITATION.cff) is available for the software. The paper describes my use of OpenAI Codex on page 8.
