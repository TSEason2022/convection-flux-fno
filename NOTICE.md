# Attribution and reuse

The [MIT License](LICENSE) covers Shuo Tan's original software and accompanying software documentation. The report, presentation, figures, and archived measurements are outside that grant. Third-party components retain their own terms.

## Simulation data

The project uses Rudy Morel's [Rayleigh–Bénard uniform-grid simulations](https://polymathic-ai.org/the_well/datasets/rayleigh_benard_uniform/) in [The Well](https://arxiv.org/abs/2412.00568) by Ohana et al. (NeurIPS 2024), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project restricts the simulations to Prandtl number one, regroups trajectories by initial noise, and averages two-by-two blocks for the coarse grid. The two example field extracts and the derived physical measurements reflect those changes. Full simulation files and trained weights are not included.

## Reference software and benchmark

The public one-step comparison uses the [original Rayleigh–Bénard dataset](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard), separate from the uniform-grid study. Reference evaluation code from [The Well](https://github.com/PolymathicAI/the_well) retains its [BSD 3-Clause license](official_well_baseline/LICENSE-The-Well.txt). The [replay notes](official_well_baseline/provenance.md) identify the historical implementation and released weights.

## Manuscript

The report uses the [NeurIPS 2025 style](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip) in preprint mode for a course project at UC Irvine. The template is distributed separately by NeurIPS. No conference acceptance or endorsement is implied.
