# Provenance of the released Rayleigh–Bénard FNO

> Run `python restore.py` and then `python reproduce.py` from the repository root. Paths under `generated/` refer to local files after these steps.

The allocation number below is an alias. The public archive includes the summary and all 175 trajectory score arrays. Raw scheduler logs are omitted.

## What the replay measures

The Well paper reports **0.8395 on the test set** for one-step FNO VRMSE on `rayleigh_benard` in Table 2. On 34,240 test windows, the released weights under the historical test protocol gave **0.549173**, a difference of **−0.290327**. The published score cannot be traced to a specific checkpoint hash. [Paper, Table 2](https://arxiv.org/html/2412.00568v2#S4.T2) · [Official test results](https://polymathic-ai.org/the_well/benchmarks/#test-results)

The paper’s Appendix Table 5 and the official validation leaderboard report **0.6049 on the validation set**. This agrees with the number on the released checkpoint card, which lists a learning rate of 0.0001 and 32 epochs and describes selecting “the model performing best on the validation set.” The original evaluation logs and exact run-to-checkpoint identity remain unverified. [Paper, Table 5](https://arxiv.org/html/2412.00568v2#A5.T5) · [Official validation results](https://polymathic-ai.org/the_well/benchmarks/#validation-results) · [Pinned checkpoint card](https://huggingface.co/polymathic-ai/FNO-rayleigh_benard/blob/9975702db32232c3dce6dd9cfc45dfc049523c39/README.md)

**Matched release replay** refers to evaluating the released weights with the historical model operations, test files, normalization rule, field order, forecast horizon and score aggregation. The course experiment uses uniform-grid data, a different split and a long-horizon transport metric.

## Frozen inputs

| Item | Revision or digest |
|---|---|
| The Well v1.0.0 source (December 2, 2024) | `560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a` |
| The Well model-hub export support (March 25, 2025) | `dc7b10b54f8aba6d71d4f6dc8086e6b9828421dd` |
| Neural Operator dependency | `neuraloperator==0.3.0`, tag `0.3.0` at `43c76a4c57dec3cea3bc26b297de479f57600086` |
| Published FNO repository (March 28, 2025) | `polymathic-ai/FNO-rayleigh_benard@9975702db32232c3dce6dd9cfc45dfc049523c39` |
| Actual model bytes | `model.safetensors`, 76,048,656 bytes, SHA-256 `5b50d7093e813b682535b59bc5c4c7a79fd4fe6533720e4dd17f437dc5598075` |
| Published model configuration | SHA-256 `c9f7b43e2fbd744a675bd14caed768ef63462bed27a4f0310e6031635ee5648d` |
| Official data snapshot used for this replay | `polymathic-ai/rayleigh_benard@e531e245c0ba4dccdb3cfe05c85f240c18bc71d9` |
| Release `stats.yaml` | 263 bytes, SHA-256 `225e6ed8826b6cbb0d63ddd391e0928018f453b4fccfb574eeebf4d68ec18424`. The Hugging Face and v1.0.0 GitHub files match byte for byte. |
| Official test split | 35 LFS objects, 37,874,565,120 bytes. SHA-256 of the canonical test-file hash list is `92e1b4085132d7e2098527992f203aad25e9289040929ab968d8ba8d3d917a46`. Hash each sorted repository path with the line format `<LFS SHA256>  <repo_path>\n` to reproduce the list digest. |

The project records the expected identities of all 35 HDF5 files in [source_manifest.json](source_manifest.json). The later April 2025 dataset snapshot has the same test-file digests but a revised, rounded statistics file. The period snapshot keeps the original statistics for the separately reported normalized-input sensitivity. [Release](https://github.com/PolymathicAI/the_well/tree/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a) · [Neural Operator 0.3.0](https://github.com/neuraloperator/neuraloperator/tree/43c76a4c57dec3cea3bc26b297de479f57600086) · [Official test files](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard/tree/e531e245c0ba4dccdb3cfe05c85f240c18bc71d9/data/test) · [Later data change](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard/commit/10e143ebedae8a9b1c699b95d5b1eb8feaae09b5)

## Model and test-data semantics

1. Both the 2024 release and the March 2025 model-hub wrapper call four Fourier blocks but discard each return value. The checkpoint includes their tensors. With this configuration, padding is disabled, and the historical output is exactly the lifting network followed by the projection network. The effective layers are four pointwise convolutions, with widths 16→256→128→256→4 and GELU after the first and third convolutions. All 17 tensors of the checkpoint strictly load into the historical model. In November 2025, commit `21e51f6313ccd520e1f0af78e7f74ec649e8b80a` assigned the block output back to `x`. This changes the forward function even with identical weights. A checkpoint alone cannot reveal which Python forward was run. [Historical model](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/benchmark/models/fno/__init__.py) · [Export-compatible wrapper](https://github.com/PolymathicAI/the_well/blob/dc7b10b54f8aba6d71d4f6dc8086e6b9828421dd/the_well/benchmark/models/fno/__init__.py) · [Upstream correction](https://github.com/PolymathicAI/the_well/commit/21e51f6313ccd520e1f0af78e7f74ec649e8b80a)
2. Four consecutive frames supply 16 channels. The loader visits tensor orders 0, 1, 2, taking field names from the HDF5 group attribute in sequence. A 131,072-byte HDF5 metadata range check of the pinned Ra=10⁶, Pr=1 official test file gave the scalar field names `[buoyancy, pressure]`, the vector field name `[velocity]`, the coordinate names `[x,y]`, scalar shapes `(5,200,512,128)` and velocity shape `(5,200,512,128,2)`. The evaluator checks the field names and shapes on each file. The evaluator preserves spatial axes `(x,y) = (512,128)`. The channels-first formatter uses time-major flattening, `b t ... c -> b (t c) ...`. Outputs represent the next frame directly. [Release dataset](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/data/datasets.py) · [Release formatter](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/data/data_formatter.py)
3. The Rayleigh–Bénard configuration enables mean/std normalization. The release data module forwards this flag to training and validation, but its ordinary test dataset omits the argument and inherits the dataset default `False`. The historical test replay therefore feeds raw fields and scores raw targets. The separate `consistent_zscore` calculation feeds the same checkpoint normalized inputs and compares its outputs to normalized targets. It uses the original published means/stds for the respective fields. [Release Rayleigh–Bénard config](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/benchmark/configs/data/rayleigh_benard.yaml) · [Release data module](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/data/datamodule.py)
4. One-step VRMSE is computed independently per forecast window and field as `sqrt(spatial_MSE / (sample_spatial_variance_of_target + 1e-7))`, followed by averaging over fields and windows. The replay uses batch size 64, stride 1, ordered windows and the official test loader's global `drop_last=True`. With 35 files, five trajectories of 200 frames per file and four context frames, this yields 34,300 candidate windows, 535 full batches and 34,240 scored windows. The omitted 60 windows come from the final partial batch. The release window rule is fixed before looking at the score. [Release VRMSE](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/benchmark/metrics/spatial.py) · [Release reduction](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/benchmark/trainer/training.py)

The November 5, 2024 repository revision already listed 0.8395 for this FNO. In that same revision, both ordinary test entry points ran the full loader, with raw fields and a configured batch size of 64. The training loop used shorter passes for intermediate validation. The post-training test used the final model in memory, and standalone validation defaulted to `recent.pt` when available. The checkpoint digest underlying the table remains unknown. [Contemporaneous table](https://github.com/PolymathicAI/the_well/blob/5b1f594b782d7e0f866ed7741bcfb9477dbe788e/datasets/rayleigh_benard/README.md#L51-L53) · [November evaluation paths](https://github.com/PolymathicAI/the_well/blob/5b1f594b782d7e0f866ed7741bcfb9477dbe788e/the_well/benchmark/trainer/training.py#L383-L474) · [November test construction](https://github.com/PolymathicAI/the_well/blob/5b1f594b782d7e0f866ed7741bcfb9477dbe788e/the_well/benchmark/data/datamodule.py#L126-L140) · [November batch size](https://github.com/PolymathicAI/the_well/blob/5b1f594b782d7e0f866ed7741bcfb9477dbe788e/the_well/benchmark/configs/data/rayleigh_benard.yaml) · [Release checkpoint selection](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/benchmark/utils/experiment_utils.py#L64-L86)

The authors documented a test normalization fix in release v1.1.0 on April 4, 2025. A maintainer later described normalization and pre-release axis conventions as reproducibility issues for some public models. The discussion leaves the cause of any discrepancy for this particular Rayleigh–Bénard FNO open. [Release notes](https://github.com/PolymathicAI/the_well/releases/tag/v1.1.0) · [Maintainer's explanation](https://github.com/PolymathicAI/the_well/issues/49#issuecomment-3513232215)

## GPU evaluation and file verification

The Slurm log for allocation `10000012` records one NVIDIA A30 with 24,576 MiB of memory and driver 580.82.07. The job specifies GPU forward microbatches of four. The reduction reconstructs the configured batches of 64. The deployed evaluator uses float32 without autocast, sets PyTorch matmul precision to `high`, and enables the cuDNN benchmark and TF32 allowance. The `high` setting allows accelerated kernels. The runtime log does not identify the kernel used by each layer. The release entry point likewise enables cuDNN benchmarking and sets matmul precision to `high`. [Release numerical settings](https://github.com/PolymathicAI/the_well/blob/560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a/the_well/benchmark/train.py#L125-L128) · [Project evaluator](evaluate.py)

The deployed evaluator, source manifest, staging code and Slurm script matched the local copies by SHA-256 at the time of evaluation. The evaluator digest is `f4b4915e9f3036fa7cbe1130d305cbb71861e1561691d3bbdd9eeeae31c2f5fc`. The source manifest digest is `5eb5c52593da0673114c0fc7df47b2d4872db129ae53852750ceeaa66c38db63`. The manifest covers 35 HDF5 files across five Rayleigh and seven Prandtl numbers, the released model and configuration, and the statistics file (38 objects, 37,950,614,253 bytes). The course experiment uses the separately resampled `rayleigh_benard_uniform` data at Prandtl number 1 with a different test split. [Staging manifest](source_manifest.json) · [Stage verifier](stage.py)

At 06:15:22 UTC on December 5, 2026, HPC3 recorded successful byte verification of all 38 objects. Every source revision, file path, length, and SHA-256 in the staging receipt agrees with the frozen manifest. The GPU evaluator recorded PyTorch `2.3.0a0+git022cd98`, CUDA 12.2, cuDNN 8.9.6, and NVIDIA A30. Its full-split configuration records 34,240 planned scored windows, four context frames, microbatch four, batch size 64, and global partial-batch dropping. Its evaluator, source manifest, model and statistics digests agree with the local source and staging receipt. The downloaded receipt and runtime configuration match their HPC3 copies byte for byte (SHA-256 prefixes `954748691e41` and `8cbd8ce9c346`).

- HPC3 staging receipt · `generated/official_well_baseline/allocations/10000012/stage_manifest.json`
- Recorded GPU evaluation configuration · `generated/official_well_baseline/full_trajectory_scores/evaluation_config.json`

The allocation completed the one-step test on 35 files, 175 trajectories and all 34,240 prespecified scored windows. The historical raw-input FNO scored **0.549173**, a signed difference of **−0.290327** from the paper's test VRMSE of 0.8395. The separate normalized-input sensitivity scored 0.834874, and carrying the last observed raw frame forward scored 0.198714. The historical replay therefore did not reproduce the reported Table 2 value to four decimal places. The sensitivity score alone cannot identify the original run settings. The final result retains every runtime configuration field above and has SHA-256 `9d498ebc8136cd7693929172bfd5323ffba3105c73741ca57b29493084d31180`.

- Full test result and per-field scores · `generated/official_well_baseline/final_summary.json`

## Computed implementation check

On December 4, 2026, on a CPU using PyTorch 2.15.0, float32, one thread and Neural Operator 0.3.0, strict loading succeeded for both the March 2025 wrapper and the November correction. Input was synthetic Gaussian `torch.randn(1, 16, 36, 24, generator=torch.Generator().manual_seed(20261204))`. In evaluation mode, the March wrapper and this project's `evaluate.load_model` had bitwise-identical `1 × 4 × 36 × 24` outputs (maximum absolute error 0, `atol=rtol=0`). Applying the November correction to exactly the same weights and input yielded a maximum absolute difference of 3.646683931 and RMS difference of 0.951429486. This tests implementation identity on a recorded input. It contains no physical test examples and yields no benchmark score.

To repeat this diagnostic on a CPU with the old dependencies installed, clone the pinned source repository into `WELL_GIT`, set `WELL_MODEL` to the verified safetensors file and execute the snippet from the project's root. It extracts the upstream wrapper from each revision. Only import-time dependencies for unrelated architectures were bypassed in the macOS test.

```python
import ast
import os
from pathlib import Path
import subprocess
import sys
import torch
from neuralop.models.fno import FNO
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path("official_well_baseline").resolve()))
from evaluate import load_model

torch.set_num_threads(1)
weights = os.environ["WELL_MODEL"]
state = {name.removeprefix("model."): tensor for name, tensor in load_file(weights).items()}
historical = "dc7b10b54f8aba6d71d4f6dc8086e6b9828421dd"
corrected = "21e51f6313ccd520e1f0af78e7f74ec649e8b80a"

def upstream_model(revision):
    source = subprocess.check_output([
        "git", "-C", os.environ["WELL_GIT"], "show",
        revision + ":the_well/benchmark/models/fno/__init__.py",
    ])
    wrapper = next(node for node in ast.parse(source).body
                   if isinstance(node, ast.ClassDef) and node.name == "NeuralOpsCheckpointWrapper")
    scope = dict(neuralop_FNO=FNO, torch=torch, checkpoint=checkpoint)
    exec(compile(ast.Module(body=[wrapper], type_ignores=[]), revision, "exec"), scope)
    model = scope["NeuralOpsCheckpointWrapper"](n_modes=(16, 16), in_channels=16,
        out_channels=4, hidden_channels=128, gradient_checkpointing=False)
    model.load_state_dict(state, strict=True)
    return model.eval()

x = torch.randn(1, 16, 36, 24, generator=torch.Generator().manual_seed(20261204))
with torch.inference_mode():
    release = upstream_model(historical)(x)
    replay = load_model(Path(weights), torch.device("cpu"))(x)
    torch.testing.assert_close(release, replay, atol=0, rtol=0)
    delta = upstream_model(corrected)(x) - release
    print(delta.abs().max().item(), delta.square().mean().sqrt().item())
```

The replay verifies the released checkpoint under the recorded evaluation conditions. The original training random state, hardware kernels, scoring command and run behind each published score remain unknown.
