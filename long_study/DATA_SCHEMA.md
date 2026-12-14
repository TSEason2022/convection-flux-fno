# Full Pr=1 data preparation

Complete acquisition on the CPU before starting a fresh training run. This script downloads about **52.43 GB** of native field payload through HTTP ranges and stores **13.11 GB** of coarse arrays. It never stores complete native HDF5 files. Four workers should fit comfortably in 16 GB RAM; allow at least 20 GB free output storage, preferably 30 GB. Network speed determines preparation time.

```sh
python long_study/acquire_full.py --output data_full --workers 4
```

Dependencies: Python >=3.10, numpy, h5py, fsspec, aiohttp. The script uses no torch or GPU. `--smoke` reads one initial frame and metadata only. `--audit-only` performs the complete cross-Rayleigh initial-condition audit without downloading trajectories. Default per-request timeout is 180 seconds with five attempts; both are configurable.

For an end-to-end real-array CPU smoke, run `--max-trajectories 1 --workers 1`. This still verifies the full cross-Rayleigh initial-condition audit, then writes one complete `[200,4,256,64]` trajectory and a manifest with **status `partial_smoke`**, `normalization: null`. The GPU smoke can inspect the first path for shape and gradient checks, but the main trainer must reject this partial manifest. A subsequent full command reuses the audited metadata and verified trajectory. A partial smoke refuses to overwrite a complete final manifest.

## Training contract

Read `data_full/manifest.json` and require `status == "complete"` and `schema_version == 1`. During acquisition this path explicitly has `status: preparing`. All paths are relative to the manifest directory. Record `dataset_hash` in training and evaluation artifacts; it binds data checksums, split assignment, coordinates, and normalization. `audit_sha256` binds the frozen provenance and grouping audit.

Each entry in `trajectories` includes:

| Field | Meaning |
|---|---|
| `id`, `path`, `sha256` | Stable identifier, relative NPY path, SHA-256 of the closed NPY file |
| `shape`, `dtype` | `[200, 4, 256, 64]`, float32; axes `[time, channel, x, y]` |
| `rayleigh`, `log10_rayleigh`, `prandtl` | Physical parameters; Prandtl is always 1 |
| `amplitude`, `group_id`, `split` | Initial-condition amplitude, derived noise group 0-9, train/val/test |
| `times` | 200 measured physical snapshot times, increasing; nominal 0.25 interval with jitter |
| `q_native`, `q_coarse` | 200 values each: arithmetic spatial mean of b*uy on native and coarse grids |
| `source_url`, `source_row`, `official_split` | Original file URL, row, and original distribution split |
| `noise_reference_correlation` | Verified cosine similarity to the selected pilot noise anchor |

Load an array with `np.load(manifest_dir / row["path"], mmap_mode="r", allow_pickle=False)`. Channel order is **buoyancy, velocity_x, velocity_y, pressure**. Top-level `x` and `y` contain the means of each two-point native coordinate block (256 and 64 values). Every field is coarsened by the same 2x2 block average, accumulated in float64 and stored as float32. Fields retain their original physical normalization in the NPY files.

`normalization.channel_mean` and `normalization.channel_std` have four elements. These statistics use **frames 20..199 inclusive of the 150 training trajectories only**, accumulated by a float64 Chan/Welford merge. Population standard deviations use ddof=0 and a floor of 1e-8; unfloored values are also stored. `q_mean`, `q_std`, `q_scale` describe training coarse flux values over the same frames, with `q_scale=max(q_std,1e-8)`. `q_by_rayleigh[str(int(Ra))]` supplies mean/std/scale and frame count within each training regime. Aliases `q_std_by_rayleigh` and `q_scale_by_rayleigh` use keys `str(float(Ra))`, such as `"1000000.0"`. Validation and test values are excluded from every normalization statistic.

## Frozen grouping and split

The complete design is five Rayleigh values (1e6, 1e7, 1e8, 1e9, 1e10), five amplitudes (0.2, 0.4, 0.6, 0.8, 1.0), and ten noise groups. Groups 0-5 train, 6-7 validate, 8-9 test, yielding **150/50/50** complete trajectories. No temporal windows from one trajectory cross splits.

The original source omits numeric simulator seed labels. Group IDs preserve the measured pilot grouping; they **must not be relabeled as simulator seeds 40-49**. Each anchor is an identified amplitude-1 trajectory at Ra=1e6. Subtract the initial buoyancy's horizontal mean, flatten, and L2-normalize; every initial frame must match exactly one anchor with cosine similarity >0.999. Before any full acquisition, verify all 250 distinct `(Ra, amplitude, group)` combinations and all split counts. Any unmatched group, ambiguous match, unexpected amplitude, shape, parameter, or nonuniform grid aborts preparation.

The previous pilot already inspected the two Ra=1e6, amplitude-1 test trajectories. This is disclosed in the final manifest; the expanded test evaluation is exploratory rather than a pristine confirmation set. The released manifest records the cross-Rayleigh audit for all 250 trajectories.

## Restart and integrity

`audit.json` freezes the full source-row mapping and split before acquisition. Every trajectory is written to a temporary NPY, flushed and fsynced, checksummed, and atomically renamed; only then is its JSON receipt written atomically. Interrupted runs restart with the same command. A matching receipt, expected shape/dtype, and verified full-file SHA allow reuse. Missing, mismatched, or corrupt entries are reacquired. Complete manifests are committed only after all 250 trajectories and training-only statistics succeed. `progress.json` supports monitoring without opening arrays.

The official uniform validation files retain the shorter `rayleigh_benard_...` filename and old `dataset_name` string. Actual coordinates are inspected, and all source grids must match. The authoritative URL list is [The Well registry](https://github.com/PolymathicAI/the_well/blob/master/the_well/utils/registry.yaml); scientific context is in the [uniform dataset documentation](https://polymathic-ai.org/the_well/datasets/rayleigh_benard_uniform/).
