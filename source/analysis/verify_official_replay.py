"""Independently reaggregate the saved one-step The Well checkpoint replay.

Run from the project root after the real full_trajectory_scores and
final_summary.json are available. No HDF5 files, GPU or network access needed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


FIELDS = ("buoyancy", "pressure", "velocity_x", "velocity_y")
MODES = ("historical_raw", "consistent_zscore", "raw_persistence")
SOURCE_RELEASE = "560d98cceb1f9316fe01ae1ae98dec2ce3c95b0a"
BATCH_SIZE = 64
TRAJECTORIES_PER_FILE = 5
WINDOWS_PER_TRAJECTORY = 200 - 4
PUBLISHED_TEST_VRMSE = 0.8395


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(result_dir, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    files = sorted((row for row in manifest["files"] if
                    row["repo_path"].startswith("data/test/") and
                    row["repo_path"].endswith(".hdf5")), key=lambda row: row["repo_path"])
    require(len(files) == 35, "Expected the 35-file official Rayleigh–Bénard test split.")
    summary = json.loads((result_dir / "final_summary.json").read_text())
    require(summary["status"] == "complete" and summary["scope"] == "full_official_test",
            "A completed full-test replay is required.")
    require(summary["official_release"] == SOURCE_RELEASE, "Unexpected historical release.")
    require(summary["manifest_sha256"] == file_sha256(manifest_path), "Source manifest mismatch.")
    for name, key in (("model.safetensors", "checkpoint_sha256"), ("stats.yaml", "stats_sha256")):
        source, = [row for row in manifest["files"] if Path(row["path"]).name == name]
        require(summary[key] == source["sha256"], f"Unexpected source identity for {name}.")
    require(summary["score_axes"] == ["window", list(MODES), list(FIELDS)], "Unexpected score axes.")
    require(summary["horizons"] == [1] and summary["context_frames"] == 4,
            "The release benchmark is four input frames and one target frame.")
    require(summary["official_batch_size"] == BATCH_SIZE and summary["drop_last_globally"] is True,
            "This audit implements the single-process, globally truncated release test loader.")

    n_trajectories = len(files) * TRAJECTORIES_PER_FILE
    n_candidate = n_trajectories * WINDOWS_PER_TRAJECTORY
    n_batches, dropped = divmod(n_candidate, BATCH_SIZE)
    n_scored = n_batches * BATCH_SIZE
    require(summary["full_dataset_candidate_windows"] == n_candidate and
            summary["full_dataset_dropped_windows"] == dropped and
            summary["evaluated_windows"] == n_scored and
            summary["evaluated_trajectories"] == n_trajectories and
            summary["evaluated_files"] == len(files), "Final summary coverage differs from the release rules.")

    values = np.empty((n_scored, len(MODES), len(FIELDS)), dtype=np.float32)
    rows = summary["trajectories"]
    require(len(rows) == n_trajectories, "Missing trajectory receipts.")
    trajectory_mean_error = 0.0
    for index, row in enumerate(rows):
        file_id, tr = divmod(index, TRAJECTORIES_PER_FILE)
        source = files[file_id]
        start = index * WINDOWS_PER_TRAJECTORY
        stop = min(start + WINDOWS_PER_TRAJECTORY, n_scored)
        relative = f"full_trajectory_scores/file{file_id:02d}_trajectory{tr}.npy"
        require(row["score_file"] == relative and row["file"] == Path(source["repo_path"]).name
                and row["file_sha256"] == source["sha256"] and row["trajectory_index"] == tr,
                f"Wrong official file, order, or trajectory ID for {relative}.")
        require((row["first_global_window"], row["windows"]) == (start, stop-start),
                f"Incorrect window coverage in {relative}.")
        score_file = result_dir / relative
        require(file_sha256(score_file) == row["score_file_sha256"], f"Digest mismatch in {relative}.")
        score = np.load(score_file, allow_pickle=False)
        require(score.shape == (stop-start, len(MODES), len(FIELDS)) and score.dtype == np.float32,
                f"Unexpected score tensor in {relative}.")
        require(np.isfinite(score).all() and (score >= 0).all(), f"Invalid VRMSE in {relative}.")
        values[start:stop] = score
        measured = score.mean(axis=(0, 2), dtype=np.float64)
        recorded = [row["mean_vrmse"][mode] for mode in MODES]
        np.testing.assert_allclose(measured, recorded, rtol=1e-12, atol=1e-12)
        trajectory_mean_error = max(trajectory_mean_error, float(np.max(np.abs(measured - recorded))))

    # Decode historical batch boundaries after concatenating all trajectories.
    # Recording a separate FP64 full-population estimate catches a per-file or
    # per-trajectory averaging mistake even if its FP32 roundoff is negligible.
    batches = values.reshape(n_batches, BATCH_SIZE, len(MODES), len(FIELDS))
    field_means = values.mean(axis=0, dtype=np.float64)
    total32 = np.zeros(len(MODES), dtype=np.float32)
    field32 = np.zeros((len(MODES), len(FIELDS)), dtype=np.float32)
    for batch in batches:
        batch_fields = batch.mean(axis=0, dtype=np.float32)
        total32 += batch_fields.mean(axis=1) / n_batches
        field32 += batch_fields / n_batches
    modes = {}
    for i, mode in enumerate(MODES):
        recorded = summary["results"][mode]
        reference = float(recorded["mean_vrmse"])
        published_fields = [recorded["per_field"][field] for field in FIELDS]
        # NumPy and PyTorch use different FP32 reduction trees inside a batch.
        np.testing.assert_allclose(total32[i], reference, rtol=5e-6, atol=2e-7)
        np.testing.assert_allclose(field32[i], published_fields, rtol=5e-6, atol=2e-7)
        total64 = math.fsum(field_means[i]) / len(FIELDS)
        np.testing.assert_allclose(total64, recorded["all_windows_float64_crosscheck"], rtol=1e-12, atol=1e-12)
        modes[mode] = {
            "float64_window_mean": total64,
            "independent_float32_batch_mean": float(total32[i]),
            "recorded_float32_batch_mean": reference,
            "float64_per_field": dict(zip(FIELDS, map(float, field_means[i]))),
        }

    primary = modes["historical_raw"]["recorded_float32_batch_mean"]
    difference = primary - PUBLISHED_TEST_VRMSE
    require(summary["published_single_step_test_vrmse"] == PUBLISHED_TEST_VRMSE,
            "Incorrect official test reference value.")
    np.testing.assert_allclose(summary["historical_minus_published"], difference, rtol=0, atol=1e-15)
    require(summary["agrees_at_reported_precision"] == (round(primary, 4) == PUBLISHED_TEST_VRMSE),
            "Published-precision agreement flag disagrees.")
    return {
        "status": "verified",
        "command": "python source/analysis/verify_official_replay.py",
        "source_release": SOURCE_RELEASE,
        "weights_sha256": summary["checkpoint_sha256"],
        "input_summary_sha256": file_sha256(result_dir / "final_summary.json"),
        "original_training_seed": "unknown; deterministic scoring of saved per-window values",
        "scoring_method": "independent NumPy FP32 batch reduction and FP64 window-weighted reduction",
        "tolerances": {"fp32_vs_archived": {"rtol": 5e-6, "atol": 2e-7},
                       "fp64_vs_archived": {"rtol": 1e-12, "atol": 1e-12}},
        "window_coverage": {"files": len(files), "trajectories": n_trajectories,
                            "candidate_windows": n_candidate, "scored_windows": n_scored,
                            "batches": n_batches, "batch_size": BATCH_SIZE,
                            "dropped_windows": dropped,
                            "last_trajectory_scored_windows": rows[-1]["windows"]},
        "modes": modes, "largest_trajectory_mean_abs_difference": trajectory_mean_error,
        "historical_raw_minus_published": difference,
        "agrees_with_published_at_four_decimals": round(primary, 4) == PUBLISHED_TEST_VRMSE,
        "interpretation": {
            "historical_raw": "released ordinary test loader: raw inputs and raw targets; primary comparison",
            "consistent_zscore": "normalized inputs and normalized targets; preprocessing sensitivity",
            "raw_persistence": "raw last input frame scored against the raw next frame",
        },
    }


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root / "generated/official_well_baseline")
    parser.add_argument("--manifest", type=Path, default=root / "official_well_baseline/source_manifest.json")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON receipt.")
    args = parser.parse_args()
    receipt = json.dumps(audit(args.results, args.manifest), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(receipt)
    print(receipt, end="")


if __name__ == "__main__":
    main()
