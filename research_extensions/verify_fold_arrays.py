"""Independently check each coarse array and all three sets of group-training statistics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


GROUPS = {
    "original": ([0, 1, 2, 3, 4, 5], [6, 7], [8, 9]),
    "fold_01": ([2, 3, 4, 5, 6, 7], [8, 9], [0, 1]),
    "fold_23": ([4, 5, 6, 7, 8, 9], [0, 1], [2, 3]),
}
ATOL, RTOL = 2e-12, 1e-12


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**22), b""):
            value.update(chunk)
    return value.hexdigest()


def compare(left, right):
    left = np.asarray(left)
    np.testing.assert_allclose(left, right, atol=ATOL, rtol=RTOL, equal_nan=False)
    return float(np.abs(left - right).max())


def verify(source_path, fold_root):
    source = json.loads(source_path.read_text())
    if digest(source_path) != "6b3f218b7f0d98fbb412a0818a102cb2775f1c8f4214a308d5886b93d6fc1f2c":
        raise ValueError("Unexpected source manifest")
    moments = {}
    source_rows = source["trajectories"]
    assert len({r["id"] for r in source_rows}) == len(source_rows) == 250
    assert len({r["sha256"] for r in source_rows}) == 250
    assert len({(r["group_id"], r["amplitude"], r["rayleigh"]) for r in source_rows}) == 250
    q_error = 0.0
    byte_count = 0
    for row in source_rows:
        path = source_path.parent / row["path"]
        if digest(path) != row["sha256"]:
            raise ValueError("Array SHA-256 mismatch: " + row["id"])
        byte_count += path.stat().st_size
        arr = np.load(path, allow_pickle=False, mmap_mode="r")
        assert arr.shape == (200, 4, 256, 64) and arr.dtype == np.float32
        sums = np.zeros(4)
        squares = np.zeros(4)
        q = []
        for start in range(0, 200, 10):
            block = arr[start:start+10].astype(np.float64)
            q.extend((block[:, 0] * block[:, 2]).mean(axis=(1, 2)))
            if start >= 20:
                sums += block.sum(axis=(0, 2, 3))
                squares += np.square(block).sum(axis=(0, 2, 3))
        q_error = max(q_error, compare(q, row["q_coarse"]))
        moments[row["id"]] = (sums, squares)

    reports = {}
    for label, (train, val, test) in GROUPS.items():
        path = source_path if label == "original" else fold_root / label / "manifest.json"
        fold = json.loads(path.read_text())
        rows = fold["trajectories"]
        assert len(rows) == 250
        for new, old in zip(rows, source_rows):
            assert set(new) == set(old)
            assert all(new[key] == old[key] for key in old if key not in ("split", "path"))
            assert (path.parent / new["path"]).resolve() == (source_path.parent / old["path"]).resolve()
        counts = []
        for groups, split in [(train, "train"), (val, "val"), (test, "test")]:
            selected = [r for r in rows if r["split"] == split]
            assert {r["group_id"] for r in selected} == set(groups)
            assert len(selected) == 25 * len(groups)
            counts.append(len(selected))
        assert len(set(train) | set(val) | set(test)) == len(train) + len(val) + len(test) == 10
        selected = [r for r in rows if r["group_id"] in train]
        count = 256 * 64 * 180 * len(selected)
        sums, squares = np.sum([moments[r["id"]] for r in selected], axis=0)
        mean = sums / count
        std = np.sqrt(squares / count - np.square(mean))
        norm = fold["normalization"]
        assert norm["channel_values_per_channel"] == count and norm["n_training_frames"] == 27000
        assert norm["frame_start_inclusive"] == 20 and norm["frame_stop_exclusive"] == 200
        report = {"manifest_sha256": digest(path), "groups_train_val_test": [train, val, test],
                  "trajectory_counts_train_val_test": counts, "field_mean": mean.tolist(),
                  "field_sd": std.tolist(), "field_mean_max_abs_error": compare(mean, norm["channel_mean"]),
                  "field_sd_max_abs_error": compare(std, norm["channel_std"])}
        offsets = []
        coarse_scales = {}
        native_scales = {}
        if label != "original":
            native = json.loads((path.parent / "native_flux_reference.json").read_text())
            assert native["coarse_manifest_sha256"] == report["manifest_sha256"]
        for ra in source["rayleigh_values"]:
            subset = [r for r in selected if r["rayleigh"] == ra]
            q = np.concatenate([r["q_coarse"][20:] for r in subset])
            assert q.size == 5400
            key = str(int(ra))
            coarse_scales[key] = float(np.std(q))
            offsets.append(compare(coarse_scales[key], norm["q_by_rayleigh"][key]["std"]))
            offsets.append(compare(np.mean(q), norm["q_by_rayleigh"][key]["mean"]))
            if label != "original":
                native_scales[key] = float(np.std(np.concatenate([r["q_native"][20:] for r in subset])))
                offsets.append(compare(native_scales[key], native["q_scale_by_rayleigh"][key]))
        report.update(coarse_train_flux_sd=coarse_scales, native_train_flux_sd=native_scales,
                      train_flux_moments_max_abs_error=max(offsets))
        reports[label] = report
    return {"status": "pass", "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "command": sys.argv,
            "seed": None, "solver": "deterministic float64 raw sums and second moments, independent of original Welford merge",
            "shape_per_array": [200, 4, 256, 64], "arrays_sha256_matched": 250, "total_bytes_verified": byte_count,
            "all_frame_coarse_flux_max_abs_error": q_error, "absolute_tolerance": ATOL, "relative_tolerance": RTOL,
            "script_sha256": digest(Path(__file__)), "folds": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=Path("data_full/manifest.json"))
    parser.add_argument("--fold-root", type=Path, default=Path("generated/robustness_extensions/fold_data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = verify(args.source_manifest.resolve(), args.fold_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + "." + str(os.getpid()) + ".part")
    temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    os.replace(temp, args.output)
    print("Verified 250 original array hashes and three no-overlap training folds.", flush=True)
