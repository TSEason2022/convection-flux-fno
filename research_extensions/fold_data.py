"""Prepare two group-disjoint rotations of the frozen 256 x 64 Well dataset."""

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from long_study import acquire_full


SOURCE_SHA256 = "6b3f218b7f0d98fbb412a0818a102cb2775f1c8f4214a308d5886b93d6fc1f2c"
FOLDS = {
    "fold_01": {"train": [2, 3, 4, 5, 6, 7], "val": [8, 9], "test": [0, 1]},
    "fold_23": {"train": [4, 5, 6, 7, 8, 9], "val": [0, 1], "test": [2, 3]},
}
NORMALIZATION_ATOL = 2e-12
NORMALIZATION_RTOL = 1e-12
IDENTITY_KEYS = ("id", "sha256", "rayleigh", "amplitude", "group_id", "split", "times",
                 "q_native", "q_coarse", "source_url", "source_row")


def configure_protocol(protocol, fold):
    """Return an independent protocol using this fold's train, validation and test groups."""
    groups = FOLDS[fold]
    updated = copy.deepcopy(protocol)
    data = updated["data"]
    for split, field in (("train", "train_group_ids"), ("val", "validation_group_ids"), ("test", "test_group_ids")):
        data[field] = list(groups[split])
    data["split_trajectory_counts"] = [150, 50, 50]
    data["resolution"] = [256, 64]
    data["pilot_test_exposure"] = (
        "Supplemental rotation defined after the original factorial study. Groups 8 and 9 appeared in its "
        "test set. The new test groups previously contributed to training other models."
    )
    return updated


def check_original(source, manifest, output):
    """Check file identities and reproduce the published training statistics once per output root."""
    receipt = output / "verification.json"
    original_code_sha = acquire_full.sha256_file(acquire_full.__file__)
    if original_code_sha != manifest["source_script_sha256"]:
        raise ValueError("Original normalization and acquisition source does not match the frozen manifest")
    provenance = {"source_manifest": str(source), "source_manifest_sha256": SOURCE_SHA256,
                  "source_dataset_hash": manifest["dataset_hash"], "acquisition_code_sha256": original_code_sha,
                  "fold_code_sha256": acquire_full.sha256_file(__file__)}
    if receipt.is_file():
        existing = json.loads(receipt.read_bytes())
        if existing["status"] != "pass" or any(existing.get(k) != v for k, v in provenance.items()):
            raise ValueError("Existing data-preparation receipt has different provenance: " + str(receipt))
        return
    rows = manifest["trajectories"]
    for row in rows:
        path = source.parent / row["path"]
        if acquire_full.sha256_file(path) != row["sha256"]:
            raise ValueError("Coarse trajectory SHA-256 mismatch: " + str(path))
    print("Verified frozen arrays; checking original train-only normalization", flush=True)
    original = acquire_full.compute_normalization(rows, SimpleNamespace(output=source.parent))
    deviations = {}

    def compare(expected, actual, field="normalization"):
        if isinstance(expected, dict):
            if expected.keys() != actual.keys():
                raise ValueError("Original normalization schema changed at " + field)
            for key in expected:
                compare(expected[key], actual[key], field + "." + key)
        elif isinstance(expected, str):
            if expected != actual:
                raise ValueError("Original normalization metadata mismatch at " + field)
        else:
            np.testing.assert_allclose(actual, expected, atol=NORMALIZATION_ATOL, rtol=NORMALIZATION_RTOL,
                                       equal_nan=False, err_msg=field)
            deviations[field] = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))

    compare(manifest["normalization"], original)
    acquire_full.atomic_json(receipt, dict(provenance, status="pass", verified_array_count=len(rows),
        counts=manifest["split_counts"], groups=manifest["frozen_split"],
        absolute_tolerance=NORMALIZATION_ATOL, relative_tolerance=NORMALIZATION_RTOL,
        maximum_absolute_error=max(deviations.values()), absolute_errors=deviations))


def write_fold(source, original, folder, fold):
    split = FOLDS[fold]
    split_for_group = {group: role for role, groups in split.items() for group in groups}
    rows = []
    for row in original["trajectories"]:
        rows.append(dict(row, split=split_for_group[row["group_id"]],
                         path=os.path.relpath(source.parent / row["path"], folder)))
    for role, groups in split.items():
        observed = [(r["rayleigh"], r["amplitude"], r["group_id"]) for r in rows if r["split"] == role]
        expected = {(ra, amp, g) for ra in original["rayleigh_values"] for amp in original["amplitudes"] for g in groups}
        if set(observed) != expected or len(observed) != len(expected):
            raise ValueError("Invalid fold membership for " + role)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Computing {fold} normalization from training trajectories", flush=True)
    norm = acquire_full.compute_normalization(rows, SimpleNamespace(output=folder))
    audit = {"fold": fold, "groups": split, "split_counts": original["split_counts"],
             "source_manifest_sha256": SOURCE_SHA256, "source_dataset_hash": original["dataset_hash"],
             "source_group_audit_sha256": original["audit_sha256"], "fold_code_sha256": acquire_full.sha256_file(__file__),
             "training_frame_slice": [20, 200], "channel_order": original["channels"],
             "arrays": "Original coarse arrays, shared read-only; source order preserved."}
    audit_path = folder / "fold_audit.json"
    acquire_full.atomic_json(audit_path, audit)
    audit_hash = acquire_full.sha256_file(audit_path)
    identity = {"trajectories": [{k: r[k] for k in IDENTITY_KEYS} for r in rows],
                "channels": original["channels"], "normalization": norm, "x": original["x"], "y": original["y"],
                "audit_sha256": audit_hash}
    manifest = dict(original, trajectories=rows, normalization=norm, frozen_split=split, audit_sha256=audit_hash,
        dataset_hash=hashlib.sha256(acquire_full.canonical_bytes(identity)).hexdigest(),
        fold=fold, fold_source_sha256=SOURCE_SHA256, source_group_audit_sha256=original["audit_sha256"],
        test_exposure_note="Exploratory group rotation; these test groups were used to train earlier, distinct models.",
        command="python research_extensions/fold_data.py --source-manifest data_full/manifest.json --output FOLD_ROOT",
        evidence="Frozen coarse trajectories regrouped by initial-condition fingerprint; training-only statistics recomputed.")
    manifest_path = folder / "manifest.json"
    acquire_full.atomic_json(manifest_path, manifest)
    manifest_hash = acquire_full.sha256_file(manifest_path)
    # Common-reference transport evaluation needs native scalar flux, not native field arrays.
    q_scales = {}
    for ra in original["rayleigh_values"]:
        series = np.concatenate([np.asarray(r["q_native"][20:200], dtype=np.float64) for r in rows
                                 if r["split"] == "train" and r["rayleigh"] == ra])
        if series.size != 5400 or not np.isfinite(series).all():
            raise ValueError("Invalid native reference training series")
        q_scales[str(int(ra))] = max(float(series.std(ddof=0)), 1e-8)
    native_path = folder / "native_flux_reference.json"
    acquire_full.atomic_json(native_path, {"fold": fold, "scope": "Native scalar q train SD, frames 20..199",
        "coarse_manifest_sha256": manifest_hash, "source_manifest_sha256": SOURCE_SHA256,
        "q_native_source": "Same-row q_native in the hash-bound adjacent manifest.json",
        "training_groups": split["train"], "q_scale_by_rayleigh": q_scales})
    acquire_full.atomic_json(folder / "ready.json", {"status": "complete", "fold": fold,
        "source_manifest_sha256": SOURCE_SHA256, "manifest_sha256": manifest_hash, "audit_sha256": audit_hash,
        "native_flux_reference_sha256": acquire_full.sha256_file(native_path)})


def prepare_fold(source_manifest, output_dir, fold):
    """Prepare or reuse OUTPUT_DIR/<fold>/manifest.json; no trajectory arrays are copied."""
    if fold not in FOLDS:
        raise ValueError("Unknown fold: " + str(fold))
    source = Path(source_manifest).resolve()
    if acquire_full.sha256_file(source) != SOURCE_SHA256:
        raise ValueError("Expected the original 250-trajectory coarse manifest")
    original = json.loads(source.read_bytes())
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    folder = output / fold
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        check_original(source, original, output)
        ready = folder / "ready.json"
        if ready.is_file():
            data = json.loads(ready.read_bytes())
            if data["status"] != "complete" or data["fold"] != fold or data["source_manifest_sha256"] != SOURCE_SHA256:
                raise ValueError("Invalid fold-completion receipt: " + str(ready))
            for name, key in [("manifest.json", "manifest_sha256"), ("fold_audit.json", "audit_sha256"),
                              ("native_flux_reference.json", "native_flux_reference_sha256")]:
                if acquire_full.sha256_file(folder / name) != data[key]:
                    raise ValueError("Changed frozen fold file: " + str(folder / name))
        else:
            write_fold(source, original, folder, fold)
    return folder / "manifest.json"


def make_native_flux_reference(fold_manifest):
    """Construct the scalar-only native-reference object needed by train_suite.evaluate."""
    manifest_path = Path(fold_manifest)
    path = manifest_path.with_name("native_flux_reference.json")
    ref = json.loads(path.read_bytes())
    if ref["coarse_manifest_sha256"] != acquire_full.sha256_file(manifest_path):
        raise ValueError("Native reference is from a different coarse fold")
    manifest = json.loads(manifest_path.read_bytes())
    rows = {(float(r["rayleigh"]), float(r["amplitude"]), int(r["group_id"])): r for r in manifest["trajectories"]}
    return SimpleNamespace(path=path, by_physical_key=rows,
                           q_scale={float(k): float(v) for k, v in ref["q_scale_by_rayleigh"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=Path("data_full/manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", choices=FOLDS)
    args = parser.parse_args()
    for fold in ([args.fold] if args.fold else FOLDS):
        print(prepare_fold(args.source_manifest, args.output, fold), flush=True)


if __name__ == "__main__":
    main()
