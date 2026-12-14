"""Reconstruct fold-specific scalar flux baselines from the original trajectories."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from cross_fold_flux import FOLDS, RAYLEIGH, inspect_manifest


ORIGINAL = Path("generated/full_data_manifest.json")
EXTENSIONS = Path("generated/robustness_extensions")
OUTPUT = Path("generated/robustness_analysis/fold_baseline_audit.json")
METHODS = ("train_time_ra_empirical_distribution", "persistence")
HORIZONS = (1, 10, 50, 100)


def compute(fold, path, original, source_hash):
    manifest, manifest_hash, scales = inspect_manifest(path, fold)
    if fold != "original" and manifest["fold_source_sha256"] != source_hash:
        raise ValueError(f"Unexpected parent of {fold}")
    for trajectory in manifest["trajectories"]:
        parent = original[trajectory["id"]]
        if any(trajectory[key] != parent[key] for key in ("group_id", "amplitude", "rayleigh", "times", "q_coarse")):
            raise ValueError(f"Changed physical trajectory {trajectory['id']} in {fold}")
    regional = []
    max_difference = 0.0
    for ra in RAYLEIGH:
        train, test = [
            np.array([r["q_coarse"] for r in original.values()
                      if r["rayleigh"] == ra and r["group_id"] in FOLDS[fold][split]])
            for split in ("train", "test")
        ]
        if train.shape != (30, 200) or test.shape != (10, 200):
            raise ValueError(f"Unexpected {fold}/{ra} group support")
        for h in HORIZONS:
            target = test[:, 99+h]
            samples = [train[:, 99+h], test[:, 99]]
            row = {"rayleigh": ra, "horizon": h}
            for label, predictions in zip(METHODS, samples):
                # Repeat each sorted test observation to align the two equal-mass quantile grids.
                ref_quantiles = np.repeat(np.sort(target), len(predictions)//len(target))
                scaled_w1 = float(np.mean(np.abs(np.sort(predictions)-ref_quantiles)) / scales[ra])
                scipy_w1 = float(wasserstein_distance(predictions, target) / scales[ra])
                np.testing.assert_allclose(scaled_w1, scipy_w1, rtol=1e-12, atol=1e-12)
                max_difference = max(max_difference, abs(scaled_w1 - scipy_w1))
                row[label] = scaled_w1
            regional.append(row)
    macro = {
        str(h): {method: float(np.mean([r[method] for r in regional if r["horizon"] == h]))
                 for method in METHODS} for h in HORIZONS
    }
    summary_path = EXTENSIONS / fold / "study_summary.json"
    if fold == "original":
        original_output = Path("generated/factorial_analysis_20261204/training_flux_baseline/summary.json")
        saved = json.loads(original_output.read_text())["grids"]["fno_coarse"]["baselines_scaled_w1_by_horizon"]
        status = "original archived baseline verified"
    elif summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if summary["status"] != "complete" or summary["fold"] != fold:
            raise ValueError(f"Unexpected completed fold summary in {summary_path}")
        saved = {h: {method: scores[method]["q_w1_train_scaled"] for method in METHODS}
                 for h, scores in summary["baseline_macro_by_horizon"].items()}
        status = "completed fold suite baseline verified"
    else:
        saved = {}
        status = "manifest-based scores available; fold suite summary unavailable"
    if saved:
        for horizon, values in macro.items():
            for method, value in values.items():
                np.testing.assert_allclose(value, saved[horizon][method], rtol=1e-12, atol=1e-12)
    return {"groups": FOLDS[fold], "manifest_sha256": manifest_hash, "status": status,
            "macro_scaled_w1": macro, "per_rayleigh_scaled_w1": regional,
            "max_absolute_difference_between_w1_implementations": max_difference}


def main():
    source = ORIGINAL.read_bytes()
    source_hash = hashlib.sha256(source).hexdigest()
    original = {r["id"]: r for r in json.loads(source)["trajectories"]}
    result = {
        "evidence": "computed from same-frame scalar fluxes in the original coarse-grid source manifest",
        "command": ".venv/bin/python source/analysis/verify_fold_baselines.py",
        "date_first_recomputed_local": "2026-12-04 (America/Los_Angeles)",
        "source_manifest": str(ORIGINAL), "source_manifest_sha256": source_hash,
        "seed": None, "dimensions": "256 x 64; 250 trajectories with 200 frames; 5 Rayleigh regimes; per regime, 30 train fluxes against 10 test fluxes",
        "method": "One-dimensional empirical W1 from repeated sorted quantiles, checked against SciPy float64 Wasserstein distance. Mean over five regime-specific W1/train flux SD scores. Population SD uses each fold's own training frames 20..199.",
        "origin_index": 99, "horizons": HORIZONS, "rtol": 1e-12, "atol": 1e-12,
        "folds": {},
    }
    for fold in FOLDS:
        path = ORIGINAL if fold == "original" else EXTENSIONS / "fold_data" / fold / "manifest.json"
        result["folds"][fold] = compute(fold, path, original, source_hash)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
