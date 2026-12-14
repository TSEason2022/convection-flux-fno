"""Compare the completed factorial test runs with training-only flux baselines."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from training_flux_baselines import aggregate, digest, long_study


PHASES = {
    "fno_coarse": (Path("generated/full_data_manifest.json"), "q_coarse"),
    "fno_native": (Path("generated/native_metadata/manifest.json"), "q_native"),
}
BASELINES = ["train_time_ra_empirical_distribution", "train_time_ra_mean",
             "train_time_ra_median", "persistence"]


def grid_scores(phase, manifest, flux_key, plan):
    designs = {(entry["spec"]["variant"], entry["spec"]["seed"]) for entry in plan}
    if len(designs) != 12 or len(plan) != 12:
        raise ValueError(f"Expected twelve unique arm/seed pairs in {phase}")
    baselines = {}
    arms = defaultdict(dict)
    metric_hashes = {}
    per_regime = []
    max_reference_difference = 0.0
    for entry in plan:
        name = entry["name"]
        metrics_path = phase / "principal" / name / "test_metrics.json"
        metrics = json.loads(metrics_path.read_text())
        if metrics["split"] != "test" or metrics["origin"] != 99:
            raise ValueError(f"Unexpected test split or origin in {name}")
        cases, audit = long_study(manifest, metrics_path, flux_key)
        scores = aggregate(cases)
        if set(scores) != {"1", "10", "50", "100"}:
            raise ValueError(f"Incomplete horizon coverage in {name}")
        run_baselines = {
            h: {method: values[method]["q_w1_train_scaled"] for method in BASELINES}
            for h, values in scores.items()
        }
        if not baselines:
            if len(cases) != 20 or any(
                (case["training_sample_count"], case["reference_sample_count"],
                 case["train_group_count"], case["evaluation_group_count"]) != (30, 10, 6, 2)
                for case in cases
            ):
                raise ValueError("Expected five Rayleigh regimes and the declared train/test group counts")
            baselines = run_baselines
            per_regime = [
                {"rayleigh": case["rayleigh"], "horizon": case["horizon"],
                 "target_index": case["target_index"], "n_train": case["training_sample_count"],
                 "n_test": case["reference_sample_count"], "training_sd": case["training_flux_scale"],
                 "empirical_scaled_w1": case["scores"][BASELINES[0]]["q_w1_train_scaled"]}
                for case in cases
            ]
        elif baselines != run_baselines:
            raise ValueError(f"Baseline comparison changes across matched test runs: {name}")
        max_reference_difference = max(max_reference_difference, audit["reference_identity_max_abs_difference"])
        # Compare each reconstructed scalar score with the archived summary.
        for h, methods in scores.items():
            for method in ("model", "persistence"):
                stored = metrics["macro_by_horizon"][h][method]["scaled_w1"]
                np.testing.assert_allclose(methods[method]["q_w1_train_scaled"], stored,
                                           rtol=1e-10, atol=1e-12)
        variant = entry["spec"]["variant"]
        seed = entry["spec"]["seed"]
        arms[variant][seed] = {h: values["model"]["q_w1_train_scaled"] for h, values in scores.items()}
        metric_hashes[name] = digest(metrics_path)
    summary = {}
    for variant, seeds in arms.items():
        values = [seeds[seed]["100"] for seed in sorted(seeds)]
        summary[variant] = {
            "training_seeds": sorted(seeds),
            "model_scaled_w1_by_seed": values,
            "mean_model_scaled_w1": float(np.mean(values)),
            "seeds_below_empirical_scaled_w1": sum(v < baselines["100"][BASELINES[0]] for v in values),
        }
    return {
        "baselines_scaled_w1_by_horizon": baselines,
        "model_comparison_h100": summary,
        "per_rayleigh_baseline": per_regime,
        "model_scaled_w1_by_arm_seed_horizon": arms,
        "manifest": str(manifest),
        "manifest_sha256": digest(manifest),
        "test_metrics_sha256_by_run": metric_hashes,
        "max_abs_difference_test_flux_reference_vs_manifest": max_reference_difference,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path("generated/factorial_study"))
    parser.add_argument("--output", type=Path, default=Path(
        "generated/factorial_analysis_20261204/training_flux_baseline/summary.json"))
    args = parser.parse_args()
    plan_path = args.study_dir / "principal_run_plan.json"
    plan = json.loads(plan_path.read_text())["phases"]
    results = {
        "evidence": "computed supplementary test-set comparison of frozen models",
        "command": shlex.join([".venv/bin/python", *sys.argv]),
        "reproduce_from_project_root": ".venv/bin/python source/analysis/factorial_flux_baseline.py",
        "frozen_run_plan_sha256": digest(plan_path),
        "solver": "SciPy float64 empirical Wasserstein distance, no optimizer or random baseline draws",
        "baseline_seed": None,
        "status": "complete",
        "dimensions": "2 grids; 5 Rayleigh numbers; 30 training and 10 held-out trajectories per regime; 6 train and 2 test noise groups; 4 arms and 3 training seeds per grid",
        "target": "Time index 99+h, h in [1, 10, 50, 100]; one scalar per trajectory; equal amplitude weights.",
        "normalization": "Divide each regime's W1 by the training flux SD for that grid and regime. Average equally across the five regimes.",
        "baseline": "Use the training flux distribution at the known target frame, conditioned on Rayleigh number. The baseline ignores the input field and produces only a marginal distribution.",
        "tolerances": {"reference_atol": 1e-9, "reference_rtol": 1e-6,
                       "training_sd_atol": 1e-12, "training_sd_rtol": 1e-6,
                       "metric_atol": 1e-12, "metric_rtol": 1e-10},
        "grids": {grid: grid_scores(args.study_dir / "phases" / grid, manifest, flux_key, plan[grid])
                  for grid, (manifest, flux_key) in PHASES.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
