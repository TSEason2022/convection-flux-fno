"""Reconstruct the high-weight flux decomposition on the original coarse-grid test split."""
from pathlib import Path
import argparse
import csv
import json
from statistics import mean

from final_flux_mechanism import (
    ATOL, HORIZONS, RAYLEIGH, SEEDS, check, regime_metrics, verify_physical_fields,
)

METRICS = (
    "flux_w1_scaled", "strip_w1_scaled", "flux_bias_scaled", "mean_flow_bias_scaled",
    "fluctuating_flux_bias_scaled", "horizontal_mean_uy_rms", "reference_horizontal_mean_uy_rms",
)
ROOT = Path(__file__).resolve().parents[2]


def summarize(rows):
    rows = list(rows)
    return {key: mean(row[key] for row in rows) for key in METRICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, help="Destination for the CSV and audit record.")
    parser.add_argument("--verify-fields", action="store_true",
                        help="Recompute flux and covariance from all saved physical fields.")
    args = parser.parse_args()
    root = args.project_root
    sources = {
        "uncorrected": root / "generated/coarse_flux_0p1",
        "corrected": root / "generated/robustness_extensions/corrected_0p1",
    }
    rows, runs, max_error = [], [], 0.
    for setting, source in sources.items():
        corrected = setting == "corrected"
        arm = "projected_flux" if corrected else "flux"
        summary = json.loads((source / "study_summary.json").read_text())
        if summary["completed_training_runs"] != 3 or summary["completed_test_runs"] != 3:
            raise ValueError(f"Incomplete high-weight study: {source}")
        for seed in SEEDS:
            run = source / "principal" / f"{arm}_seed{seed}"
            trained = json.loads((run / "training_summary.json").read_text())
            spec = trained["spec"]
            data = json.loads((run / "test_metrics.json").read_text())
            if not (spec["seed"] == seed and spec["lambda_flux"] == 0.1
                    and spec["project_mean_uy"] is corrected and trained["steps_completed"] == 60700
                    and trained["best_checkpoint_sha256"] == data["checkpoint_sha256"]
                    and data["split"] == "test" and data["origin"] == 99
                    and tuple(data["horizons"]) == HORIZONS
                    and set(map(int, data["by_rayleigh"])) == set(RAYLEIGH)):
                raise ValueError(f"Unexpected run or test protocol: {run}")
            run_error = None
            if args.verify_fields:
                run_error = verify_physical_fields(run, data, (256, 64))
                max_error = max(max_error, run_error)
            runs.append({"setting": setting, "seed": seed, "checkpoint": data["checkpoint_sha256"],
                         "raw_field_max_abs_error": run_error})
            for h in HORIZONS:
                regimes = []
                for ra in RAYLEIGH:
                    regime = data["by_rayleigh"][str(ra)]
                    values = regime_metrics(regime, h)
                    pairs = regime["horizons"][str(h)]["model"]["per_trajectory"]
                    ranked_predictions = sorted(case["q_prediction"] for case in pairs)
                    ranked_references = sorted(case["q_reference"] for case in pairs)
                    ranks_above = sum(pred > ref for pred, ref in zip(ranked_predictions, ranked_references))
                    item = {"setting": setting, "seed": seed, "horizon": h, "rayleigh": ra,
                            "sorted_fluxes_above_reference": ranks_above,
                            **{key: values[key] for key in METRICS}}
                    regimes.append(item)
                check(summarize(regimes)["flux_w1_scaled"], data["macro_by_horizon"][str(h)]["model"]["scaled_w1"])
                rows.extend(regimes)
    out = args.output_dir or root / "generated/robustness_analysis"
    out.mkdir(exist_ok=True, parents=True)
    csv_path = out / "high_weight_flux_mechanism.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "status": "verified", "evidence": "computed", "lambda_flux": 0.1,
        "command": ".venv/bin/python -B source/analysis/high_weight_flux_mechanism.py"
                   + (" --verify-fields" if args.verify_fields else ""),
        "grid": [256, 64], "channels": ["b", "ux", "uy", "p"], "test_trajectories": 50,
        "noise_groups": [8, 9], "origin": 99, "horizons": HORIZONS, "seeds": SEEDS,
        "method": "Empirical one-dimensional W1 uses sorted predictions and full, unmodified references. "
                  "The stripped score uses predicted covariance flux alone. Each flux score is divided "
                  "by its Rayleigh number's training flux SD. Each macro mean weights all five regimes equally.",
        "bias_identity": "total signed bias = mean-flow signed bias + fluctuation signed bias",
        "fields_checked_per_model_and_tensor": 200 if args.verify_fields else 0, "rtol": 0, "atol": ATOL,
        "raw_field_max_abs_error": max_error if args.verify_fields else None, "runs": runs,
        "means_over_regimes_and_seeds": [
            {"setting": setting, "horizon": h, **summarize(row for row in rows
             if row["setting"] == setting and row["horizon"] == h)}
            for setting in sources for h in HORIZONS],
        "per_seed_per_regime_records": csv_path.name,
    }
    if args.verify_fields:
        (out / "high_weight_flux_mechanism.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(rows)} records. Largest raw-field discrepancy: {report['raw_field_max_abs_error']}")


if __name__ == "__main__":
    main()
