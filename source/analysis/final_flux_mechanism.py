"""Audit horizontal-mean and fluctuating flux in the frozen factorial test runs.

Run from the project root with
  .venv/bin/python source/analysis/final_flux_mechanism.py --verify-fields
For the separate, completed coarse-grid sensitivity experiment, add
  --supplement generated/coarse_flux_0p1
This writes flux_mechanism_lambda_0p1.csv and checks all three new seeds.

One output row represents one grid, trained model, seed and forecast horizon.
Within each Rayleigh number the ensemble is ten paired trajectories (two noise
groups and five amplitudes), evaluated from frame 99. Each row averages its
five regime-specific numbers equally. Flux and velocity values are physical
nondimensional quantities. Columns ending in "_scaled" use each regime's
own-grid training flux SD before averaging. The two dispersion columns use
population SD across the ten ensemble members (ddof=0). "strip" evaluates
the frozen prediction's fluctuating flux against the original full reference
flux, with no retraining or change to the trajectory. Bias and SD comparisons
describe aspects of the ensemble distributions; they do not add up to W1.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from transport_physics_diagnostics import components


PHASES = {"fno_coarse": (256, 64), "fno_native": (512, 128)}
ARMS = ("field", "flux", "projected_field", "projected_flux")
SEEDS = (20261116, 20261117, 20261118)
HORIZONS = (1, 10, 50, 100)
RAYLEIGH = tuple(10 ** n for n in range(6, 11))
ATOL = 1e-12


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0, equal_nan=False)


def w1(predicted, reference):
    return np.abs(np.sort(predicted) - np.sort(reference)).mean()


def regime_metrics(regime, horizon):
    model = regime["horizons"][str(horizon)]["model"]
    if model["status"] != "finite" or model["nonfinite_trajectories"]:
        raise ValueError("Nonfinite forecast in the frozen test ensemble")
    cases = model["per_trajectory"]
    groups = {(int(c["noise_group"]), float(c["amplitude"])) for c in cases}
    if len(cases) != 10 or len(groups) != 10 or {g for g, _ in groups} != {8, 9}:
        raise ValueError("Incomplete test ensemble")

    def column(name):
        return np.array([c[name] for c in cases], dtype=np.float64)

    p, t = column("q_prediction"), column("q_reference")
    m, m_ref = column("q_mean_flow_component"), column("reference_q_mean_flow_component")
    f, f_ref = column("q_covariance_component"), column("reference_q_covariance_component")
    scale = regime["q_scale_training"]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training flux SD")
    check(p, m + f)
    check(t, m_ref + f_ref)
    diag = model["mean_flow_diagnostics"]
    values = {
        "horizontal_mean_uy_rms": column("horizontal_mean_uy_rms").mean(),
        "reference_horizontal_mean_uy_rms": column("reference_horizontal_mean_uy_rms").mean(),
        "mean_flow_flux_abs": np.abs(m).mean(),
        "reference_mean_flow_flux_abs": np.abs(m_ref).mean(),
        "mean_flow_flux_abs_scaled": np.abs(m).mean() / scale,
        "mean_flow_bias_scaled": (m - m_ref).mean() / scale,
        "fluctuating_flux_bias_scaled": (f - f_ref).mean() / scale,
        "flux_bias_scaled": (p - t).mean() / scale,
        "absolute_regime_bias_scaled": abs((p - t).mean()) / scale,
        "flux_mae": np.abs(p - t).mean(),
        "strip_flux_mae": np.abs(f - t).mean(),
        "flux_w1_scaled": w1(p, t) / scale,
        "strip_w1_scaled": w1(f, t) / scale,
        "predicted_flux_sd_scaled": p.std(ddof=0) / scale,
        "reference_flux_sd_scaled": t.std(ddof=0) / scale,
    }
    check(values["flux_w1_scaled"], model["q_w1_train_scaled"])
    check(values["flux_mae"], model["q_mae"])
    check(values["strip_flux_mae"], diag["counterfactual_projected_q_mae"])
    check(values["mean_flow_flux_abs"], diag["q_mean_flow_component_abs_mean"])
    check(values["horizontal_mean_uy_rms"], diag["horizontal_mean_uy_rms_mean"])
    check(values["flux_bias_scaled"], values["mean_flow_bias_scaled"] + values["fluctuating_flux_bias_scaled"])
    if values["absolute_regime_bias_scaled"] > values["flux_w1_scaled"] + ATOL:
        raise ValueError("W1 is smaller than its mean-displacement lower bound")
    return values


def verify_physical_fields(run, evaluation, shape):
    """Direct spatial covariance, independent of the producer's q-minus-mean formula."""
    by_id = {}
    for group in evaluation["by_rayleigh"].values():
        for h in HORIZONS:
            for case in group["horizons"][str(h)]["model"]["per_trajectory"]:
                by_id[case["id"], h] = case
    max_error = 0.0
    with np.load(run / "test_selected_fields.npz", allow_pickle=False) as arrays:
        ids = arrays["trajectory_ids"].tolist()
        if len(set(ids)) != 50 or int(arrays["origin"]) != 99:
            raise ValueError(f"Unexpected trajectory IDs or origin in {run}")
        np.testing.assert_array_equal(arrays["horizons"], HORIZONS)
        for name, prefix, q_column in (("prediction", "", "q_prediction"),
                                        ("reference", "reference_", "q_reference")):
            fields = arrays[name]
            if fields.shape != (50, len(HORIZONS), 4, *shape):
                raise ValueError(f"Unexpected {name} shape in {run}")
            observed, expected = [], []
            for i, trajectory in enumerate(ids):
                for j, h in enumerate(HORIZONS):
                    c = by_id[trajectory, h]
                    direct = components(fields[i, j])
                    observed.append([direct["q"], direct["mean_flow_q"], direct["fluctuation_q"],
                                     direct["horizontal_mean_uy_rms"], direct["identity_residual"]])
                    expected.append([c[q_column], c[prefix + "q_mean_flow_component"],
                                     c[prefix + "q_covariance_component"],
                                     c[prefix + "horizontal_mean_uy_rms"], 0.0])
            check(observed, expected)
            max_error = max(max_error, float(np.max(np.abs(np.subtract(observed, expected)))))
            del fields
    return max_error


def runs_to_analyze(args):
    if args.supplement is None:
        for phase in PHASES:
            for arm in ARMS:
                for seed in SEEDS:
                    yield phase, arm, seed, args.study / "phases" / phase / "principal" / f"{arm}_seed{seed}"
        return

    summary = json.loads((args.supplement / "study_summary.json").read_text())
    if not (summary["status"] == "complete" and summary["phase"] == "fno_coarse"
            and summary["completed_test_runs"] == 3 and summary["weight"] == 0.1
            and summary["project_mean_uy"] is False):
        raise ValueError("Expected the completed, uncorrected coarse-grid lambda=0.1 supplement")
    for seed in SEEDS:
        run = args.supplement / "principal" / f"flux_seed{seed}"
        training = json.loads((run / "training_summary.json").read_text())
        spec = training["spec"]
        if not (training["status"] == "complete" and training["steps_completed"] == 60700
                and spec["seed"] == seed and spec["lambda_flux"] == 0.1 and spec["project_mean_uy"] is False):
            raise ValueError(f"Unexpected supplementary run in {run}")
        yield "fno_coarse", "flux_lambda_0p1", seed, run


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", type=Path, default=Path("generated/factorial_study"))
    parser.add_argument("--supplement", type=Path, help="Analyze only the three post hoc lambda=0.1 runs in this directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-fields", action="store_true", help="Also read the archived physical fields for every selected run")
    args = parser.parse_args()
    if args.output is None:
        filename = "flux_mechanism.csv" if args.supplement is None else "flux_mechanism_lambda_0p1.csv"
        args.output = Path("generated/report_analysis") / filename
    rows = []
    max_field_error = 0.0
    for phase, arm, seed, run in runs_to_analyze(args):
        d = json.loads((run / "test_metrics.json").read_text())
        if d["split"] != "test" or d["origin"] != 99 or tuple(d["horizons"]) != HORIZONS:
            raise ValueError(f"Unexpected evaluation context in {run}")
        if set(map(int, d["by_rayleigh"])) != set(RAYLEIGH):
            raise ValueError(f"Unexpected Rayleigh coverage in {run}")
        for h in HORIZONS:
            regimes = [regime_metrics(d["by_rayleigh"][str(ra)], h) for ra in RAYLEIGH]
            means = {k: np.mean([r[k] for r in regimes]) for k in regimes[0]}
            check(means["flux_w1_scaled"], d["macro_by_horizon"][str(h)]["model"]["scaled_w1"])
            rows.append({"phase": phase, "arm": arm, "seed": seed, "horizon": h, **means})
        if args.verify_fields:
            max_field_error = max(max_field_error, verify_physical_fields(run, d, PHASES[phase]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} run/horizon rows; wrote {args.output}")
    if args.verify_fields:
        print(f"Maximum field-reconstruction residual {max_field_error:.3g} (atol {ATOL}, rtol 0)")
    if args.supplement is not None:
        for h in (1, 100):
            selected = [r for r in rows if r["horizon"] == h]
            print(f"Horizon {h}, mean across the three seeds")
            for key in ("mean_flow_bias_scaled", "fluctuating_flux_bias_scaled", "flux_bias_scaled",
                        "flux_w1_scaled", "strip_w1_scaled"):
                print(f"  {key}: {np.mean([r[key] for r in selected]):.6f}")
            print("  W1 reductions after removing the endpoint mean-flow component for each seed:")
            for r in selected:
                print(f"    {r['seed']}: {r['flux_w1_scaled'] - r['strip_w1_scaled']:+.6f}")


if __name__ == "__main__":
    main()
