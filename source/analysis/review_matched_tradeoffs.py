"""Recheck endpoint-only effects, trajectory pairing and discrete Pareto dominance.

Run from the project root: .venv/bin/python source/analysis/review_matched_tradeoffs.py
All scores use held-out groups 8 and 9 on the 256 x 64 grid at forecast step 100.
"""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from final_flux_mechanism import HORIZONS, RAYLEIGH, SEEDS, check, w1
from rollout_timing_effects import load_scores


ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "generated"
ROBUST = GEN / "robustness_analysis"
OUT = GEN / "reviewer_diagnostics"
ORIGINAL = GEN / "factorial_study/phases/fno_coarse/principal"
HIGH = GEN / "coarse_flux_0p1/principal"
WEIGHTS = (0.0, 0.01, 0.1)


def average_scores(rows, keys):
    return {key: mean(row[key] for row in rows) for key in keys}


def dump_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def timing_contrasts():
    scores = load_scores(GEN / "robustness_extensions/rollout_probes")
    rows = []
    for seed in SEEDS:
        b, endpoint, every = (scores["flux", seed, 99, policy, 100]["scaled_w1"]
                              for policy in ("as_trained", "only_final", "each_step"))
        gain_all = b - every
        if gain_all <= 0:
            raise ValueError(f"Endpoint share lacks a positive full-schedule benefit for seed {seed}")
        rows.append(dict(seed=seed, untreated_w1=b, endpoint_w1=endpoint, every_step_w1=every,
                         endpoint_gain=b - endpoint, every_step_gain=gain_all,
                         feedback_increment=endpoint - every, endpoint_fraction=(b - endpoint) / gain_all))
    averages = average_scores(rows, [key for key in rows[0] if key not in ("seed", "endpoint_fraction")])
    overall_ratio = averages["endpoint_gain"] / averages["every_step_gain"]
    rows.append(dict(seed="seed_means", **averages, endpoint_fraction=overall_ratio))
    return rows


def pareto_comparisons(points):
    rows = []
    for tag in (*SEEDS, "seed_means"):
        candidates = {}
        for weight in WEIGHTS:
            matched = [p for p in points if p["project_mean_uy"] and p["lambda_flux"] == weight
                       and (tag == "seed_means" or p["seed"] == tag)]
            expected = set(SEEDS) if tag == "seed_means" else {tag}
            if {p["seed"] for p in matched} != expected or len(matched) != len(expected):
                raise ValueError(f"Incomplete corrected cohort for {tag}, lambda={weight}")
            candidates[weight] = (mean(p["field_nrmse"] for p in matched), mean(p["scaled_w1"] for p in matched))
        for weight, (field, flux) in candidates.items():
            better = [w for w, (e, j) in candidates.items()
                      if e <= field and j <= flux and (e < field or j < flux)]
            rows.append(dict(seed=tag, lambda_flux=weight, field_nrmse=field, scaled_w1=flux,
                             nondominated=not better, dominated_by_weights=" ".join(map(str, better))))
    return rows


def paired_scores():
    rows, regional = [], []
    audit = json.loads((ROBUST / "fold_baseline_audit.json").read_text())["folds"]["original"]
    empirical = audit["macro_scaled_w1"]["100"]["train_time_ra_empirical_distribution"]
    for seed in SEEDS:
        hi = json.loads((HIGH / f"flux_seed{seed}/test_metrics.json").read_text())
        control = json.loads((ORIGINAL / f"projected_field_seed{seed}/test_metrics.json").read_text())
        if not (hi["origin"] == control["origin"] == 99
                and hi["manifest_sha256"] == control["manifest_sha256"] == audit["manifest_sha256"]):
            raise ValueError("Different input cohort or forecast origin")
        subset = []
        for ra in RAYLEIGH:
            high_reg = hi["by_rayleigh"][str(ra)]
            control_reg = control["by_rayleigh"][str(ra)]
            scale = high_reg["q_scale_training"]
            check(scale, control_reg["q_scale_training"])
            model_metrics = high_reg["horizons"]["100"]
            control_metrics = control_reg["horizons"]["100"]["model"]
            cases = [sorted(x["per_trajectory"], key=lambda c: c["id"])
                     for x in (model_metrics["model"], model_metrics["persistence"], control_metrics)]
            if any(len(group) != 10 or len({c["id"] for c in group}) != 10 for group in cases):
                raise ValueError("Wrong number of cases within Rayleigh number")
            if not all([c["id"] for c in group] == [c["id"] for c in cases[0]] for group in cases):
                raise ValueError("Unmatched forecasts and targets")

            def column(group, name):
                return np.array([case[name] for case in cases[group]], dtype=np.float64)

            target = column(0, "q_reference")
            check(column(1, "q_reference"), target)
            check(column(2, "q_reference"), target)
            stripped = column(0, "q_covariance_component")
            raw = column(0, "q_prediction")
            check(stripped + column(0, "q_mean_flow_component"), raw)
            vals = {}
            for label, pred in (("raw", raw), ("stripped", stripped), ("persistence", column(1, "q_prediction")),
                                ("control_c", column(2, "q_prediction"))):
                vals[label + "_w1"] = float(w1(pred, target) / scale)
                vals[label + "_paired_mae"] = float(np.abs(pred - target).mean() / scale)
            # Marginally each index of a uniform permutation receives each target with probability 1/n.
            vals["stripped_random_pairing_expected_mae"] = float(np.abs(stripped[:, None] - target).mean() / scale)
            check(vals["raw_w1"], model_metrics["model"]["q_w1_train_scaled"])
            check(vals["persistence_w1"], model_metrics["persistence"]["q_w1_train_scaled"])
            check(vals["control_c_w1"], control_metrics["q_w1_train_scaled"])
            check(vals["stripped_paired_mae"], model_metrics["model"]["mean_flow_diagnostics"]["counterfactual_projected_q_mae"] / scale)
            regional.append(dict(seed=seed, rayleigh=ra, **vals))
            subset.append(vals)
        aggregate = average_scores(subset, subset[0].keys())
        check(aggregate["persistence_w1"], audit["macro_scaled_w1"]["100"]["persistence"])
        rows.append(dict(seed=seed, **aggregate, training_empirical_w1=empirical))
    rows.append(dict(seed="seed_means", **average_scores(rows, [key for key in rows[0] if key != "seed"])))
    return rows, regional


def loss_decomposition():
    """Held-out, training-form flux MSE before/after removing the final mean mode.

    For each matched case, e is the fluctuation-only forecast minus true total
    flux and m is the predicted mean-flow flux, in training-SD units. Then
    the original total squared residual is (e + m)^2.
    """
    rows = []
    sources = []
    native = GEN / "factorial_study/phases/fno_native/principal"
    settings = [("256x64", ORIGINAL, "field", 0.), ("256x64", ORIGINAL, "flux", .01),
                ("512x128", native, "field", 0.), ("512x128", native, "flux", .01),
                ("256x64", HIGH, "flux", .1)]
    for grid, directory, arm, weight in settings:
        for seed in SEEDS:
            source = directory / f"{arm}_seed{seed}/test_metrics.json"
            sources.append(source)
            test = json.loads(source.read_text())
            for h in HORIZONS:
                details = []
                for ra in RAYLEIGH:
                    reg = test["by_rayleigh"][str(ra)]
                    cases = reg["horizons"][str(h)]["model"]["per_trajectory"]
                    if len(cases) != 10 or set(c["noise_group"] for c in cases) != {8, 9}:
                        raise ValueError("Unexpected regime composition")

                    def scaled(key):
                        return np.array([c[key] for c in cases]) / reg["q_scale_training"]

                    e = scaled("q_covariance_component") - scaled("q_reference")
                    m = scaled("q_mean_flow_component")
                    total = scaled("q_prediction") - scaled("q_reference")
                    check(total, e + m)
                    values = {"raw_mse": float(np.mean(total**2)), "stripped_mse": float(np.mean(e**2)),
                              "mean_squared_mean_flow_flux": float(np.mean(m**2)), "twice_residual_mean_flow_product": float(2 * np.mean(e*m)),
                              "stripped_bias": float(np.mean(e)), "mean_flow_flux": float(np.mean(m))}
                    check(values["raw_mse"], values["stripped_mse"] + values["mean_squared_mean_flow_flux"] + values["twice_residual_mean_flow_product"])
                    check(float(np.abs(total).mean()), reg["horizons"][str(h)]["model"]["q_mae"] / reg["q_scale_training"])
                    details.append(values)
                    rows.append(dict(grid=grid, seed=seed, lambda_flux=weight, horizon=h, rayleigh=ra, **values))
                rows.append(dict(grid=grid, seed=seed, lambda_flux=weight, horizon=h, rayleigh="macro",
                                 **average_scores(details, details[0].keys())))
    return rows, sources


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = json.loads((ROBUST / "weight_response_physical_audit.json").read_text())
    if records["status"] != "pass" or records["runs"] != 18:
        raise ValueError("Unverified field/W1 coordinates")
    pareto = pareto_comparisons(records["recomputed_model_points"])
    timing = timing_contrasts()
    paired, regional = paired_scores()
    squared_loss, loss_sources = loss_decomposition()
    files = {"matched_loss_decomposition.csv": squared_loss, "matched_timing.csv": timing, "matched_postprocessing.csv": paired,
             "matched_conditional_by_rayleigh.csv": regional, "matched_pareto.csv": pareto}
    for name, rows in files.items():
        dump_csv(name, rows)
    inputs = [ROBUST / "weight_response_physical_audit.json", ROBUST / "fold_baseline_audit.json",
              ROOT / "research_extensions/rollout_probes_design.json"]
    inputs += [GEN / "robustness_extensions/rollout_probes" / name
               for name in ("by_trajectory.csv", "per_seed.csv", "verification.csv", "status.json")]
    inputs += loss_sources
    for seed in SEEDS:
        inputs += [HIGH / f"flux_seed{seed}/test_metrics.json",
                   ORIGINAL / f"projected_field_seed{seed}/test_metrics.json"]
    report = {
        "evidence": "computed", "status": "verified", "command": ".venv/bin/python source/analysis/review_matched_tradeoffs.py",
        "dimensions": {"grid": [256, 64], "seeds": list(SEEDS), "rayleigh": list(RAYLEIGH),
                       "origin": 99, "horizon": 100, "test_trajectories_per_seed": 50, "test_groups": [8, 9]},
        "solver": "Deterministic CPU reanalysis; no model retraining. Sorted empirical W1 and matched MAE, scaled within Ra.",
        "tolerance": {"raw_score_absolute": 1e-12, "raw_score_relative": 0, "pareto": "strict dominance on unrounded coordinates"},
        "endpoint_fraction_ratio_of_means": timing[-1]["endpoint_fraction"],
        "endpoint_fraction_mean_of_seed_ratios": mean(r["endpoint_fraction"] for r in timing[:-1]),
        "ratio_interpretation": "Endpoint-only W1 gain divided by every-step W1 gain, conditional on the schedule contrast; not a causal attribution.",
        "matched_loss_decomposition": "Forecast steps 1/10/50/100, original coarse/native A/B and follow-up coarse uncorrected 0.1. Per-trajectory MSE without the training coefficient lambda; c is the predicted mean-flow flux and e is the stripped residual against the full reference. Each row verifies raw MSE = stripped MSE + E[c^2] + 2E[e c]. Units are squared training flux SD. This is a held-out fixed-endpoint comparison, not a training gradient record.",
        "paired_errors": "Each prediction is compared to its own trajectory. Random pairing averages all 10x10 assignments analytically within each Ra.",
        "pareto_scope": "Only the three corrected weights on the original split at step 100. Seed means are arithmetic means before dominance comparisons.",
        "inputs_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "outputs": list(files),
    }
    (OUT / "matched_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({name: len(rows) for name, rows in files.items()}))


if __name__ == "__main__":
    main()
