"""Post hoc train-only scalar-flux baselines; never changes training/selection.

Long-study example (validation or final test metrics):
  python source/analysis/training_flux_baselines.py --manifest generated/full_data_manifest.json \
    --metrics generated/long_study_60h_snapshot/tuning/lambda_0p0/validation_rollout_metrics.json \
    --flux-key q_coarse --output generated/analysis/validation_flux_baselines.json
Pilot example:
  python source/analysis/training_flux_baselines.py --pilot-npz data/pilot.npz \
    --pilot-predictions generated/fno_field/predictions.npz generated/fno_flux/predictions.npz \
    --output generated/analysis/pilot_flux_baselines.json

Every empirical sample is one trajectory at one fixed target frame. Times are
not pooled. Equal-amplitude mixtures are checked in long-study mode. Forecast
targets are read only for scoring/identity checks, never baseline fitting.
These deliberately simple baselines know Ra and target frame, but ignore the
observed forecast context; they are diagnostics, not full-field surrogates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.stats import wasserstein_distance


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_vector(values):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError("Expected a nonempty finite one-dimensional vector")
    return result


def score_case(train_values, reference, predictions, scale):
    """Unequal sample counts are supported by SciPy empirical CDF integration."""
    train = finite_vector(train_values)
    ref = finite_vector(reference)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training flux scale must be finite and positive")
    baseline_mean, baseline_median = float(train.mean()), float(np.median(train))
    candidates = {
        "train_time_ra_mean": np.full(ref.size, baseline_mean),
        "train_time_ra_median": np.full(ref.size, baseline_median),
        **predictions,
    }
    results = {}
    for name, values in candidates.items():
        pred = np.asarray(values, dtype=np.float64)
        if pred.shape != ref.shape:
            raise ValueError(f"Paired prediction shape mismatch: {name}")
        if not np.isfinite(pred).all():
            results[name] = {"status": "nonfinite_rollout", "no_failed_cases_discarded": True}
            continue
        distance = float(wasserstein_distance(pred, ref))
        results[name] = {
            "status": "finite", "q_w1": distance, "q_w1_train_scaled": distance / scale,
            "q_mae": float(np.abs(pred - ref).mean()), "q_bias": float((pred - ref).mean()),
        }
    distance = float(wasserstein_distance(train, ref))
    results["train_time_ra_empirical_distribution"] = {
        "status": "finite", "q_w1": distance, "q_w1_train_scaled": distance / scale,
        "q_mae": None, "q_bias": float(train.mean() - ref.mean()),
        "paired_error_note": "No pairing: this baseline predicts a distribution, not a trajectory-specific point.",
    }
    return {
        "training_sample_count": int(train.size), "reference_sample_count": int(ref.size),
        "training_mean": baseline_mean, "training_median": baseline_median,
        "training_flux_scale": float(scale), "scores": results,
    }


def balanced_amplitudes(records):
    counts = Counter(float(row["amplitude"]) for row in records)
    if not counts or len(set(counts.values())) != 1:
        raise ValueError("Unequal amplitude weights: this sidecar requires a balanced amplitude mixture")
    return dict(sorted(counts.items()))


def long_study(manifest_path, metrics_path, flux_key):
    manifest = json.loads(Path(manifest_path).read_text())
    metrics = json.loads(Path(metrics_path).read_text())
    if metrics.get("manifest_sha256") != digest(manifest_path):
        raise ValueError("Manifest bytes do not match the evaluated model's manifest SHA256")
    split = metrics["split"]
    if split not in {"val", "test"}:
        raise ValueError("Only saved validation/test evaluations are supported")
    rows = manifest["trajectories"]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate trajectory IDs")
    train = [row for row in rows if row["split"] == "train"]
    held = [row for row in rows if row["split"] == split]
    if not train or not held:
        raise ValueError("Missing train or evaluation trajectories")
    if {r["group_id"] for r in train} & {r["group_id"] for r in held}:
        raise ValueError("Noise-group leakage between training and evaluation")
    start = int(manifest["normalization"]["frame_start_inclusive"])
    stop = int(manifest["normalization"]["frame_stop_exclusive"])
    origin = int(metrics["origin"])
    horizons = [int(h) for h in metrics["horizons"]]
    if origin < 0 or not horizons or min(horizons) < 1 or len(set(horizons)) != len(horizons):
        raise ValueError("Invalid or duplicated forecast origin/horizons")
    expected_ras = {float(r["rayleigh"]) for r in held}
    recorded_ras = [float(k) for k in metrics["by_rayleigh"]]
    if not recorded_ras or len(set(recorded_ras)) != len(recorded_ras) or set(recorded_ras) != expected_ras:
        raise ValueError("Evaluation does not cover every declared Rayleigh regime")
    cases = []
    max_ref_error = 0.0
    for ra_key, entry in metrics["by_rayleigh"].items():
        ra = float(ra_key)
        recorded_horizons = [int(k) for k in entry["horizons"]]
        if len(set(recorded_horizons)) != len(recorded_horizons) or set(recorded_horizons) != set(horizons):
            raise ValueError("Evaluation does not cover every declared horizon")
        train_ra = [r for r in train if float(r["rayleigh"]) == ra]
        held_ra = [r for r in held if float(r["rayleigh"]) == ra]
        train_counts, held_counts = balanced_amplitudes(train_ra), balanced_amplitudes(held_ra)
        if set(train_counts) != set(held_counts):
            raise ValueError("Training/evaluation amplitude support differs")
        for row in train_ra + held_ra:
            if origin + max(horizons) >= len(row[flux_key]) or origin + max(horizons) >= len(row["times"]):
                raise ValueError("Forecast target index is out of bounds")
        if start < 0 or stop <= start or any(stop > len(row[flux_key]) for row in train_ra):
            raise ValueError("Training normalization frame range is out of bounds")
        # The scale uses all declared TRAIN frames, not forecast-target outcomes.
        train_series = np.asarray([r[flux_key][start:stop] for r in train_ra], dtype=np.float64)
        scale = max(float(train_series.std()), 1e-8)
        if not np.isclose(scale, entry["q_scale_training"], atol=1e-12, rtol=1e-6):
            raise ValueError("Selected flux representation does not match evaluated training scale")
        for h_key, result in entry["horizons"].items():
            horizon = int(h_key)
            target = origin + horizon
            # Persistence retains target metadata even if a model rollout fails.
            reference_rows = result["persistence"]["per_trajectory"]
            ids = [r["id"] for r in reference_rows]
            if len(ids) != len(set(ids)) or set(ids) != {r["id"] for r in held_ra}:
                raise ValueError("Evaluation trajectory IDs do not cover the declared split/regime")
            ref = np.asarray([r["q_reference"] for r in reference_rows], dtype=np.float64)
            manifest_ref = np.asarray([by_id[i][flux_key][target] for i in ids], dtype=np.float64)
            error = float(np.max(np.abs(ref - manifest_ref)))
            max_ref_error = max(max_ref_error, error)
            if not np.allclose(ref, manifest_ref, atol=1e-9, rtol=1e-6):
                raise ValueError("Flux reference/target-frame/representation identity check failed")
            predictions = {}
            for label in ["model", "persistence"]:
                item = result[label]
                if item["status"] != "finite":
                    predictions[label] = np.full(len(ids), np.nan)
                else:
                    mapping = {r["id"]: r for r in item["per_trajectory"]}
                    if len(mapping) != len(item["per_trajectory"]) or set(mapping) != set(ids):
                        raise ValueError("Model/reference trajectory pairing differs")
                    predictions[label] = [mapping[i]["q_prediction"] for i in ids]
            case = score_case([r[flux_key][target] for r in train_ra], ref, predictions, scale)
            case.update({
                "rayleigh": ra, "origin_index": origin, "horizon": horizon, "target_index": target,
                "target_time_range": [min(by_id[i]["times"][target] for i in ids), max(by_id[i]["times"][target] for i in ids)],
                "train_group_count": len({r["group_id"] for r in train_ra}),
                "evaluation_group_count": len({r["group_id"] for r in held_ra}),
                "train_count_by_amplitude": train_counts, "evaluation_count_by_amplitude": held_counts,
                "training_trajectory_ids": [r["id"] for r in train_ra], "evaluation_trajectory_ids": ids,
            })
            cases.append(case)
    return cases, {"mode": "long_study", "split": split, "flux_key": flux_key,
                   "reference_identity_max_abs_difference": max_ref_error,
                   "reference_identity_tolerance": {"atol": 1e-9, "rtol": 1e-6},
                   "checkpoint_sha256": metrics["checkpoint_sha256"], "selected_step": metrics["selected_step"],
                   "manifest_dataset_hash": manifest["dataset_hash"]}


def pilot(data_path, prediction_paths):
    data = np.load(data_path)
    q = np.asarray(data["q_coarse"], dtype=np.float64)
    train, held = data["train_indices"], data["test_indices"]
    if set(train) & set(held):
        raise ValueError("Training/test trajectories overlap")
    arrays = {Path(p).parent.name: np.load(p) for p in prediction_paths}
    first = next(iter(arrays.values()))
    origins = first["origins"].tolist()
    for a in arrays.values():
        if a["origins"].tolist() != origins or not np.array_equal(a["test_indices"], held):
            raise ValueError("Pilot context/trajectory pairing mismatch")
    scale = max(float(q[train, 20:200].std()), 1e-8)
    cases = []
    for oi, origin in enumerate(origins):
        for h in [1, 5, 10, 20]:
            ref = q[held, origin + h]
            predictions = {"persistence": q[held, origin]}
            for name, a in arrays.items():
                fields = np.asarray(a["prediction"][oi::len(origins), h - 1], dtype=np.float64)
                prediction_ref = np.asarray(a["reference"][oi::len(origins), h - 1], dtype=np.float64)
                if not np.allclose(np.mean(prediction_ref[:, 0] * prediction_ref[:, 2], axis=(-2, -1)), ref, atol=1e-12, rtol=1e-10):
                    raise ValueError("Pilot reference flux identity mismatch")
                predictions[name] = np.mean(fields[:, 0] * fields[:, 2], axis=(-2, -1))
            case = score_case(q[train, origin + h], ref, predictions, scale)
            case.update({"rayleigh": 1e6, "origin_index": origin, "horizon": h,
                         "target_index": origin + h, "target_time_range": [float(data["times"][origin + h])] * 2,
                         "train_group_count": len(train), "evaluation_group_count": len(held)})
            cases.append(case)
    return cases, {"mode": "pilot", "split": "test", "flux_key": "q_coarse",
                   "grid": [128, 32], "neural_training_seed": 20261115,
                   "reference_identity_tolerance": {"atol": 1e-12, "rtol": 1e-10}}


def aggregate(cases):
    """Equal mean over origins within Ra, then equal mean over Ra."""
    output = {}
    for horizon in sorted({c["horizon"] for c in cases}):
        selected = [c for c in cases if c["horizon"] == horizon]
        result = {}
        for name in selected[0]["scores"]:
            if any(c["scores"][name]["status"] != "finite" for c in selected):
                result[name] = {"status": "nonfinite_rollout", "no_failed_cases_discarded": True}
                continue
            scores = {"status": "finite"}
            for metric in ["q_w1", "q_w1_train_scaled", "q_mae", "q_bias"]:
                if any(c["scores"][name][metric] is None for c in selected):
                    scores[metric] = None
                else:
                    scores[metric] = float(np.mean([
                        np.mean([c["scores"][name][metric] for c in selected if c["rayleigh"] == ra])
                        for ra in sorted({c["rayleigh"] for c in selected})]))
            result[name] = scores
        output[str(horizon)] = result
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--flux-key", choices=["q_coarse", "q_native"])
    parser.add_argument("--pilot-npz", type=Path)
    parser.add_argument("--pilot-predictions", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pilot_npz:
        if not args.pilot_predictions or any([args.manifest, args.metrics, args.flux_key]):
            parser.error("Use either pilot inputs or long-study manifest/metrics/flux-key")
        inputs = [args.pilot_npz, *args.pilot_predictions]
        cases, details = pilot(args.pilot_npz, args.pilot_predictions)
    else:
        if not all([args.manifest, args.metrics, args.flux_key]) or args.pilot_predictions:
            parser.error("Long-study mode requires --manifest, --metrics, and --flux-key")
        inputs = [args.manifest, args.metrics]
        cases, details = long_study(args.manifest, args.metrics, args.flux_key)
    output = {
        "evidence": "computed post hoc secondary diagnostic; not a preregistered endpoint",
        "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": shlex.join([sys.executable, *sys.argv]), "seed": None,
        "source_sha256": digest(__file__), "inputs_sha256": {str(p): digest(p) for p in inputs},
        "solver": "direct float64 means/medians; scipy.stats.wasserstein_distance for unequal empirical sample counts",
        "baseline_fit_scope": "TRAIN trajectories only, conditioned on Ra and fixed target frame; no validation/test target used to fit or select baselines",
        "selection": "No hyperparameters or baseline choice selected using outcomes; all declared baselines retained; frozen study unchanged",
        "scope": "Time/Ra-conditioned equal-amplitude mixture, not stationary climatology or a conditional full-field forecast",
        "independence": "Training seeds, amplitudes, and origins do not add independent test noise groups",
        "macro_definition": "Equal mean over origins within each Rayleigh regime, then equal mean over regimes",
        **details, "macro_by_horizon": aggregate(cases), "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "split": details["split"], "cases": len(cases),
                      "macro_by_horizon": output["macro_by_horizon"]}, indent=2))


if __name__ == "__main__":
    main()
