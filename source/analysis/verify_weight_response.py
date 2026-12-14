"""Independently verify 100-step weight-response coordinates from saved physical fields.

Run from the project root with the project Python. The default audits both correction
settings and all three weights. Use --original-only to check the original 12 runs,
or --figure-table to also verify every plotted seed coordinate and three-seed mean.
The program prints its JSON evidence record only after all checks pass.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


SEEDS = (20261116, 20261117, 20261118)
FIELDS = ["buoyancy", "velocity_x", "velocity_y", "pressure"]
HORIZONS = [1, 10, 50, 100]
ORIGIN = 99
HORIZON = 100
ATOL = 1e-12


def read_json(path):
    return json.loads(path.read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def flux(fields):
    return (fields[:, 0] * fields[:, 2]).mean(axis=(-2, -1))


class Deviations:
    def __init__(self):
        self.maxima = defaultdict(float)

    def check(self, label, observed, expected, location):
        delta = float(np.max(np.abs(np.asarray(observed) - np.asarray(expected))))
        if not np.isfinite(delta) or delta > ATOL:
            raise ValueError(f"{location}: {label} differs by {delta}, absolute tolerance {ATOL}")
        self.maxima[label] = max(self.maxima[label], delta)


def check_forecast(pred, q_pred, ref, q_ref, std, ids, rayleigh, scales, metrics,
                   model, errors, location):
    w1s, nrmses = [], []
    by_ra = metrics["by_rayleigh"]
    require(set(by_ra) == {str(int(ra)) for ra in set(rayleigh)}, f"{location}: wrong Ra set")
    for ra in sorted(set(rayleigh)):
        take = np.flatnonzero(rayleigh == ra)
        where = f"{location}/{model}/Ra={ra}"
        require(len(take) == 10, f"{where}: expected ten trajectories")
        section = by_ra[str(ra)]
        errors.check("training_q_scale", section["q_scale_training"], scales[ra], where)
        target = section["horizons"][str(HORIZON)][model]
        forecast = pred[take]
        failed = int((~np.isfinite(forecast).all(axis=(1, 2, 3))).sum())
        if failed:
            require(target["status"] == "nonfinite_rollout"
                    and target["nonfinite_trajectories"] == failed, f"{where}: nonfinite count")
            continue
        require(target["status"] == "finite", f"{where}: finite physical fields")
        q = q_pred[take]
        target_q = q_ref[take]
        scaled = np.abs(np.sort(q) - np.sort(target_q)).mean() / scales[ra]
        residuals = (forecast - ref[take]) / std[None, :, None, None]
        field = np.sqrt(np.mean(residuals ** 2, axis=(1, 2, 3)))
        rows = {row["id"]: row for row in target["per_trajectory"]}
        names = [ids[n] for n in take]
        require(len(target["per_trajectory"]) == len(rows) == 10
                and set(names) == set(rows), f"{where}: trajectory identities")
        for label, computed, key in (("physical_predicted_flux", q, "q_prediction"),
                                     ("physical_reference_flux", target_q, "q_reference"),
                                     ("trajectory_field_nrmse", field, "field_nrmse")):
            errors.check(label, computed, [rows[name][key] for name in names], where)
        errors.check("per_ra_scaled_w1", scaled, target["q_w1_train_scaled"], where)
        errors.check("per_ra_field_nrmse", field.mean(), target["field_nrmse"], where)
        w1s.append(float(scaled))
        nrmses.append(float(field.mean()))
    saved = metrics["macro_by_horizon"][str(HORIZON)][model]
    if len(w1s) != len(scales):
        require(saved["status"] == "nonfinite_rollout" and saved["scaled_w1"] is None
                and saved["field_nrmse"] is None, f"{location}: failed result omitted")
        return {"status": "nonfinite_rollout", "scaled_w1": None, "field_nrmse": None}
    require(saved["status"] == "finite", f"{location}: wrong macro status")
    result = {"scaled_w1": float(np.mean(w1s)), "field_nrmse": float(np.mean(nrmses))}
    for metric, value in result.items():
        errors.check("macro_" + metric, value, saved[metric], location)
    return {"status": "finite", **result}


def read_endpoint(arrays, name):
    tensor = arrays[name]
    require(tensor.shape == (50, 4, 4, 256, 64) and tensor.dtype == np.float32,
            f"{name}: unexpected raw field dtype or dimensions")
    return tensor[:, HORIZONS.index(HORIZON)].astype(np.float64)


def check_run(path, seed, weight, corrected, held_out, std, scales, manifest_hash,
              common, errors):
    metrics = read_json(path / "test_metrics.json")
    training = read_json(path / "training_summary.json")
    spec = training["spec"]
    require((spec["seed"], spec["lambda_flux"], spec["project_mean_uy"], spec["phase_id"])
            == (seed, weight, corrected, "fno_coarse"), f"{path}: training identity")
    require(training["status"] == "complete" and
            training["best_checkpoint_sha256"] == metrics["checkpoint_sha256"]
            and training["best_step"] == metrics["selected_step"], f"{path}: checkpoint")
    require(metrics["split"] == "test" and metrics["origin"] == ORIGIN
            and metrics["horizons"] == HORIZONS and metrics["manifest_sha256"] == manifest_hash,
            f"{path}: manifest or test endpoint mismatch")
    with np.load(path / "test_selected_fields.npz", allow_pickle=False) as z:
        ids = z["trajectory_ids"].tolist()
        require(len(ids) == len(set(ids)) == 50 and set(ids) == set(held_out),
                f"{path}: unexpected test set")
        require(z["origin"].item() == ORIGIN and z["horizons"].tolist() == HORIZONS,
                f"{path}: saved field indices")
        np.testing.assert_array_equal(z["channel_std"], std)
        rayleigh = np.asarray([int(held_out[k]["rayleigh"]) for k in ids])
        order = np.argsort(ids)
        ref = read_endpoint(z, "reference")
        q_ref = flux(ref)
        require(np.isfinite(ref).all(), f"{path}: nonfinite test reference")
        errors.check("reference_flux_vs_manifest", q_ref,
                     [held_out[k]["q_coarse"][ORIGIN + HORIZON] for k in ids], path)
        by_method = {}
        for key, kind in (("persistence", "persistence"), ("prediction", "model")):
            pred = read_endpoint(z, key)
            q_pred = flux(pred)
            if kind == "persistence":
                errors.check("origin_flux_vs_manifest", q_pred,
                             [held_out[k]["q_coarse"][ORIGIN] for k in ids], path)
                for label, array in (("reference", ref), ("persistence", pred)):
                    digest = hashlib.sha256(array[order].tobytes()).hexdigest()
                    require(common.setdefault(label, digest) == digest,
                            f"{path}: differing physical {label} fields")
            by_method[kind] = check_forecast(pred, q_pred, ref, q_ref, std, ids, rayleigh,
                                             scales, metrics, kind, errors, path)
    return {"seed": seed, "lambda_flux": weight, "project_mean_uy": corrected, **by_method["model"]}


def check_figure(path, runs, errors):
    expected = {(r["project_mean_uy"], r["lambda_flux"], str(r["seed"])): r for r in runs}
    for corrected, weight in {(r["project_mean_uy"], r["lambda_flux"]) for r in runs}:
        group = [expected[corrected, weight, str(seed)] for seed in SEEDS]
        finite = all(r["status"] == "finite" for r in group)
        expected[corrected, weight, ""] = dict(
            status="finite" if finite else "nonfinite_seed_retained",
            **{key: float(np.mean([r[key] for r in group])) if finite else None
               for key in ("scaled_w1", "field_nrmse")})
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            require(row["row_type"] == ("seed" if row["seed"] else "mean")
                    and row["project_mean_uy"] in {"True", "False"}
                    and int(row["horizon"]) == HORIZON, f"{path}: unexpected row type")
            key = row["project_mean_uy"] == "True", float(row["lambda_flux"]), row["seed"]
            record = expected.pop(key)
            require(row["status"] == record["status"], f"{path}: wrong status {key}")
            for metric in ("scaled_w1", "field_nrmse"):
                if record[metric] is None:
                    require(row[metric] == "", f"{path}: expected an empty coordinate for {key}")
                else:
                    errors.check("figure_" + metric, float(row[metric]), record[metric], key)
    require(not expected, f"{path}: missing figure coordinates: {list(expected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("generated/factorial_study"))
    parser.add_argument("--uncorrected", type=Path, default=Path("generated/coarse_flux_0p1"))
    parser.add_argument("--corrected", type=Path,
                        default=Path("generated/robustness_extensions/corrected_0p1"))
    parser.add_argument("--manifest", type=Path, default=Path("generated/full_data_manifest.json"))
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--figure-table", type=Path)
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    require(manifest["channels"] == FIELDS and manifest["shape_per_trajectory"] == [200, 4, 256, 64],
            "Unexpected coarse manifest channels or dimensions")
    held_out = {r["id"]: r for r in manifest["trajectories"] if r["split"] == "test"}
    require({r["group_id"] for r in held_out.values()} == {8, 9}, "Unexpected test groups")
    normal = manifest["normalization"]
    std = np.asarray(normal["channel_std"], dtype=np.float32)
    scales = {int(float(k)): v for k, v in normal["q_scale_by_rayleigh"].items()}
    require(len(scales) == 5 and min(scales.values()) > 0, "Unexpected training flux scales")
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    common = {}
    errors = Deviations()
    rows = []
    weights = (0., .01) if args.original_only else (0., .01, .1)
    for corrected in (False, True):
        for weight in weights:
            root = args.parent / "phases" / "fno_coarse"
            if weight == .1:
                root = args.corrected if corrected else args.uncorrected
            arm = ("projected_" if corrected else "") + ("field" if weight == 0 else "flux")
            for seed in SEEDS:
                run = root / "principal" / f"{arm}_seed{seed}"
                rows.append(check_run(run, seed, weight, corrected, held_out, std, scales,
                                      digest, common, errors))
    if args.figure_table:
        check_figure(args.figure_table, rows, errors)
    print(json.dumps({
        "status": "pass", "evidence": "Recomputed from float32 physical fields in float64.",
        "runs": len(rows), "origin": ORIGIN, "forecast_horizon": HORIZON,
        "grid": [256, 64], "channels": FIELDS, "rayleighs": sorted(scales),
        "test_trajectories": len(held_out), "manifest_sha256": digest,
        "tolerance": {"atol": ATOL, "rtol": 0}, "max_absolute_errors": dict(errors.maxima),
        "ordered_endpoint_field_sha256_float64": common,
        "verified_figure_table": str(args.figure_table) if args.figure_table else None,
        "recomputed_model_points": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
