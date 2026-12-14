"""Recompute paired spatial diagnostics from checkpoint-linked, per-trajectory data."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from verify_weight_response import SEEDS, require

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "generated/reviewer_diagnostics"
PROFILE = "time_transport_endpoint_profile_trajectories.csv"
GRADIENT = "flux_gradient_by_trajectory.csv"
PLUME = "plume_matched_trajectories.csv"


def load_rows(filename, digest):
    path = OUT / filename
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            f"Per-trajectory data differ from the physical-field receipt for {filename}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def physical_measurements(manifest_digest):
    """Yield metric, forecast, horizon, seed, trajectory, Ra, and measured value."""
    profile = json.loads((OUT / "time_transport_endpoint_profile.json").read_bytes())
    gradient = json.loads((OUT / "flux_gradient_verification.json").read_bytes())
    plume = json.loads((OUT / "plume_matched_receipt.json").read_bytes())
    checkpoints = {r["source"]: r["checkpoint_sha256"] for r in profile["checkpoints"]}
    require(profile["source_manifest_sha256"] == manifest_digest and len(checkpoints) == 18,
            "Wrong manifest or checkpoint panel")
    require(checkpoints == {r["path"]: r["checkpoint"] for r in gradient["sources"]}
            == {r["path"]: r["sha256"] for r in plume["checkpoints"]},
            "The physical diagnostics used different checkpoints")
    require(gradient["reference_position_sorted_f32_sha256"] == plume["truth_sha256_sorted_ids_float32"],
            "Reference arrays differ between the velocity Jacobian and plume diagnostics")
    rows = load_rows(PROFILE, profile["trajectory_sha256"])
    for row in rows:
        spec = (row["lambda_flux"], row["mean_flow_correction"], row["estimator"])
        arm = {("0.1", "False", "terminal_stripped"): "unconstrained_0.1_terminal_strip",
               ("0.1", "False", "model"): "unconstrained_0.1",
               ("0.0", "True", "model"): "corrected_0",
               ("0.0", "True", "persistence"): "persistence"}.get(spec)
        if arm:
            # Every run repeats the same persistence forecast. Count it once.
            if arm == "persistence" and int(row["seed"]) != SEEDS[0]:
                continue
            seed = "" if arm == "persistence" else row["seed"]
            yield ("paired_profile_mae_scaled", arm, 100, seed, row["trajectory"],
                   int(row["rayleigh"]), float(row["paired_profile_mae_scaled"]))

    rows = load_rows(GRADIENT, gradient["outputs"][GRADIENT])
    for row in rows:
        if row["horizon"] == "1" and (row["source"] == "reference" or
                (row["lambda_flux"], row["correction"]) == ("0.1", "False")):
            arm = "reference" if row["source"] == "reference" else "unconstrained_0.1"
            yield ("velocity_jacobian_k0_squared_fraction", arm, 1, row["seed"], row["trajectory"],
                   int(row["rayleigh"]), float(row["velocity_component_k0_fraction"]))

    rows = load_rows(PLUME, plume["outputs"][PLUME])
    for row in rows:
        if row["horizon"] not in ("1", "100"):
            continue
        arm = {("0.1", "False"): "unconstrained_0.1",
               ("0.0", "True"): "corrected_0",
               ("", ""): "persistence"}.get((row["lambda_flux"], row["corrected"]))
        if arm:
            yield ("fluctuation_map_spatial_pearson", arm, int(row["horizon"]), row["seed"], row["id"],
                   int(row["rayleigh"]), float(row["pearson_xy"]))


def main():
    manifest_bytes = (ROOT / "generated/full_data_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    held = {r["id"]: (int(r["rayleigh"]), r["group_id"]) for r in manifest["trajectories"]
            if r["split"] == "test"}
    regimes = sorted({ra for ra, group in held.values()})
    require(len(held) == 50 and len(regimes) == 5 and {g for ra, g in held.values()} == {8, 9},
            "Expected the original five-regime, two-group test panel")
    groups = defaultdict(dict)
    for metric, arm, horizon, seed, ident, ra, value in physical_measurements(hashlib.sha256(manifest_bytes).hexdigest()):
        cases = groups[metric, arm, horizon, seed]
        require(ident in held and ra == held[ident][0] and ident not in cases,
                f"Duplicate or mismatched {metric}/{arm}/{seed}/{ident}")
        require(float("-inf") < value < float("inf"), f"Undefined measurement {metric}/{ident}")
        cases[ident] = value

    combinations = sorted({(m, a, h) for m, a, h, s in groups})
    require(len(combinations) == 12, "Missing diagnostic, treatment or horizon")
    table = []
    for metric, arm, horizon in combinations:
        fixed = arm in ("reference", "persistence")
        seeds = [""] if fixed else [str(s) for s in SEEDS]
        for ra in [*regimes, "all"]:
            ids = [ident for ident, (regime, _) in held.items() if ra == "all" or regime == ra]
            require(len(ids) == (50 if ra == "all" else 10), "Unbalanced regime panel")
            means = []
            for seed in seeds:
                cases = groups[metric, arm, horizon, seed]
                require(cases.keys() == held.keys(), f"Wrong trajectories for {metric}/{arm}/{seed}")
                means.append(fmean(cases[i] for i in ids))
                table.append([metric, arm, horizon, seed or "fixed", ra, len(ids), means[-1]])
            if not fixed:
                table.append([metric, arm, horizon, "mean", ra, len(ids), fmean(means)])

    path = OUT / "spatial_evidence.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "forecast", "horizon", "seed", "rayleigh",
                         "distinct_test_trajectories", "value"))
        writer.writerows(table)
    print(f"Recomputed {len(table)} spatial diagnostic rows from three physical-field receipts.")


if __name__ == "__main__":
    main()
