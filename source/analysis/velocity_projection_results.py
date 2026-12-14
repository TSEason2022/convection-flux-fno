"""Summarize the discrete projection probe on the original, unprojected labels.

Run from the project root after the completed nine-shard result is present:
    .venv/bin/python source/analysis/velocity_projection_results.py
The velocity and divergence diagnostics in the forecast table are means of
per-trajectory RMS values. The separate reference perturbation uses one
pooled volume-weighted L2 ratio over both velocity components and all 50
reference fields at frame 199, as computed by solenoidal_reference_floor.py.
"""

import argparse
import csv
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
POLICIES = {"none": "Uncorrected", "horizontal_mean": "Zero horizontal mean",
            "solenoidal": "Discrete solenoidal"}
SEEDS = (20261116, 20261117, 20261118)
REGIMES = tuple(10 ** p for p in range(6, 11))
DIAGNOSTICS = ("prediction_div_rms", "prediction_wall_normal_rms", "mean_uy_rms",
               "kinetic_energy_relative_error", "velocity_correction_rms")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def endpoint_rows(source):
    status = json.loads((source / "status.json").read_text())
    if (status["status"] != "complete" or status["completed_shards"] != 9
            or status["failed_audit_comparisons"] or status["nonfinite_trajectory_horizons"]
            or status["trajectory_horizon_rows"] != 2250):
        raise ValueError("Expected all three finite deployment policies with completed audit")
    audits = csv_rows(source / "verification.csv")
    if not audits or any(int(a["failed"]) or int(a["checked"]) <= 0 for a in audits):
        raise ValueError("Invalid control-replay verification")
    original = ROOT / "generated/factorial_study/phases/fno_coarse/principal"
    controls = {}
    for seed in SEEDS:
        model = json.loads((original / f"flux_seed{seed}" / "test_metrics.json").read_text())
        controls[seed] = model["checkpoint_sha256"]
    by_run = defaultdict(list)
    reference = {}
    for r in csv_rows(source / "by_trajectory.csv"):
        if r["horizon"] != "100":
            continue
        if r["origin"] != "99" or r["arm"] != "flux" or r["predictor"] != "model" or r["finite"] != "True":
            raise ValueError("Unexpected forecast cohort")
        trajectory, ra = r["trajectory"], int(r["rayleigh"])
        ref = (ra, float(r["q_ref"]), float(r["q_training_sd"]))
        if reference.setdefault(trajectory, ref) != ref:
            raise ValueError("Reference flux or scale changed under intervention")
        by_run[int(r["seed"]), r["policy"]].append(r)
    totals = {}
    for r in csv_rows(source / "per_seed.csv"):
        if r["horizon"] == "100" and r["predictor"] == "model" and r["noise_group"] == "all":
            key = int(r["seed"]), r["policy"]
            if key in totals or r["all_finite"] != "True" or int(r["test_trajectories"]) != 50:
                raise ValueError("Invalid aggregate")
            totals[key] = r
    out = []
    for policy in POLICIES:
        for seed in SEEDS:
            ident = json.loads((source / "shards" / f"{policy}_{seed}.json").read_text())["identity"]
            if (ident["checkpoint"] != controls[seed] or ident["operator_sha256"] != status["identity"]["operator_sha256"]
                    or ident["policy"] != policy or ident["seed"] != seed):
                raise ValueError("Deployment checkpoint or operator changed")
            rows = by_run[seed, policy]
            if len(rows) != 50 or len({r["trajectory"] for r in rows}) != 50:
                raise ValueError("Incomplete trajectory cohort")
            w1 = []
            for ra in REGIMES:
                group = [r for r in rows if int(r["rayleigh"]) == ra]
                if len(group) != 10 or len({r["q_training_sd"] for r in group}) != 1:
                    raise ValueError("Incomplete or inconsistent ensemble")
                pred = sorted(float(r["q_pred"]) for r in group)
                ref = sorted(float(r["q_ref"]) for r in group)
                scale = float(group[0]["q_training_sd"])
                w1.append(mean(abs(p - t) for p, t in zip(pred, ref)) / scale)
            values = {key: mean(float(r[key]) for r in rows) for key in ("field_nrmse", *DIAGNOSTICS)}
            values["scaled_w1"] = mean(w1)
            for key in ("field_nrmse", "scaled_w1", "prediction_div_rms", "prediction_wall_normal_rms"):
                if not isclose(values[key], float(totals[seed, policy][key]), abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"Mismatch for {policy}, {seed}, {key}")
            if not all(isfinite(v) for v in values.values()):
                raise ValueError("Nonfinite endpoint diagnostic")
            out.append({"policy": policy, "seed": seed, "origin": 99, "target_frame": 199,
                        "checkpoint_sha256": controls[seed], **values})
    return out, status["identity"]["operator_sha256"]


def scientific(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa}\!\times\!10^{{{int(exponent)}}}$"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=ROOT / "generated/robustness_extensions/project_velocity")
    parser.add_argument("--reference-floor", type=Path, default=ROOT / "generated/report_analysis/solenoidal_reference_floor.json")
    parser.add_argument("--output", type=Path, default=ROOT / "generated/robustness_analysis")
    args = parser.parse_args()
    rows, operator_sha = endpoint_rows(args.source)
    floor = json.loads(args.reference_floor.read_text())
    if (floor["status"] != "passed" or floor["trajectories"] != 50 or floor["target_frame"] != 199
            or floor["horizon"] != 100
            or floor["inputs_sha256"]["research_extensions/solenoidal.py"] != operator_sha):
        raise ValueError("Unexpected reference projection audit")
    all_scores = {(r["policy"], r["seed"]): r for r in rows}
    for r in rows:
        for comparison, baseline in (("unmodified", "none"), ("mean_corrected", "horizontal_mean")):
            control = all_scores[baseline, r["seed"]]
            r[f"delta_w1_vs_{comparison}"] = r["scaled_w1"] - control["scaled_w1"]
            r[f"delta_field_nrmse_vs_{comparison}"] = r["field_nrmse"] - control["field_nrmse"]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "velocity_projection_by_seed.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    header = [r"\begin{tabular}{lrrrr}", r"\toprule",
              r"Per-step correction & Scaled ${W}_1$ & Field NRMSE & Div. RMS & Wall-normal RMS \\",
              r"\midrule"]
    for policy, label in POLICIES.items():
        group = [r for r in rows if r["policy"] == policy]
        w1, field, div, wall = (mean(r[k] for r in group) for k in
                                ("scaled_w1", "field_nrmse", "prediction_div_rms", "prediction_wall_normal_rms"))
        header.append(f"{label} & {w1:.4f} & {field:.4f} & {scientific(div)} & {scientific(wall)} " + r"\\")
    header.extend([r"\bottomrule", r"\end{tabular}"])
    (args.output / "velocity_projection_table.tex").write_text("\n".join(header) + "\n")
    for line in header[4:-2]:
        print(line)
    print(f"Reference pooled relative velocity perturbation: {100 * floor['pooled_relative_velocity_change_l2_volume_weighted']:.4f}%")


if __name__ == "__main__":
    main()
