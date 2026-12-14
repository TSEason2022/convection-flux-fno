"""Compare covariance-only flux supervision with the matched, unprojected coarse FNOs.

Run from the project root after retrieval:
    .venv/bin/python -B source/analysis/covariance_loss_comparison.py
All test scores use physical fields with the original full-flux definition.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_flux_mechanism import HORIZONS, RAYLEIGH, SEEDS, check, regime_metrics, verify_physical_fields
from full_coarse_weight_response import PHASE, compare_matched_run, plan_digest, read, read_run, require


ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "generated"
ORIGINAL = GENERATED / "factorial_study"
NEW = GENERATED / "covariance_flux_0p01"
ARMS = ("field_only", "full_flux", "covariance_flux")
LABELS = ("Field only", "Full flux", "Fluctuating flux")
KEYS = (
    "w1_scaled", "paired_mae_scaled", "paired_mse_scaled", "field_nrmse",
    "bias_scaled", "mean_flow_bias_scaled", "fluctuating_bias_scaled",
    "mean_flow_abs_scaled", "horizontal_mean_uy_rms", "stripped_w1_scaled",
    "stripped_paired_mse_scaled", "mse_change_on_restoring_mean_flow",
)
SEED_COLORS = ("#007491", "#c45e2f", "#6a5798")


def regular_metrics(regime, horizon):
    physics = regime_metrics(regime, horizon)
    result = regime["horizons"][str(horizon)]["model"]
    cases = result["per_trajectory"]
    predicted = np.array([c["q_prediction"] for c in cases])
    target = np.array([c["q_reference"] for c in cases])
    covariance = np.array([c["q_covariance_component"] for c in cases])
    scale = regime["q_scale_training"]
    u = (predicted - target) / scale
    e = (covariance - target) / scale
    m = (predicted - covariance) / scale
    field = mean(c["field_nrmse"] for c in cases)
    check(field, result["field_nrmse"])
    mse, stripped_mse = np.mean(u**2), np.mean(e**2)
    gain = mse - stripped_mse
    check(gain, np.mean(m**2 + 2 * m * e))
    return {
        "w1_scaled": physics["flux_w1_scaled"],
        "paired_mae_scaled": physics["flux_mae"] / scale, "paired_mse_scaled": mse,
        "field_nrmse": field, "bias_scaled": physics["flux_bias_scaled"],
        "mean_flow_bias_scaled": physics["mean_flow_bias_scaled"],
        "fluctuating_bias_scaled": physics["fluctuating_flux_bias_scaled"],
        "mean_flow_abs_scaled": physics["mean_flow_flux_abs_scaled"],
        "horizontal_mean_uy_rms": physics["horizontal_mean_uy_rms"],
        "stripped_w1_scaled": physics["strip_w1_scaled"],
        "stripped_paired_mse_scaled": stripped_mse, "mse_change_on_restoring_mean_flow": gain,
    }


def target_signature(regime, horizon):
    """Use persistence for target identities, including when a model is nonfinite."""
    r = regime["horizons"][str(horizon)]["persistence"]
    return sorted((c["id"], c["noise_group"], c["amplitude"], c["q_reference"],
                   c["q_prediction"]) for c in r["per_trajectory"])


def score_records(records):
    rows = []
    for seed in SEEDS:
        reference = records["full_flux", seed][2]
        for arm in ARMS:
            test = records[arm, seed][2]
            for h in HORIZONS:
                by_ra = []
                for ra in RAYLEIGH:
                    regime = test["by_rayleigh"][str(ra)]
                    control = reference["by_rayleigh"][str(ra)]
                    check(regime["q_scale_training"], control["q_scale_training"])
                    ids = target_signature(regime, h)
                    require(len(ids) == len({v[0] for v in ids}) == 10 and
                            ids == target_signature(control, h), f"{arm}/{seed}/{ra}/{h}: unmatched test targets")
                    group = regime["horizons"][str(h)]["model"]
                    status = group["status"]
                    if status == "finite":
                        require(sorted((c["id"], c["q_reference"]) for c in group["per_trajectory"])
                                == [(v[0], v[3]) for v in ids], f"{arm}: model forecast/reference mismatch")
                        metrics = {k: float(v) for k, v in regular_metrics(regime, h).items()}
                    else:
                        require(status == "nonfinite_rollout", f"Unexpected recorded status {status!r}")
                        metrics = dict.fromkeys(KEYS)
                    by_ra.append(dict(arm=arm, seed=seed, horizon=h, rayleigh=str(ra), status=status, **metrics))
                rows.extend(by_ra)
                finite = all(r["status"] == "finite" for r in by_ra)
                average = {key: mean(r[key] for r in by_ra) if finite else None for key in KEYS}
                saved = test["macro_by_horizon"][str(h)]["model"]
                require((saved["status"] == "finite") == finite, f"{arm}: inconsistent macro status")
                if finite:
                    check(average["w1_scaled"], saved["scaled_w1"])
                    check(average["field_nrmse"], saved["field_nrmse"])
                rows.append(dict(arm=arm, seed=seed, horizon=h, rayleigh="macro", status=saved["status"], **average))
    return rows


def paired_tables(rows):
    lookup = {(r["arm"], r["seed"], r["horizon"], r["rayleigh"]): r for r in rows}
    contrasts = []
    summaries = []
    for h in HORIZONS:
        for ra in [*(str(v) for v in RAYLEIGH), "macro"]:
            for comparator in ("full_flux", "field_only"):
                group = []
                for seed in SEEDS:
                    test = lookup["covariance_flux", seed, h, ra]
                    control = lookup[comparator, seed, h, ra]
                    finite = test["status"] == control["status"] == "finite"
                    diff = {f"delta_{k}": test[k] - control[k] if finite else None for k in KEYS}
                    rel_field = 100 * (test["field_nrmse"] / control["field_nrmse"] - 1) if finite else None
                    group.append(dict(comparator=comparator, seed=seed, horizon=h, rayleigh=ra,
                                      finite_pair=finite, relative_field_change_pct=rel_field, **diff))
                contrasts.extend(group)
                finite = all(r["finite_pair"] for r in group)
                summary = dict(comparator=comparator, horizon=h, rayleigh=ra,
                               finite_pairs=sum(r["finite_pair"] for r in group))
                for k in KEYS:
                    col = [r[f"delta_{k}"] for r in group]
                    summary[f"mean_delta_{k}"] = mean(col) if finite else None
                    summary[f"paired_delta_sd_{k}"] = stdev(col) if finite else None
                lower = sum(r["delta_w1_scaled"] < 0 for r in group) if finite else None
                med = median(r["delta_w1_scaled"] for r in group) if finite else None
                field = median(r["relative_field_change_pct"] for r in group) if finite else None
                summary.update(seeds_lower_w1=lower, median_delta_w1_scaled=med,
                               median_relative_field_change_pct=field)
                # The 5% rule was fixed for the original macro 100-step experiment.
                # Applying it descriptively to this extension does not preregister the new contrast.
                summary["meets_original_descriptive_rule"] = (
                    lower >= 2 and med < 0 and field <= 5 if finite and h == 100 and ra == "macro" else None
                )
                summaries.append(summary)
    return contrasts, summaries


def plot(rows, output):
    macro = {(r["arm"], r["seed"], r["horizon"]): r for r in rows if r["rayleigh"] == "macro"}
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.65), sharex=True, layout="constrained")
    for col, h in enumerate((1, 100)):
        axes[0, col].set_title(f"Forecast step {h}", fontsize=12)
        for j, (key, label) in enumerate((("w1_scaled", r"Full-flux $W_1$ (training SD)"),
                                           ("field_nrmse", "Field NRMSE"))):
            ax = axes[j, col]
            series = []
            for seed, color in zip(SEEDS, SEED_COLORS):
                values = [macro[arm, seed, h][key] for arm in ARMS]
                series.append([np.nan if v is None else v for v in values])
                ax.plot(range(len(ARMS)), series[-1], color=color, marker="o",
                        mfc="white", markersize=4.5, lw=1.0, label=str(seed))
            ax.plot(range(len(ARMS)), np.mean(series, axis=0), color="#17252c", marker="D",
                    markersize=4.5, linewidth=2.1, label="Three-seed mean")
            ax.set_xticks(range(len(ARMS)), labels=LABELS, fontsize=9)
            ax.set_xlim(-.15, 2.15)
            ax.grid(axis="y", color="0.88", linewidth=.6)
            if col == 0:
                ax.set_ylabel(label)
            if np.any(~np.isfinite(series)):
                ax.text(.03, .96, "Missing points: nonfinite forecasts", transform=ax.transAxes,
                        ha="left", va="top", fontsize=7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.savefig(output / "matched_comparison.pdf", bbox_inches="tight")
    fig.savefig(output / "matched_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readout(rows, contrasts, summary, destination):
    """Compact report with seed spread and both full-flux comparators."""
    scale = {1: "Step 1", 100: "Step 100"}
    names = {"field_only": "Field only", "full_flux": "Full flux", "covariance_flux": "Covariance"}
    lines = [
        "# Matched forecasts with covariance supervision",
        "",
        "All three models used uncorrected velocity feedback on the 256 × 64 grid, with groups 8 and 9 held out. "
        "Both flux penalties used weight 0.01. The test flux is the spatial average of buoyancy times vertical velocity, ⟨b uᵧ⟩. "
        "Errors were computed separately for each Rayleigh number and averaged equally across all five. Entries show the mean ± sample standard deviation over three training seeds.",
        "",
        "| Horizon | Objective | Flux W₁ | Paired flux MAE | Paired flux MSE | Field NRMSE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for h, title in scale.items():
        for arm in ARMS:
            group = [r for r in rows if (r["arm"], r["horizon"], r["rayleigh"]) == (arm, h, "macro")]
            cells = []
            for key in ("w1_scaled", "paired_mae_scaled", "paired_mse_scaled", "field_nrmse"):
                values = [r[key] for r in group]
                cells.append(f"{mean(values):.5f} ± {stdev(values):.5f}" if None not in values else "Nonfinite forecast")
            lines.append("| " + " | ".join([title, names[arm], *cells]) + " |")
    lines.extend(["", "## Effect of replacing the full-flux loss with covariance", "",
                  "Each entry gives the covariance result minus the full-flux result. Negative differences indicate lower error or less transport by mean flow. "
                  "Absolute mean-flow transport is the magnitude of the height-averaged product of the two horizontal means, scaled by the training flux standard deviation at the same Rayleigh number.",
                  "", "| Horizon | Seed | ΔW₁ | Δpaired MSE | Relative change in field error | Δabsolute mean-flow transport |",
                  "|---|---:|---:|---:|---:|---:|"])
    for h, title in scale.items():
        for r in contrasts:
            if (r["comparator"], r["horizon"], r["rayleigh"]) != ("full_flux", h, "macro"):
                continue
            values = []
            for key, suffix in (("delta_w1_scaled", ""), ("delta_paired_mse_scaled", ""),
                                ("relative_field_change_pct", "%"), ("delta_mean_flow_abs_scaled", "")):
                digits = 2 if suffix else 5
                values.append(f"{r[key]:+.{digits}f}{suffix}" if r[key] is not None else "Unavailable")
            lines.append("| " + " | ".join([title, str(r["seed"]), *values]) + " |")
    lines.extend(["", "## How often covariance supervision lowered error", ""])
    for h, title in scale.items():
        for s in summary:
            if (s["horizon"], s["rayleigh"]) != (h, "macro"):
                continue
            comparator_name = names[s["comparator"]]
            if s["finite_pairs"] != len(SEEDS):
                statement = f"{s['finite_pairs']}/3 pairs were finite. The full three-seed comparison is unavailable."
            else:
                statement = (f"W₁ fell in {s['seeds_lower_w1']} of the three seeds. "
                             f"The median paired change in W₁ was {s['median_delta_w1_scaled']:+.5f}"
                             f" and the median relative change in field error was {s['median_relative_field_change_pct']:+.2f}%.")
            lines.append(f"- {title} against {comparator_name.lower()} — {statement}")
    lines.extend(["", "All three seeds use the same 50 test trajectories. "
                  "The original 5% field-error tolerance is retained for this follow-up analysis. Counts describe the three matched pairs.",
                  "", "[Paired comparisons](matched_comparison.pdf) · [Scores by regime](scores.csv) · "
                  "[Differences by seed](paired_scores.csv) · [Paired summaries by regime](paired_summary.csv) · [Audit](audit.json)"])
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def verify_field_nrmse(path, test, channel_std):
    expected = {(c["id"], h): c["field_nrmse"] for reg in test["by_rayleigh"].values()
                for h in HORIZONS for c in reg["horizons"][str(h)]["model"]["per_trajectory"]}
    with np.load(path, allow_pickle=False) as fields:
        pred = fields["prediction"]
        ref = fields["reference"]
        std = fields["channel_std"]
        np.testing.assert_array_equal(std, np.asarray(channel_std, dtype=np.float32))
        errors = []
        for i, trajectory in enumerate(fields["trajectory_ids"]):
            difference = pred[i].astype(np.float64) - ref[i].astype(np.float64)
            computed = np.sqrt(np.mean((difference / std[None, :, None, None])**2, axis=(1, 2, 3)))
            values = [expected[trajectory, h] for h in HORIZONS]
            check(computed, values)
            errors.extend(abs(computed - values))
    return float(max(errors))


def check_pair(record, baseline, arm, seed):
    train, config, test = record
    if arm == "covariance_flux":
        optimization = dict(config["optimization"])
        require(optimization.pop("flux_loss_observable", None) == "horizontal_covariance",
                "The new optimizer must specify horizontal_covariance as its only changed observable")
        require("flux_loss_observable" not in baseline[1]["optimization"],
                "Historical full-flux optimizer settings unexpectedly changed")
        config = dict(config, optimization=optimization)
    compare_matched_run((train, config, test), baseline, f"{arm}/{seed}")


def archived_field_checks():
    path = ROOT / "reference" / NEW.relative_to(ROOT) / "analysis/audit.json"
    audit = read(path)
    require(audit["status"] == "verified"
            and audit.get("field_check_mode") == "physical_snapshots"
            and audit["new_plan_sha256"] == plan_digest(NEW / "principal_run_plan.json")
            and audit["new_gate_sha256"] == plan_digest(NEW / "test_gate.json"),
            "Compact analysis requires the verified physical-field audit for the same plan and test gate")
    by_run = {(r["arm"], r["seed"]): r for r in audit["records"]}
    expected = {(arm, seed) for arm in ARMS for seed in SEEDS}
    require(len(audit["records"]) == len(expected) and set(by_run) == expected,
            "The physical-field audit did not identify the matched nine runs")
    return by_run


def load_and_verify(compact=False):
    parent = ORIGINAL / "phases" / PHASE
    parent_plan = {r["name"]: r["spec"]
                   for r in read(ORIGINAL / "principal_run_plan.json")["phases"][PHASE]}
    parent_gate = read(parent / "test_gate.json")
    require(parent_gate["all_phase_runs_complete"] and parent_gate["principal_plan_sha256"] ==
            plan_digest(ORIGINAL / "principal_run_plan.json"), "Original coarse plan/gate mismatch")
    gate = read(NEW / "test_gate.json")
    plan_path = NEW / "principal_run_plan.json"
    plan_data = read(plan_path)
    parent_digest = plan_digest(ORIGINAL / "principal_run_plan.json")
    require(plan_data["parent_plan_sha256"] == parent_digest
            and plan_data["training_flux_observable"] == "horizontal_covariance"
            and plan_data["primary_horizons"] == [1, 100], "Unexpected new protocol")
    completed = read(NEW / "study_summary.json")
    require(completed["status"] == "complete" and completed["completed_training_runs"] == 3
            and completed["completed_test_runs"] == 3, "New three-seed study incomplete")
    require(gate["principal_plan_sha256"] == plan_digest(plan_path) and gate["all_phase_runs_complete"]
            and gate["phase_run_count"] == 3 and gate["new_tests_after_all_training"],
            "Follow-up test gate does not identify three completed, frozen runs")
    expected = {f"flux_seed{s}" for s in SEEDS}
    require(set(gate["checkpoints"]) == set(plan_data["runs"]) == expected, "Wrong gated cohort")
    archived_checks = archived_field_checks() if compact else {}
    records, receipts = {}, []
    for seed in SEEDS:
        for arm in ARMS:
            is_new = arm == "covariance_flux"
            base = NEW if is_new else parent
            name = f"{'field' if arm == 'field_only' else 'flux'}_seed{seed}"
            weight = 0 if arm == "field_only" else .01
            spec = (plan_data["runs"] if is_new else parent_plan)[name]
            record = read_run(base, name, seed, weight, False, spec,
                              gated_hash=gate["checkpoints"][name] if is_new else None)
            if is_new:
                require(spec.get("flux_loss_observable") == "horizontal_covariance",
                        "Follow-up is missing the covariance-only training observable")
            elif "flux_loss_observable" in spec:
                raise ValueError("Reference run changed its loss observable")
            records[arm, seed] = record
            run = base / "principal" / name
            test = record[2]
            all_finite = all(r["model"]["status"] == "finite" for r in test["macro_by_horizon"].values())
            test_sha = plan_digest(run / "test_metrics.json")
            if is_new:
                archived = completed["by_run_primary_horizons"][name]
                for h in ("1", "100"):
                    require(archived[h] == test["macro_by_horizon"][h]["model"], "Study summary mismatch")
            else:
                control_sha = plan_data["comparators"][name]
                require(control_sha["test_metrics_sha256"] == test_sha
                        and control_sha["training_summary_sha256"] == plan_digest(run / "training_summary.json")
                        and control_sha["best_checkpoint_sha256"] == test["checkpoint_sha256"],
                        "Historical comparator differs from its pre-training frozen provenance")
            identity = dict(arm=arm, seed=seed, input=str(run.relative_to(ROOT)),
                            test_sha256=test_sha, selected_step=test["selected_step"],
                            checkpoint_sha256=test["checkpoint_sha256"],
                            initialization_sha256=record[0]["initialization_sha256"])
            if compact:
                saved = archived_checks[arm, seed]
                require(all(saved[key] == value for key, value in identity.items()),
                        f"Test record or checkpoint differs from physical-field audit: {name}")
                field_sha = saved["new_fields_sha256"]
                raw_error = saved["max_new_raw_flux_diagnostic_abs_error"]
                field_error = saved["max_new_raw_field_nrmse_abs_error"]
                if is_new:
                    require(isinstance(field_sha, str) and len(field_sha) == 64
                            and all(c in "0123456789abcdef" for c in field_sha),
                            f"Missing audited snapshot identity: {name}")
                    if all_finite:
                        require(all(isinstance(e, (int, float)) and 0 <= e <= 1e-12
                                    for e in (raw_error, field_error)),
                                f"Missing or failed physical-field verification: {name}")
            else:
                require(test["checkpoint_sha256"] == plan_digest(run / "best.pt"),
                        f"Checkpoint mismatch in {run}")
                snapshot = run / "test_selected_fields.npz"
                field_sha = plan_digest(snapshot) if is_new else None
                raw_error, field_error = None, None
                if is_new and all_finite:
                    raw_error = verify_physical_fields(run, test, (256, 64))
                    field_error = verify_field_nrmse(snapshot, test, record[1]["normalization"]["channel_std"])
            receipts.append(dict(**identity, new_fields_sha256=field_sha,
                                 max_new_raw_flux_diagnostic_abs_error=raw_error,
                                 max_new_raw_field_nrmse_abs_error=field_error))
        baseline = records["full_flux", seed]
        for arm in ("field_only", "covariance_flux"):
            check_pair(records[arm, seed], baseline, arm, seed)
    return records, receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true",
                        help="Recompute scores from archived trajectory records; verify their identities "
                             "against the reference raw-field audit in the compact course package.")
    args = parser.parse_args()
    records, receipts = load_and_verify(args.compact)
    rows = score_records(records)
    comparisons, summary = paired_tables(rows)
    audit = dict(
        status="verified", evidence="computed on matched held-out trajectories",
        command=".venv/bin/python -B source/analysis/covariance_loss_comparison.py"
                + (" --compact" if args.compact else ""),
        field_check_mode="archived_physical_audit" if args.compact else "physical_snapshots",
        seeds=list(SEEDS), grid=[256, 64], held_out_noise_groups=[8, 9],
        rayleigh_numbers=list(RAYLEIGH), trajectories_per_regime=10, origin=99, horizons=list(HORIZONS),
        score="Physical full q = mean_xy(b * u_y). Forecast feedback is unprojected for all three arms.",
        averaging="Normalize by frozen training flux SD within Ra, average all five Ra equally within seed, then all three matched seeds. Sample SD uses ddof=1. Missing pairs propagate without filtering.",
        deltas="covariance-supervised minus comparator. Negative favors covariance supervision for error metrics. Signed bias and mean-flow contribution need both magnitude and sign.",
        mse_change_on_restoring_mean_flow="MSE(full q, original full reference) minus MSE(saved terminal fluctuation, same reference), scaled by each training flux variance. Negative means measured mean flow reduces paired MSE.",
        dimensions="3 arms x 3 seeds x 4 horizons x (5 Ra + 1 macro), 216 score rows",
        tolerance=dict(atol=1e-12, rtol=0, purpose="Per-trajectory decomposition and regime/macro metric checks."),
        comparison_rule="Descriptive transplant of original 100-step rule to this post hoc follow-up only; 2/3 W1 wins, negative median delta W1, median field increase <=5%. No independent-trajectory significance claim.",
        all_trajectories_finite=all(r["status"] == "finite" for r in rows),
        new_plan_sha256=plan_digest(NEW / "principal_run_plan.json"),
        new_gate_sha256=plan_digest(NEW / "test_gate.json"),
        script_sha256=plan_digest(Path(__file__)), records=receipts,
        macro_summary=[r for r in summary if r["rayleigh"] == "macro" and r["horizon"] in (1,100)])
    output = NEW / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        save_csv(stage / "scores.csv", rows)
        save_csv(stage / "paired_scores.csv", comparisons)
        save_csv(stage / "paired_summary.csv", summary)
        plot(rows, stage)
        write_readout(rows, comparisons, summary, stage / "comparison.md")
        (stage / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for f in sorted(stage.iterdir(), key=lambda f: f.name == "audit.json"):
            f.replace(output / f.name)
    print(output)


if __name__ == "__main__":
    main()
