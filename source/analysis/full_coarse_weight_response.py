"""Rebuild the 18-run, 100-step coarse-grid weight-response figure and table.

Both weight-0.1 groups are post hoc extensions of the original factorial study.
Run from the project root after both independently gated test sets are complete.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_coarse_lambda_tradeoff import HORIZON, INK, SEEDS, SEED_COLORS, SEED_STYLES
from plot_coarse_lambda_tradeoff import WEIGHTS, WEIGHT_MARKERS, _matched_optimization, make_rows


PARENT = Path("generated/factorial_study")
UNCORRECTED = Path("generated/coarse_flux_0p1")
CORRECTED = Path("generated/robustness_extensions/corrected_0p1")
OUTPUT = Path("generated/robustness_analysis")
PHASE = "fno_coarse"


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_name(seed, weight, corrected):
    variant = "field" if weight == 0 else "flux"
    return ("projected_" if corrected else "") + f"{variant}_seed{seed}"


def read_run(root, name, seed, weight, corrected, planned, gated_hash=None):
    run = root / "principal" / name
    train = read(run / "training_summary.json")
    config = read(run / "frozen_config.json")
    identity = read(run / "initialization.json")
    test = read(run / "test_metrics.json")
    frozen = train["spec"]
    require(frozen == config["spec"] == planned, f"{run}: frozen run plan mismatch")
    require(frozen["phase_id"] == PHASE and frozen["architecture"] == "fno"
            and frozen["variant"] == name.split("_seed")[0]
            and frozen["seed"] == seed and frozen["project_mean_uy"] is corrected
            and frozen["lambda_flux"] == weight and frozen["unroll_steps"] == 4,
            f"{run}: unexpected arm, correction, weight, or seed")
    # Field-only arms use zero per-run weight under the original .01 default.
    require(weight == 0 or config["optimization"]["lambda_flux"] == weight,
            f"{run}: mismatched positive loss weight in optimizer settings")
    require(train["status"] == "complete" and train["steps_completed"] == train["steps_planned"]
            == train["last_validation_step"] == frozen["steps"] == 60700
            and train["sampler_seed"] == seed and identity["seed"] == seed
            and identity["state_sha256"] == train["initialization_sha256"],
            f"{run}: incomplete training or inconsistent initialization")
    history = read(run / "history.json")
    require(history[0]["step"] == 0 and history[-1]["step"] == 60700,
            f"{run}: missing initial or final validation")
    best = min(history, key=lambda row: row["validation_field_mse"])
    require(best["step"] == train["best_step"] == test["selected_step"]
            and best["validation_field_mse"] == train["best_four_step_validation_field_mse"]
            and test["checkpoint_sha256"] == train["best_checkpoint_sha256"]
            and (gated_hash is None or gated_hash == test["checkpoint_sha256"]),
            f"{run}: chosen validation checkpoint does not match the test record")
    require(test["split"] == "test" and test["origin"] == 99
            and test["horizons"] == [1, 10, 50, 100]
            and test["autoregressive_field_updates"] == 5000,
            f"{run}: unexpected endpoint or evaluated sample count")
    return train, config, test


def compare_matched_run(run, reference, name):
    train, config, test = run
    ref_train, ref_config, ref_test = reference
    for a, b, keys in (
        (train, ref_train, ("initialization_sha256", "sampler_seed", "sampler_next_sample", "steps_completed")),
        (config, ref_config, ("model", "validation", "data_stream", "normalization", "checkpoint_rule")),
        (test, ref_test, ("manifest_sha256", "reference_manifest_sha256", "origin", "horizons",
                          "field_nrmse_definition", "w1_definition", "flux_definition")),
    ):
        for key in keys:
            require(a[key] == b[key], f"{name}: paired {key} differs")
    require(_matched_optimization(config["optimization"]) == _matched_optimization(ref_config["optimization"]),
            f"{name}: other optimizer settings changed")
    for metric in ("scaled_w1", "field_nrmse"):
        np.testing.assert_allclose(test["macro_by_horizon"][HORIZON]["persistence"][metric],
                                   ref_test["macro_by_horizon"][HORIZON]["persistence"][metric],
                                   rtol=1e-10, atol=1e-12, err_msg=f"{name}: baseline {metric}")


def read_parent(parent):
    phase = parent / "phases" / PHASE
    plan_path = parent / "principal_run_plan.json"
    digest = plan_digest(plan_path)
    plan = {row["name"]: row["spec"] for row in read(plan_path)["phases"][PHASE]}
    gate = read(phase / "test_gate.json")
    require(gate["phase_id"] == PHASE and gate["all_phase_runs_complete"]
            and gate["all_phase_plans_frozen"] and gate["no_test_selection"]
            and gate["phase_run_count"] == len(plan) == 12
            and gate["principal_plan_sha256"] == digest, "Original coarse test gate mismatch")
    runs = {}
    for seed in SEEDS:
        for corrected in (False, True):
            for weight in (0., 0.01):
                name = run_name(seed, weight, corrected)
                record = read_run(phase, name, seed, weight, corrected, plan[name])
                runs[corrected, seed, weight] = record
                compare_matched_run(record, runs[False, seed, 0.], name)
    return runs, digest


def add_followup(runs, root, corrected, parent_digest):
    gate = read(root / "test_gate.json")
    status = read(root / "status.json")
    summary = read(root / "study_summary.json")
    plan_path = root / "principal_run_plan.json"
    plan = read(plan_path)
    names = {run_name(seed, 0.1, corrected) for seed in SEEDS}
    require(status["status"] == summary["status"] == "complete"
            and status["completed_test_runs"] == summary["completed_test_runs"] == len(SEEDS)
            and status["completed_training_runs"] == summary["completed_training_runs"] == len(SEEDS)
            and summary["weight"] == 0.1 and summary["project_mean_uy"] is corrected
            and summary["phase"] == PHASE and summary["primary_horizon"] == int(HORIZON),
            f"{root}: final test results incomplete or mislabeled")
    require(gate["all_phase_runs_complete"] and gate["phase_run_count"] == 3
            and gate["new_tests_after_all_training"] and gate["principal_plan_sha256"] == plan_digest(plan_path)
            and plan["parent_plan_sha256"] == parent_digest and plan["phase"] == PHASE
            and set(gate["checkpoints"]) == set(plan["runs"]) == set(summary["by_run"]) == names,
            f"{root}: supplement gate, seeds, or parent plan digest mismatch")
    for seed in SEEDS:
        name = run_name(seed, 0.1, corrected)
        record = read_run(root, name, seed, 0.1, corrected, plan["runs"][name], gate["checkpoints"][name])
        compare_matched_run(record, runs[False, seed, 0.], name)
        require(record[2]["macro_by_horizon"][HORIZON]["model"] == summary["by_run"][name],
                f"{root}: reported summary does not match {name} test output")
        runs[corrected, seed, 0.1] = record


def plot_line(ax, rows, color, style, mean=False):
    x = [r["field_nrmse"] if r["status"] == "finite" else np.nan for r in rows]
    y = [r["scaled_w1"] if r["status"] == "finite" else np.nan for r in rows]
    ax.plot(x, y, color=color, ls=style, lw=1.55 if mean else 0.85, zorder=4 if mean else 2)
    for xi, yi, marker in zip(x, y, WEIGHT_MARKERS, strict=True):
        ax.scatter(xi, yi, marker=marker, s=47 if mean else 28,
                   facecolor="none" if mean else "white", edgecolor=color,
                   linewidth=1.15 if mean else 0.8, zorder=5 if mean else 3)


def make_figure(rows):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 9.0, "pdf.fonttype": 42, "text.color": INK,
                         "axes.labelcolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.08), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.73, bottom=0.23, wspace=0.13)
    lines = [Line2D([], [], color=c, ls=st, lw=1.05, label=str(seed))
             for seed, c, st in zip(SEEDS, SEED_COLORS, SEED_STYLES, strict=True)]
    lines.append(Line2D([], [], color=INK, lw=1.7, label="Three-seed mean"))
    shapes = [Line2D([], [], marker=m, color=INK, markerfacecolor="white", markersize=4.8,
                     linestyle="none", label=rf"$\lambda={w:g}$")
              for w, m in zip(WEIGHTS, WEIGHT_MARKERS, strict=True)]
    fig.legend(handles=lines, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 1.0),
               frameon=False, fontsize=8, columnspacing=1.1, handlelength=2.0)
    fig.legend(handles=shapes, ncol=3, loc="upper center", bbox_to_anchor=(0.53, 0.921),
               frameon=False, fontsize=8.5, columnspacing=1.35, handlelength=1.1)
    for corrected, ax in zip((False, True), axes, strict=True):
        subset = [r for r in rows if r["project_mean_uy"] is corrected]
        ax.set_title("(b) Mean-flow correction" if corrected else "(a) No correction", fontsize=9.8, pad=4)
        ax.set_axisbelow(True)
        ax.grid(color="#DDE0E2", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.6)
            ax.spines[side].set_color("#839099")
        ax.tick_params(axis="both", direction="out", width=0.5, length=2.5, labelsize=8)
        ax.set_xlabel("Field NRMSE", labelpad=3)
        for seed, color, style in zip(SEEDS, SEED_COLORS, SEED_STYLES, strict=True):
            plot_line(ax, [r for r in subset if r["seed"] == seed], color, style)
        plot_line(ax, [r for r in subset if r["row_type"] == "mean"], INK, "-", mean=True)
        ax.margins(x=0.09, y=0.13)
    axes[0].set_ylabel(r"Training-scaled flux $W_1$", labelpad=4)
    n_failed = sum(r["status"] != "finite" for r in rows if r["row_type"] == "seed")
    note = r"Coarse grid, 100 steps. Both $\lambda=0.1$ arms are post hoc. Lower errors are better."
    if n_failed:
        note += f" {n_failed} nonfinite test result(s); affected means omitted."
    fig.text(0.105, 0.012, note, fontsize=7.7, ha="left", va="bottom", wrap=True)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--uncorrected", type=Path, default=UNCORRECTED)
    parser.add_argument("--corrected", type=Path, default=CORRECTED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    runs, digest = read_parent(args.parent)
    for corrected, supplement in ((False, args.uncorrected), (True, args.corrected)):
        add_followup(runs, supplement, corrected, digest)
    rows = []
    for corrected in (False, True):
        tests = {(seed, w): runs[corrected, seed, w][2] for seed in SEEDS for w in WEIGHTS}
        for row in make_rows(tests):
            rows.append(dict(project_mean_uy=corrected, **row))
    fig = make_figure(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        stem = Path(tmp) / "coarse_weight_response"
        with stem.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        plt.close(fig)
        for output in Path(tmp).iterdir():
            output.replace(args.output / output.name)


if __name__ == "__main__":
    main()
