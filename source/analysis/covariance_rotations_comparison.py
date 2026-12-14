"""Score matched full-flux forecasts on the original and two rotated group splits.

Run from the project root. --check-historical verifies the original triple and
both rotated A/B controls without publishing results for untested models.
--verify-fields additionally recomputes the three covariance models on every included split's physical
transport and field scores from their four saved horizon snapshots.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from covariance_loss_comparison import ARMS, check_pair, save_csv, verify_field_nrmse
from cross_fold_flux import FOLDS, HORIZONS, RAYLEIGH, inspect_manifest, regional_scores
from final_flux_mechanism import check, verify_physical_fields
from full_coarse_weight_response import SEEDS, plan_digest, read, read_run, require

ROOT = Path(os.environ.get("COVARIANCE_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
GENERATED = ROOT / "generated"
EXT = GENERATED / "robustness_extensions"
NEW = GENERATED / "covariance_flux_rotations"
KEYS = ("w1_scaled", "field_nrmse", "paired_mse_scaled", "mean_flow_abs_scaled")
GROUPS = {"original": "8, 9", "fold_01": "0, 1", "fold_23": "2, 3"}


def inputs(fold):
    if fold == "original":
        study = GENERATED / "factorial_study"
        parent = study / "phases/fno_coarse"
        manifest = GENERATED / "full_data_manifest.json"
        if not manifest.is_file():
            manifest = ROOT / "data_full/manifest.json"
        specs = {
            r["name"]: r["spec"] for r in read(study / "principal_run_plan.json")["phases"]["fno_coarse"]
        }
        new = GENERATED / "covariance_flux_0p01"
    else:
        study = parent = EXT / fold
        manifest = EXT / "fold_data" / fold / "manifest.json"
        specs = read(study / "principal_run_plan.json")["runs"]
        new = NEW / fold
    return parent, study / "principal_run_plan.json", manifest, specs, new


def verify_new_plan(fold, folder, parent_hash, manifest_hash):
    plan = read(folder / "principal_run_plan.json")
    gate = read(folder / "test_gate.json")
    finished = read(folder / "study_summary.json")
    names = {f"flux_seed{s}" for s in SEEDS}
    require(
        plan["training_flux_observable"] == "horizontal_covariance"
        and plan["primary_horizons"] == [1, 100]
        and plan["parent_plan_sha256" if fold == "original" else "parent_fold_plan_sha256"] == parent_hash
        and plan["coarse_manifest_sha256"] == manifest_hash,
        f"{folder}: unexpected covariance protocol",
    )
    require(
        gate["principal_plan_sha256"] == plan_digest(folder / "principal_run_plan.json")
        and gate["all_phase_runs_complete"]
        and gate["new_tests_after_all_training"]
        and gate["phase_run_count"] == 3
        and set(plan["runs"]) == set(gate["checkpoints"]) == names,
        f"{folder}: incomplete or changed checkpoint gate",
    )
    require(
        read(folder / "status.json")["status"] == finished["status"] == "complete"
        and finished["completed_training_runs"] == finished["completed_test_runs"] == 3
        and set(finished["by_run_primary_horizons"]) == names,
        f"{folder}: missing tested seed",
    )
    if fold != "original":
        expected = {role: list(groups) for role, groups in FOLDS[fold].items()}
        require(
            plan["fold"] == finished["fold"] == fold and plan["groups"] == expected,
            f"{folder}: wrong planned held-out or training groups",
        )
    return plan, gate, finished


def score_run(fold, arm, seed, test, manifest, scales):
    rows = []
    for h in HORIZONS:
        regional = regional_scores(test, manifest, scales, h, "pooled")
        by_ra = []
        for ra in RAYLEIGH:
            # regional_scores rechecks trajectory IDs, amplitudes, group membership,
            # unsorted reference flux, per-regime and five-regime recorded scores.
            result = test["by_rayleigh"][str(ra)]["horizons"][str(h)]["model"]
            status = result["status"]
            values = dict.fromkeys(KEYS)
            if status == "finite":
                cases = result["per_trajectory"]
                pred = np.array([c["q_prediction"] for c in cases])
                ref = np.array([c["q_reference"] for c in cases])
                m = np.array([c["q_mean_flow_component"] for c in cases])
                check(pred, m + np.array([c["q_covariance_component"] for c in cases]))
                values = dict(
                    w1_scaled=float(regional[ra]["scaled_w1"]),
                    field_nrmse=float(regional[ra]["field_nrmse"]),
                    paired_mse_scaled=float(np.mean(((pred - ref) / scales[ra]) ** 2)),
                    mean_flow_abs_scaled=float(np.mean(np.abs(m)) / scales[ra]),
                )
            by_ra.append(
                dict(fold=fold, arm=arm, seed=seed, horizon=h, rayleigh=str(ra), status=status, **values)
            )
        rows.extend(by_ra)
        complete = all(row["status"] == "finite" for row in by_ra)
        rows.append(
            dict(
                fold=fold,
                arm=arm,
                seed=seed,
                horizon=h,
                rayleigh="macro",
                status=test["macro_by_horizon"][str(h)]["model"]["status"],
                **{key: mean(r[key] for r in by_ra) if complete else None for key in KEYS},
            )
        )
    return rows


def verify_cohort(fold, include_covariance, raw_fields=False):
    parent, sourceplan, manifest_path, specs, new = inputs(fold)
    manifest, manifest_hash, scales = inspect_manifest(manifest_path, fold)
    parent_hash = plan_digest(sourceplan)
    parent_gate = read(parent / "test_gate.json")
    require(
        parent_gate["principal_plan_sha256"] == parent_hash
        and parent_gate["all_phase_runs_complete"]
        and parent_gate["phase_run_count"] == len(specs),
        f"{fold}: historical cohort gate mismatch",
    )
    if include_covariance:
        plan, gate, completed = verify_new_plan(fold, new, parent_hash, manifest_hash)
    arms = ARMS if include_covariance else ARMS[:2]
    rows, receipts, fields = [], [], []
    for seed in SEEDS:
        cohort = {}
        for arm in arms:
            fresh = arm == "covariance_flux"
            field = arm == "field_only"
            name = f"{'field' if field else 'flux'}_seed{seed}"
            folder = new if fresh else parent
            run = folder / "principal" / name
            spec = plan["runs"][name] if fresh else specs[name]
            gate_hash = (gate if fresh else parent_gate).get("checkpoints", {}).get(name)
            rec = read_run(folder, name, seed, 0 if field else 0.01, False, spec, gate_hash)
            training, config, test = rec
            require(
                config["normalization"] == manifest["normalization"]
                and test["manifest_sha256"] == manifest_hash,
                f"{run}: fold normalization or dataset identity differs",
            )
            test_hash = plan_digest(run / "test_metrics.json")
            if fresh:
                # All changes to the requested run specification are confined to
                # the observable and the two labels documenting follow-up status.
                excluded = {"flux_loss_observable", "stage", "lambda_policy"}
                require(
                    {k: v for k, v in spec.items() if k not in excluded}
                    == {k: v for k, v in specs[name].items() if k not in excluded},
                    f"{run}: another intervention entered the frozen specification",
                )
                require(
                    test["reference_manifest_sha256"]
                    == {"coarse": manifest_hash, "native": plan["native_reference_manifest_sha256"]},
                    f"{run}: native reference identity differs from the frozen protocol",
                )
                require(
                    spec.get("flux_loss_observable") == "horizontal_covariance"
                    and all(
                        completed["by_run_primary_horizons"][name][str(h)]
                        == test["macro_by_horizon"][str(h)]["model"]
                        for h in HORIZONS
                    ),
                    f"{run}: summary or flux intervention differs",
                )
            elif include_covariance:
                provenance = plan["comparators"][name]
                require(
                    provenance["test_metrics_sha256"] == test_hash
                    and provenance["training_summary_sha256"] == plan_digest(run / "training_summary.json")
                    and provenance["best_checkpoint_sha256"] == test["checkpoint_sha256"],
                    f"{run}: changed comparator",
                )
            cohort[arm] = rec
            rows.extend(score_run(fold, arm, seed, test, manifest, scales))
            receipts.append(
                dict(
                    fold=fold,
                    arm=arm,
                    seed=seed,
                    manifest_sha256=manifest_hash,
                    input=str(run.relative_to(ROOT)),
                    test_sha256=test_hash,
                    checkpoint_sha256=test["checkpoint_sha256"],
                    selected_step=test["selected_step"],
                    initialization_sha256=training["initialization_sha256"],
                )
            )
            if raw_fields and fresh:
                snap = run / "test_selected_fields.npz"
                require(plan_digest(run / "best.pt") == test["checkpoint_sha256"], f"{run}: wrong checkpoint")
                finite = all(v["model"]["status"] == "finite" for v in test["macro_by_horizon"].values())
                fields.append(
                    dict(
                        fold=fold,
                        seed=seed,
                        all_finite=finite,
                        snapshot_sha256=plan_digest(snap),
                        test_sha256=test_hash,
                        max_flux_error=verify_physical_fields(run, test, (256, 64)) if finite else None,
                        max_field_nrmse_error=verify_field_nrmse(
                            snap, test, config["normalization"]["channel_std"]
                        )
                        if finite
                        else None,
                    )
                )
        for arm in arms:
            if arm != "full_flux":
                check_pair(cohort[arm], cohort["full_flux"], arm, seed)
    return rows, receipts, fields


def check_archives(rows, cluster_archive=False):
    def keyed(path, fields, match):
        with path.open(newline="") as f:
            return {tuple(r[k] for k in fields): r for r in csv.DictReader(f) if match(r)}

    original_path = GENERATED / "covariance_flux_0p01/analysis/scores.csv"
    original = (
        keyed(
            original_path,
            ("arm", "seed", "horizon", "rayleigh"),
            lambda r: int(r["horizon"]) in HORIZONS,
        )
        if original_path.is_file() or not cluster_archive
        else {}
    )
    archived = keyed(
        GENERATED / "robustness_analysis/fold_paired_scores.csv",
        ("fold", "seed", "horizon", "rayleigh"),
        lambda r: r["group"] == "pooled",
    )
    for r in rows:
        index = str(r["seed"]), str(r["horizon"]), r["rayleigh"]
        if r["fold"] == "original" and original:
            previous = original[(r["arm"], *index)]
            require(previous["status"] == r["status"], "Original recorded status differs")
            if r["status"] == "finite":
                check([r[k] for k in KEYS], [float(previous[k]) for k in KEYS])
        if r["arm"] != "covariance_flux":
            prev = archived[(r["fold"], *index)]
            pre = "field_only" if r["arm"] == "field_only" else "flux_loss"
            for key, old in (("w1_scaled", "scaled_w1"), ("field_nrmse", "field_nrmse")):
                expected = prev[f"{pre}_{old}"]
                if r[key] is None:
                    require(expected == "", "Old control nonfinite status differs")
                else:
                    check(r[key], float(expected))


def summarize(rows, folds):
    samples = {(r["fold"], r["horizon"], r["rayleigh"], r["arm"], r["seed"]): r for r in rows}
    pairs, summaries, arms = [], [], []
    for fold in folds:
        for h in HORIZONS:
            for ra in (*map(str, RAYLEIGH), "macro"):
                point = (fold, h, ra)
                header = dict(fold=fold, horizon=h, rayleigh=ra)
                for arm in ARMS:
                    vals = [samples[point + (arm, s)] for s in SEEDS]
                    count = sum(v["status"] == "finite" for v in vals)
                    stats = {
                        f"{kind}_{k}": fn(v[k] for v in vals) if count == 3 else None
                        for k in KEYS
                        for kind, fn in (("mean", mean), ("sd", stdev))
                    }
                    arms.append(dict(**header, arm=arm, finite_seeds=count, **stats))
                for comp in ("full_flux", "field_only"):
                    group = []
                    for s in SEEDS:
                        a, b = samples[point + ("covariance_flux", s)], samples[point + (comp, s)]
                        finite = a["status"] == b["status"] == "finite"
                        group.append(
                            dict(
                                **header,
                                comparator=comp,
                                seed=s,
                                finite_pair=finite,
                                relative_field_change_pct=100 * (a["field_nrmse"] / b["field_nrmse"] - 1)
                                if finite
                                else None,
                                **{f"delta_{k}": a[k] - b[k] if finite else None for k in KEYS},
                            )
                        )
                    pairs.extend(group)
                    count = sum(v["finite_pair"] for v in group)
                    finite = count == 3
                    stats = {
                        f"{kind}_delta_{k}": fn(v[f"delta_{k}"] for v in group) if finite else None
                        for k in KEYS
                        for kind, fn in (("mean", mean), ("sd", stdev))
                    }
                    summaries.append(
                        dict(
                            **header,
                            comparator=comp,
                            finite_pairs=count,
                            **stats,
                            seeds_lower_w1=sum(v["delta_w1_scaled"] < 0 for v in group) if finite else None,
                            median_delta_w1_scaled=median(v["delta_w1_scaled"] for v in group)
                            if finite
                            else None,
                            median_relative_field_change_pct=median(
                                v["relative_field_change_pct"] for v in group
                            )
                            if finite
                            else None,
                        )
                    )
    return pairs, summaries, arms


def plot(pairs, folder, folds):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "font.size": 10,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.5))
    for h, ax in zip(HORIZONS, axes):
        ax.axvline(0, color="0.45", lw=0.9)
        positions = []
        for i, fold in enumerate(folds):
            for j, comparator in enumerate(("field_only", "full_flux")):
                group = [
                    r
                    for r in pairs
                    if (r["fold"], r["comparator"], r["horizon"], r["rayleigh"])
                    == (fold, comparator, h, "macro")
                ]
                base = 3 * i + j
                positions.append(base)
                for k, r in enumerate(group):
                    if r["finite_pair"]:
                        ax.scatter(
                            r["delta_w1_scaled"],
                            base + (k - 1) * 0.15,
                            s=19,
                            marker=("o", "^", "s")[k],
                            facecolors="none",
                            edgecolors=("#076C7A", "#AC4C21", "#665193")[k],
                            label=str(r["seed"]) if base == 0 else None,
                            zorder=3,
                        )
                if all(r["finite_pair"] for r in group):
                    ax.scatter(
                        mean(r["delta_w1_scaled"] for r in group),
                        base,
                        color="#182326",
                        s=20,
                        marker="D",
                        label="Seed mean" if base == 0 else None,
                        zorder=4,
                    )
        ax.set_title(f"Step {h}")
        ax.grid(axis="x", lw=0.5, color=".86")
        ax.set_xlabel(r"Change in full-flux $W_1$")
        ax.set_yticks(positions, [f"{GROUPS[f]}    {c}" for f in folds for c in ("field only", "full flux")])
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Test groups and comparator")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.22, right=0.98, top=0.90, bottom=0.27, wspace=0.12)
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.54, 0.01))
    for ext in ("pdf", "png"):
        extra = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {"dpi": 220}
        fig.savefig(folder / f"matched_rotations.{ext}", **extra)
    plt.close(fig)


def reversal_pairs(pairs):
    points = {}
    for row in pairs:
        if row["rayleigh"] == "macro" and row["comparator"] == "full_flux":
            points.setdefault((row["fold"], row["seed"]), {})[row["horizon"]] = row["delta_w1_scaled"]
    output = []
    for (fold, seed), horizons in points.items():
        short, long = horizons[1], horizons[100]
        finite = short is not None and long is not None
        output.append(
            dict(
                fold=fold,
                seed=seed,
                finite_pair=finite,
                delta_step1=short,
                delta_step100=long,
                step1_higher=short > 0 if finite else None,
                step100_lower=long < 0 if finite else None,
                joint_reversal=short > 0 and long < 0 if finite else None,
            )
        )
    return output


def readout(arms, summaries, reversals, dest, folds):
    lines = [
        "# Covariance supervision across held-out noise patterns",
        "",
        "The held-out pairs of noise patterns were " + ", ".join(GROUPS[f].replace(", ", "/") for f in folds) + ".",
        "",
        "Each model trained for 60,700 updates on a 256 × 64 grid. The three seeds were matched across all objectives within each split. "
        "Both flux penalties used weight 0.01. All models fed back uncorrected velocities. "
        "Forecasts started from frame 99. The full convective flux was scored at frames 100 and 199.",
        "",
        "## Distribution error in full convective flux",
        "",
        "Entries show the mean ± sample standard deviation over three training seeds. For each seed, the Wasserstein distance W₁ is divided by the training flux standard deviation for that split and Rayleigh number, then averaged equally across the five Rayleigh numbers.",
        "",
        "| Test groups | Step | Field only | Full flux | Covariance |",
        "|---|---:|---:|---:|---:|",
    ]
    for fold in folds:
        for h in HORIZONS:
            g = [r for r in arms if (r["fold"], r["horizon"], r["rayleigh"]) == (fold, h, "macro")]
            cells = [
                f"{r['mean_w1_scaled']:.5f} ± {r['sd_w1_scaled']:.5f}"
                if r["finite_seeds"] == 3
                else "Nonfinite forecast"
                for r in g
            ]
            lines.append("| " + " | ".join([GROUPS[fold], str(h), *cells]) + " |")
    lines.extend(
        [
            "",
            "## Differences within matched seeds",
            "",
            "Each difference subtracts the comparator from the covariance model for the same seed. Negative changes in error favor covariance supervision.",
            "",
            "| Test groups | Step | Comparator | Seeds with lower W₁ | Mean ΔW₁ | Median relative change in field error | Mean Δpaired MSE |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for r in summaries:
        if r["rayleigh"] != "macro":
            continue
        name = "Full flux" if r["comparator"] == "full_flux" else "Field only"
        values = (
            [
                f"{r['seeds_lower_w1']}/3",
                f"{r['mean_delta_w1_scaled']:+.5f}",
                f"{r['median_relative_field_change_pct']:+.2f}%",
                f"{r['mean_delta_paired_mse_scaled']:+.5f}",
            ]
            if r["finite_pairs"] == 3
            else ["Nonfinite forecast"] * 4
        )
        lines.append("| " + " | ".join([GROUPS[r["fold"]], str(r["horizon"]), name, *values]) + " |")
    rotated = [r for r in reversals if r["fold"] != "original"]
    if all(r["finite_pair"] for r in rotated):
        lines.extend(
            [
                "",
                "## Do the one-step and 100-step effects reverse on the other splits?",
                "",
                f"Across the {len(rotated)} additional split and seed pairs, covariance supervision produced higher W₁ than full-flux supervision at step 1 in "
                f"{sum(r['step1_higher'] for r in rotated)} pairs and lower W₁ at step 100 in "
                f"{sum(r['step100_lower'] for r in rotated)} pairs. "
                f"Both effects occurred in {sum(r['joint_reversal'] for r in rotated)}/{len(rotated)}.",
            ]
        )
        exceptions = [f"{GROUPS[r['fold']]} with seed {r['seed']}" for r in rotated if not r["joint_reversal"]]
        if exceptions:
            lines.append("Exceptions included groups " + ", ".join(exceptions) + ".")
    lines.extend(
        [
            "",
            "## Mean ΔW₁ by Rayleigh number, covariance minus full flux",
            "",
            "| Test groups | Step | Ra = 10⁶ | 10⁷ | 10⁸ | 10⁹ | 10¹⁰ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for f in folds:
        for h in HORIZONS:
            vals = [
                r
                for r in summaries
                if (r["fold"], r["horizon"], r["comparator"]) == (f, h, "full_flux")
                and r["rayleigh"] != "macro"
            ]
            cells = [
                f"{r['mean_delta_w1_scaled']:+.5f}" if r["finite_pairs"] == 3 else "Nonfinite forecast"
                for r in vals
            ]
            lines.append("| " + " | ".join([GROUPS[f], str(h), *cells]) + " |")
    lines.extend(
        [
            "",
            f"The {len(folds)} splits cover {2 * len(folds)} held-out noise patterns. The training sets overlap. Variation across seeds reflects training variability on fixed test cases. "
            "Paired flux MSE compares each forecast with its own trajectory.",
            "",
            "[Paired comparisons](matched_rotations.pdf) · [Scores by regime and seed](scores.csv) · [Differences by seed](paired_scores.csv) · "
            "[Paired summaries](paired_summary.csv) · [Seed variation](arm_summary.csv) · [Audit](audit.json)",
        ]
    )
    dest.write_text("\n".join(lines) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group()
    options.add_argument("--check-historical", action="store_true")
    options.add_argument("--verify-fields", action="store_true")
    cli.add_argument(
        "--folds",
        choices=("fold_01", "fold_23"),
        nargs="+",
        default=["fold_01", "fold_23"],
        help="Rotated folds to score alongside the original.",
    )
    cli.add_argument(
        "--cluster-archive",
        action="store_true",
        help="Read HPC3 raw inputs; the optional locally scored original covariance CSV may be absent.",
    )
    args = cli.parse_args()
    require(len(args.folds) == len(set(args.folds)), "Duplicate fold")
    folds = ["original", *(f for f in FOLDS if f in args.folds)]
    rows, receipts, fields = [], [], []
    for fold in folds:
        records, identity, checks = verify_cohort(
            fold, fold == "original" or not args.check_historical, args.verify_fields
        )
        rows.extend(records)
        receipts.extend(identity)
        fields.extend(checks)
    check_archives(rows, args.cluster_archive)
    if args.check_historical:
        print(
            f"Verified {len(receipts)} historical runs and {len(rows)} score rows. No prospective results written."
        )
        return
    pairs, summaries, arms = summarize(rows, folds)
    reversals = reversal_pairs(pairs)
    output = NEW / "analysis"
    output.mkdir(exist_ok=True, parents=True)
    audit = dict(
        status="verified",
        command=" ".join(
            [sys.executable, "-B", str(Path(__file__).resolve().relative_to(ROOT)), *sys.argv[1:]]
        ),
        source_sha256=plan_digest(Path(__file__)),
        grid=[256, 64],
        unroll=4,
        updates_per_seed=60700,
        seeds=SEEDS,
        origin=99,
        horizons=HORIZONS,
        rayleigh=RAYLEIGH,
        matched_runs=len(receipts),
        arms=ARMS,
        test_groups_by_fold={f: FOLDS[f]["test"] for f in folds},
        held_out_trajectories_per_fold=50,
        score="W1 and paired MSE score full physical flux. Field NRMSE covers all four channels; mean-flow transport is a separate diagnostic. All three arms use original velocity feedback.",
        training_flux_scale="Population SD from fold-specific training frames 20–199, separately by Ra.",
        tolerances={"numeric_atol": 1e-12, "manifest_scale_rtol": 1e-12, "reference_rtol": 1e-10},
        status_by_run=receipts,
        reversal_pairs=reversals,
        finite_macro_pairs=sum(r["finite_pair"] for r in pairs if r["rayleigh"] == "macro"),
    )
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for filename, table in (
            ("scores", rows),
            ("paired_scores", pairs),
            ("paired_summary", summaries),
            ("arm_summary", arms),
        ):
            save_csv(stage / (filename + ".csv"), table)
        plot(pairs, stage, folds)
        readout(arms, summaries, reversals, stage / "comparison.md", folds)
        (stage / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        if args.verify_fields:
            require(len(fields) == 3 * len(folds), "Incomplete snapshot audit")
            (stage / "raw_field_checks.json").write_text(json.dumps(fields, indent=2, allow_nan=False) + "\n")
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "audit.json"):
            p.replace(output / p.name)
    print(f"Verified {len(receipts)} runs, {len(rows)} scores and {len(pairs)} paired contrasts: {output}")


if __name__ == "__main__":
    main()
