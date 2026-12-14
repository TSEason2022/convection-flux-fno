"""Plot the completed test comparisons using retained metrics and train-only baselines.

Run from the repository root with the project Python environment. The input to
--baseline is the summary produced by the separate training-flux baseline analysis.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


OUTPUT = Path("generated/factorial_analysis_20261204")
ARMS = ("field", "flux", "projected_field", "projected_flux")
LABELS = ("Field loss", "Field + flux loss", "Mean-flow corrected field",
          "Mean-flow corrected field + flux", "Persistence", "Train-only flux distribution")
GRIDS = {"fno_coarse": "Coarse grid  ·  256 × 64", "fno_native": "Native grid  ·  512 × 128"}
SEED_COLORS = ("#196477", "#AE4C28", "#5C518A")
SEED_MARKERS = ("o", "^", "s")
CONDITION_COLORS = ("#A44829", "#126277")
INK = "#26343D"
HORIZON = "100"


def read_json(path):
    return json.loads(path.read_text())


def seed_table(source, protocol):
    """Match every planned principal run with a completed last validation and test."""
    if read_json(source / "status.json")["status"] != "complete":
        raise ValueError("The result directory must contain the completed study.")
    records = []
    for phase in protocol["phases"]:
        grid = phase["id"]
        phase_path = source / "phases" / grid
        summary = read_json(phase_path / "study_summary.json")
        reported = {row["seed"]: row["arms"] for row in summary["paired_seed_factorial"]}
        for seed in protocol["training_seeds"]:
            for arm in phase["variants"]:
                run = phase_path / "principal" / f"{arm}_seed{seed}"
                train = read_json(run / "training_summary.json")
                test = read_json(run / "test_metrics.json")
                complete = (train["status"] == "complete" and train["steps_completed"]
                            == train["steps_planned"] == train["last_validation_step"])
                if not complete or test["split"] != "test" or (
                        test["checkpoint_sha256"] != train["best_checkpoint_sha256"]):
                    raise ValueError(f"Incomplete or mismatched test result: {run}")
                endpoint = test["macro_by_horizon"][HORIZON]
                model, last = endpoint["model"], endpoint["persistence"]
                if model["status"] != "finite" or last["status"] != "finite":
                    raise ValueError(f"Nonfinite endpoint in {run}. Review before plotting.")
                for key in ("scaled_w1", "field_nrmse"):
                    np.testing.assert_allclose(model[key], reported[seed][arm][key],
                                               rtol=1e-12, atol=1e-12)
                spec = train["spec"]
                records.append(dict(grid=grid, seed=seed, arm=arm,
                                    project_mean_uy=spec["project_mean_uy"],
                                    lambda_flux=spec["lambda_flux"], horizon=int(HORIZON),
                                    scaled_w1=model["scaled_w1"], field_nrmse=model["field_nrmse"],
                                    persistence_scaled_w1=last["scaled_w1"],
                                    persistence_field_nrmse=last["field_nrmse"]))
    return records


def save_figure(fig, output, stem):
    for suffix in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else None
        fig.savefig(output / f"{stem}.{suffix}", dpi=210, facecolor="white", metadata=metadata)
    plt.close(fig)


def format_panel(ax, grid):
    ax.set_title(GRIDS[grid], loc="left", fontsize=13, fontweight="bold", color=INK, pad=10)
    ax.tick_params(colors=INK, length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DEE3E4", linewidth=0.65)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9EAAB0")


def plot_distributions(output, rows, seeds, reference):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.267, right=0.975, top=0.72, bottom=0.16, wspace=0.13)
    fig.suptitle("100-step error in convective-flux distributions", x=0.032, y=0.985,
                 ha="left", fontsize=18, fontweight="bold", color=INK)
    handles = [Line2D([], [], color=c, marker=m, lw=1, ms=6, label=f"Seed {s}")
               for s, c, m in zip(seeds, SEED_COLORS, SEED_MARKERS, strict=True)]
    handles.append(Line2D([], [], color=INK, marker="|", lw=0, ms=13,
                          markeredgewidth=2.4, label="Mean across seeds"))
    fig.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(0.022, 0.918),
               frameon=False, handlelength=1.5, columnspacing=1.55)
    positions = np.array([0, 1, 2.3, 3.3])
    reference_rows = [4.7, 5.7]
    for ax, grid in zip(axes, GRIDS, strict=True):
        format_panel(ax, grid)
        results = {(r["seed"], r["arm"]): r for r in rows if r["grid"] == grid}
        matrix = np.array([[results[seed, arm]["scaled_w1"] for arm in ARMS] for seed in seeds])
        for idx, (color, marker) in enumerate(zip(SEED_COLORS, SEED_MARKERS, strict=True)):
            shift = (idx - 1) * 0.16
            for start in (0, 2):
                pair = slice(start, start + 2)
                ax.plot(matrix[idx, pair], positions[pair] + shift, color=color, marker=marker,
                        linewidth=0.9, markersize=5, markeredgecolor="white", markeredgewidth=0.5)
        ax.plot(matrix.mean(axis=0), positions, linestyle="none", marker="|", markersize=15,
                markeredgewidth=2.3, color=INK, zorder=4)
        persistence = np.array([r["persistence_scaled_w1"] for r in results.values()])
        np.testing.assert_allclose(persistence, persistence[0], atol=1e-12, rtol=1e-12)
        ax.scatter([persistence[0], reference[grid]], reference_rows, color="#596873", s=34,
                   marker="D", zorder=3)
        ax.axhline(4.0, color="#B7C1C6", lw=0.7)
        ax.set_xlabel("Training-scaled flux $W_1$  (lower is better)", labelpad=9)
        ax.set_yticks([*positions, *reference_rows], LABELS)
        ax.set_ylim(6.15, -0.58)
        ax.set_xlim(left=0)
    save_figure(fig, output, "figure1_flux_distributions")


def plot_relative_changes(output, rows, seeds, guard):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, top=0.72, bottom=0.16, wspace=0.16)
    fig.suptitle(r"Adding flux loss ($\lambda=0.01$) at 100 steps", x=0.032, y=0.985, ha="left",
                 fontsize=18, fontweight="bold", color=INK)
    handles = [Line2D([], [], color=c, lw=3, label=s)
               for c, s in zip(CONDITION_COLORS, ("Uncorrected", "Mean-flow corrected"), strict=True)]
    handles.extend([Line2D([], [], linestyle="none", color=INK, marker="o",
                           markerfacecolor="white", label="Individual seed"),
                    Line2D([], [], linestyle="none", color=INK, marker="D", markerfacecolor="none",
                           label="Coordinate-wise medians")])
    fig.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(0.022, 0.918),
               frameon=False, handlelength=1.5, columnspacing=1.5)
    for ax, grid in zip(axes, GRIDS, strict=True):
        format_panel(ax, grid)
        results = {(r["seed"], r["arm"]): r for r in rows if r["grid"] == grid}
        for (control, treatment), color in zip((ARMS[:2], ARMS[2:]), CONDITION_COLORS, strict=True):
            x, y = [], []
            for seed in seeds:
                before, after = results[seed, control], results[seed, treatment]
                x.append(100 * (after["field_nrmse"] / before["field_nrmse"] - 1))
                y.append(after["scaled_w1"] - before["scaled_w1"])
            ax.scatter(x, y, marker="o", facecolors="white", edgecolors=color, s=55,
                       linewidth=1.6, zorder=3)
            ax.scatter(np.median(x), np.median(y), marker="D", facecolors="none", s=134,
                       edgecolors=color, linewidth=1.7, zorder=4)
        ax.axhline(0, color=INK, lw=0.9)
        ax.axvline(guard, color=INK, lw=1, ls=(0, (4, 3)))
        ax.text(guard - 0.25, 0.98, f"+{guard:g}% field limit", ha="right", va="top",
                fontsize=9, color=INK, transform=ax.get_xaxis_transform())
        ax.set_xlabel("Change in field NRMSE (%)", labelpad=9)
        ax.margins(x=0.14, y=0.14)
    axes[0].set_ylabel("Change in training-scaled flux $W_1$", labelpad=9)
    save_figure(fig, output, "supplement_flux_field_changes")


def plot_absolute_tradeoff(output, rows, seeds):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.115, right=0.97, top=0.747, bottom=0.105, wspace=0.16, hspace=0.38)
    fig.suptitle("Field error versus flux-distribution error at 100 steps", x=0.035,
                 y=0.982, ha="left", fontsize=17.5, fontweight="bold", color=INK)
    fig.text(0.035, 0.892,
             r"Each line pairs one training seed. $\lambda=0.1$ has no matched 100-step test run.",
             fontsize=10.8)
    handles = [
        Line2D([], [], lw=0, marker="o", ms=7, markerfacecolor="white",
               markeredgecolor=INK, markeredgewidth=1.4, label=r"$\lambda=0$"),
        Line2D([], [], lw=0, marker="^", color=INK, ms=7, label=r"$\lambda=0.01$"),
    ]
    handles.extend(Line2D([], [], color=c, lw=2, label=f"Seed {seed}")
                   for seed, c in zip(seeds, SEED_COLORS, strict=True))
    fig.legend(handles=handles, ncol=5, loc="upper left", bbox_to_anchor=(0.024, 0.876),
               frameon=False, handlelength=1.4, columnspacing=1.15)
    for col, grid in enumerate(GRIDS):
        results = {(r["seed"], r["arm"]): r for r in rows if r["grid"] == grid}
        for idx, ((control, treatment), condition) in enumerate(zip(
                (ARMS[:2], ARMS[2:]), ("Uncorrected", "Mean-flow corrected"), strict=True)):
            ax = axes[idx, col]
            format_panel(ax, grid)
            grid_label = "256 × 64" if grid == "fno_coarse" else "512 × 128"
            ax.set_title(f"{grid_label}   ·   {condition}", loc="left", fontsize=12.5,
                         fontweight="bold", pad=7)
            ax.grid(axis="y", color="#E4E8E9", linewidth=0.65)
            for seed, color in zip(seeds, SEED_COLORS, strict=True):
                pair = [results[seed, arm] for arm in (control, treatment)]
                xs = [r["field_nrmse"] for r in pair]
                ys = [r["scaled_w1"] for r in pair]
                ax.plot(xs, ys, color=color, linewidth=1.25)
                ax.scatter(xs[0], ys[0], marker="o", s=52, facecolors="white",
                           edgecolors=color, linewidth=1.6, zorder=3)
                ax.scatter(xs[1], ys[1], marker="^", s=59, color=color,
                           edgecolors="white", linewidth=0.6, zorder=4)
            ax.margins(x=0.1, y=0.13)
    for ax in axes[:, 0]:
        ax.set_ylabel("Training-scaled flux $W_1$", labelpad=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("Field NRMSE", labelpad=7)
    save_figure(fig, output, "figure2_flux_field_tradeoff")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("generated/factorial_study"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--protocol", type=Path, default=Path("factorial_study/protocol.json"))
    parser.add_argument("--baseline", type=Path, default=OUTPUT / "training_flux_baseline/summary.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = read_json(args.protocol)
    rows = seed_table(args.source, protocol)
    baseline = read_json(args.baseline)
    reference = {
        grid: baseline["grids"][grid]["baselines_scaled_w1_by_horizon"][HORIZON]
                      ["train_time_ra_empirical_distribution"]
        for grid in GRIDS
    }
    for row in rows:
        row["train_only_empirical_scaled_w1"] = reference[row["grid"]]
    with (args.output / "factorial_100step_seed_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK})
    seeds = protocol["training_seeds"]
    plot_distributions(args.output, rows, seeds, reference)
    plot_absolute_tradeoff(args.output, rows, seeds)
    plot_relative_changes(args.output, rows, seeds,
                          100 * protocol["evaluation"]["field_guardrail_max_relative_degradation"])


if __name__ == "__main__":
    main()
