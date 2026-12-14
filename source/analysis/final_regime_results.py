"""Rebuild the 100-step Rayleigh-regime comparison from factorial test metrics."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator


GRIDS = {"fno_coarse": "Coarse grid  ·  256 × 64", "fno_native": "Native grid  ·  512 × 128"}
SEEDS = (20261116, 20261117, 20261118)
RAYLEIGH = tuple(10**p for p in range(6, 11))
ARMS = ("field", "flux", "projected_field", "projected_flux")
COMPARISONS = (
    ("flux", "field", "Add flux loss\nwithout correction"),
    ("projected_flux", "projected_field", "Add flux loss\nwith correction"),
    ("projected_field", "field", "Add correction\nwithout flux loss"),
    ("projected_flux", "flux", "Add correction\nwith flux loss"),
)


def collect_study(root):
    rows = []
    values = {}
    residuals = []
    for grid in GRIDS:
        for seed in SEEDS:
            for arm in ARMS:
                path = root / "phases" / grid / "principal" / f"{arm}_seed{seed}" / "test_metrics.json"
                d = json.loads(path.read_text())
                if d["split"] != "test" or set(map(int, d["by_rayleigh"])) != set(RAYLEIGH):
                    raise ValueError(f"Unexpected split or Rayleigh numbers in {path}")
                for source in ("model", "persistence"):
                    scaled_w1, field = [], []
                    for ra in RAYLEIGH:
                        group = d["by_rayleigh"][str(ra)]
                        m = group["horizons"]["100"][source]
                        if m["status"] != "finite":
                            raise ValueError(f"Nonfinite result in {path}, Ra={ra}, {source}")
                        scaled_w1.append(m["q_w1_train_scaled"])
                        field.append(m["field_nrmse"])
                        rows.append({
                            "phase": grid, "seed": seed, "arm": arm, "source": source,
                            "rayleigh": ra, "forecast_horizon": 100,
                            "test_trajectories": group["trajectory_count"],
                            "test_noise_groups": group["independent_noise_groups"],
                            "scaled_w1": scaled_w1[-1], "field_nrmse": field[-1],
                        })
                    original = d["macro_by_horizon"]["100"][source]
                    macro = np.array([original["scaled_w1"], original["field_nrmse"]])
                    reconstructed = np.array([np.mean(scaled_w1), np.mean(field)])
                    np.testing.assert_allclose(reconstructed, macro, rtol=0, atol=1e-12)
                    residuals.extend(np.abs(reconstructed - macro).tolist())
                    if source == "model":
                        values[grid, seed, arm] = np.array(scaled_w1)
    return rows, values, max(residuals)


def contrasts_for_grid(values, grid):
    deltas = []
    for intervention, control, _ in COMPARISONS:
        deltas.append([values[grid, s, intervention] - values[grid, s, control] for s in SEEDS])
    return np.array(deltas)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_model_seeds(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["source"] == "model":
            groups[row["phase"], row["arm"], row["rayleigh"]].append(row)
    summaries = []
    for (grid, arm, ra), group in groups.items():
        entry = {"phase": grid, "arm": arm, "rayleigh": ra, "seed_count": len(group)}
        for name in ("scaled_w1", "field_nrmse"):
            scores = [r[name] for r in group]
            for row in group:
                entry[f"{name}_seed_{row['seed']}"] = row[name]
            entry[f"{name}_seed_mean"] = np.mean(scores)
            entry[f"{name}_seed_sample_sd"] = np.std(scores, ddof=1)
            entry[f"{name}_seed_min"] = np.min(scores)
            entry[f"{name}_seed_max"] = np.max(scores)
        summaries.append(entry)
    return summaries


def make_figure(output, deltas):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 5.0), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.27, top=0.78, wspace=0.08)
    fig.suptitle("How does the 100-step flux error change across Rayleigh numbers?",
                 x=0.055, y=0.966, ha="left", fontsize=18, weight="bold")
    fig.text(0.055, 0.878, "Each cell gives the mean paired change across three training seeds. "
             "The count shows how many seeds improved.", fontsize=11, color="#374151")
    means = {grid: d.mean(axis=1) for grid, d in deltas.items()}
    bound = max(np.abs(m).max() for m in means.values())
    cmap = LinearSegmentedColormap.from_list("paired_w1", ["#166268", "#f7f6ef", "#a33f22"])
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    for i, (grid, title) in enumerate(GRIDS.items()):
        axis = ax[i]
        scores = means[grid]
        image = axis.imshow(scores, cmap=cmap, norm=norm, aspect="auto")
        axis.set_xticks(range(5), [rf"$10^{{{i}}}$" for i in range(6, 11)])
        axis.set_yticks(range(4), [x[2] for x in COMPARISONS])
        axis.set_xlabel("Rayleigh number", labelpad=5)
        axis.tick_params(length=0, pad=6)
        axis.set_title(title, loc="left", fontsize=12, weight="bold", pad=8)
        for edge in axis.spines.values():
            edge.set_visible(False)
        axis.set_xticks(np.arange(0.5, 4.5), minor=True)
        axis.set_yticks(np.arange(0.5, 3.5), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.4)
        axis.tick_params(which="minor", length=0)
        counts = (deltas[grid] < 0).sum(axis=1)
        for (row, col), score in np.ndenumerate(scores):
            color = "white" if abs(score) > 0.68 * bound else "#172b34"
            axis.text(col, row - 0.11, f"{score:+.3f}", ha="center", va="center",
                      color=color, fontsize=10, weight="bold")
            axis.text(col, row + 0.20, f"{counts[row, col]}/3", ha="center",
                      va="center", color=color, fontsize=8)
    cax = fig.add_axes([0.36, 0.10, 0.40, 0.029])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal")
    bar.locator = MaxNLocator(nbins=5, symmetric=True)
    bar.update_ticks()
    bar.outline.set_visible(False)
    bar.set_label("Change in scaled W₁  (intervention − control, lower is better)", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"w1_by_rayleigh.{ext}", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("generated/factorial_study"))
    parser.add_argument("--output", type=Path,
                        default=Path("generated/factorial_analysis_20261204/regimes"))
    args = parser.parse_args()
    rows, values, residual = collect_study(args.study)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "scores_by_rayleigh.csv", rows)
    write_csv(args.output / "seed_spread_by_rayleigh.csv", summarize_model_seeds(rows))
    deltas = {grid: contrasts_for_grid(values, grid) for grid in GRIDS}
    contrasts = []
    for grid, matrix in deltas.items():
        for i, (arm, control, _) in enumerate(COMPARISONS):
            for j, ra in enumerate(RAYLEIGH):
                a = matrix[i, :, j]
                contrasts.append({
                    "phase": grid, "rayleigh": ra, "intervention": arm, "control": control,
                    **{f"delta_w1_seed_{seed}": val for seed, val in zip(SEEDS, a)},
                    "mean_delta_w1": a.mean(), "median_delta_w1": np.median(a),
                    "seed_sample_sd": np.std(a, ddof=1),
                    "improved_seeds": int((a < 0).sum()),
                })
    write_csv(args.output / "contrasts_by_rayleigh.csv", contrasts)
    make_figure(args.output, deltas)
    print(f"Checked 96 macro metrics. Maximum absolute difference {residual:.3g}.")


if __name__ == "__main__":
    main()
