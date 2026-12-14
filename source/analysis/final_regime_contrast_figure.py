"""Draw paired 100-step flux-error changes by Rayleigh number from the 24 test records."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from final_regime_results import GRIDS, RAYLEIGH, SEEDS, collect_study


CONTRASTS = (
    ("flux", "field", "B−A", "flux loss", "#A74825", "o", "-"),
    ("projected_flux", "flux", "D−B", "mean-flow correction", "#146176", "^", "--"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("generated/factorial_study"))
    parser.add_argument("--output", type=Path, default=Path("generated/report_analysis"))
    parser.add_argument("--compare-table", type=Path, help="Check the seed points and mean lines against contrasts_by_rayleigh.csv.")
    args = parser.parse_args()
    _, values, _ = collect_study(args.study)
    reference = {}
    if args.compare_table:
        with args.compare_table.open(newline="") as f:
            reference = {
                (r["phase"], r["intervention"], r["control"], int(r["rayleigh"])): r
                for r in csv.DictReader(f)
            }

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.27), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.101, right=0.992, bottom=0.19, top=0.76, wspace=0.14)
    positions = np.arange(len(RAYLEIGH))
    for ax, (grid, grid_title), panel in zip(axes, GRIDS.items(), "ab", strict=True):
        ax.axhline(0, color="#47545A", linewidth=0.8, zorder=1.5)
        for offset, (added, control, _, _, color, marker, style) in zip(
            (-0.205, 0.205), CONTRASTS, strict=True
        ):
            paired = np.stack([values[grid, seed, added] - values[grid, seed, control] for seed in SEEDS])
            means = np.mean(paired, axis=0)
            if args.compare_table:
                for col, ra in enumerate(RAYLEIGH):
                    row = reference[grid, added, control, ra]
                    stored = [float(row[f"delta_w1_seed_{seed}"]) for seed in SEEDS]
                    np.testing.assert_allclose(paired[:, col], stored, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(means[col], float(row["mean_delta_w1"]), atol=1e-12, rtol=0)
            x = positions + offset
            # Separate every seed from its mean in x, including almost coincident scores.
            seed_offsets = -np.sign(offset) * np.array([0.05, 0.105, 0.16])
            for seed_offset, seed_points in zip(seed_offsets, paired, strict=True):
                ax.scatter(x + seed_offset, seed_points, s=9.5, marker=marker,
                           facecolors="white", edgecolors=color, linewidths=0.68, zorder=4)
            ax.plot(x, means, linestyle=style, marker=marker, color=color,
                    markersize=3.6, linewidth=1.3, zorder=3)
        ax.set_title(f"({panel})  {grid_title.replace('  ·  ', ', ')}", loc="left", fontsize=9.4, pad=5)
        ax.set_xticks(positions, [rf"$10^{{{exp}}}$" for exp in range(6, 11)])
        ax.set_xlabel("Rayleigh number", labelpad=2.5)
        ax.set_xlim(-0.33, len(RAYLEIGH) - 0.67)
        ax.set_ylim(-0.40, 0.40)
        ax.set_yticks(np.arange(-0.4, 0.41, 0.2))
        ax.tick_params(length=2.3, width=0.65, labelsize=8, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.65)
        ax.grid(axis="y", color="#D5DDE0", linewidth=0.42)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"Change in scaled flux $W_1$", labelpad=2)
    handles = [
        Line2D([], [], color=c, marker=m, ms=4, lw=1.3, ls=ls, label=f"{symbol} mean ({label})")
        for _, _, symbol, label, c, m, ls in CONTRASTS
    ]
    handles.append(Line2D([], [], color="#424D51", linestyle="none", marker="o",
                          ms=3.4, mfc="white", mew=0.75, label="Individual seed (open)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncols=3, fontsize=8.1, frameon=False, handlelength=1.75,
               handletextpad=0.5, columnspacing=1.35)
    args.output.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
        fig.savefig(args.output / f"regime_contrasts.{ext}", dpi=300, facecolor="white", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
