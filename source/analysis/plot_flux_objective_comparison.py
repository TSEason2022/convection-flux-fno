"""Plot the matched coarse-grid full- and fluctuating-flux objectives.

From the project root, run
    .venv/bin/python -B source/analysis/plot_flux_objective_comparison.py
The table contains the seed scores, three-seed means and sample SDs. Each seed
is first averaged equally over the five Rayleigh numbers using the experiment's
within-regime training-flux SD. The right panel uses the trajectory mean of the
absolute spatially averaged mean-flow transport, not the absolute ensemble bias.
"""

import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / "generated/covariance_flux_0p01/analysis/scores.csv"
OUTPUT = ROOT / "generated/report_analysis"
STEM = "flux_objective_comparison"
SEEDS = (20261116, 20261117, 20261118)
HORIZONS = (1, 10, 50, 100)
REGIMES = ("1000000", "10000000", "100000000", "1000000000", "10000000000")
ARMS = {
    "field_only": ("Field loss only", "#555f64", "s", ":"),
    "full_flux": ("Field + full flux", "#a54323", "o", "-"),
    "covariance_flux": ("Field + fluctuating flux", "#126979", "^", "--"),
}
PANELS = {
    "w1_scaled": (r"(a)  Full-flux distribution error $W_1$", tuple(ARMS)),
    "mean_flow_abs_scaled": ("(b)  Absolute mean-flow transport", ("full_flux", "covariance_flux")),
}


def figure_data():
    with SCORES.open(newline="") as handle:
        scores = list(csv.DictReader(handle))
    by_key = {
        (r["arm"], int(r["seed"]), int(r["horizon"]), r["rayleigh"]): r
        for r in scores
    }
    expected = {(arm, seed, h, ra) for arm in ARMS for seed in SEEDS
                for h in HORIZONS for ra in (*REGIMES, "macro")}
    if len(by_key) != len(scores) or set(by_key) != expected:
        raise ValueError("Expected one score per arm, seed, saved horizon and regime, plus each macro mean.")
    if any(r["status"] != "finite" for r in scores):
        raise ValueError("The three-seed figure requires a finite value for every scored trajectory group.")
    rows = []
    for metric, (_, arms) in PANELS.items():
        for arm in arms:
            for h in HORIZONS:
                values = []
                for seed in SEEDS:
                    values_by_ra = [float(by_key[arm, seed, h, ra][metric]) for ra in REGIMES]
                    value = float(by_key[arm, seed, h, "macro"][metric])
                    np.testing.assert_allclose(mean(values_by_ra), value, rtol=0, atol=1e-12)
                    if not np.isfinite(value) or value <= 0:
                        raise ValueError(f"Log axis requires a positive finite value for {metric}, {arm}, {seed}, {h}.")
                    values.append(value)
                rows.append({"metric": metric, "arm": arm, "horizon": h,
                             **{f"seed_{s}": v for s, v in zip(SEEDS, values, strict=True)},
                             "mean": mean(values), "sample_sd": stdev(values)})
    return rows


def draw(rows):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#444a4e", "axes.linewidth": 0.65,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.52), sharey=True)
    fig.subplots_adjust(left=0.103, right=0.99, bottom=0.20, top=0.765, wspace=0.15)
    steps = np.arange(len(HORIZONS))
    for ax, (metric, (title, arms)) in zip(axes, PANELS.items(), strict=True):
        offsets = np.linspace(-0.075, 0.075, len(arms))
        for arm, offset in zip(arms, offsets, strict=True):
            _, color, marker, style = ARMS[arm]
            data = [row for row in rows if row["metric"] == metric and row["arm"] == arm]
            center = np.array([r["mean"] for r in data])
            seeds = np.array([[r[f"seed_{s}"] for s in SEEDS] for r in data])
            ax.errorbar(steps + offset, center,
                        yerr=[center - seeds.min(axis=1), seeds.max(axis=1) - center],
                        fmt=marker, markersize=4.6, markerfacecolor="white", markeredgewidth=0.85,
                        color=color, linestyle=style, linewidth=1.35,
                        elinewidth=0.8, capthick=0.75, capsize=2.2, zorder=3)
        ax.set_title(title, loc="left", fontsize=10, pad=6)
        ax.set_yscale("log")
        ax.set_ylim(0.018, 0.48)
        ax.set_yticks([0.02, 0.05, 0.10, 0.20, 0.40], ["0.02", "0.05", "0.10", "0.20", "0.40"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks(steps, [str(h) for h in HORIZONS])
        ax.set_xlim(-0.32, 3.32)
        ax.set_xlabel("Forecast step", labelpad=3.0)
        ax.tick_params(length=2.8, width=0.65, labelsize=8.5, pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8dee0", linewidth=0.48)
    axes[0].set_ylabel("Training-flux SD units", labelpad=3.5)
    handles = [Line2D([], [], label=label, color=color, marker=marker, linestyle=style,
                      linewidth=1.35, markersize=4.6, markerfacecolor="white", markeredgewidth=0.85)
               for label, color, marker, style in ARMS.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 1.008),
               ncol=3, frameon=False, fontsize=9, handlelength=1.55, columnspacing=1.55,
               handletextpad=0.52)
    fig.savefig(OUTPUT / f"{STEM}.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / f"{STEM}.png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    rows = figure_data()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / f"{STEM}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw(rows)


if __name__ == "__main__":
    main()
