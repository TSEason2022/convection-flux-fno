"""Plot signed horizontal cospectral flux biases from the measured band table.

Run from the project root: .venv/bin/python source/analysis/plot_flux_cospectrum.py
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "generated/reviewer_diagnostics"
SEEDS = (20261116, 20261117, 20261118)
RA = tuple(10**j for j in range(6, 11))
STEPS = (1, 10, 50, 100)
BANDS = ("zero", "low_1_15", "edge_16", "high_17_plus")
WEIGHTS = {"coarse": (0.0, 0.01, 0.1), "native": (0.0, 0.01)}
COLORS = ("#007186", "#B14A20", "#5A4689")


def read_bias(path):
    data = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["grid"], int(r["corrected"]), float(r["lambda_flux"]),
                   int(r["seed"]), int(r["horizon"]), int(r["rayleigh"]), r["band"])
            value = float(r["scaled_bias"])
            if key in data or not np.isfinite(value):
                raise ValueError(f"Duplicate or nonfinite record: {key}")
            data[key] = value
    for grid, weights in WEIGHTS.items():
        for corr in (0, 1):
            for weight in weights:
                for seed in SEEDS:
                    for step in STEPS:
                        for ra in RA:
                            k = (grid, corr, weight, seed, step, ra)
                            summed = sum(data[k + (b,)] for b in BANDS[1:])
                            np.testing.assert_allclose(summed, data[k + ("all_nonzero",)],
                                                       atol=1e-10, rtol=1e-10)
                            np.testing.assert_allclose(summed + data[k + ("zero",)],
                                                       data[k + ("all",)], atol=1e-10, rtol=1e-10)
    return data


def signed_ticks(limit):
    candidates = (0.01, 0.03, 0.1, 0.3, 1, 3, 10)
    positive = [v for v in candidates if v <= limit]
    values = [-v for v in reversed(positive)] + [0] + positive
    return values, [f"{v:g}".replace("-", "−") for v in values]


def regime_figure(data):
    panels = {}
    labels = [
        ("zero", r"Mean flow, $k_x=0$"),
        ("all_nonzero", r"All fluctuations, $|k_x|\geq 1$"),
        ("high_17_plus", r"High-mode part of fluctuations, $|k_x|\geq 17$"),
    ]
    for band, _ in labels:
        for weight in (0.01, 0.1):
            panels[band, weight] = np.array(
                [[[data["coarse", 0, weight, s, h, r, band] for s in SEEDS]
                  for h in STEPS] for r in RA]
            )
    limit = max(np.abs(arr.mean(axis=2)).max() for arr in panels.values())
    norm = SymLogNorm(linthresh=0.03, vmin=-limit, vmax=limit, linscale=0.85)
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.134, right=0.982, bottom=0.208, top=0.865,
                        hspace=0.53, wspace=0.13)
    fig.suptitle("Horizontal cospectrum of convective flux", fontsize=14, y=0.989)
    for j, weight in enumerate((0.01, 0.1)):
        midpoint = (axes[0, j].get_position().x0 + axes[0, j].get_position().x1) / 2
        fig.text(midpoint, 0.924, rf"Uncorrected coarse grid, $\lambda={weight:g}$",
                 ha="center", fontsize=11)
        for i, (band, label) in enumerate(labels):
            ax = axes[i, j]
            arr = panels[band, weight]
            im = ax.imshow(arr.mean(axis=2), cmap="RdBu_r", norm=norm,
                           origin="lower", interpolation="nearest", aspect="auto")
            common_sign = (arr.min(axis=2) > 0) | (arr.max(axis=2) < 0)
            ry, hx = np.nonzero(common_sign)
            ax.scatter(hx, ry, s=12, facecolors="none", edgecolors="#ffffff", linewidths=1.7)
            ax.scatter(hx, ry, s=12, facecolors="none", edgecolors="#252525", linewidths=0.6)
            ax.set_title(label, fontsize=9, pad=4)
            ax.set_yticks(range(len(RA)), labels=[rf"$10^{{{p}}}$" for p in range(6, 11)])
            ax.set_xticks(range(len(STEPS)), labels=[str(h) for h in STEPS])
            ax.tick_params(length=0, pad=3)
            ax.set_xticks(np.arange(0.5, len(STEPS) - 0.5), minor=True)
            ax.set_yticks(np.arange(0.5, len(RA) - 0.5), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.6)
            ax.tick_params(which="minor", length=0)
            if j == 0:
                ax.set_ylabel("Rayleigh number")
            if i == 2:
                ax.set_xlabel("Forecast step")
    cbax = fig.add_axes([0.22, 0.103, 0.62, 0.019])
    ticks, tick_labels = signed_ticks(limit)
    bar = fig.colorbar(im, cax=cbax, orientation="horizontal", ticks=ticks)
    bar.set_ticklabels(tick_labels)
    bar.ax.xaxis.set_minor_locator(NullLocator())
    bar.ax.tick_params(length=2, pad=1.5)
    bar.set_label("Predicted minus reference band flux (training flux SD)", labelpad=2)
    fig.text(0.5, 0.013,
             "Cells show three-seed means. A ring marks three biases of the same sign. "
             "Color is linear within ±0.03 and logarithmic outside.",
             ha="center", fontsize=8)
    return fig


def grid_figure(data):
    # Each seed contributes one point after an equal-weight mean over the five regimes.
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.153, right=0.983, bottom=0.224, top=0.817,
                        wspace=0.07, hspace=0.38)
    fig.suptitle("Wavenumber bands at the 100-step endpoint", fontsize=14, y=0.99)
    legend = [Line2D([0], [0], color=c, marker="o", markersize=4, lw=1.3,
                     label=rf"$\lambda={w:g}$") for c, w in zip(COLORS, WEIGHTS["coarse"])]
    fig.legend(handles=legend, ncols=3, loc="upper center", bbox_to_anchor=(0.54, 0.955),
               frameon=False, handlelength=1.25, columnspacing=1.75)
    limit = 0
    for i, (grid, resolution) in enumerate((("coarse", r"256\times64"), ("native", r"512\times128"))):
        weights = WEIGHTS[grid]
        for j, corr in enumerate((0, 1)):
            ax = axes[i, j]
            title = "mean flow corrected" if corr else "uncorrected"
            ax.set_title(rf"${resolution}$, {title}", fontsize=10)
            ax.grid(axis="x", color="#D8DADF", lw=0.45)
            ax.axvline(0, color="#454545", lw=0.75)
            for band_index, band in enumerate(BANDS):
                for w_index, (weight, color) in enumerate(zip(weights, COLORS)):
                    y = band_index + (w_index - (len(weights) - 1) / 2) * 0.22
                    x = np.array([np.mean([data[grid, corr, weight, s, 100, r, band]
                                           for r in RA]) for s in SEEDS])
                    limit = max(limit, np.abs(x).max())
                    ax.hlines(y, x.min(), x.max(), color=color, lw=1.2, zorder=3)
                    ax.scatter(x, np.full_like(x, y), marker="|", s=17, color=color,
                               linewidths=0.7, zorder=4)
                    ax.scatter(x.mean(), y, marker="o", s=16, color=color, zorder=5)
            ax.set_yticks(range(len(BANDS)), labels=[r"$k_x=0$", r"$1\!:\!15$", r"$16$", r"$\geq 17$"])
            ax.tick_params(axis="y", length=0)
            ax.set_xscale("symlog", linthresh=0.01, linscale=0.85)
            if j == 0:
                ax.set_ylabel(r"Horizontal band $|k_x|$")
    axes[0, 0].set_ylim(3.5, -0.5)
    # Label the major sign and scale changes while preserving space in each panel.
    xmax = max(0.1, 10.0 ** np.ceil(np.log10(limit * 1.05)))
    axes[0, 0].set_xlim(-xmax, xmax)
    vmax = [v for v in (0.01, 0.1, 1, 10) if v <= xmax]
    signed = [-v for v in reversed(vmax)] + [0] + vmax
    axes[0, 0].set_xticks(signed, labels=[f"{v:g}".replace("-", "−") for v in signed])
    fig.text(0.56, 0.144, "Predicted minus reference band flux (training flux SD)",
             ha="center", fontsize=10)
    fig.text(0.5, 0.060,
             "Bars span three seed estimates, ticks mark individual seeds, and dots give their mean.\n"
             "Each seed weights the five Rayleigh numbers equally. The horizontal scale is linear within ±0.01.",
             ha="center", va="center", fontsize=8.35)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT / "cospectrum_bands.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = read_bias(args.input)
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9.5,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.linewidth": 0.55, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5})
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temp:
        work = Path(temp)
        for stem, draw in (("cospectrum_diagnostic", regime_figure),
                           ("cospectrum_grid_comparison", grid_figure)):
            fig = draw(data)
            fig.savefig(work / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
            fig.savefig(work / f"{stem}.png", dpi=250)
            plt.close(fig)
        for path in work.iterdir():
            path.replace(args.output / path.name)


if __name__ == "__main__":
    main()
