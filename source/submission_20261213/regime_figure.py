"""Plot the paired step-100 flux effects at the report's print width."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


DATA = Path(__file__).resolve().parents[2] / "generated"
SOURCE = DATA / "factorial_analysis_20261204/regimes/contrasts_by_rayleigh.csv"
OUTPUT = DATA / "submission_20261213"
PAIRS = [
    ("flux", "field"),
    ("projected_flux", "projected_field"),
    ("projected_field", "field"),
    ("projected_flux", "flux"),
]


def main():
    with SOURCE.open() as handle:
        rows = {(r["phase"], r["intervention"], r["control"], int(r["rayleigh"])): r
                for r in csv.DictReader(handle)}
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.13), sharey=True)
    fig.subplots_adjust(left=.083, right=.998, top=.85, bottom=.19, wspace=.045)
    cmap = LinearSegmentedColormap.from_list("change", ["#075b62", "#faf9f3", "#a53817"])
    grids = [("fno_coarse", r"Coarse  $256\times64$"), ("fno_native", r"Native  $512\times128$")]
    for ax, (phase, name) in zip(axes, grids):
        cells = [[rows[phase, new, old, 10**k] for k in range(6, 11)] for new, old in PAIRS]
        values = np.array([[float(cell["mean_delta_w1"]) for cell in line] for line in cells])
        ax.imshow(values, aspect="auto", cmap=cmap, vmin=-.25, vmax=.25)
        ax.set_xticks(range(5), [rf"$10^{{{k}}}$" for k in range(6, 11)])
        ax.set_yticks(range(4), ["B−A", "D−C", "C−A", "D−B"])
        ax.set_xticks(np.arange(.5, 4), minor=True)
        ax.set_yticks(np.arange(.5, 3), minor=True)
        ax.tick_params(which="both", length=0, pad=3)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.set_title(name, fontsize=10, pad=5)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for (i, j), score in np.ndenumerate(values):
            wins = int(cells[i][j]["improved_seeds"])
            color = "white" if abs(score) > .15 else "#132730"
            label = f"{score:+.3f}".replace("-", "−")
            ax.text(j, i-.16, label, ha="center", va="center", color=color, fontsize=8.4)
            ax.text(j, i+.19, f"{wins}/3", ha="center", va="center", color=color, fontsize=7.6)
    fig.text(.54, .014, "Rayleigh number", ha="center", fontsize=9)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(OUTPUT / f"regime_effects.{extension}", dpi=270)
    plt.close(fig)


if __name__ == "__main__":
    main()
