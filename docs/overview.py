"""Draw the repository overview with the outputs of python reproduce.py."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

DOCS = Path(__file__).resolve().parent
DATA = DOCS.parent / "generated" / "report_analysis"
SEEDS = (20261116, 20261117, 20261118)
HORIZONS = (1, 10, 50, 100)
ARMS = (
    ("field_only", "Field only", "#52657a", "s", "--"),
    ("full_flux", "Full flux", "#b7421f", "o", "-"),
    ("covariance_flux", "Covariance", "#00796d", "^", "-"),
)


def main():
    table = DATA / "flux_objective_comparison.csv"
    with table.open(newline="") as stream:
        rows = {(r["arm"], int(r["horizon"])): r for r in csv.DictReader(stream)
                if r["metric"] == "w1_scaled"}
    with np.load(DATA / "flux_example_case.npz") as example:
        fields = [example[key].astype(float) for key in ("reference", "prediction")]
        meta = json.loads(example["metadata"].item())
    flux = [f[0] * f[2] for f in fields]
    np.testing.assert_allclose([np.mean(q) for q in flux],
                               [meta["reference_q"], meta["prediction_q"]], atol=1e-12, rtol=1e-12)
    ink, gray = "#152c40", "#496077"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": ink, "xtick.color": gray, "ytick.color": gray})
    fig = plt.figure(figsize=(12, 5.45), facecolor="#f7f9fb")
    for x, title, caption in [
        (.04, "Flux distribution error", "Mean ± one SD over three training seeds"),
        (.544, "Local flux at step 100", "One held-out simulation and its full-flux forecast"),
    ]:
        fig.text(x, .899, title, fontsize=16.5, fontweight="bold")
        fig.text(x, .833, caption, fontsize=11, color=gray)
    fig.add_artist(Line2D([.507, .507], [.085, .94], transform=fig.transFigure, color="#d3dde5"))
    ax = fig.add_axes([.089, .184, .383, .506], facecolor="none")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d3dde5", linewidth=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_yticks(np.arange(0, .31, .05))
    ax.set_ylim(0, .308)
    ax.set_xticks(range(4), labels=[str(h) for h in HORIZONS])
    ax.set_xlim(-.19, 3.19)
    handles = []
    for shift, (arm, label, color, marker, line) in zip((-.069, 0, .069), ARMS):
        runs = [[float(rows[arm, h][f"seed_{s}"]) for s in SEEDS] for h in HORIZONS]
        mu, sd = list(map(mean, runs)), list(map(stdev, runs))
        np.testing.assert_allclose(mu, [float(rows[arm, h]["mean"]) for h in HORIZONS],
                                   atol=1e-12, rtol=1e-12)
        ax.errorbar(np.arange(4) + shift, mu, yerr=sd, color=color, linewidth=2.1, linestyle=line,
                    marker=marker, ms=7, mec="white", elinewidth=1.1, capsize=3.6)
        handles.append(Line2D([], [], marker=marker, color=color, linestyle=line,
                              linewidth=2, markersize=6, label=label))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.255, .753), frameon=False,
               ncol=3, handlelength=1.7, columnspacing=1.1, handletextpad=.5, fontsize=10.5)
    fig.text(.279, .055, "Forecast step", ha="center", color=gray)
    cmap = LinearSegmentedColormap.from_list("transport",
        ["#203c66", "#4e99bd", "#c7e3ee", "#fbfaf4", "#f9c987", "#da572e", "#842540"])
    for y, q, title in zip((.511, .212), flux, ("Reference", "Prediction")):
        panel = fig.add_axes([.544, y, .416, .229])
        mesh = panel.imshow(q.T, origin="lower", extent=[0, 4, 0, 1], cmap=cmap,
                            vmin=-.45, vmax=.45, interpolation="nearest", aspect="auto")
        panel.axis("off")
        fig.text(.544, y+.246, title, weight="bold")
        fig.text(.96, y+.246, f"Mean  {q.mean():.5f}", ha="right", color=gray)
    bar = fig.colorbar(mesh, cax=fig.add_axes([.608,.116,.29,.021]),
                       orientation="horizontal", ticks=[-.45, 0, .45])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=10)
    fig.savefig(DOCS / "overview.png", dpi=180, metadata={"Software": "Matplotlib"})
    (DOCS / "seed_scores.csv").write_bytes(table.read_bytes())
    plt.close(fig)


if __name__ == "__main__":
    main()
