"""Examine signed transport-distribution errors at the 100-step coarse endpoint.

Run from the project root: .venv/bin/python source/analysis/flux_distribution_shift.py
The input is ten trajectories per Rayleigh number at Pr=1, initial-noise groups
8 and 9, on the 256 x 64 grid. Each weight uses the three matched training seeds.
All calculations use float64 with an absolute verification tolerance of 1e-12.
A centered W1 separately subtracts the two sample means before ranking.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from full_coarse_weight_response import (
    CORRECTED, HORIZON, OUTPUT, PARENT, SEEDS, UNCORRECTED, WEIGHTS,
    add_followup, plt, read_parent, require,
)

ATOL = 1e-12
RAYLEIGHS = [10**p for p in range(6, 11)]


def compute(runs):
    ranked, details, summaries = {}, [], []
    truth = {}
    for corrected in (False, True):
        for weight in WEIGHTS:
            group = []
            for seed in SEEDS:
                test = runs[corrected, seed, weight][2]
                seed_rows = []
                require({int(r) for r in test["by_rayleigh"]} == set(RAYLEIGHS),
                        "Unexpected Rayleigh numbers")
                for ra in RAYLEIGHS:
                    regime = test["by_rayleigh"][str(ra)]
                    model = regime["horizons"][HORIZON]["model"]
                    require(model["status"] == "finite", "Nonfinite prediction")
                    cases = sorted(model["per_trajectory"], key=lambda row: row["id"])
                    ids = tuple(row["id"] for row in cases)
                    require(len(set(ids)) == len(ids) == 10, "Expected ten distinct trajectories")
                    require({row["noise_group"] for row in cases} == {8, 9}, "Unexpected test groups")
                    p = np.array([row["q_prediction"] for row in cases], dtype=np.float64)
                    t = np.array([row["q_reference"] for row in cases], dtype=np.float64)
                    scale = float(regime["q_scale_training"])
                    require(np.isfinite(scale) and scale > 0 and np.isfinite(p).all()
                            and np.isfinite(t).all(), "Invalid inputs")
                    expected = truth.setdefault(ra, (ids, tuple(t), scale))
                    require((ids, tuple(t), scale) == expected, "Mismatched reference or scale")
                    gap = (np.sort(p) - np.sort(t)) / scale
                    ranked[corrected, weight, seed, ra] = gap
                    w1 = np.mean(np.abs(gap))
                    bias = np.mean(p - t) / scale
                    centered = np.mean(np.abs(gap - bias))
                    lower = abs(bias)
                    up = np.mean(np.maximum(gap, 0))
                    down = np.mean(np.maximum(-gap, 0))
                    np.testing.assert_allclose(
                        [w1, np.mean(gap), w1 - lower],
                        [model["q_w1_train_scaled"], bias, 2 * min(up, down)],
                        rtol=0, atol=ATOL,
                    )
                    row = dict(project_mean_uy=corrected, lambda_flux=weight, seed=seed,
                               rayleigh=ra, horizon=int(HORIZON), n_ranks=len(gap),
                               training_flux_sd=scale, scaled_w1=w1, signed_bias_scaled=bias,
                               absolute_bias_bound_scaled=lower, centered_w1_scaled=centered,
                               ranked_gap_min_scaled=gap.min(), ranked_gap_max_scaled=gap.max(),
                               ranks_positive=int(np.sum(gap > 0)), ranks_negative=int(np.sum(gap < 0)),
                               reference_sd_scaled=t.std() / scale, prediction_sd_scaled=p.std() / scale)
                    seed_rows.append(row)
                np.testing.assert_allclose(np.mean([r["scaled_w1"] for r in seed_rows]),
                                           test["macro_by_horizon"][HORIZON]["model"]["scaled_w1"],
                                           atol=ATOL, rtol=0)
                group.extend(seed_rows)
            details.extend(group)

            def avg(column):
                return np.mean([r[column] for r in group])

            summaries.append(dict(project_mean_uy=corrected, lambda_flux=weight,
                                  horizon=int(HORIZON), seed_regime_groups=len(group),
                                  ranks=sum(r["n_ranks"] for r in group),
                                  mean_scaled_w1=avg("scaled_w1"),
                                  mean_signed_bias_scaled=avg("signed_bias_scaled"),
                                  mean_absolute_bias_bound_scaled=avg("absolute_bias_bound_scaled"),
                                  bound_over_w1=avg("absolute_bias_bound_scaled") / avg("scaled_w1"),
                                  mean_centered_w1_scaled=avg("centered_w1_scaled"),
                                  groups_positive_bias=sum(r["signed_bias_scaled"] > 0 for r in group),
                                  groups_all_positive_ranks=sum(r["ranks_positive"] == 10 for r in group),
                                  groups_all_negative_ranks=sum(r["ranks_negative"] == 10 for r in group),
                                  ranks_positive=sum(r["ranks_positive"] for r in group),
                                  ranks_negative=sum(r["ranks_negative"] for r in group),
                                  mean_prediction_sd_scaled=avg("prediction_sd_scaled"),
                                  mean_reference_sd_scaled=avg("reference_sd_scaled")))
    return ranked, details, summaries


def draw(ranked):
    # Keep the near-zero interval linear; identical color scales allow direct comparison.
    from matplotlib.colors import SymLogNorm

    weight = 0.1
    panels = [np.array([ranked[c, weight, seed, ra] for seed in SEEDS for ra in RAYLEIGHS])
              for c in (False, True)]
    limit = max(np.abs(a).max() for a in panels)
    norm = SymLogNorm(linthresh=0.1, vmin=-limit, vmax=limit)
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.6), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.27, top=0.88, wspace=0.12)
    seed_labels = [f"{seed}      " if ra == RAYLEIGHS[0] else "" for seed in SEEDS for ra in RAYLEIGHS]
    ra_labels = [rf"$10^{{{int(np.log10(ra))}}}$" for _ in SEEDS for ra in RAYLEIGHS]
    for ax, array, title in zip(axes, panels, ["Uncorrected", "Mean flow corrected"]):
        im = ax.imshow(array, norm=norm, cmap="RdBu_r", aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1, 3, 5, 7, 9], labels=["1", "2", "4", "6", "8", "10"])
        ax.tick_params(length=0, pad=3)
        for edge in [4.5, 9.5]:
            ax.axhline(edge, color="0.15", lw=0.6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.45)
    axes[0].set_yticks(range(15), labels=[s + r for s, r in zip(seed_labels, ra_labels)])
    fig.suptitle(r"100-step convective flux at $\lambda=0.1$, $256\times64$ grid", y=0.99, fontsize=11)
    fig.text(0.077, 0.912, "Seed", ha="center", va="center")
    fig.text(0.157, 0.912, "Ra", ha="center", va="center")
    fig.text(0.58, 0.19, "Rank among ten held-out fluxes", ha="center")
    color_ax = fig.add_axes([0.25, 0.102, 0.64, 0.028])
    ticks = [v for v in [-2, -1, -0.3, -0.1, 0, 0.1, 0.3, 1, 2] if -limit <= v <= limit]
    bar = fig.colorbar(im, cax=color_ax, orientation="horizontal", ticks=ticks)
    bar.set_ticklabels([f"{v:g}" for v in ticks])
    bar.ax.tick_params(length=2, pad=2)
    bar.set_label(r"Predicted minus reference flux at equal rank (training SD units)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--uncorrected", type=Path, default=UNCORRECTED)
    parser.add_argument("--corrected", type=Path, default=CORRECTED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    runs, digest = read_parent(args.parent)
    for corrected, path in ((False, args.uncorrected), (True, args.corrected)):
        add_followup(runs, path, corrected, digest)
    ranked, details, summaries = compute(runs)
    fig = draw(ranked)
    args.output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output) as folder:
        tmp = Path(folder)
        for base, rows in (("flux_distribution_shift", details),
                           ("flux_distribution_shift_summary", summaries)):
            with (tmp / (base + ".csv")).open("w", newline="") as f:
                table = csv.DictWriter(f, fieldnames=rows[0].keys())
                table.writeheader()
                table.writerows(rows)
        fig.savefig(tmp / "flux_sorted_rank_gaps.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(tmp / "flux_sorted_rank_gaps.png", dpi=220)
        plt.close(fig)
        for path in tmp.iterdir():
            path.replace(args.output / path.name)


if __name__ == "__main__":
    main()
