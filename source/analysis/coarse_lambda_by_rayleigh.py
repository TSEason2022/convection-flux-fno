"""Summarize the measured 100-step loss-weight sensitivity by Rayleigh number."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from plot_coarse_lambda_tradeoff import SEEDS, SEED_COLORS, SEED_STYLES, WEIGHTS, load_tests


RAYLEIGH = tuple(10**exponent for exponent in range(6, 11))
SCORES = {"scaled_w1": r"Scaled flux $W_1$", "field_nrmse": "Field NRMSE"}


def collect_by_regime(tests):
    rows = []
    max_difference = 0.0
    group_scales = {}
    for seed in SEEDS:
        for weight in WEIGHTS:
            test = tests[seed, weight]
            if test["split"] != "test" or test["origin"] != 99:
                raise ValueError(f"Expected the test split at origin 99 for seed {seed}, λ={weight}")
            groups = test["by_rayleigh"]
            if set(map(int, groups)) != set(RAYLEIGH):
                raise ValueError(f"Unexpected test regimes for seed {seed}, λ={weight}")
            run_rows = []
            for ra in RAYLEIGH:
                group = groups[str(ra)]
                values = group["horizons"]["100"]["model"]
                if group["trajectory_count"] != 10 or group["independent_noise_groups"] != 2:
                    raise ValueError(f"Unexpected test population for Ra={ra}")
                scale = group["q_scale_training"]
                if scale != group_scales.setdefault(ra, scale) or scale <= 0:
                    raise ValueError(f"Inconsistent training scale for Ra={ra}")
                row = {
                    "rayleigh": ra, "lambda_flux": weight, "training_seed": seed,
                    "forecast_horizon": 100, "test_trajectories": group["trajectory_count"],
                    "independent_noise_groups": group["independent_noise_groups"],
                    "status": values["status"], "nonfinite_trajectories": values["nonfinite_trajectories"],
                    "scaled_w1": values.get("q_w1_train_scaled"),
                    "field_nrmse": values.get("field_nrmse"),
                    "unscaled_flux_w1": values.get("q_w1"), "training_flux_sd": scale,
                }
                if row["status"] == "finite":
                    np.testing.assert_allclose(row["unscaled_flux_w1"] / scale, row["scaled_w1"],
                                               atol=1e-12, rtol=0)
                elif row["status"] != "nonfinite_rollout" or row["nonfinite_trajectories"] < 1:
                    raise ValueError(f"Unexpected rollout status in {seed}, λ={weight}, Ra={ra}")
                run_rows.append(row)
            aggregate = test["macro_by_horizon"]["100"]["model"]
            all_finite = all(r["status"] == "finite" for r in run_rows)
            for score in SCORES:
                if all_finite:
                    reconstructed = np.mean([r[score] for r in run_rows])
                    np.testing.assert_allclose(reconstructed, aggregate[score], rtol=0, atol=1e-12)
                    max_difference = max(max_difference, abs(reconstructed - aggregate[score]))
                elif aggregate["status"] != "nonfinite_rollout" or aggregate[score] is not None:
                    raise ValueError(f"Recorded macro {score} must reflect the failed regime")
            rows.extend(run_rows)
    return rows, max_difference


def summarize(rows):
    by_id = {(r["rayleigh"], r["lambda_flux"], r["training_seed"]): r for r in rows}
    output = []
    for ra in RAYLEIGH:
        for weight in WEIGHTS:
            finite = sum(by_id[ra, weight, s]["status"] == "finite" for s in SEEDS)
            entry = {"rayleigh": ra, "lambda_flux": weight, "seed_count": len(SEEDS),
                     "finite_seeds": finite}
            for metric in SCORES:
                scores = [by_id[ra, weight, s][metric] for s in SEEDS]
                entry.update({f"{metric}_seed_{s}": val for s, val in zip(SEEDS, scores)})
                entry.update({
                    f"{metric}_mean": np.mean(scores) if finite == len(SEEDS) else None,
                    f"{metric}_sample_sd": np.std(scores, ddof=1) if finite == len(SEEDS) else None,
                    f"{metric}_min": min(scores) if finite == len(SEEDS) else None,
                    f"{metric}_max": max(scores) if finite == len(SEEDS) else None,
                })
            output.append(entry)
    return output


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(spread, path):
    rows = {(r["rayleigh"], r["lambda_flux"]): r for r in spread}
    x = np.arange(len(WEIGHTS))
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "font.size": 8.25})
    fig, axes = plt.subplots(2, len(RAYLEIGH), figsize=(6.6, 3.40),
                             sharex=True, sharey="row")
    fig.subplots_adjust(left=0.092, right=0.985, bottom=0.17, top=0.68, wspace=0.12, hspace=0.20)
    fig.suptitle("100-step flux and field errors by Rayleigh number", x=0.065,
                 y=0.98, ha="left", fontsize=12)
    fig.text(0.065, 0.867, "Uncorrected FNO on the 256 × 64 grid. Paired seeds share line styles. Lower values are better.",
             ha="left", fontsize=8.4, color="#334758")
    for j, ra in enumerate(RAYLEIGH):
        axes[0, j].set_title(rf"$\mathrm{{Ra}}=10^{{{j+6}}}$", fontsize=9.2, pad=5)
        for i, (metric, label) in enumerate(SCORES.items()):
            panel = axes[i, j]
            for seed, color, style in zip(SEEDS, SEED_COLORS, SEED_STYLES):
                series = [rows[ra, w][f"{metric}_seed_{seed}"] for w in WEIGHTS]
                panel.plot(x, series, marker="o", ls=style, lw=0.95, ms=2.5, color=color)
            mean = [rows[ra, w][f"{metric}_mean"] for w in WEIGHTS]
            panel.plot(x, mean, marker="D", ms=3.5, lw=1.5, color="#182832", zorder=4)
            panel.set_xticks(x, [f"{w:g}" for w in WEIGHTS])
            panel.set_xlim(-0.17, len(WEIGHTS) - 0.83)
            panel.grid(axis="y", color="#d7dedd", linewidth=0.6)
            panel.set_axisbelow(True)
            panel.spines[["top", "right"]].set_visible(False)
            panel.spines["bottom"].set_color("#a8b2b6")
            panel.spines["left"].set_color("#a8b2b6")
            panel.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if j == 0:
                panel.set_ylabel(label, fontsize=8.8)
    for panel in axes[:, 0]:
        panel.set_ylim(bottom=0)
    fig.supxlabel(r"Flux-loss weight $\lambda$", y=0.047, fontsize=9)
    handles = [Line2D([], [], color=color, ls=style, lw=1.2, marker="o", ms=2.5, label=str(seed))
               for seed, color, style in zip(SEEDS, SEED_COLORS, SEED_STYLES)]
    handles.append(Line2D([], [], color="#182832", lw=2, marker="D", ms=4, label="Mean"))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.803),
               frameon=False, ncol=4, handlelength=1.8, columnspacing=1.6, fontsize=8)
    if any(r["finite_seeds"] < len(SEEDS) for r in spread):
        fig.text(0.065, 0.008, "Missing points mark nonfinite rollouts. A three-seed mean requires all seeds.",
                 fontsize=8, color="#334758")
    for ext in ("pdf", "png"):
        fig.savefig(path / f"by_rayleigh.{ext}", dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("generated/factorial_study/phases/fno_coarse"))
    parser.add_argument("--supplement", type=Path, default=Path("generated/coarse_flux_0p1"))
    parser.add_argument("--output", type=Path, default=Path("generated/coarse_lambda_tradeoff"))
    args = parser.parse_args()
    tests = load_tests(args.original, args.supplement)
    rows, difference = collect_by_regime(tests)
    spread = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "by_rayleigh.csv", rows)
    write_csv(args.output / "by_rayleigh_seed_spread.csv", spread)
    draw(spread, args.output)
    print(f"Verified {len(rows)} per-seed, per-regime rows and 18 macro scores. "
          f"Maximum macro absolute difference {difference:.3g}.")


if __name__ == "__main__":
    main()
