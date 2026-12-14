"""Compare adding the flux objective across the four recorded forecast steps.

Run from the project root: .venv/bin/python source/analysis/final_horizon_analysis.py
Inputs are the unaltered 24 factorial test_metrics.json files. The output CSV
contains the three matched-seed differences as well as their median. A negative
difference favors adding the flux term. Each test starts at frame 99.
"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "generated/factorial_study/phases"
OUTPUT = ROOT / "generated/report_analysis"
PHASES = {"fno_coarse": "Coarse (256 × 64)", "fno_native": "Native (512 × 128)"}
ARMS = ("field", "flux", "projected_field", "projected_flux")
SEEDS = (20261116, 20261117, 20261118)
HORIZONS = (1, 10, 50, 100)
METRICS = ("field_nrmse", "scaled_w1", "scaled_paired_mae", "scaled_paired_mse")
CONTRASTS = {"B−A": ("field", "flux"), "D−C": ("projected_field", "projected_flux")}


def read_metrics(phase, variant, seed, reference_by_regime):
    path = INPUT / phase / "principal" / f"{variant}_seed{seed}" / "test_metrics.json"
    data = json.loads(path.read_text())
    if data["split"] != "test" or data["origin"] != 99 or tuple(data["horizons"]) != HORIZONS:
        raise ValueError(f"Unexpected test set or horizon in {path}")
    if sorted(map(int, data["by_rayleigh"])) != [10**n for n in range(6, 11)]:
        raise ValueError(f"Unexpected regimes in {path}")

    output = {}
    for h in HORIZONS:
        by_regime = []
        for ra, group in data["by_rayleigh"].items():
            scores = group["horizons"][str(h)]["model"]
            trajectories = sorted(scores["per_trajectory"], key=lambda row: row["id"])
            ids = tuple(row["id"] for row in trajectories)
            if scores["status"] != "finite" or len(set(ids)) != 10:
                raise ValueError(f"Expected ten finite trajectories per regime in {path}")
            prediction = np.array([row["q_prediction"] for row in trajectories])
            reference = np.array([row["q_reference"] for row in trajectories])
            scale = group["q_scale_training"]
            signature = (data["manifest_sha256"], ids, tuple(reference), scale)
            if reference_by_regime.setdefault((phase, ra, h), signature) != signature:
                raise ValueError(f"Unmatched references in {path}")
            delta = (prediction - reference) / scale
            field = np.mean([row["field_nrmse"] for row in trajectories])
            w1 = np.mean(np.abs(np.sort(prediction) - np.sort(reference))) / scale
            mae = np.mean(np.abs(delta))
            mse = np.mean(delta**2)
            np.testing.assert_allclose(
                (field, w1, mae),
                (scores["field_nrmse"], scores["q_w1_train_scaled"], scores["q_mae"] / scale),
                rtol=1e-12, atol=1e-12,
            )
            by_regime.append((field, w1, mae, mse))
        values = dict(zip(METRICS, np.mean(by_regime, axis=0)))
        recorded = data["macro_by_horizon"][str(h)]["model"]
        np.testing.assert_allclose(
            [values[m] for m in METRICS[:2]], [recorded[m] for m in METRICS[:2]],
            rtol=1e-12, atol=1e-12,
        )
        output[h] = values
    return output


def comparisons():
    reference_by_regime = {}
    rows = []
    for phase in PHASES:
        runs = {
            (variant, seed): read_metrics(phase, variant, seed, reference_by_regime)
            for variant in ARMS for seed in SEEDS
        }
        for h in HORIZONS:
            for contrast, (a, b) in CONTRASTS.items():
                for metric in METRICS:
                    control = np.array([runs[a, s][h][metric] for s in SEEDS])
                    added = np.array([runs[b, s][h][metric] for s in SEEDS])
                    deltas = added - control
                    rows.append({
                        "grid": phase, "horizon": h, "contrast": contrast, "metric": metric,
                        "control_mean": control.mean(), "flux_loss_mean": added.mean(),
                        **{f"delta_seed_{s}": value for s, value in zip(SEEDS, deltas)},
                        "median_paired_delta": np.median(deltas),
                        "seeds_with_lower_error": int(np.sum(deltas < 0)),
                    })
    return rows


def plot(rows):
    labels = {"field_nrmse": "Field NRMSE", "scaled_paired_mae": "Paired flux MAE",
              "scaled_w1": r"Flux distribution $W_1$"}
    colors = {"B−A": "#A74825", "D−C": "#146176"}
    styles = {"B−A": ("o", "-"), "D−C": ("^", "--")}
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 2.98), sharex=True, sharey="col")
    x = np.arange(len(HORIZONS))
    for (phase, phase_label), panel in zip(PHASES.items(), axes):
        for (metric, title), ax in zip(labels.items(), panel):
            ax.axhline(0, color="0.40", lw=0.7)
            for contrast, offset in zip(CONTRASTS, (-0.08, 0.08)):
                selected = [r for r in rows if (r["grid"], r["metric"], r["contrast"])
                            == (phase, metric, contrast)]
                marker, line = styles[contrast]
                for seed, jitter in zip(SEEDS, (-0.042, 0, 0.042), strict=True):
                    ax.scatter(x + offset + jitter, [r[f"delta_seed_{seed}"] for r in selected],
                               s=9, marker=marker, facecolors="white", edgecolors=colors[contrast],
                               linewidth=0.6)
                ax.plot(x + offset, [r["median_paired_delta"] for r in selected], marker=marker,
                        ls=line, ms=3.6, lw=1.2, color=colors[contrast])
            if phase == "fno_coarse":
                ax.set_title(title, fontsize=10)
            else:
                ax.set_xlabel("Forecast step", fontsize=9)
            if metric == "field_nrmse":
                ax.set_ylabel(f"{phase_label}\nChange in error", fontsize=8.5)
            ax.set_xticks(x, HORIZONS)
            ax.tick_params(labelsize=8.5, length=2)
            ax.set_xlim(-0.28, 3.28)
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", color="#dee1e3", linewidth=0.5)
            ax.set_axisbelow(True)
    legend = [Line2D([], [], color=colors[k], marker=styles[k][0], ls=styles[k][1], ms=4, lw=1.3, label=v) for k, v
              in zip(CONTRASTS, ("B−A (uncorrected)", "D−C (mean-flow corrected)"))]
    fig.legend(handles=legend, loc="lower center", ncols=2, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.92, bottom=0.21, wspace=0.36, hspace=0.18)
    fig.savefig(OUTPUT / "horizon_flux_effects.pdf")
    fig.savefig(OUTPUT / "horizon_flux_effects.png", dpi=300)
    plt.close(fig)


def main():
    rows = comparisons()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / "horizon_flux_effects.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)
    print(f"Validated 24 runs × 4 horizons × 5 regimes. Wrote {len(rows)} contrasts to {OUTPUT}.")


if __name__ == "__main__":
    main()
