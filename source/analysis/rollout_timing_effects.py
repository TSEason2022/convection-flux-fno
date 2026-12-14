"""Summarize checkpoint-matched mean-flow correction schedules and repeated origins.

Run from the project root after the inference probes finish:
  .venv/bin/python source/analysis/rollout_timing_effects.py

Timing uses B's three frozen uncorrected coarse-grid checkpoints, lambda=.01.
For each seed an identical checkpoint receives four true context frames ending
at frame 99. Correct the specified output steps before scoring and feedback.
The origin table uses the original trained arms without any inference override.
Origins share test trajectories and are repeated measurements.
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (20261116, 20261117, 20261118)
ORIGINS = (49, 74, 99)
STEPS = (1, 10, 25, 50, 75, 100)
TIMING = {
    "as_trained": ("Never", []),
    "only_final": ("Endpoint only", [100, 100]),
    "early": ("First half", [1, 50]),
    "late": ("Second half", [51, 100]),
    "each_step": ("Every step", [1, 100]),
}
CONTRASTS = (("field", "flux"), ("projected_field", "projected_flux"),
             ("field", "projected_field"), ("flux", "projected_flux"))
METRICS = ("scaled_w1", "field_nrmse")


def load_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify_endpoints(source, scores):
    """Reconstruct the plotted 100-step scores from unrounded trajectory data."""
    regimes = defaultdict(list)
    refs = {}
    with (source / "by_trajectory.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["predictor"] != "model" or r["horizon"] != "100":
                continue
            origin, seed = int(r["origin"]), int(r["seed"])
            key = r["arm"], seed, origin, r["policy"], 100
            signature = int(r["rayleigh"]), float(r["q_ref"]), float(r["q_training_sd"])
            ref_key = origin, r["trajectory"]
            if refs.setdefault(ref_key, signature) != signature:
                raise ValueError(f"Changed reference or training flux scale: {ref_key}")
            regimes[key, signature[0]].append((r["trajectory"], float(r["q_pred"]), signature[1],
                                                float(r["field_nrmse"]), signature[2]))
    for key, expected in scores.items():
        if key[-1] != 100:
            continue
        values = []
        for ra in (10**i for i in range(6, 11)):
            cases = regimes[key, ra]
            if len(cases) != 10 or len({c[0] for c in cases}) != 10 or len({c[4] for c in cases}) != 1:
                raise ValueError(f"Invalid regime in trajectory check: {key}, Ra={ra}")
            p, t = np.sort([c[1] for c in cases]), np.sort([c[2] for c in cases])
            values.append((np.abs(p - t).mean() / cases[0][4], mean(c[3] for c in cases)))
        np.testing.assert_allclose(np.mean(values, axis=0), [expected[k] for k in METRICS], rtol=0, atol=1e-12)


def load_scores(source):
    design_path = ROOT / "research_extensions/rollout_probes_design.json"
    design = json.loads(design_path.read_text())
    windows = {key: window for key, (_, window) in TIMING.items()}
    if (design["intervention_windows_inclusive"] != windows or design["timing_arm"] != "flux"
            or design["timing_origin"] != 99 or design["phase"] != "fno_coarse"):
        raise ValueError("Mismatch with the frozen correction schedules or timing cohort")
    status = json.loads((source / "status.json").read_text())
    if (status["status"] != "complete" or status["completed_shards"] != 48
            or status["failed_audit_comparisons"] != 0
            or status["identity"]["design"] != hashlib.sha256(design_path.read_bytes()).hexdigest()):
        raise ValueError("Expected all 48 inference tasks under the frozen design with verified replay checks")
    audits = load_csv(source / "verification.csv")
    if not audits or any(int(r["failed"]) or not int(r["checked"]) for r in audits):
        raise ValueError("Incomplete or failed numerical verification")

    scores = {}
    for row in load_csv(source / "per_seed.csv"):
        if row["noise_group"] != "all" or row["predictor"] != "model":
            continue
        key = (row["arm"], int(row["seed"]), int(row["origin"]), row["policy"], int(row["horizon"]))
        if key in scores or int(row["test_trajectories"]) != 50:
            raise ValueError(f"Duplicate or incomplete ensemble: {key}")
        if row["all_finite"] != "True":
            raise ValueError(f"A nonfinite rollout requires explicit reporting: {key}")
        values = {metric: float(row[metric]) for metric in METRICS}
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError(f"Invalid finite metrics in {key}")
        scores[key] = values
    if len(scores) != 48 * len(STEPS):
        raise ValueError("Unexpected number of model/seed/policy/horizon records")
    verify_endpoints(source, scores)
    return scores


def timing_rows(scores):
    rows = []
    for policy, (_, window) in TIMING.items():
        for seed in SEEDS:
            for h in STEPS:
                values = scores["flux", seed, 99, policy, h]
                control = scores["flux", seed, 99, "as_trained", h]
                # At 100 the available endpoint-only arm gives a comparison
                # with identical endpoint processing but no earlier correction.
                endpoint_control = None
                if h == 100:
                    endpoint_control = "only_final" if window and window[-1] == 100 else "as_trained"
                matched = scores["flux", seed, 99, endpoint_control, h] if endpoint_control else None
                rows.append({
                    "arm": "flux", "lambda_flux": 0.01, "seed": seed, "origin": 99, "horizon": h,
                    "target_frame": 99 + h, "policy": policy,
                    "first_corrected_step": window[0] if window else "",
                    "last_corrected_step": window[-1] if window else "", **values,
                    "delta_w1_vs_as_trained": values["scaled_w1"] - control["scaled_w1"],
                    "delta_nrmse_vs_as_trained": values["field_nrmse"] - control["field_nrmse"],
                    "same_endpoint_control_without_earlier_correction_at_100": endpoint_control or "",
                    "delta_w1_vs_same_endpoint_at_100": values["scaled_w1"] - matched["scaled_w1"] if matched else "",
                    "delta_nrmse_vs_same_endpoint_at_100": values["field_nrmse"] - matched["field_nrmse"] if matched else "",
                })
    return rows


def origin_rows(scores):
    rows = []
    for origin in ORIGINS:
        for control, treated in CONTRASTS:
            base = [scores[control, seed, origin, "as_trained", 100] for seed in SEEDS]
            new = [scores[treated, seed, origin, "as_trained", 100] for seed in SEEDS]
            dw = [b["scaled_w1"] - a["scaled_w1"] for a, b in zip(base, new)]
            df = [100 * (b["field_nrmse"] / a["field_nrmse"] - 1) for a, b in zip(base, new)]
            row = {"origin": origin, "target_frame": origin + 100, "control": control, "intervention": treated,
                   "mean_w1_control": mean(x["scaled_w1"] for x in base),
                   "mean_w1_intervention": mean(x["scaled_w1"] for x in new),
                   "median_delta_w1": median(dw), "seeds_with_lower_w1": sum(x < 0 for x in dw),
                   "median_relative_nrmse_change_pct": median(df)}
            for seed, delta in zip(SEEDS, dw):
                row[f"delta_w1_seed_{seed}"] = delta
            rows.append(row)
    return rows


def save_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_timing(rows, out):
    endpoint = {(r["policy"], r["seed"]): r for r in rows if r["horizon"] == 100}
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 8.7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True,
                             gridspec_kw={"width_ratios": (.94, 1, 1.02)})
    fig.subplots_adjust(left=.137, right=.985, bottom=.30, top=.755, wspace=.28)
    colors = ("#216675", "#a94d32", "#705487")
    markers = ("o", "^", "s")
    positions = np.arange(len(TIMING))
    schedule = axes[0]
    for y, (_, window) in zip(positions, TIMING.values()):
        schedule.hlines(y, 1, 100, color="#d2dcda", linewidth=0.8)
        if window and window[0] < 100:
            schedule.hlines(y, window[0], min(window[-1], 99), color="#305f60", linewidth=3.4)
        if window and window[-1] == 100:
            schedule.scatter(100, y, marker="s", s=28, linewidths=1.1,
                             facecolor="white", edgecolor="#305f60", zorder=4)
    schedule.set(xlim=(-4, 105), xticks=[1, 50, 100], xlabel="Forecast step")
    schedule.set_title("(a)  Correction schedule", loc="left", fontsize=9.5, pad=6)
    schedule.set_yticks(positions, [label for label, _ in TIMING.values()])
    schedule.spines[["top", "right", "left"]].set_visible(False)
    schedule.tick_params(axis="y", length=0, pad=6)
    schedule.tick_params(axis="both", labelsize=8.5)
    schedule.tick_params(axis="x", length=2.7)
    for axis, metric, title, label in zip(
            axes[1:], METRICS, ("(b)  Convective flux", "(c)  Predicted fields"),
            (r"Scaled flux $W_1$ at step 100", "Field NRMSE at step 100")):
        for seed, color, marker, shift in zip(SEEDS, colors, markers, (-.27, 0, .27)):
            points = [endpoint[policy, seed][metric] for policy in TIMING]
            axis.scatter(points, positions + shift, marker=marker, s=21, color=color,
                         edgecolor="white", linewidth=0.45, zorder=3)
        for y in positions:
            axis.axhline(y, color="#dce3e2", linewidth=0.5, zorder=0)
        axis.margins(x=0.10)
        axis.set_title(title, loc="left", fontsize=9.5, pad=6)
        axis.set_xlabel(label, labelpad=3.5)
        axis.set_ylim(len(TIMING) - 0.52, -0.52)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0, pad=6)
        axis.tick_params(axis="x", length=2.7, labelsize=8.5)
        axis.locator_params(axis="x", nbins=4)
    handles = [Line2D([], [], marker=m, linestyle="none", color=c, label=f"Seed {s}", markersize=5)
               for s, m, c in zip(SEEDS, markers, colors)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, 1.0),
               ncol=3, frameon=False, handletextpad=.2, columnspacing=1.2, fontsize=8.7)
    fig.text(.035, .035, "Bars mark corrected feedback steps. Open squares mark correction at the scored endpoint.",
             fontsize=8.5, color="#354448")
    for ext in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else None
        fig.savefig(out / f"timing_correction.{ext}", dpi=280, facecolor="white", metadata=metadata)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=ROOT / "generated/robustness_extensions/rollout_probes")
    parser.add_argument("--output", type=Path, default=ROOT / "generated/robustness_analysis")
    args = parser.parse_args()
    scores = load_scores(args.source)
    timing = timing_rows(scores)
    origins = origin_rows(scores)
    args.output.mkdir(parents=True, exist_ok=True)
    save_table(args.output / "timing_by_seed.csv", timing)
    save_table(args.output / "timing_origin_contrasts.csv", origins)
    draw_timing(timing, args.output)
    for policy in TIMING:
        endpoint = [r for r in timing if r["policy"] == policy and r["horizon"] == 100]
        print(policy, "mean W1", f"{mean(r['scaled_w1'] for r in endpoint):.6f}",
              "mean NRMSE", f"{mean(r['field_nrmse'] for r in endpoint):.6f}")


if __name__ == "__main__":
    main()
