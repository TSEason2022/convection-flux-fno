"""Plot the measured three-weight comparison for the uncorrected coarse-grid FNO.

All points use the same three training seeds and the held-out 100-step endpoint.
Supply both completed run directories before running from the project root.
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SEEDS = (20261116, 20261117, 20261118)
WEIGHTS = (0.0, 0.01, 0.1)
ORIGINAL = Path("generated/factorial_study/phases/fno_coarse")
SUPPLEMENT = Path("generated/coarse_flux_0p1")
OUTPUT = Path("generated/coarse_lambda_tradeoff")
HORIZON = "100"
INK = "#26343D"
SEED_COLORS = ("#196477", "#AE4C28", "#5C518A")
SEED_STYLES = ("-", "--", ":")
WEIGHT_MARKERS = ("o", "^", "s")


def _read(path):
    return json.loads(path.read_text())


def _load_run(path, seed, weight):
    training = _read(path / "training_summary.json")
    config = _read(path / "frozen_config.json")
    test = _read(path / "test_metrics.json")
    spec = training["spec"]
    expected = dict(phase_id="fno_coarse", seed=seed, project_mean_uy=False,
                    lambda_flux=weight, architecture="fno")
    for key, value in expected.items():
        if spec[key] != value or config["spec"][key] != value:
            raise ValueError(f"{path}: unexpected {key}; expected {value}")
    if weight > 0 and config["optimization"]["lambda_flux"] != weight:
        raise ValueError(f"{path}: intervention weight differs between the run and optimizer settings")
    complete = (training["status"] == "complete" and training["steps_completed"] > 0
                and training["steps_completed"] == training["steps_planned"]
                == training["last_validation_step"] == spec["steps"])
    if not complete or training["best_step"] != test["selected_step"] or (
            test["checkpoint_sha256"] != training["best_checkpoint_sha256"]):
        raise ValueError(f"{path}: incomplete training or test checkpoint mismatch")
    if test["split"] != "test" or test["origin"] != 99 or HORIZON not in test["macro_by_horizon"]:
        raise ValueError(f"{path}: unexpected evaluation split, origin or horizon")
    return training, config, test


def _compare_keys(current, reference, keys, run_path):
    for key in keys:
        if current[key] != reference[key]:
            raise ValueError(f"{run_path}: unmatched {key} across loss weights")


def _matched_optimization(settings):
    # Frozen parent arms share a phase-level default of .01, including the field-only arm.
    # The follow-up records .1 and its rationale; all other optimizer keys must agree.
    return {key: value for key, value in settings.items()
            if key not in ("lambda_flux", "lambda_policy")}


def load_tests(original=ORIGINAL, supplement=SUPPLEMENT):
    """Return the nine original test documents, keyed by (training seed, loss weight).

    Compare full training settings and test definitions within seed, excluding the
    intended loss-weight change and run-specific scheduling metadata.
    """
    tests = {}
    for seed in SEEDS:
        ref_train, ref_config, ref_test = _load_run(
            original / "principal" / f"field_seed{seed}", seed, 0.0)
        tests[seed, 0.0] = ref_test
        for weight, root in ((0.01, original), (0.1, supplement)):
            path = root / "principal" / f"flux_seed{seed}"
            train, config, test = _load_run(path, seed, weight)
            _compare_keys(train, ref_train, ("steps_completed", "initialization_sha256",
                          "sampler_seed", "sampler_next_sample"), path)
            _compare_keys(config, ref_config, ("model", "validation", "data_stream",
                          "normalization", "checkpoint_rule"), path)
            if _matched_optimization(config["optimization"]) != _matched_optimization(ref_config["optimization"]):
                raise ValueError(f"{path}: optimizer settings differ beyond the loss weight and its rationale")
            _compare_keys(config["spec"], ref_config["spec"], ("unroll_steps",), path)
            _compare_keys(test, ref_test, ("split", "manifest_sha256", "reference_manifest_sha256",
                          "origin", "horizons", "field_nrmse_definition", "w1_definition",
                          "flux_definition"), path)
            reference = ref_test["macro_by_horizon"][HORIZON]["persistence"]
            persistence = test["macro_by_horizon"][HORIZON]["persistence"]
            for key in ("scaled_w1", "field_nrmse"):
                np.testing.assert_allclose(persistence[key], reference[key], atol=1e-12,
                                           rtol=1e-10, err_msg=f"{path}: persistence {key}")
            tests[seed, weight] = test
    return tests


def make_rows(tests):
    rows = []
    for weight in WEIGHTS:
        group = []
        for seed in SEEDS:
            endpoint = tests[seed, weight]["macro_by_horizon"][HORIZON]["model"]
            finite = endpoint["status"] == "finite"
            values = [endpoint.get(k) for k in ("field_nrmse", "scaled_w1")]
            if finite and not all(v is not None and np.isfinite(v) for v in values):
                raise ValueError(f"Finite status disagrees with metrics for seed {seed}, weight {weight}")
            group.append(dict(row_type="seed", seed=seed, lambda_flux=weight, horizon=int(HORIZON),
                              study="follow_up" if weight == 0.1 else "original_factorial",
                              status=endpoint["status"], field_nrmse=values[0], scaled_w1=values[1]))
        rows.extend(group)
        finite_group = all(r["status"] == "finite" for r in group)
        rows.append(dict(row_type="mean", seed="", lambda_flux=weight, horizon=int(HORIZON),
                         study=group[0]["study"],
                         status="finite" if finite_group else "nonfinite_seed_retained",
                         **{k: float(np.mean([r[k] for r in group])) if finite_group else None
                            for k in ("field_nrmse", "scaled_w1")}))
    return rows


def plot_group(ax, points, color, style="-"):
    xs = [r["field_nrmse"] if r["status"] == "finite" else np.nan for r in points]
    ys = [r["scaled_w1"] if r["status"] == "finite" else np.nan for r in points]
    ax.plot(xs, ys, color=color, linestyle=style, lw=1.35, zorder=2)
    for x, y, marker in zip(xs, ys, WEIGHT_MARKERS, strict=True):
        ax.scatter(x, y, marker=marker, s=36, facecolor="white" if marker == "o" else color,
                   edgecolor=color if marker == "o" else "white", lw=0.95, zorder=3)


def make_figure(rows):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 9.25, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.70, bottom=0.235, wspace=0.10)
    fig.suptitle("Field and transport errors across flux-loss weights", x=0.036, y=0.984,
                 ha="left", fontsize=12, color=INK)
    fig.text(0.036, 0.887, "Uncorrected FNO on the 256 × 64 grid  ·  100-step held-out forecasts",
             fontsize=8.6)
    handles = [Line2D([], [], linestyle="none", marker=m, ms=5.5,
                      color=INK, markerfacecolor="white" if i == 0 else INK,
                      label=rf"$\lambda={w:g}$")
               for i, (w, m) in enumerate(zip(WEIGHTS, WEIGHT_MARKERS, strict=True))]
    handles.extend(Line2D([], [], color=c, ls=style, lw=1.35, label=f"Seed {s}")
                   for s, c, style in zip(SEEDS, SEED_COLORS, SEED_STYLES, strict=True))
    fig.legend(handles=handles, ncol=6, loc="upper left", bbox_to_anchor=(0.024, 0.867),
               frameon=False, columnspacing=1, handlelength=1.6, fontsize=8.0)
    for ax, title in zip(axes, ("Paired runs", "Mean across the three seeds"), strict=True):
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=5)
        ax.tick_params(colors=INK, length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(color="#DEE3E4", lw=0.67)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9EAAB0")
        ax.set_xlabel("Field NRMSE", labelpad=8)
        ax.margins(x=0.12, y=0.15)
    axes[0].set_ylabel("Training-scaled flux $W_1$", labelpad=9)
    for seed, color, style in zip(SEEDS, SEED_COLORS, SEED_STYLES, strict=True):
        plot_group(axes[0], [r for r in rows if r["seed"] == seed], color, style)
    plot_group(axes[1], [r for r in rows if r["row_type"] == "mean"], INK)
    failed = [f"{r['seed']} / {r['lambda_flux']:g}" for r in rows
              if r["row_type"] == "seed" and r["status"] != "finite"]
    note = ("Nonfinite seed / weight: " + ", ".join(failed) + ". Affected means are undefined."
            if failed else "Lower is better.")
    note += r" The $\lambda=0.1$ runs were added after the original study."
    fig.text(0.105, 0.018, fill(note, width=105), fontsize=7.6, color=INK, ha="left", va="bottom")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--supplement", type=Path, default=SUPPLEMENT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows = make_rows(load_tests(args.original, args.supplement))
    fig = make_figure(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        stem = Path(tmp) / "coarse_lambda_tradeoff"
        with stem.with_suffix(".csv").open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
        fig.savefig(stem.with_suffix(".png"), dpi=210, facecolor="white")
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white",
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
        for result in sorted(Path(tmp).iterdir()):
            result.replace(args.output / result.name)


if __name__ == "__main__":
    main()
