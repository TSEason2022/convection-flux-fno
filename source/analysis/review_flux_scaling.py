"""Re-score frozen rollouts after varying the training-only flux normalization window.

Run from the project root with .venv/bin/python source/analysis/review_flux_scaling.py.
The alternate scales are population SDs over equally weighted trajectory-frame pairs
within each grid, split and Rayleigh number. Frame 199 therefore uses 30 distinct
training trajectories. Only evaluation weights change; predictions and field scores
stay fixed. A squared physical-unit flux residual receives coefficient lambda/s**2.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from all_models_baseline_comparison import PROJECT, SEEDS, model_rows

OUT = PROJECT / "generated/reviewer_diagnostics"
GEN = PROJECT / "generated"
WINDOWS = {"frames_20_199": slice(20, 200), "frames_150_199": slice(150, 200),
           "frame_199": slice(199, 200)}
ORIGINAL = "frames_20_199"
HORIZONS = (1, 10, 50, 100)
RA = tuple(10**i for i in range(6, 11))
MANIFESTS = {
    ("256x64", "original"): GEN / "full_data_manifest.json",
    ("512x128", "original"): GEN / "native_metadata/manifest.json",
    ("256x64", "fold_01"): GEN / "robustness_extensions/fold_data/fold_01/manifest.json",
    ("256x64", "fold_23"): GEN / "robustness_extensions/fold_data/fold_23/manifest.json",
}


def save_csv(stem, rows):
    with (OUT / f"flux_scaling_{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assert_close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def read_manifest(path, grid, split):
    content = path.read_bytes()
    data = json.loads(content)
    digest = hashlib.sha256(content).hexdigest()
    key = "q_coarse" if grid == "256x64" else "q_native"
    rows, scales, raw_baselines = [], {}, {}
    for ra in RA:
        selected = [t for t in data["trajectories"] if t["rayleigh"] == ra]
        train, test = (np.array([t[key] for t in selected if t["split"] == label]) for label in ("train", "test"))
        if (train.shape, test.shape) != ((30, 200), (10, 200)):
            raise ValueError(f"Incomplete {path}, Ra={ra}")
        train_groups = sorted({r["group_id"] for r in selected if r["split"] == "train"})
        if train_groups != sorted(data["frozen_split"]["train"]):
            raise ValueError("Unexpected training groups")
        original = train[:, WINDOWS[ORIGINAL]].std()
        assert_close(original, data["normalization"]["q_by_rayleigh"][str(ra)]["scale"])
        for name, span in WINDOWS.items():
            sample = train[:, span]
            sd = sample.std()
            variance_of_frame_means = sample.mean(axis=0).var()
            assert_close(sd**2, variance_of_frame_means + sample.var(axis=0).mean())
            row = dict(grid=grid, split=split, rayleigh=ra, window=name,
                       first_frame=span.start, last_frame=span.stop - 1,
                       training_trajectories=len(train), trajectory_frame_pairs=sample.size,
                       train_groups=" ".join(map(str, train_groups)), flux_sd=sd,
                       sd_ratio_to_original=sd / original,
                       w1_weight_ratio_to_original=original / sd,
                       squared_loss_coefficient_ratio_to_original=(original / sd)**2,
                       fraction_of_variance_between_ensemble_frame_means=variance_of_frame_means / sd**2)
            scales[ra, name] = sd
            rows.append(row)
        for h in HORIZONS:
            target = np.sort(test[:, 99+h])
            persist = np.abs(target - np.sort(test[:, 99])).mean()
            empirical = np.abs(np.repeat(target, 3) - np.sort(train[:, 99+h])).mean()
            raw_baselines[ra, h] = (persist, empirical)
    return rows, scales, raw_baselines, digest


def make_scores(run, manifest):
    _, scales, baselines, digest = manifest
    test = json.loads((PROJECT / run["source"]).read_text())
    if test["manifest_sha256"] != digest:
        raise ValueError(f"Model and manifest differ: {run['source']}")
    rows = []
    for h in HORIZONS:
        raw = []
        for ra in RA:
            regime = test["by_rayleigh"][str(ra)]
            assert_close(regime["q_scale_training"], scales[ra, ORIGINAL])
            section = regime["horizons"][str(h)]
            t = section["model"]["per_trajectory"]
            reference, forecast = (np.sort([r[k] for r in t]) for k in ("q_reference", "q_prediction"))
            w = np.abs(reference - forecast).mean()
            assert_close(w, section["model"]["q_w1"])
            persist, empirical = baselines[ra, h]
            assert_close(persist, section["persistence"]["q_w1"])
            raw.append([w, persist, empirical])
        for name in WINDOWS:
            divisor = np.array([scales[ra, name] for ra in RA])
            model, persist, empirical = (np.array(raw) / divisor[:, None]).mean(axis=0)
            e = test["macro_by_horizon"][str(h)]["model"]["field_nrmse"]
            if name == ORIGINAL:
                assert_close(model, test["macro_by_horizon"][str(h)]["model"]["scaled_w1"])
                if h == 100:
                    assert_close(empirical, run["training_distribution_scaled_flux_w1"])
            rows.append(dict(grid=run["grid"], split=run["split"], seed=run["seed"],
                             corrected=run["mean_flow_correction"], weight=run["lambda_flux"],
                             horizon=h, window=name, model_w1=model, persistence_w1=persist,
                             training_empirical_w1=empirical, field_nrmse=e))
    return rows


def compare(scores):
    index = {}
    for row in scores:
        k = (row["grid"], row["split"], row["corrected"], row["weight"], row["horizon"], row["window"])
        index.setdefault(k, {})[row["seed"]] = row
    comparisons = []
    for key, intervention in index.items():
        grid, split, corrected, weight, h, window = key
        if weight == 0:
            continue
        control = index[grid, split, corrected, 0, h, window]
        if set(intervention) != set(control) or set(control) != set(SEEDS):
            raise ValueError(f"Unmatched seeds {key}")
        base = np.array([control[s]["model_w1"] for s in SEEDS])
        new = np.array([intervention[s]["model_w1"] for s in SEEDS])
        de = [intervention[s]["field_nrmse"] / control[s]["field_nrmse"] - 1 for s in SEEDS]
        delta = new - base
        wins = int(np.sum(delta < 0))
        comparisons.append(dict(grid=grid, split=split, corrected=corrected, weight=weight,
                                horizon=h, window=window, mean_w1_at_zero=base.mean(),
                                mean_w1_at_weight=new.mean(), mean_delta_w1=delta.mean(),
                                median_delta_w1=np.median(delta), n_lower_w1=wins,
                                **{f"delta_w1_{s}": v for s, v in zip(SEEDS, delta)},
                                median_relative_field_change=np.median(de),
                                passes_joint_rule=bool(wins >= 2 and np.median(delta) < 0 and np.median(de) <= .05)))
    return comparisons


def make_figure(rows):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.0), layout="constrained")
    for grid, marker in [("256x64", "o"), ("512x128", "s")]:
        for window, color in [(ORIGINAL, "#38516f"), ("frames_150_199", "#b04d28")]:
            part = [r for r in rows if (r["split"], r["grid"], r["window"]) == ("original", grid, window)]
            sd = np.array([r["flux_sd"] for r in part])
            style = dict(color=color, marker=marker, markersize=4,
                         linestyle="-" if grid == "256x64" else ":", fillstyle="none",
                         label=f"{'20–199' if window == ORIGINAL else '150–199'} · {grid.replace('x','×')}")
            axes[0].plot(RA, sd, **style)
            axes[1].plot(RA, (sd[0] / sd)**2, **style)
    for ax in axes:
        ax.set(xscale="log", yscale="log", xlabel="Rayleigh number", xticks=RA)
        ax.minorticks_off()
        ax.grid(which="major", linewidth=.45, alpha=.34)
    axes[0].set_ylabel("Training flux standard deviation")
    axes[1].set_ylabel(r"Squared-loss weight relative to $Ra=10^6$")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.savefig(OUT / "flux_scaling_windows.pdf")
    fig.savefig(OUT / "flux_scaling_windows.png", dpi=190)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifests = {key: read_manifest(path, *key) for key, path in MANIFESTS.items()}
    scales = [r for manifest in manifests.values() for r in manifest[0]]
    runs = list(model_rows(PROJECT))
    if len(runs) != 42:
        raise ValueError("Expected all 42 frozen runs")
    scores = [row for run in runs for row in make_scores(run, manifests[run["grid"], run["split"]])]
    comparisons = compare(scores)
    save_csv("windows", scales)
    save_csv("model_scores", scores)
    save_csv("paired_contrasts", comparisons)
    make_figure(scales)
    receipt = dict(status="verified", evidence="computed", command=".venv/bin/python source/analysis/review_flux_scaling.py",
                   seeds=SEEDS, grids=["256x64", "512x128"], splits=["original", "fold_01", "fold_23"],
                   manifests={str(p.relative_to(PROJECT)): v[3] for p, v in zip(MANIFESTS.values(), manifests.values())},
                   model_count=len(runs), n_test_trajectories_per_run=50, n_ra=5, horizons=HORIZONS,
                   solver="float64 population standard deviation, sorted empirical 1D W1",
                   tolerance={"rtol":1e-12, "atol":1e-12},
                   check="Original SD in each manifest and test, each raw regime model/persistence W1, original macro model W1 at all horizons, original empirical macro W1 at 100, population variance decomposition.",
                   scope="Fixed predictions. Multipliers give loss coefficients for the same physical residual and lambda, not measured optimizer gradients. Alternate windows use training trajectories only.",
                   outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("flux_scaling_*")) if p.suffix in (".csv", ".pdf", ".png")})
    (OUT / "flux_scaling_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{len(scales)} scale entries, {len(scores)} model scores, {len(comparisons)} paired comparisons")


if __name__ == "__main__":
    main()
