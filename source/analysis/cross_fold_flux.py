"""Compare matched field-only and flux-loss FNOs under three observed group splits.

At each fixed horizon, compute equal-mass Wasserstein distances within each Ra
on ten held-out trajectories or on the five amplitudes sharing one held-out
noise group. Report raw and fold-training-scaled W1; weight all five Ra equally.
Averaging the two conditional W1 distances generally differs from pooling.
Each split uses six initial noise groups for fitting, two for validation and
two for evaluation. Rotations train different models on overlapping groups.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_coarse_lambda_tradeoff import SEEDS, _load_run


FOLDS = {
    "original": {"train": (0, 1, 2, 3, 4, 5), "val": (6, 7), "test": (8, 9)},
    "fold_01": {"train": (2, 3, 4, 5, 6, 7), "val": (8, 9), "test": (0, 1)},
    "fold_23": {"train": (4, 5, 6, 7, 8, 9), "val": (0, 1), "test": (2, 3)},
}
RAYLEIGH = tuple(10**i for i in range(6, 11))
HORIZONS = (1, 100)
METRICS = ("scaled_w1", "raw_w1", "field_nrmse")


def inspect_manifest(path, fold):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest["shape_per_trajectory"] != [200, 4, 256, 64] or manifest["prandtl"] != 1:
        raise ValueError(f"Unexpected physical dataset for {fold}")
    split = FOLDS[fold]
    for role, expected in split.items():
        assigned = [r for r in manifest["trajectories"] if r["split"] == role]
        if set(manifest["frozen_split"][role]) != set(expected) or (
                {r["group_id"] for r in assigned} != set(expected) or len(assigned) != 25 * len(expected)):
            raise ValueError(f"Incorrect group assignment in {fold}/{role}")
    norm = manifest["normalization"]
    scales = {}
    for ra in RAYLEIGH:
        values = [np.asarray(r["q_coarse"][20:200]) for r in manifest["trajectories"]
                  if r["split"] == "train" and r["rayleigh"] == ra]
        samples = np.concatenate(values)
        if samples.size != 5400:
            raise ValueError(f"Incorrect count of training flux samples in {fold}, Ra={ra}")
        scale = max(np.std(samples, ddof=0), norm["q_scale_floor"])
        np.testing.assert_allclose(scale, norm["q_by_rayleigh"][str(ra)]["scale"], rtol=1e-12, atol=1e-12)
        scales[ra] = scale
    return manifest, hashlib.sha256(raw).hexdigest(), scales


def regional_scores(test, manifest, scales, horizon, group):
    """Compute the pooled or noise-conditional errors, separately for each Ra."""
    scores = {}
    references = {r["id"]: r for r in manifest["trajectories"] if r["split"] == "test"}
    for ra in RAYLEIGH:
        regime = test["by_rayleigh"][str(ra)]
        model = regime["horizons"][str(horizon)]["model"]
        np.testing.assert_allclose(regime["q_scale_training"], scales[ra], rtol=1e-12, atol=1e-12)
        if model["status"] != "finite":
            if model["status"] != "nonfinite_rollout":
                raise ValueError(f"Unrecognized rollout status {model['status']}")
            # The evaluator writes no per-trajectory forecasts for this entire regime.
            scores[ra] = {name: None for name in METRICS}
            continue
        entries = [r for r in model["per_trajectory"] if group == "pooled" or r["noise_group"] == group]
        expected = {k for k, v in references.items()
                    if v["rayleigh"] == ra and (group == "pooled" or v["group_id"] == group)}
        if {r["id"] for r in entries} != expected or len(entries) != (10 if group == "pooled" else 5):
            raise ValueError(f"Unexpected test trajectories at Ra={ra}, noise={group}")
        predictions = np.sort([r["q_prediction"] for r in entries])
        truth = []
        for record in entries:
            source = references[record["id"]]
            if source["group_id"] != record["noise_group"] or source["amplitude"] != record["amplitude"]:
                raise ValueError(f"Test record identity changed for {record['id']}")
            reference = source["q_coarse"][test["origin"] + horizon]
            np.testing.assert_allclose(record["q_reference"], reference, rtol=1e-10, atol=1e-12)
            truth.append(record["q_reference"])
        distance = np.mean(np.abs(predictions - np.sort(truth)))
        scores[ra] = dict(raw_w1=distance, scaled_w1=distance / scales[ra],
                          field_nrmse=np.mean([r["field_nrmse"] for r in entries]))
        if group == "pooled":
            for key, recorded in (("raw_w1", "q_w1"), ("scaled_w1", "q_w1_train_scaled"),
                                  ("field_nrmse", "field_nrmse")):
                np.testing.assert_allclose(scores[ra][key], model[recorded], rtol=1e-10, atol=1e-12)
    finite = all(v["scaled_w1"] is not None for v in scores.values())
    macro = {k: np.mean([v[k] for v in scores.values()]) if finite else None for k in METRICS}
    if group == "pooled":
        reported = test["macro_by_horizon"][str(horizon)]["model"]
        if finite != (reported["status"] == "finite"):
            raise ValueError("Recalculated and recorded macro status differ")
        if finite:
            np.testing.assert_allclose([macro[k] for k in METRICS],
                                       [reported[k] for k in ("scaled_w1", "raw_w1_macro", "field_nrmse")],
                                       rtol=1e-10, atol=1e-12)
    scores["macro"] = macro
    return scores


def fold_records(fold, phase_root, manifest_path):
    manifest, digest, scales = inspect_manifest(manifest_path, fold)
    gate = json.loads((phase_root / "test_gate.json").read_text())
    if not gate["all_phase_runs_complete"] or gate["phase_run_count"] != (12 if fold == "original" else 6):
        raise ValueError(f"Missing completed test gate in {fold}")
    output = []
    for seed in SEEDS:
        runs = []
        for arm, weight in (("field", 0.), ("flux", .01)):
            training, config, test = _load_run(phase_root / "principal" / f"{arm}_seed{seed}", seed, weight)
            if "checkpoints" in gate and gate["checkpoints"][f"{arm}_seed{seed}"] != test["checkpoint_sha256"]:
                raise ValueError(f"Test checkpoint differs from frozen gate in {fold}/{arm}/{seed}")
            if not (config["normalization"] == manifest["normalization"] and test["manifest_sha256"] == digest
                    and training["steps_completed"] == 60700):
                raise ValueError(f"Training manifest, normalization or update count mismatch in {fold}/{arm}/{seed}")
            runs.append((training, config, test))
        ta, ca, a = runs[0]
        tb, cb, b = runs[1]
        for k in ("initialization_sha256", "sampler_seed", "sampler_next_sample"):
            if ta[k] != tb[k]:
                raise ValueError(f"Pairing mismatch for {k} in {fold}/{seed}")
        for k in ("model", "optimization", "checkpoint_rule", "validation", "data_stream"):
            if ca[k] != cb[k]:
                raise ValueError(f"Training configurations differ in {fold}/{seed}/{k}")
        for h in HORIZONS:
            for group in ("pooled", *FOLDS[fold]["test"]):
                sa = regional_scores(a, manifest, scales, h, group)
                sb = regional_scores(b, manifest, scales, h, group)
                for ra in sa:
                    row = dict(fold=fold, seed=seed, horizon=h, group=group, rayleigh=ra,
                               training_flux_sd=scales.get(ra))
                    for k in METRICS:
                        left, right = sa[ra][k], sb[ra][k]
                        row[f"field_only_{k}"] = left
                        row[f"flux_loss_{k}"] = right
                        row[f"delta_{k}"] = right - left if left is not None and right is not None else None
                    field = sa[ra]["field_nrmse"]
                    row["relative_field_change"] = (row["delta_field_nrmse"] / field
                                                    if row["delta_field_nrmse"] is not None and field else None)
                    output.append(row)
    return output


def decisions(records):
    summaries = []
    for fold in FOLDS:
        for h in HORIZONS:
            rows = [r for r in records if (r["fold"], r["horizon"], r["rayleigh"], r["group"]) ==
                    (fold, h, "macro", "pooled")]
            if [r["seed"] for r in rows] != list(SEEDS):
                raise ValueError(f"Missing seed pair in {fold} at horizon {h}")
            finite = all(r["delta_scaled_w1"] is not None and r["relative_field_change"] is not None for r in rows)
            delta = np.median([r["delta_scaled_w1"] for r in rows]) if finite else None
            degraded = np.median([r["relative_field_change"] for r in rows]) if finite else None
            improved = sum(r["delta_scaled_w1"] < 0 for r in rows) if finite else None
            summaries.append({
                "fold": fold, **{role+"_groups": " ".join(map(str, groups)) for role, groups in FOLDS[fold].items()},
                "horizon": h, "pairs": len(rows), "finite_pairs": sum(r["delta_scaled_w1"] is not None for r in rows),
                "status": "finite" if finite else "unavailable_nonfinite_pair",
                "improved_seeds": improved, "median_delta_scaled_w1": delta, "median_relative_field_change": degraded,
                "guardrail_satisfied": bool(finite and improved >= 2 and delta < 0 and degraded <= .05),
                "interpretation": ("original prespecified comparison" if h == 100 and fold == "original" else
                                   "descriptive application of the original rule"),
            })
    return summaries


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def draw(records, output):
    data = {(r["fold"], r["horizon"], r["group"], r["seed"]): r for r in records if r["rayleigh"] == "macro"}
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 8.7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.95), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    fig.subplots_adjust(left=.09, right=.985, bottom=.31, top=.76, wspace=.62)
    horizons = ((1, "#216974", "o", "white", -.20), (100, "#974724", "^", "#974724", .20))
    handles = [Line2D([], [], lw=0, marker=m, ms=4.6, markerfacecolor=f, markeredgecolor=c, label=label)
               for (_, c, m, f, _), label in zip(horizons, ("1 step", "100 steps"))]
    handles.append(Line2D([], [], lw=0, marker="D", markersize=4.8, color="#353535",
                          label="Three-seed median"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,.995), ncol=3, frameon=False,
               columnspacing=1.5, handletextpad=.25, fontsize=8.7)
    pool = [(f, "pooled") for f in FOLDS]
    groups = [(f, g) for f in FOLDS for g in FOLDS[f]["test"]]
    panels = [(pool, "delta_scaled_w1", "(a)  Pooled flux", r"Change in scaled $W_1$"),
              (pool, "relative_field_change", "(b)  Pooled field error", "NRMSE change (%)"),
              (groups, "delta_scaled_w1", "(c)  Flux by noise group", r"Change in scaled $W_1$")]
    for axis, (keys, metric, title, ylab) in zip(axes, panels):
        axis.axhline(0, color="#657885", lw=.9, zorder=1)
        if metric == "relative_field_change":
            axis.axhline(5, color="#645568", lw=.9, ls="--", zorder=1)
        for x, (fold, group) in enumerate(keys):
            for h, color, marker, facecolor, jitter in horizons:
                ds = [data[fold, h, group, s][metric] for s in SEEDS]
                values = np.array(ds, dtype=float) * (100 if metric == "relative_field_change" else 1)
                xp = x + jitter + np.array([.025, .075, .125])
                axis.scatter(xp, values, marker=marker, facecolor=facecolor, edgecolor=color,
                             linewidth=.65, s=13, zorder=3)
                if np.isfinite(values).all():
                    med_x = x + jitter - .13
                    axis.plot([med_x] * 2, [min(values), max(values)], c=color, lw=.75, alpha=.6, zorder=2)
                    axis.scatter(med_x, np.median(values), marker="D", facecolor=facecolor,
                                 s=25, edgecolor=color, linewidth=1.0, zorder=4)
        axis.set_xticks(np.arange(len(keys)), [",".join(map(str, FOLDS[f]["test"])) if g == "pooled" else str(g)
                                              for f, g in keys])
        axis.set(xlim=(-.45,len(keys)-.55), ylabel=ylab,
                 xlabel="Held-out group pair" if keys == pool else "Held-out group")
        axis.set_title(title, loc="left", fontsize=9.5, pad=5)
        axis.tick_params(labelsize=8.5, length=2.5, pad=2)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e3e6e6", linewidth=.65)
        axis.spines[["top","right"]].set_visible(False)
    fig.text(.09,.1,"Negative changes favor flux loss. Dashes mark the 5% field-error threshold.", fontsize=8.5)
    fig.text(.09,.047,"Uncorrected FNO, 256 × 64. Training sets overlap across splits.", fontsize=8.5)
    if any(r["delta_scaled_w1"] is None for r in data.values()):
        fig.text(.09,.003,"Medians require three finite pairs. Gaps indicate missing scores.", fontsize=8.5)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"fold_flux_effects.{extension}", dpi=280)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original", type=Path, default=Path("generated/factorial_study/phases/fno_coarse"))
    ap.add_argument("--original-manifest", type=Path, default=Path("generated/full_data_manifest.json"))
    ap.add_argument("--extensions", type=Path, default=Path("generated/robustness_extensions"))
    ap.add_argument("--output", type=Path, default=Path("generated/robustness_analysis"))
    args = ap.parse_args()
    records = fold_records("original", args.original, args.original_manifest)
    for fold in ("fold_01", "fold_23"):
        records += fold_records(fold, args.extensions / fold, args.extensions / "fold_data" / fold / "manifest.json")
    summary = decisions(records)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "fold_paired_scores.csv", records)
    write_csv(args.output / "fold_decisions.csv", summary)
    draw(records, args.output)
    method = {
        "evidence": "Computed descriptive split-rotation sensitivity",
        "command_from_project_root": ".venv/bin/python source/analysis/cross_fold_flux.py",
        "folds": FOLDS, "training_seeds": SEEDS, "grid": [256, 64], "prandtl_number": 1,
        "weights_control_intervention": [0, 0.01], "mean_flow_correction": False, "training_updates": 60700,
        "steps_from_origin_99": HORIZONS, "rayleigh_numbers": RAYLEIGH, "arithmetic": "NumPy float64",
        "validation": "Checked each fold's manifest identity, per-regime training-only flux SD, held-out trajectory IDs, references and recorded pooled scores.",
        "tolerances": {"score_atol": 1e-12, "score_rtol": 1e-10, "scale_atol": 1e-12, "scale_rtol": 1e-12},
        "paired_change": "Flux-loss score minus field-only score for the same training seed, grid and fold.",
        "scales": "Scaled W1 uses that fold's training flux standard deviation within Ra. Field NRMSE uses its training channel scales.",
        "group_scores": "Pooled W1 uses ten test trajectories per Ra. Conditional W1 uses five amplitudes sharing one noise group. Their mean generally differs from pooled W1.",
        "averaging": "Macro scores give equal weight to the five Ra. The seed median and field threshold are applied separately within each fold.",
        "guardrail": "At least two of three seeds improve in pooled macro scaled W1, median W1 change is negative, and median relative field NRMSE increase is at most 5%.",
        "scope": "Primary horizon 100 was fixed in the original experiment. Extra folds are post hoc. The three held-out pairs are disjoint, yet the folds share training groups and the rotations reuse some groups previously seen by different models. Training seeds reflect optimizer and sampling variation, not independent physical initial states.",
    }
    (args.output / "fold_method.json").write_text(json.dumps(method, indent=2) + "\n")
    print(f"Verified {len(records)} paired effects and {len(summary)} split/horizon summaries.")


if __name__ == "__main__":
    main()
