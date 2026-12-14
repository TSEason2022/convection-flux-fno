"""Reconstruct same-grid, same-split, 100-step baseline comparisons for 42 completed models.

Run from the project root with Python 3.12:
    .venv/bin/python source/analysis/all_models_baseline_comparison.py

Four-field NRMSE is standardized by training channel SDs. Each trajectory is scored
against its own reference. For flux, sort predictions and references separately within
each Rayleigh number, average their paired absolute distances and divide by the training
flux SD of that regime. Both metrics give the five regimes equal weight. Persistence
repeats frame 99 at frame 199. The training-distribution baseline uses the 30 training
fluxes at frame 199 from the matching regime, grid and split. Only strict wins count.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


PROJECT = Path(__file__).resolve().parents[2]
ARMS = ("field", "flux", "projected_field", "projected_flux")
SEEDS = (20261116, 20261117, 20261118)
RAYLEIGH = tuple(str(10**n) for n in range(6, 11))


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def agree(x, y, source):
    require(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), f"Score mismatch in {source}: {x} vs {y}")


def test_scores(record, method, test_groups, source):
    fields, distances = [], []
    for ra in RAYLEIGH:
        regime = record["by_rayleigh"][ra]
        scores = regime["horizons"]["100"][method]
        t = scores["per_trajectory"]
        require(scores["status"] == "finite" and len(t) == len({r["id"] for r in t}) == 10,
                f"Incomplete or nonfinite {method} in {source}, Ra={ra}")
        require(sorted(int(r["noise_group"]) for r in t) == sorted(test_groups * 5),
                f"Wrong test noise groups in {source}, Ra={ra}")
        predictions = sorted(r["q_prediction"] for r in t)
        references = sorted(r["q_reference"] for r in t)
        w = mean(abs(p - q) for p, q in zip(predictions, references)) / regime["q_scale_training"]
        e = mean(r["field_nrmse"] for r in t)
        agree(w, scores["q_w1_train_scaled"], source)
        agree(e, scores["field_nrmse"], source)
        fields.append(e)
        distances.append(w)
    saved = record["macro_by_horizon"]["100"][method]
    agree(mean(fields), saved["field_nrmse"], source)
    agree(mean(distances), saved["scaled_w1"], source)
    return saved["field_nrmse"], saved["scaled_w1"]


def model_rows(root):
    generated = root / "generated"
    original = generated / "factorial_study/phases"
    ext = generated / "robustness_extensions"
    original_bases = read(generated / "factorial_analysis_20261204/training_flux_baseline/summary.json")["grids"]
    fold_bases = read(generated / "robustness_analysis/fold_baseline_audit.json")["folds"]
    studies = [
        ("original_factorial", "original", "fno_coarse", original / "fno_coarse", ARMS),
        ("original_factorial", "original", "fno_native", original / "fno_native", ARMS),
        ("added_weight", "original", "fno_coarse", generated / "coarse_flux_0p1", ("flux",)),
        ("added_weight", "original", "fno_coarse", ext / "corrected_0p1", ("projected_flux",)),
        ("rotated_split", "fold_01", "fno_coarse", ext / "fold_01", ("field", "flux")),
        ("rotated_split", "fold_23", "fno_coarse", ext / "fold_23", ("field", "flux")),
    ]
    for study, fold, grid, base, arms in studies:
        groups = fold_bases[fold]["groups"]["test"]
        if fold == "original":
            manifest_hash = original_bases[grid]["manifest_sha256"]
            baseline = original_bases[grid]["baselines_scaled_w1_by_horizon"]["100"]
        else:
            manifest_hash = fold_bases[fold]["manifest_sha256"]
            baseline = fold_bases[fold]["macro_scaled_w1"]["100"]
            archived = read(base / "study_summary.json")["baseline_macro_by_horizon"]["100"]
            for key in baseline:
                agree(baseline[key], archived[key]["q_w1_train_scaled"], base)
        empirical = baseline["train_time_ra_empirical_distribution"]
        for arm in arms:
            for seed in SEEDS:
                path = base / "principal" / f"{arm}_seed{seed}"
                train = read(path / "training_summary.json")
                source = path / "test_metrics.json"
                test = read(source)
                spec = train["spec"]
                require((spec["phase_id"], spec["variant"], spec["seed"]) == (grid, arm, seed)
                        and train["status"] == "complete" and train["steps_completed"] == spec["steps"]
                        and train["best_checkpoint_sha256"] == test["checkpoint_sha256"]
                        and test["manifest_sha256"] == manifest_hash
                        and test["split"] == "test" and test["origin"] == 99, f"Run identity mismatch: {path}")
                model_e, model_w = test_scores(test, "model", groups, source)
                persist_e, persist_w = test_scores(test, "persistence", groups, source)
                agree(persist_w, baseline["persistence"], source)
                yield dict(study=study, split=fold, grid="256x64" if grid == "fno_coarse" else "512x128",
                           test_groups=" ".join(map(str, groups)), seed=seed, variant=arm,
                           mean_flow_correction=spec["project_mean_uy"], lambda_flux=spec["lambda_flux"],
                           steps_trained=spec["steps"], horizon=100, model_field_nrmse=model_e,
                           persistence_field_nrmse=persist_e, model_scaled_flux_w1=model_w,
                           persistence_scaled_flux_w1=persist_w, training_distribution_scaled_flux_w1=empirical,
                           lower_field_error_than_persistence=model_e < persist_e,
                           lower_flux_w1_than_persistence=model_w < persist_w,
                           lower_flux_w1_than_training_distribution=model_w < empirical,
                           source=source.relative_to(root).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = args.output or root / "generated/robustness_analysis/all_models_baseline_comparison.csv"
    rows = list(model_rows(root))
    require(len({r["source"] for r in rows}) == len(rows) == 42, "Expected 42 unique test records")
    out.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", newline="", dir=out.parent, delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, out)
    print(out)


if __name__ == "__main__":
    main()
