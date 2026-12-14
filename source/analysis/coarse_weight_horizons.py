"""Recompute the coarse-grid weight sweep at every saved forecast horizon.

From the project root, run .venv/bin/python source/analysis/coarse_weight_horizons.py.
Each row is one training seed at a single Rayleigh number or the equal-regime
macro average. Dominance compares six alternatives within that same stratum.
"""
import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from full_coarse_weight_response import add_followup, read_parent, require
from plot_coarse_lambda_tradeoff import SEEDS, WEIGHTS

HORIZONS = (1, 10, 50, 100)
REGIMES = tuple(10**k for k in range(6, 11))
METRICS = ("field_nrmse", "scaled_w1")


def recompute_runs(runs):
    results = {}
    reference_sets = {}
    for (corrected, seed, weight), (_, _, test) in runs.items():
        for h in HORIZONS:
            regional = []
            for ra in REGIMES:
                group = test["by_rayleigh"][str(ra)]
                saved = group["horizons"][str(h)]["model"]
                require(saved["status"] == "finite" and saved["nonfinite_trajectories"] == 0,
                        f"Nonfinite result for seed {seed}, weight {weight}, Ra {ra}, step {h}")
                trajectories = sorted(saved["per_trajectory"], key=lambda t: t["id"])
                ids = tuple((t["id"], t["q_reference"], t["noise_group"]) for t in trajectories)
                scale = group["q_scale_training"]
                require(len(ids) == len({t[0] for t in ids}) == 10 and
                        {t[2] for t in ids} == {8, 9} and scale > 0, "Test population or scale changed")
                ref = (ids, scale)
                require(reference_sets.setdefault((ra, h), ref) == ref, "Inconsistent reference or flux scale")
                qhat = np.sort([t["q_prediction"] for t in trajectories])
                qref = np.sort([t["q_reference"] for t in trajectories])
                score = np.array([np.mean([t["field_nrmse"] for t in trajectories]),
                                  np.mean(np.abs(qhat - qref)) / scale])
                np.testing.assert_allclose(score, [saved["field_nrmse"], saved["q_w1_train_scaled"]],
                                           rtol=0, atol=1e-12)
                regional.append(score)
                results[corrected, seed, weight, h, ra] = score
            macro = np.mean(regional, axis=0)
            saved_macro = test["macro_by_horizon"][str(h)]["model"]
            np.testing.assert_allclose(macro, [saved_macro[m] for m in METRICS], rtol=0, atol=1e-12)
            results[corrected, seed, weight, h, "macro"] = macro
    return results


def dominates(left, right):
    return np.all(left <= right) and np.any(left < right)


def export_rows(scores):
    rows = []
    for h in HORIZONS:
        for ra in ("macro", *REGIMES):
            for seed in SEEDS:
                for corrected in (False, True):
                    for weight in WEIGHTS:
                        field, w1 = scores[corrected, seed, weight, h, ra]
                        field0, w10 = scores[corrected, seed, 0., h, ra]
                        correction = scores[True, seed, weight, h, ra] - scores[False, seed, weight, h, ra]
                        correction0 = scores[True, seed, 0., h, ra] - scores[False, seed, 0., h, ra]
                        alternatives = [scores[c, seed, w, h, ra] for c in (False, True) for w in WEIGHTS]
                        within_policy = [scores[corrected, seed, w, h, ra] for w in WEIGHTS]
                        rows.append({
                            "horizon": h, "rayleigh": ra, "seed": seed, "corrected": corrected,
                            "lambda_flux": weight, "field_nrmse": field, "scaled_w1": w1,
                            "relative_field_change_from_zero": field / field0 - 1,
                            "delta_w1_from_zero": w1 - w10, "correction_delta_w1": correction[1],
                            "w1_interaction_vs_zero": correction[1] - correction0[1],
                            "on_frontier_same_correction": not any(dominates(v, (field, w1)) for v in within_policy),
                            "on_frontier_all_six": not any(dominates(v, (field, w1)) for v in alternatives),
                        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-root", type=Path, default=Path("generated"))
    parser.add_argument("--output", type=Path,
                        default=Path("generated/robustness_analysis/coarse_weight_across_horizons.csv"))
    args = parser.parse_args()
    root = args.generated_root
    runs, digest = read_parent(root / "factorial_study")
    add_followup(runs, root / "coarse_flux_0p1", False, digest)
    add_followup(runs, root / "robustness_extensions/corrected_0p1", True, digest)
    rows = export_rows(recompute_runs(runs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", dir=args.output.parent, delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(f.name)
    temporary.replace(args.output)
    print(f"{len(runs)} matched checkpoints; {len(rows)} verified rows; tolerance 1e-12; {args.output}")


if __name__ == "__main__":
    main()
