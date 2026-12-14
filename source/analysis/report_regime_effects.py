"""Reconstruct 100-step paired regime effects for the frozen 24-run factorial study."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from final_regime_results import ARMS, COMPARISONS, GRIDS, RAYLEIGH, SEEDS


def read_scores(root, grid):
    # Axis 0 of each score vector pools the ten trajectories. Axes 1 and 2
    # condition on one test noise group and pool only its five amplitudes.
    scores = {}
    exclusions = {}
    for seed in SEEDS:
        for arm in ARMS:
            source = root / grid / "principal" / f"{arm}_seed{seed}" / "test_metrics.json"
            doc = json.loads(source.read_text())
            if doc["split"] != "test" or doc["origin"] != 99:
                raise ValueError(f"Unexpected test split or forecast origin in {source}")
            pooled = []
            for ra in RAYLEIGH:
                group = doc["by_rayleigh"][str(ra)]
                model = group["horizons"]["100"]["model"]
                if model["status"] != "finite":
                    raise ValueError(f"100-step regime contains a failed forecast in {source}")
                distances = []
                for noise in (None, 8, 9):
                    records = [r for r in model["per_trajectory"] if noise is None or r["noise_group"] == noise]
                    if len(records) != (10 if noise is None else 5):
                        raise ValueError(f"Unexpected test count in {source}, Ra={ra}, noise={noise}")
                    prediction = np.sort([r["q_prediction"] for r in records])
                    reference = np.sort([r["q_reference"] for r in records])
                    distances.append(np.mean(np.abs(prediction - reference)) / group["q_scale_training"])
                np.testing.assert_allclose(distances[0], model["q_w1_train_scaled"], rtol=0, atol=1e-12)
                scores[seed, arm, ra] = np.asarray(distances)
                pooled.append(distances[0])
                all_records = model["per_trajectory"]
                for removed in all_records:
                    remaining = [r for r in all_records if r["id"] != removed["id"]]
                    if len(remaining) != 9:
                        raise ValueError(f"Repeated test trajectory in {source}")
                    p = np.sort([r["q_prediction"] for r in remaining])
                    q = np.sort([r["q_reference"] for r in remaining])
                    without = np.mean(np.abs(p - q)) / group["q_scale_training"]
                    # Equal regime weights are preserved when one trajectory is omitted.
                    exclusions[seed, arm, removed["id"]] = (without - distances[0]) / len(RAYLEIGH)
            np.testing.assert_allclose(np.mean(pooled), doc["macro_by_horizon"]["100"]["model"]["scaled_w1"],
                                       rtol=0, atol=1e-12)
    return scores, exclusions


def influential_trajectory(exclusions, scores, intervention, control, grid):
    full = np.mean([[scores[s, intervention, ra][0] - scores[s, control, ra][0]
                     for ra in RAYLEIGH] for s in SEEDS], axis=1)
    ids = sorted({key[2] for key in exclusions})
    if len(ids) != 50:
        raise ValueError("Expected 50 unique test trajectories")
    # For each omitted trajectory remove it from both arms and all seeds, keeping
    # all five regime weights fixed. Select the largest change in the seed mean.
    changes = np.array([[exclusions[s, intervention, tid] - exclusions[s, control, tid]
                         for s in SEEDS] for tid in ids])
    with_omission = changes + full
    full_mean = np.mean(full)
    loo_means = np.mean(with_omission, axis=1)
    index = int(np.argmax(np.abs(loo_means - full_mean)))
    return {
        "grid": grid, "intervention": intervention, "control": control,
        "full_data_mean_delta": full_mean, "most_influential_omission": ids[index],
        "mean_delta_after_this_omission": loo_means[index],
        **{f"full_data_delta_seed{s}": v for s, v in zip(SEEDS, full)},
        **{f"delta_after_this_omission_seed{s}": v for s, v in zip(SEEDS, with_omission[index])},
        "min_of_50_omission_mean_deltas": min(loo_means), "max_of_50_omission_mean_deltas": max(loo_means),
        "omissions_reversing_mean_direction": np.sum(full_mean * loo_means < 0),
        "total_omissions": len(ids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phases", type=Path, default=Path("generated/factorial_study/phases"))
    parser.add_argument("--output", type=Path, default=Path("generated/report_analysis/regime_effects.csv"))
    args = parser.parse_args()
    rows = []
    influence = []
    for grid in GRIDS:
        scores, exclusions = read_scores(args.phases, grid)
        for intervention, control, _ in COMPARISONS:
            influence.append(influential_trajectory(exclusions, scores, intervention, control, grid))
            for ra in RAYLEIGH:
                deltas = np.array([scores[seed, intervention, ra] - scores[seed, control, ra] for seed in SEEDS])
                row = {"grid": grid, "intervention": intervention, "control": control, "rayleigh": ra,
                       "contribution_to_mean_macro_delta": deltas[:, 0].mean() / len(RAYLEIGH)}
                for j, label in enumerate(("pooled", "noise8", "noise9")):
                    for i, seed in enumerate(SEEDS):
                        row[f"{label}_delta_seed{seed}"] = deltas[i, j]
                    row[f"{label}_mean_delta"] = np.mean(deltas[:, j])
                    row[f"{label}_improved_seeds"] = int(np.sum(deltas[:, j] < 0))
                rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for output, values in ((args.output, rows), (args.output.with_name("trajectory_influence.csv"), influence)):
        with output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=values[0])
            writer.writeheader()
            writer.writerows(values)
    print(f"Wrote {len(rows)} regime contrasts after checking 120 pooled regime scores and 24 macro scores.")


if __name__ == "__main__":
    main()
