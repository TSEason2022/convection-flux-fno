"""Summarize all nine matched, uncorrected coarse-grid FNO tests at 100 steps.

Flux improvements use control minus intervention. Field changes use intervention
minus control. Relative values are fractions. The original protocol's 5% rule
applies to the paired median across all three seeds. Contrasts involving λ=.1
are follow-up analyses. A failed seed is retained and precludes a finite-only
aggregate or a successful guardrail decision.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

from plot_coarse_lambda_tradeoff import HORIZON, ORIGINAL, OUTPUT, SEEDS, SUPPLEMENT, WEIGHTS
from plot_coarse_lambda_tradeoff import load_tests, make_rows


METRICS = ("scaled_w1", "field_nrmse")
# factorial_study/protocol.json and the matched-seed rule in train_suite.py
MAX_RELATIVE_FIELD_DEGRADATION = 0.05
CHANGES = ("scaled_w1_improvement", "relative_scaled_w1_improvement",
           "field_nrmse_change", "relative_field_degradation")
COMPARISONS = ((0.0, 0.01), (0.0, 0.1), (0.01, 0.1))


def summarize_weights(points):
    result = []
    for weight in WEIGHTS:
        group = [points[seed, weight] for seed in SEEDS]
        finite = sum(p["status"] == "finite" for p in group)
        row = {"lambda_flux": weight, "horizon": int(HORIZON), "seed_count": len(SEEDS),
               "finite_seeds": finite, "study": group[0]["study"]}
        for seed, p in zip(SEEDS, group, strict=True):
            row[f"status_seed_{seed}"] = p["status"]
        for metric in METRICS:
            values = [p[metric] for p in group]
            for seed, value in zip(SEEDS, values, strict=True):
                row[f"{metric}_seed_{seed}"] = value
            for name, statistic in (("mean", mean), ("sample_sd", stdev),
                                    ("min", min), ("max", max)):
                row[f"{metric}_{name}"] = statistic(values) if finite == len(SEEDS) else None
        result.append(row)
    return result


def summarize_pairs(points):
    result = []
    for control, intervention in COMPARISONS:
        base = {"control_lambda": control, "intervention_lambda": intervention,
                "horizon": int(HORIZON),
                "study": "follow_up" if intervention == 0.1 else "original_factorial",
                "field_guardrail_limit": MAX_RELATIVE_FIELD_DEGRADATION}
        pairs = []
        for seed in SEEDS:
            a, b = points[seed, control], points[seed, intervention]
            finite = a["status"] == b["status"] == "finite"
            row = {**base, "row_type": "seed", "seed": seed,
                   "control_status": a["status"], "intervention_status": b["status"],
                   "status": "finite" if finite else "nonfinite_pair",
                   **dict.fromkeys(CHANGES), "w1_improved": None,
                   "finite_pairs": None, "positive_seeds": None,
                   "field_guardrail_satisfied": None, "joint_rule_satisfied": None}
            if finite:
                improvement = a["scaled_w1"] - b["scaled_w1"]
                row.update(scaled_w1_improvement=improvement,
                           relative_scaled_w1_improvement=(
                               improvement / a["scaled_w1"] if a["scaled_w1"] > 0 else None),
                           field_nrmse_change=b["field_nrmse"] - a["field_nrmse"],
                           relative_field_degradation=(
                               b["field_nrmse"] / max(a["field_nrmse"], 1e-12) - 1),
                           w1_improved=improvement > 0)
            pairs.append(row)
        count = sum(r["status"] == "finite" for r in pairs)
        all_finite = count == len(SEEDS)
        pooled = {**base, "row_type": "paired_median", "seed": None,
                  "control_status": None, "intervention_status": None,
                  "status": "finite" if all_finite else "nonfinite_pair_retained",
                  "w1_improved": None, "finite_pairs": count, "positive_seeds": None,
                  "field_guardrail_satisfied": None, "joint_rule_satisfied": False}
        for metric in CHANGES:
            values = [r[metric] for r in pairs]
            pooled[metric] = median(values) if all_finite and None not in values else None
        if all_finite:
            positive = sum(r["w1_improved"] for r in pairs)
            field_pass = pooled["relative_field_degradation"] <= MAX_RELATIVE_FIELD_DEGRADATION
            pooled.update(positive_seeds=positive, field_guardrail_satisfied=field_pass,
                          joint_rule_satisfied=(positive >= 2
                                               and pooled["scaled_w1_improvement"] > 0
                                               and field_pass))
        result.extend(pairs)
        result.append(pooled)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--supplement", type=Path, default=SUPPLEMENT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    rows = make_rows(load_tests(args.original, args.supplement))
    points = {(r["seed"], r["lambda_flux"]): r for r in rows if r["row_type"] == "seed"}
    tables = {"coarse_lambda_seed_spread.csv": summarize_weights(points),
              "coarse_lambda_paired_contrasts.csv": summarize_pairs(points)}
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        for filename, records in tables.items():
            with (Path(temporary) / filename).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        for filename in tables:
            (Path(temporary) / filename).replace(args.output / filename)


if __name__ == "__main__":
    main()
