"""Rebuild report tables and audit scores against the 51 per-trajectory test records."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "generated"
OUTPUT = DATA / "submission_20261213"
ROTATIONS = DATA / "covariance_flux_rotations/analysis"
SEEDS = [20261116, 20261117, 20261118]
GRIDS = {"256x64": "Coarse", "512x128": "Native"}
ARMS = {"field": "A", "flux": "B", "projected_field": "C", "projected_flux": "D"}
SPLITS = {"original": "8, 9", "fold_01": "0, 1", "fold_23": "2, 3"}
TRAIN = {"original": range(6), "fold_01": range(2, 8), "fold_23": range(4, 10)}
HORIZONS = [1, 10, 50, 100]
TOL = 1e-12


def read_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write_rows(filename, rows):
    lines = []
    for index, row in enumerate(rows):
        if index and row[0] and row[0] != rows[index-1][0]:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")
    (OUTPUT / filename).write_text("\n".join(lines) + "\n")


def spread(values):
    return f"${mean(values):.4f}\\pm{stdev(values):.4f}$"


def check(actual, target):
    np.testing.assert_allclose(actual, target, rtol=TOL, atol=TOL)


def regime_scores(records, grid_key, regime, row, h):
    groups = set(map(int, row["test_groups"].split()))
    train = np.array([item[grid_key] for item in records if item["group_id"] in TRAIN[row["split"]]])
    expected = {item["id"]: item[grid_key][99+h] for item in records if item["group_id"] in groups}
    if train.shape != (30, 200) or len(expected) != 10:
        raise ValueError("Unexpected ensemble size")
    scale = train[:, 20:].std()
    check(scale, regime["q_scale_training"])
    truth = np.sort(list(expected.values()))
    scores = []
    for method in ("model", "persistence"):
        result = regime["horizons"][str(h)][method]
        cases = result["per_trajectory"]
        if result["status"] != "finite" or len(cases) != 10 or {c["id"] for c in cases} != set(expected):
            raise ValueError("Invalid test trajectories")
        check([c["q_reference"] for c in cases], [expected[c["id"]] for c in cases])
        prediction = np.array([c["q_prediction"] for c in cases])
        check(prediction, [c["q_mean_flow_component"] + c["q_covariance_component"] for c in cases])
        scores.append(np.mean([c["field_nrmse"] for c in cases]))
        scores.append(np.abs(np.sort(prediction) - truth).mean() / scale)
    scores.append(np.abs(np.sort(train[:, 99+h]) - np.repeat(truth, 3)).mean() / scale)
    return scores


def audit_scores(inventory):
    manifest = json.loads((DATA / "full_data_manifest.json").read_text())["trajectories"]
    groups = {split: sorted({r["group_id"] for r in manifest if r["official_split"] == split})
              for split in ("train", "valid", "test")}
    if groups["train"] != list(range(10)) or groups["test"] != groups["train"]:
        raise ValueError("Unexpected overlap of initial patterns in the public release")
    counts = {"planned": np.zeros(3, dtype=int), "all": np.zeros(3, dtype=int)}
    if len(inventory) != 51 or len({row["source"] for row in inventory}) != 51:
        raise ValueError("Expected 51 distinct test records")
    for row in inventory:
        test = json.loads((DATA.parent / row["source"]).read_text())
        grid_key = "q_native" if row["grid"] == "512x128" else "q_coarse"
        if test["origin"] != 99 or test["horizons"] != HORIZONS or len(test["by_rayleigh"]) != 5:
            raise ValueError("Incorrect forecast origin, horizons or number of regimes")
        for h in HORIZONS:
            scores = []
            for ra, regime in test["by_rayleigh"].items():
                records = [item for item in manifest if item["rayleigh"] == int(ra)]
                scores.append(regime_scores(records, grid_key, regime, row, h))
            field, flux, p_field, p_flux, empirical = np.mean(scores, axis=0)
            summary = test["macro_by_horizon"][str(h)]["model"]
            check([field, flux], [summary["field_nrmse"], summary["scaled_w1"]])
            if h == 100:
                columns = ["model_field_nrmse", "model_scaled_flux_w1", "persistence_field_nrmse",
                           "persistence_scaled_flux_w1", "training_distribution_scaled_flux_w1"]
                check([field, flux, p_field, p_flux, empirical], [float(row[col]) for col in columns])
                wins = np.array([field < p_field, flux < p_flux, flux < empirical])
                counts["all"] += wins
                if row["study"] == "original_factorial":
                    counts["planned"] += wins
    check(counts["planned"], [24, 5, 3])
    check(counts["all"], [51, 11, 9])
    return {key: value.tolist() for key, value in counts.items()}, groups


def supplemental_checks(inventory):
    """Measure seed variation and the effect of restoring m to each frozen forecast."""
    raw = {}
    spreads = {}
    for row in inventory:
        if row["split"] != "original":
            continue
        record = json.loads((DATA.parent / row["source"]).read_text())["by_rayleigh"]
        seed = int(row["seed"])
        if row["study"] == "original_factorial":
            for ra, reg in record.items():
                key = (row["grid"], int(ra), row["variant"])
                spreads.setdefault(key, {})[seed] = reg["horizons"]["100"]["model"]["q_w1_train_scaled"]
        if row["grid"] != "256x64" or row["mean_flow_correction"] != "False":
            continue
        name = {"added_weight": "Full, 0.1", "fluctuating_flux": "Covariance",
                "original_factorial": ARMS[row["variant"]]}[row["study"]]
        for h in (1, 100):
            arrays = []
            for reg in record.values():
                scale = reg["q_scale_training"]
                for c in reg["horizons"][str(h)]["model"]["per_trajectory"]:
                    arrays.append(((c["q_covariance_component"] - c["q_reference"]) / scale,
                                   c["q_mean_flow_component"] / scale, c["horizontal_mean_uy_rms"],
                                   (c["q_prediction"] - c["q_reference"]) / scale))
            if len(arrays) != 50:
                raise ValueError("Expected 50 cases per seed")
            e, a, velocity, total = np.asarray(arrays, dtype=np.float64).T
            check(e + a, total)
            check(e**2 + 2*a*e + a**2, total**2)
            raw.setdefault((name, h), {})[seed] = {
                "without_m": float(np.mean(e**2)), "with_m": float(np.mean(total**2)),
                "mean_square": float(np.mean(a**2)), "cross_term": float(np.mean(2*a*e)),
                "n_lower": int(np.sum(np.abs(total) < np.abs(e))),
                "mean_velocity_rms": float(np.mean(velocity)),
            }
    rows = []
    for grid, label in GRIDS.items():
        for power in range(6, 11):
            cells = [label if power == 6 else "", f"$10^{{{power}}}$"]
            for variant in ARMS:
                by_seed = spreads[grid, 10**power, variant]
                if sorted(by_seed) != SEEDS:
                    raise ValueError("Incomplete regime results")
                values = list(by_seed.values())
                cells.append(f"${mean(values):.3f}\\pm{stdev(values):.3f}$")
            rows.append(cells)
    write_rows("by_regime.tex", rows)
    rows, audit = [], {}
    for h in (1, 100):
        for name in ("A", "B", "Full, 0.1", "Covariance"):
            runs = raw[name, h]
            if sorted(runs) != SEEDS:
                raise ValueError("Incomplete endpoint results")
            audit.setdefault(str(h), {})[name] = runs
            cells = [str(h) if name == "A" else "", name]
            for k in ("without_m", "with_m"):
                cells.append(f'{mean(run[k] for run in runs.values()):.6f}')
            cells += [str(runs[s]["n_lower"]) for s in SEEDS]
            rows.append(cells)
    write_rows("restoration.tex", rows)
    return audit


def factorial_tables(inventory):
    rows = []
    effects = []
    diagnostics = []
    secondary = read_rows(DATA / "report_analysis/secondary_diagnostics.csv")
    for grid, label in GRIDS.items():
        matrix = []
        for arm, letter in ARMS.items():
            runs = [r for r in inventory if r["study"] == "original_factorial"
                    and r["grid"] == grid and r["variant"] == arm]
            runs.sort(key=lambda r: int(r["seed"]))
            if [int(r["seed"]) for r in runs] != SEEDS:
                raise ValueError("Incomplete factorial comparison")
            matrix.append([float(r["model_scaled_flux_w1"]) for r in runs])
            rows.append([label if letter == "A" else "", letter,
                         spread([float(r["model_field_nrmse"]) for r in runs]), spread(matrix[-1])])
        rows.append(["", "Persistence", f'{float(runs[0]["persistence_field_nrmse"]):.4f}',
                     f'{float(runs[0]["persistence_scaled_flux_w1"]):.5f}'])
        rows.append(["", "Training distribution", "---",
                     f'{float(runs[0]["training_distribution_scaled_flux_w1"]):.5f}'])
        a, b, c, d = np.array(matrix)
        for seed, changes in zip(SEEDS, np.stack([b-a, d-c, c-a, d-b, (d-c)-(b-a)], axis=1)):
            effects.append([label, str(seed)] + [f"${x:+.4f}$" for x in changes])
        for arm, letter in {**ARMS, "persistence": "Persistence"}.items():
            selected = [r for r in secondary if r["grid"] == "fno_" + label.lower() and r["arm"] == arm]
            metrics = ["well_vrmse", "q_mae", "q_bias", "kinetic_energy_relative_error",
                       "horizontal_spectrum_relative_l1", "ms_per_trajectory_step"]
            numbers = []
            for key in metrics:
                values = [float(r[key]) for r in selected if r[key]]
                if key in ("q_mae", "q_bias"):
                    values = [1000 * v for v in values]
                numbers.append(f"{mean(values):.3f}" if values else "---")
            diagnostics.append([label if letter == "A" else "", letter] + numbers)
    write_rows("factorial.tex", rows)
    write_rows("contrasts.tex", effects)
    write_rows("diagnostics.tex", diagnostics)


def followup_tables():
    summary = read_rows(ROTATIONS / "arm_summary.csv")
    contrasts = read_rows(ROTATIONS / "paired_summary.csv")
    split_rows = []
    regime_rows = []
    for split, label in SPLITS.items():
        for h in ("1", "100"):
            entries = {r["arm"]: r for r in summary if r["fold"] == split and r["horizon"] == h
                       and r["rayleigh"] == "macro"}
            cells = [label if h == "1" else "", h]
            for arm in ("field_only", "full_flux", "covariance_flux"):
                item = entries[arm]
                cells.append(f'${float(item["mean_w1_scaled"]):.4f}\\pm{float(item["sd_w1_scaled"]):.4f}$')
            split_rows.append(cells)
        delta = {int(r["rayleigh"]): float(r["mean_delta_w1_scaled"]) for r in contrasts
                 if r["fold"] == split and r["horizon"] == "100" and r["rayleigh"] != "macro"
                 and r["comparator"] == "full_flux"}
        regime_rows.append([label] + [f"${delta[10**k]:+.4f}$" for k in range(6, 11)])
    write_rows("splits.tex", split_rows)
    write_rows("regimes.tex", regime_rows)


def additional_metrics(inventory):
    """Summarize the follow-ups and rescore the planned models on shared grids."""
    original = {}
    followups = {}
    for row in inventory:
        test = json.loads((DATA.parent / row["source"]).read_text())
        endpoint = test["macro_by_horizon"]["100"]["model"]
        if row["study"] == "original_factorial":
            key = (GRIDS[row["grid"]], ARMS[row["variant"]])
            by_pattern = []
            for group in ("8", "9"):
                errors = []
                for regime in test["by_rayleigh"].values():
                    scores = regime["horizons"]["100"]["model"]["by_noise_group"][group]
                    errors.append(scores["q_mae"] / regime["q_scale_training"])
                by_pattern.append(mean(errors))
            original.setdefault(key, []).append([endpoint["common_coarse_grid_field_nrmse"],
                                                endpoint["common_native_reference_scaled_w1"], *by_pattern])
        else:
            arm = ARMS[row["variant"]]
            if row["study"] == "fluctuating_flux":
                arm = "Covariance"
            elif row["study"] == "added_weight":
                arm = "Full, corrected" if arm == "D" else "Full, raw"
            key = (SPLITS[row["split"]], arm, row["lambda_flux"])
            followups.setdefault(key, []).append([endpoint["field_nrmse"], endpoint["scaled_w1"]])
    if len(original) != 8 or len(followups) != 9:
        raise ValueError("Unexpected number of conditions")
    grids = []
    for key, runs in original.items():
        if len(runs) != 3:
            raise ValueError("Incomplete grid condition")
        field, flux, group8, group9 = zip(*runs)
        grids.append([*key, spread(field), spread(flux), f"{mean(group8):.4f}", f"{mean(group9):.4f}"])
    write_rows("shared.tex", grids)
    extra = []
    for pair in SPLITS.values():
        for key, runs in followups.items():
            if key[0] != pair:
                continue
            if len(runs) != 3:
                raise ValueError("Incomplete follow-up condition")
            field, flux = zip(*runs)
            extra.append([*key, spread(field), spread(flux)])
    write_rows("additional.tex", extra)


def example():
    with np.load(DATA / "report_analysis/flux_example_case.npz") as case:
        b, _, velocity, _ = case["prediction"].astype(float)
        ref_b, _, ref_velocity, _ = case["reference"].astype(float)
        metadata = json.loads(case["metadata"].item())
    q = (b * velocity).mean()
    truth = (ref_b * ref_velocity).mean()
    m = (b.mean(axis=0) * velocity.mean(axis=0)).mean()
    ref_m = (ref_b.mean(axis=0) * ref_velocity.mean(axis=0)).mean()
    check([q, truth], [metadata["prediction_q"], metadata["reference_q"]])
    return {"case": metadata["trajectory"], "seed": metadata["seed"], "q": q, "truth": truth,
            "m": m, "reference_m": ref_m, "overshoot_pct": 100*(q/truth-1),
            "mean_flow_share_of_excess_pct": 100*(m-ref_m)/(q-truth)}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inventory = read_rows(ROTATIONS / "all_model_baselines.csv")
    wins, groups = audit_scores(inventory)
    factorial_tables(inventory)
    followup_tables()
    additional_metrics(inventory)
    receipt = {
        "evidence": "computed", "status": "passed", "command": "python source/submission_20261213/tables.py",
        "seeds": SEEDS, "grids": list(GRIDS), "fits": len(inventory), "horizons": HORIZONS,
        "cases_per_fit": 50, "regimes": 5, "solver": "direct float64 reductions", "rtol": TOL, "atol": TOL,
        "wins_field_vs_persistence_flux_vs_persistence_flux_vs_training": wins,
        "public_release_pattern_ids": groups,
        "restoring_mean_transport": supplemental_checks(inventory),
        "example": example(), "output": "generated/submission_20261213",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Verified all four horizons for 51 models. Wrote report table rows and audit.json.")


if __name__ == "__main__":
    main()
