"""Rebuild the 100-step supplementary diagnostics for the original 24 runs.

From the project root run: python3 source/analysis/final_secondary_diagnostics.py
The only inputs are the original test_metrics.json files. Five Rayleigh numbers
get equal weight. Within each Rayleigh number, the frozen evaluator averaged
over ten trajectories. The persistence rows are shared across arms and seeds.

Well VRMSE averages per-channel RMSE divided by sqrt(reference spatial sample
variance + 1e-7). Field NRMSE uses training channel standard deviations.
Flux MAE and signed bias (prediction minus truth) use physical buoyancy flux.
Kinetic-energy error is absolute relative error in the spatial mean of
(ux² + uy²)/2, calculated per trajectory. The additional spectral L1 error
uses the complete ensemble-mean one-sided horizontal kinetic-energy spectrum
in each regime: sum_n |E_pred(n)-E_ref(n)| / sum_n E_ref(n). Bins include
the zero and Nyquist modes. The FFT convention is in the raw test files.
Timing measures elapsed batched rollout time per trajectory step, including
transfers of the four retained output frames. Persistence was not timed.
Nonfinite counts cover the 50 test trajectories at each recorded horizon.
"""

import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
PHASES = {"fno_coarse": 129, "fno_native": 257}
ARMS = ("field", "flux", "projected_field", "projected_flux")
SEEDS = (20261116, 20261117, 20261118)
HORIZONS = (1, 10, 50, 100)
REGIMES = tuple(str(10**n) for n in range(6, 11))


def spectral_error(entry, bins):
    mode = entry["horizontal_energy_wavenumber_index"]
    pred = entry["horizontal_energy_spectrum_prediction"]
    ref = entry["horizontal_energy_spectrum_reference"]
    if mode != list(range(bins)) or len(pred) != bins or len(ref) != bins:
        raise ValueError("Incomplete horizontal kinetic-energy spectrum")
    if not all(isfinite(x) and x >= 0 for x in (*pred, *ref)) or sum(ref) <= 0:
        raise ValueError("Invalid spectral energy")
    return sum(abs(x - y) for x, y in zip(pred, ref)) / sum(ref)


def summarize(data, grid, arm, seed, method):
    groups = data["by_rayleigh"]
    if set(groups) != set(REGIMES) or any(g["trajectory_count"] != 10 for g in groups.values()):
        raise ValueError("Unexpected test regimes or ensemble sizes")
    records = [groups[ra]["horizons"]["100"][method] for ra in REGIMES]
    cells = [groups[ra]["horizons"][str(h)][method] for ra in REGIMES for h in HORIZONS]
    if any(entry["status"] != "finite" or entry["nonfinite_trajectories"] for entry in cells):
        raise ValueError("A failed forecast requires explicit reporting before aggregation")
    row = {"grid": grid, "arm": arm, "seed": seed, "horizon": 100}
    for key in ("field_nrmse", "well_vrmse", "q_mae", "q_bias", "kinetic_energy_relative_error"):
        row[key] = mean(entry[key] for entry in records)
    if not isclose(row["field_nrmse"], data["macro_by_horizon"]["100"][method]["field_nrmse"],
                   abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError("Field NRMSE aggregation differs from the frozen evaluator")
    row["horizontal_spectrum_relative_l1"] = mean(
        spectral_error(entry, PHASES[grid]) for entry in records
    )
    row["horizontal_spectrum_bins"] = PHASES[grid]
    row["nonfinite_trajectories_at_h100"] = sum(r["nonfinite_trajectories"] for r in records)
    row["nonfinite_trajectory_horizon_cells_of_200"] = sum(r["nonfinite_trajectories"] for r in cells)
    row["ms_per_trajectory_step"] = (
        1000 * data["seconds_per_trajectory_forecast_step"] if method == "model" else ""
    )
    return row


def main():
    rows = []
    phases = ROOT / "generated/factorial_study/phases"
    for grid in PHASES:
        persistence = None
        for arm in ARMS:
            for seed in SEEDS:
                path = phases / grid / "principal" / f"{arm}_seed{seed}" / "test_metrics.json"
                data = json.loads(path.read_text())
                if data["split"] != "test" or data["origin"] != 99 or tuple(data["horizons"]) != HORIZONS:
                    raise ValueError(f"Unexpected test configuration in {path}")
                if data["autoregressive_field_updates"] != 5000 or not isclose(
                    data["inference_seconds"] / 5000, data["seconds_per_trajectory_forecast_step"]
                ):
                    raise ValueError(f"Inconsistent inference timing in {path}")
                rows.append(summarize(data, grid, arm, seed, "model"))
                baseline = summarize(data, grid, "persistence", "", "persistence")
                if persistence is not None and baseline != persistence:
                    raise ValueError(f"Inconsistent persistence reference in {path}")
                persistence = baseline
        rows.append(persistence)
    output = ROOT / "generated/report_analysis/secondary_diagnostics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
