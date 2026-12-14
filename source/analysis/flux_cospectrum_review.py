"""Horizontal buoyancy/vertical-velocity cospectrum of the frozen original-split tests.

Run from the project root with .venv/bin/python -B source/analysis/flux_cospectrum_review.py.
The integral of the signed one-sided cospectrum is convective buoyancy flux.
"""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from final_flux_mechanism import ATOL, HORIZONS, RAYLEIGH, SEEDS

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "generated"
OUT = GENERATED / "reviewer_diagnostics"
BANDS = {
    "zero": slice(0, 1),
    "low_1_15": slice(1, 16),
    "edge_16": slice(16, 17),
    "high_17_plus": slice(17, None),
    "all_nonzero": slice(1, None),
    "all": slice(None),
}
KEYS = ["grid", "lambda_flux", "corrected", "seed", "horizon", "rayleigh"]
SCORES = ["predicted", "reference", "bias", "scaled_bias"]


def check_close(actual, expected, name, errors):
    difference = float(np.max(np.abs(np.asarray(actual) - expected)))
    if not np.isfinite(difference) or difference > ATOL:
        raise ValueError(f"{name} maximum absolute discrepancy {difference}")
    errors[name] = max(errors.get(name, 0), difference)


def cospectrum(fields, errors):
    spectra = []
    for step in range(len(HORIZONS)):
        # Use float64 before multiplying and before transforming the stored float32 values.
        buoyancy = fields[:, step, 0].astype(np.float64)
        vertical = fields[:, step, 2].astype(np.float64)
        b_hat = np.fft.rfft(buoyancy, axis=1, norm="forward")
        v_hat = np.fft.rfft(vertical, axis=1, norm="forward")
        cross = (b_hat.conj() * v_hat).real.mean(axis=2)
        cross[:, 1:-1] *= 2  # Both grids have an even number of horizontal sites.
        zero = (buoyancy.mean(axis=1) * vertical.mean(axis=1)).mean(axis=1)
        truth = (buoyancy * vertical).mean(axis=(1, 2))
        check_close(cross.sum(axis=1), truth, "parseval_total", errors)
        check_close(cross[:, 0], zero, "zero_vs_mean_flow", errors)
        check_close(cross[:, 1:].sum(axis=1), truth - zero, "nonzero_vs_covariance", errors)
        spectra.append(cross)
    return np.stack(spectra, axis=1)


def run_dir(grid, weight, corrected, seed):
    base = GENERATED / "factorial_study" / "phases" / f"fno_{grid}"
    if weight == .1:
        base = (GENERATED / "robustness_extensions/corrected_0p1" if corrected
                else GENERATED / "coarse_flux_0p1")
    arm = ("projected_" if corrected else "") + ("field" if weight == 0 else "flux")
    return base / "principal" / f"{arm}_seed{seed}"


def extract_grid(grid, band_writer, mode_writer, audit):
    mesh = (256, 64) if grid == "coarse" else (512, 128)
    manifest_file = GENERATED / ("full_data_manifest.json" if grid == "coarse" else "native_metadata/manifest.json")
    raw = manifest_file.read_bytes()
    manifest_hash = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    assert manifest["channels"] == ["buoyancy", "velocity_x", "velocity_y", "pressure"]
    held_out = {case["id"]: case for case in manifest["trajectories"] if case["split"] == "test"}
    ids = None
    reference_hash = None
    sources = []
    errors = audit["max_abs_errors"]
    for weight in ((0., .01, .1) if grid == "coarse" else (0., .01)):
        for corrected in (False, True):
            for seed in SEEDS:
                run = run_dir(grid, weight, corrected, seed)
                metrics = json.loads((run / "test_metrics.json").read_bytes())
                train = json.loads((run / "training_summary.json").read_bytes())
                spec = train["spec"]
                assert (train["status"], spec["phase_id"], spec["seed"], spec["lambda_flux"],
                        spec["project_mean_uy"], spec["unroll_steps"], train["steps_completed"]) == (
                            "complete", "fno_" + grid, seed, weight, corrected, 4,
                            60700 if grid == "coarse" else 21500)
                assert metrics["checkpoint_sha256"] == train["best_checkpoint_sha256"]
                assert metrics["split"] == "test" and metrics["manifest_sha256"] == manifest_hash
                with np.load(run / "test_selected_fields.npz", allow_pickle=False) as z:
                    assert tuple(z["horizons"]) == tuple(metrics["horizons"]) == HORIZONS
                    assert z["origin"].item() == metrics["origin"] == 99
                    names = z["trajectory_ids"].tolist()
                    assert len(names) == len(set(names)) == 50 and set(names) == set(held_out)
                    if ids is None:
                        ids = names
                    assert names == ids
                    target = z["reference"]
                    assert target.shape == (50, 4, 4, *mesh) and target.dtype == np.float32
                    digest = hashlib.sha256(memoryview(target)).hexdigest()
                    if reference_hash is None:
                        reference_hash = digest
                        reference = cospectrum(target, errors)
                    assert reference_hash == digest
                    del target
                    forecasts = z["prediction"]
                    assert forecasts.shape == (50, 4, 4, *mesh) and forecasts.dtype == np.float32
                    prediction = cospectrum(forecasts, errors)
                    del forecasts
                for ra in RAYLEIGH:
                    take = [i for i, name in enumerate(names) if int(held_out[name]["rayleigh"]) == ra]
                    assert len(take) == 10 and {held_out[names[i]]["group_id"] for i in take} == {8, 9}
                    regime = metrics["by_rayleigh"][str(ra)]
                    scale = regime["q_scale_training"]
                    scales = manifest["normalization"]["q_scale_by_rayleigh"]
                    assert np.isfinite(scale) and scale > 0 and scale == {int(float(k)): v for k,v in scales.items()}[ra]
                    for step, horizon in enumerate(HORIZONS):
                        pred = prediction[take, step]
                        ref = reference[take, step]
                        model = regime["horizons"][str(horizon)]["model"]
                        assert model["status"] == "finite"
                        cases = {row["id"]: row for row in model["per_trajectory"]}
                        assert set(cases) == {names[i] for i in take}
                        for arr, metrics_keys in (
                            (pred, ("q_prediction", "q_mean_flow_component", "q_covariance_component")),
                            (ref, ("q_reference", "reference_q_mean_flow_component", "reference_q_covariance_component")),
                        ):
                            totals = (arr.sum(axis=1), arr[:, 0], arr[:, 1:].sum(axis=1))
                            for total, key in zip(totals, metrics_keys):
                                check_close(total, np.array([cases[names[i]][key] for i in take]),
                                            "test_metric_" + key, errors)
                        keys = [grid, weight, int(corrected), seed, horizon, ra]
                        p, t = pred.mean(axis=0), ref.mean(axis=0)
                        for band, sl in BANDS.items():
                            a, b = p[sl].sum(), t[sl].sum()
                            band_writer.writerow([*keys, band, a, b, a-b, (a-b)/scale])
                        for k, (a, b) in enumerate(zip(p, t)):
                            mode_writer.writerow([*keys, k, a, b, a-b, (a-b)/scale])
                sources.append({"dir": str(run.relative_to(ROOT)), "checkpoint": metrics["checkpoint_sha256"]})
                print(f"{grid} weight={weight} corrected={corrected} seed={seed}", flush=True)
    audit["sources"][grid] = {"reference_tensor_float32_sha256": reference_hash,
                              "manifest": str(manifest_file.relative_to(ROOT)),
                              "manifest_sha256": manifest_hash, "runs": sources}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = {
        "evidence": "computed", "status": "passed",
        "command": ".venv/bin/python -B source/analysis/flux_cospectrum_review.py",
        "numpy_version": np.__version__, "solver": "numpy.fft.rfft float64, norm=forward",
        "atol": ATOL, "rtol": 0, "max_abs_errors": {}, "sources": {},
        "training_seeds": SEEDS, "horizons": HORIZONS, "origin_frame": 99, "n_test_per_Ra": 10,
        "test_noise_groups": [8,9], "rayleighs": RAYLEIGH, "grids": [[256,64],[512,128]],
        "axis": "horizontal k index; angular wavenumber 2*pi*k/4; y mean matches the evaluator",
        "field_order": ["buoyancy","velocity_x","velocity_y","pressure"],
        "definition": "For each trajectory, horizontal rfft(b) and rfft(uy) at each y, followed by real(conj(b_hat)*u_hat), y mean and one-sided weights. DC and Nyquist have unit weight, others double. Group rows average 10 trajectories.",
        "model_band": "Each spectral convolution writes x indices 0..15 and -16..-1. A real one-sided spectrum folds both signs; k=16 is shown separately. k>=17 lies outside both bands. Pointwise and residual paths plus nonlinearities can transmit band-exterior structure.",
        "band_additivity": "zero, low_1_15, edge_16, high_17_plus partition total. all_nonzero, all are overlapping convenience rows. All scaled quantities divide by the grid- and Ra-specific training flux SD.",
        "tables": ["cospectrum_bands.csv","cospectrum_modes.csv.gz"],
    }
    with TemporaryDirectory(dir=OUT) as work:
        tmp = Path(work)
        band_path, mode_path = (tmp / n for n in audit["tables"])
        with (band_path.open("w", newline="") as band_file, mode_path.open("wb") as raw,
              gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
              io.TextIOWrapper(compressed, newline="") as mode_file):
            band_writer, mode_writer = csv.writer(band_file), csv.writer(mode_file)
            band_writer.writerow([*KEYS, "band", *SCORES])
            mode_writer.writerow([*KEYS, "k", *SCORES])
            for grid in ["coarse","native"]:
                extract_grid(grid, band_writer, mode_writer, audit)
        record = tmp / "cospectrum_audit.json"
        audit["table_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (band_path,mode_path)}
        record.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        for file in (band_path, mode_path, record):
            file.replace(OUT / file.name)
    print(audit["max_abs_errors"])


if __name__ == "__main__":
    main()
