"""Refit one cohort using the original model, loss, sampler and checkpoint rule."""

import argparse
import fcntl
import signal
from types import SimpleNamespace
from unittest.mock import patch

import torch

from research_extensions import fluctuating_flux, fold_data
from source.analysis import training_flux_baselines
from supplemental_coarse_flux.run import PROTOCOL, ROOT, digest_file, freeze, read, require, suite


DATA = ROOT / "generated"
COARSE = DATA / "full_data_manifest.json"
NATIVE = DATA / "native_metadata/manifest.json"
FOLDS = DATA / "robustness_extensions/fold_data"
COHORTS = {
    "coarse": DATA / "factorial_study/phases/fno_coarse",
    "native": DATA / "factorial_study/phases/fno_native",
    "weight": DATA / "coarse_flux_0p1",
    "weight-corrected": DATA / "robustness_extensions/corrected_0p1",
    "covariance": DATA / "covariance_flux_0p01",
    "fold_01": DATA / "robustness_extensions/fold_01",
    "fold_23": DATA / "robustness_extensions/fold_23",
    "covariance_01": DATA / "covariance_flux_rotations/fold_01",
    "covariance_23": DATA / "covariance_flux_rotations/fold_23",
}


def load_plan(cohort):
    """Check each plan against its saved run configurations."""
    folder = COHORTS[cohort]
    fold = folder.name if folder.name in fold_data.FOLDS else None
    source = NATIVE if cohort == "native" else COARSE
    if fold:
        source = FOLDS / fold / "manifest.json"
    if cohort in ("coarse", "native"):
        plan = read(DATA / "factorial_study/principal_run_plan.json")
        runs = {r["name"]: r["spec"] for r in plan["phases"][folder.name]}
    else:
        runs = read(folder / "principal_run_plan.json")["runs"]
    identities = {
        "trainer_sha256": suite.sha(suite.__file__),
        "model_source_sha256": suite.sha(PROTOCOL.with_name("models.py")),
        "protocol_sha256": suite.sha(PROTOCOL),
        "manifest_sha256": suite.sha(source),
    }
    base = read(PROTOCOL)
    if fold:
        base = fold_data.configure_protocol(base, fold)
    first = next(iter(runs))
    sample = runs[first]
    phase = next(p for p in base["phases"] if p["id"] == sample["phase_id"])
    protocol = suite.effective_protocol(base, phase, source, sample["max_seconds"])
    normalization = read(source)["normalization"]
    for name, spec in runs.items():
        config = read(folder / "principal" / name / "frozen_config.json")
        require(config["spec"] == spec, f"Unexpected run specification for {name}")
        require(config["normalization"] == normalization, f"Normalization differs for {name}")
        for key, value in identities.items():
            require(config["provenance"][key] == value, f"{key} differs for {name}")
        for key in ("model", "validation", "optimization"):
            if name == first:
                protocol[key] = config[key]
            require(protocol[key] == config[key], f"{key} differs within {cohort}")
    print(f"{cohort}: {len(runs)} fits, {sample['steps']:,} updates each, "
          f"test groups {protocol['data']['test_group_ids']}", flush=True)
    return runs, protocol, source


def load_catalog(protocol, source):
    # Fresh manifests contain machine-specific timings. Preserve the frozen statistics
    # and verify every local array against the corresponding historical SHA-256.
    if source in (COARSE, NATIVE):
        directory = ROOT / ("data_native" if source == NATIVE else "data_full")
        local = directory / "study_manifest.json"
        if not directory.is_dir():
            raise FileNotFoundError(f"Prepare {directory.name} as described in README.md.")
        with (directory / ".manifest.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not local.exists():
                temp = local.with_suffix(".tmp")
                temp.write_bytes(source.read_bytes())
                temp.replace(local)
            require(suite.sha(source) == suite.sha(local), f"Unexpected manifest at {local}")
    else:
        local = source
    catalog = suite.Catalog(local, protocol)
    for row in catalog.records:
        path = catalog.base / row["path"]
        require(digest_file(path) == row["sha256"], f"Array hash mismatch for {path}")
    if source == NATIVE:
        base = read(PROTOCOL)
        phase = next(p for p in base["phases"] if p["id"] == "fno_coarse")
        coarse = load_catalog(suite.effective_protocol(base, phase, COARSE, 8055), COARSE)
        suite.validate_cross_grid(coarse, catalog)
    elif source == COARSE:
        native = read(NATIVE)
        reference = SimpleNamespace(
            path=NATIVE,
            by_physical_key={(row["rayleigh"], row["amplitude"], row["group_id"]): row
                             for row in native["trajectories"]},
            q_scale={float(ra): values["std"]
                     for ra, values in native["normalization"]["q_by_rayleigh"].items()},
        )
        suite.validate_cross_grid(catalog, reference)
    else:
        suite.validate_cross_grid(catalog, fold_data.make_native_flux_reference(source))
    return catalog


def run(cohort, output, workers, device):
    runs, protocol, source = load_plan(cohort)
    catalog = load_catalog(protocol, source)
    provenance = suite.provenance(catalog, protocol, PROTOCOL, device)
    provenance["rerun_driver_sha256"] = suite.sha(__file__)
    provenance["loss_driver_sha256"] = suite.sha(fluctuating_flux.__file__)
    validation = suite.fixed_validation_data(catalog, protocol)
    # The historical time limits were cluster specific. Preserve the update counts
    # on the new machine and keep the new accounting separate.
    seconds = 365 * 24 * 3600
    budget = suite.AllocationBudget(output / "elapsed.json", seconds, allow_local=True)
    freeze(output / "plan.json", {
        "original_runs": runs, "max_seconds": seconds, "global_reserve_seconds": 0,
        "provenance": {k: v for k, v in provenance.items()
                       if k.endswith("_sha256") or k in ("torch_version", "numpy_version", "device")},
    })
    checkpoints = {}
    pairing = {}
    for name, original in runs.items():
        spec = dict(original, max_seconds=seconds, global_reserve_seconds=0)
        loss = suite.losses
        if spec.get("flux_loss_observable") == "horizontal_covariance":
            loss = fluctuating_flux.training_losses
        with patch.object(suite, "losses", loss):
            result = suite.train_run(output / name, spec, catalog, protocol, provenance,
                                     device, budget, validation, workers)
        require(result["status"] == "complete", f"Incomplete training at {name}. Run again to resume.")
        controls = tuple(result[key] for key in ("initialization_sha256", "sampler_seed",
                                                  "sampler_next_sample", "steps_completed"))
        expected = pairing.setdefault(spec["seed"], controls)
        require(controls == expected, f"Paired initialization or data order differs for {name}")
        checkpoints[name] = result["best_checkpoint_sha256"]
    freeze(output / "test_gate.json", checkpoints)
    summary = {}
    for name, expected in checkpoints.items():
        folder = output / name
        require(suite.sha(folder / "best.pt") == expected, f"Checkpoint changed for {name}")
        metrics = suite.evaluate(folder, catalog, protocol, device, budget, save_fields=False)
        flux_key = "q_native" if source == NATIVE else "q_coarse"
        cases, _ = training_flux_baselines.long_study(catalog.path, folder / "test_metrics.json", flux_key)
        summary[name] = {
            "metrics": metrics["macro_by_horizon"],
            "flux_baselines": training_flux_baselines.aggregate(cases),
        }
    suite.atomic_json(output / "summary.json", summary)
    print(f"Results saved to {output / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=COHORTS, nargs="?")
    parser.add_argument("--plan-only", action="store_true", help="Verify plans without training.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.plan_only:
        for name in ([args.cohort] if args.cohort else COHORTS):
            load_plan(name)
        return
    if not args.cohort:
        parser.error("Choose one cohort to train.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check PyTorch or specify --device cpu.")
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark = False
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, suite.signal_stop)
    output = ROOT / "reruns" / args.cohort
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.cohort, output, args.workers, torch.device(args.device))


if __name__ == "__main__":
    main()
