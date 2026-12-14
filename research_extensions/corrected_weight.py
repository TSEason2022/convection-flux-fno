"""Matched coarse FNO runs with mean-flow correction and flux-loss weight 0.1."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supplemental_coarse_flux import run as base


suite = base.suite
POLICY = "Post hoc corrected coarse-grid sensitivity at fixed lambda=0.1, after the original factorial test."
DEFAULT_OUTPUT = ROOT / "generated/robustness_extensions/corrected_0p1"
PAIR_KEYS = ("steps_planned", "steps_completed", "last_validation_step", "initialization_sha256",
             "sampler_seed", "sampler_next_sample")
PROVENANCE_KEYS = (*base.ENV_KEYS, "manifest_sha256", "dataset_hash", "phase_id",
                   "effective_phase_protocol_sha256", "protocol_sha256", "trainer_sha256", "model_source_sha256")


def parent_comparisons(args):
    # Reuse the original supplemental program's checks on frozen sources,
    # execution and data manifests, phase gate, and the uncorrected parent arms.
    effective, _, _, uncorrected, _ = base.paired_inputs(args)
    plan_path = args.parent / "principal_run_plan.json"
    entries = base.read(plan_path)["phases"][base.PHASE]
    specs = {entry["name"]: entry["spec"] for entry in entries}
    directory = args.parent / "phases" / base.PHASE / "principal"
    runs, controls, hashes = {}, {}, {}
    for seed in base.SEEDS:
        name = f"projected_flux_seed{seed}"
        path = directory / name
        config = base.read(path / "frozen_config.json")
        summary = base.read(path / "training_summary.json")
        spec = specs[name]
        identity = base.read(path / "initialization.json")
        base.require(spec == config["spec"] == summary["spec"] and spec["seed"] == seed and
                     spec["variant"] == "projected_flux" and spec["project_mean_uy"] is True and
                     spec["lambda_flux"] == 0.01 and spec["unroll_steps"] == 4, f"Invalid parent arm: {name}")
        base.require(all(config[k] == effective[k] for k in ("model", "optimization", "validation"))
                     and all(summary[k] == uncorrected[f"flux_seed{seed}"][k] for k in PAIR_KEYS)
                     and summary["status"] == "complete" and summary["steps_completed"] == spec["steps"] == 60700
                     and identity["state_sha256"] == summary["initialization_sha256"], f"Parent pairing mismatch: {name}")
        files = {f: base.digest_file(path / f) for f in ("best.pt", "frozen_config.json", "initialization.json",
                                                        "training_summary.json", "test_metrics.json", "test_selected_fields.npz")}
        metrics = base.read(path / "test_metrics.json")
        base.require(files["best.pt"] == summary["best_checkpoint_sha256"] == metrics["checkpoint_sha256"]
                     and metrics["split"] == "test", f"Parent checkpoint mismatch: {name}")
        runs[name] = dict(spec, lambda_flux=0.1, lambda_policy=POLICY, stage="supplemental")
        controls[name] = (config, summary)
        hashes[name] = files
    return effective, runs, controls, hashes


def execute(args, budget):
    effective, runs, controls, hashes = parent_comparisons(args)
    base.require(suite.torch.cuda.is_available(), "CUDA is required")
    device = suite.torch.device("cuda")
    suite.torch.set_num_threads(min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", 6))))
    suite.torch.backends.cudnn.benchmark = False
    catalog = base.initialize_catalogs(args, effective)
    original = suite.provenance(catalog, effective, base.PROTOCOL, device)
    for name, (config, _) in controls.items():
        base.require(all(original[k] == config["provenance"][k] for k in PROVENANCE_KEYS)
                     and catalog.norm == config["normalization"], f"Parent configuration mismatch: {name}")
    effective["optimization"].update(lambda_flux=0.1, lambda_policy=POLICY)
    provenance = suite.provenance(catalog, effective, base.PROTOCOL, device)
    provenance.update(extension_driver_sha256=suite.sha(__file__), shared_driver_sha256=suite.sha(base.__file__),
                      parent_effective_phase_protocol_sha256=original["effective_phase_protocol_sha256"])
    plan_path = args.output / "principal_run_plan.json"
    base.freeze(plan_path, {
        "phase": base.PHASE, "study": POLICY, "parent_plan_sha256": base.PARENT_PLAN_SHA,
        "extension_driver_sha256": provenance["extension_driver_sha256"],
        "shared_driver_sha256": provenance["shared_driver_sha256"],
        "effective_phase_protocol_sha256": provenance["effective_phase_protocol_sha256"],
        "coarse_manifest_sha256": original["manifest_sha256"], "coarse_dataset_hash": original["dataset_hash"],
        "native_reference_manifest_sha256": suite.sha(args.native_manifest), "parent_controls_sha256": hashes,
        "runs": runs,
    })
    status_path = args.output / "status.json"
    validation = suite.fixed_validation_data(catalog, effective)
    checkpoints = {}
    for name, spec in runs.items():
        path = args.output / "principal" / name
        control = controls[name][1]
        suite.atomic_json(status_path, {"status": "training", "run": name, "job_id": budget.job_id,
                                        "completed_training_runs": len(checkpoints)})
        suite.seed_all(spec["seed"])
        initial = suite.create_model(catalog, effective, device, spec)
        base.require(initial.project_mean_uy and suite.state_sha(initial) == control["initialization_sha256"],
                     f"Initial corrected model differs: {name}")
        del initial
        result = suite.train_run(path, spec, catalog, effective, provenance, device, budget, validation, 2)
        if result["status"] != "complete":
            suite.atomic_json(status_path, {"status": "partial", "run": name, "job_id": budget.job_id,
                                            "steps_completed": result["steps_completed"]})
            return False
        base.require(all(result[k] == control[k] for k in PAIR_KEYS) and result["spec"] == spec,
                     f"Completed training does not match the parent: {name}")
        config = base.read(path / "frozen_config.json")
        for filename, step in (("best.pt", result["best_step"]), ("latest.pt", result["steps_completed"])):
            saved = suite.load_checkpoint(path / filename)
            base.require(saved["config"] == config and config["spec"] == spec and saved["step"] == step,
                         f"Checkpoint metadata mismatch: {name}/{filename}")
            del saved
        checkpoints[name] = base.digest_file(path / "best.pt")
        base.require(checkpoints[name] == result["best_checkpoint_sha256"], f"Best weights changed: {name}")
    del validation

    base.require(set(checkpoints) == set(runs) and len(checkpoints) == 3, "Three paired checkpoints required")
    base.freeze(args.output / "test_gate.json", {
        "all_phase_runs_complete": True, "phase_run_count": len(checkpoints),
        "principal_plan_sha256": suite.sha(plan_path), "checkpoints": checkpoints,
        "new_tests_after_all_training": True,
    })
    results = {}
    for name in runs:
        path = args.output / "principal" / name
        suite.atomic_json(status_path, {"status": "evaluation", "run": name, "job_id": budget.job_id,
                                        "completed_test_runs": len(results)})
        metrics = suite.evaluate(path, catalog, effective, device, budget, split="test", save_fields=True)
        base.require(metrics["checkpoint_sha256"] == checkpoints[name] and metrics["split"] == "test" and
                     metrics["origin"] == 99 and metrics["horizons"] == [1, 10, 50, 100] and
                     metrics["autoregressive_field_updates"] == 5000, f"Test evaluation mismatch: {name}")
        parent = args.parent / "phases" / base.PHASE / "principal" / name
        base.check_selected_fields(path / "test_selected_fields.npz", parent / "test_selected_fields.npz")
        results[name] = metrics["macro_by_horizon"]["100"]["model"]
    completed = {"status": "complete", "completed_training_runs": 3, "completed_test_runs": 3}
    suite.atomic_json(args.output / "study_summary.json", {
        **completed, "phase": base.PHASE, "weight": 0.1, "project_mean_uy": True, "steps_per_seed": 60700,
        "primary_horizon": 100, "study": POLICY, "by_run": results,
    })
    suite.atomic_json(status_path, {**completed, "job_id": budget.job_id})
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=ROOT / "generated/factorial_study")
    parser.add_argument("--coarse-manifest", type=Path, default=ROOT / "data_full/manifest.json")
    parser.add_argument("--native-manifest", type=Path, default=ROOT / "data_native_metadata/manifest.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check-plan", action="store_true", help="Verify archived identities and print planned runs.")
    args = parser.parse_args()
    if args.check_plan:
        _, runs, _, hashes = parent_comparisons(args)
        print(json.dumps({"runs": runs, "parent_controls_sha256": hashes}, indent=2))
        return

    args.output = args.output.resolve()
    for protected in (args.parent.resolve(), (ROOT / "generated/coarse_flux_0p1").resolve()):
        base.require(not (args.output.is_relative_to(protected) or protected.is_relative_to(args.output)),
                     "Extension output overlaps an existing study")
    base.require(os.environ.get("SLURM_JOB_ID", "").isdecimal() and
                 0 < int(os.environ.get("GPU_JOB_BUDGET_SECONDS", 0)) <= 4 * 3600,
                 "Expected one budgeted Slurm allocation of up to four hours")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, suite.signal_stop)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The job wrapper admits all project reservations under the shared cap.
        # This per-experiment clock includes only its allocations so concurrent
        # work in other studies cannot age a partially trained seed on resume.
        limit = base.read(args.parent / "gpu_budget_ledger.json")["limit_seconds"]
        budget = suite.AllocationBudget(args.output / "gpu_budget_ledger.json", limit)
        try:
            if not execute(args, budget):
                raise SystemExit(2)
        except Exception as error:
            suite.atomic_json(args.output / "status.json", {
                "status": "interrupted" if suite.STOP_REQUESTED else "failed",
                "job_id": budget.job_id, "error": str(error),
            })
            raise
        finally:
            budget.save()


if __name__ == "__main__":
    main()
