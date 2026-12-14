"""Matched coarse-grid experiment using horizontal covariance in the training loss."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supplemental_coarse_flux import run as base

suite = base.suite
DEFAULT_OUTPUT = ROOT / "generated/covariance_flux_0p01"
ORIGINAL_LOSSES = suite.losses
PAIR_KEYS = ("steps_planned", "steps_completed", "last_validation_step",
             "initialization_sha256", "sampler_seed", "sampler_next_sample")
PROVENANCE_KEYS = (*base.ENV_KEYS, "manifest_sha256", "dataset_hash", "phase_id",
                   "effective_phase_protocol_sha256", "protocol_sha256",
                   "trainer_sha256", "model_source_sha256")
POLICY = "Follow-up to the coarse, uncorrected flux arm. Its weight remains fixed at 0.01."
OBSERVABLE = "horizontal_covariance"


def fluctuating_flux(normalized_fields, mean, std):
    """Buoyancy/vertical-velocity covariance across x, averaged over x and y."""
    b = normalized_fields[..., 0, :, :] * std[..., 0, :, :] + mean[..., 0, :, :]
    uy = normalized_fields[..., 2, :, :] * std[..., 2, :, :] + mean[..., 2, :, :]
    b_prime = b - b.mean(dim=-2, keepdim=True)
    uy_prime = uy - uy.mean(dim=-2, keepdim=True)
    return (b_prime * uy_prime).mean(dim=(-2, -1))


def training_losses(pred, target, mean, std, scales, weight):
    # The original validator passes weight zero and reports the full-flux diagnostic.
    if weight == 0:
        return ORIGINAL_LOSSES(pred, target, mean, std, scales, weight)
    base.require(weight == 0.01, "Unexpected flux weight in the covariance arm")
    field = suite.F.mse_loss(pred, target)
    error = fluctuating_flux(pred, mean, std) - fluctuating_flux(target, mean, std)
    flux = (error / scales[:, None]).square().mean()
    return field + weight * flux, field, flux


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def inputs(args):
    protocol, _, configs, controls, _ = base.paired_inputs(args)
    runs, comparators = {}, {}
    principal = args.parent / "phases" / base.PHASE / "principal"
    for seed in base.SEEDS:
        name = f"flux_seed{seed}"
        spec = dict(controls[name]["spec"])
        runs[name] = dict(spec, stage="post_hoc_fluctuating_flux",
                          lambda_policy=POLICY, flux_loss_observable=OBSERVABLE)
        for variant, weight in (("field", 0.0), ("flux", 0.01)):
            comparator = f"{variant}_seed{seed}"
            path = principal / comparator
            training = base.read(path / "training_summary.json")
            metrics = base.read(path / "test_metrics.json")
            original_spec = training["spec"]
            base.require(original_spec["lambda_flux"] == weight
                         and original_spec["project_mean_uy"] is False
                         and original_spec["unroll_steps"] == 4 and original_spec["seed"] == seed
                         and training["status"] == "complete"
                         and all(training[k] == controls[name][k] for k in PAIR_KEYS)
                         and metrics["split"] == "test"
                         and metrics["checkpoint_sha256"] == training["best_checkpoint_sha256"],
                         f"Matched control differs: {comparator}")
            comparators[comparator] = {
                "best_checkpoint_sha256": training["best_checkpoint_sha256"],
                "test_metrics_sha256": suite.sha(path / "test_metrics.json"),
                "training_summary_sha256": suite.sha(path / "training_summary.json"),
                "initialization_sha256": training["initialization_sha256"],
            }
    plan = {
        "study": POLICY, "phase": base.PHASE, "parent_plan_sha256": base.PARENT_PLAN_SHA,
        "extension_driver_sha256": suite.sha(__file__), "shared_driver_sha256": suite.sha(base.__file__),
        "coarse_manifest_sha256": suite.sha(args.coarse_manifest),
        "native_reference_manifest_sha256": suite.sha(args.native_manifest), "runs": runs,
        "comparators": comparators, "training_flux_observable": OBSERVABLE,
        "loss": "MSE(normalized fields) + 0.01 * mean(((q_fluct_pred-q_fluct_reference)/original_Ra_training_SD)^2)",
        "q_fluct": "Mean of (b-mean_x(b))*(uy-mean_x(uy)), physical fields, centered independently at each height and time.",
        "feedback": "Original uncorrected residual FNO outputs in all four channels and all steps.",
        "checkpoint_selection": "Minimum original four-step validation field MSE, including step zero.",
        "test_scoring": "Original full physical buoyancy times vertical velocity, origin 99, horizons 1,10,50,100.",
        "primary_horizons": [1, 100], "test_gate": "All three completed and checkpoint hashes frozen before scoring.",
    }
    return plan, protocol, configs, controls


def checked_training(path, spec, control):
    training = base.read(path / "training_summary.json")
    base.require(training["status"] == "complete" and training["spec"] == spec
                 and all(training[k] == control[k] for k in PAIR_KEYS),
                 f"Training did not match the paired baseline: {path.name}")
    config = base.read(path / "frozen_config.json")
    for file, step in (("best.pt", training["best_step"]), ("latest.pt", spec["steps"])):
        checkpoint = suite.load_checkpoint(path / file)
        base.require(checkpoint["config"] == config and config["spec"] == spec
                     and checkpoint["step"] == step, f"Checkpoint mismatch: {path.name}/{file}")
        del checkpoint
    best_hash = base.digest_file(path / "best.pt")
    base.require(best_hash == training["best_checkpoint_sha256"], f"Saved checkpoint changed: {path.name}")
    return best_hash


def prepare_gpu(args, protocol, configs, plan):
    base.require(suite.torch.cuda.is_available(), "Training and held-out evaluation require CUDA")
    device = suite.torch.device("cuda")
    suite.torch.backends.cudnn.benchmark = False
    suite.torch.set_num_threads(min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", 6))))
    catalog = base.initialize_catalogs(args, protocol)
    original = suite.provenance(catalog, protocol, base.PROTOCOL, device)
    for name, config in configs.items():
        base.require(all(original[k] == config["provenance"][k] for k in PROVENANCE_KEYS)
                     and catalog.norm == config["normalization"], f"Parent provenance mismatch: {name}")
    protocol["optimization"].update(flux_loss_observable=OBSERVABLE, lambda_policy=POLICY)
    provenance = suite.provenance(catalog, protocol, base.PROTOCOL, device)
    provenance.update(extension_driver_sha256=plan["extension_driver_sha256"],
                      shared_driver_sha256=plan["shared_driver_sha256"],
                      parent_effective_phase_protocol_sha256=original["effective_phase_protocol_sha256"])
    return catalog, device, provenance


def train(args, plan, protocol, configs, controls, budget, worker_status):
    name = f"flux_seed{args.train_seed}"
    spec = plan["runs"][name]
    path = args.output / "principal" / name
    catalog, device, provenance = prepare_gpu(args, protocol, configs, plan)
    suite.seed_all(args.train_seed)
    initial = suite.create_model(catalog, protocol, device, spec)
    base.require(not initial.project_mean_uy and suite.state_sha(initial) == controls[name]["initialization_sha256"],
                 f"Model initialization differs from parent: {name}")
    del initial
    validation = suite.fixed_validation_data(catalog, protocol)
    with patch.object(suite, "losses", training_losses):
        result = suite.train_run(path, spec, catalog, protocol, provenance, device, budget, validation, 2)
    if result["status"] != "complete":
        suite.atomic_json(worker_status, {"status": "partial", "job_id": budget.job_id,
                                         "run": name, "steps_completed": result["steps_completed"]})
        return False
    best = checked_training(path, spec, controls[name])
    suite.atomic_json(worker_status, {"status": "complete", "job_id": budget.job_id,
                                     "run": name, "best_checkpoint_sha256": best,
                                     "steps_completed": result["steps_completed"]})
    return True


def evaluate(args, plan, protocol, configs, controls, budget, worker_status):
    principal = args.output / "principal"
    checksums = {name: checked_training(principal / name, spec, controls[name])
                 for name, spec in plan["runs"].items()}
    base.freeze(args.output / "test_gate.json", {
        "all_phase_runs_complete": True, "phase_run_count": len(checksums), "checkpoints": checksums,
        "principal_plan_sha256": suite.sha(args.output / "principal_run_plan.json"),
        "new_tests_after_all_training": True,
    })
    catalog, device, _ = prepare_gpu(args, protocol, configs, plan)
    results, endpoints = {}, {}
    for name, digest in checksums.items():
        suite.atomic_json(worker_status, {"status": "evaluation", "job_id": budget.job_id, "run": name,
                                         "completed_test_runs": len(results)})
        path = principal / name
        metrics = suite.evaluate(path, catalog, protocol, device, budget, split="test", save_fields=True)
        base.require(metrics["checkpoint_sha256"] == digest and metrics["split"] == "test"
                     and metrics["origin"] == 99 and metrics["horizons"] == [1, 10, 50, 100]
                     and metrics["autoregressive_field_updates"] == 5000,
                     f"Test evaluation mismatch: {name}")
        reference = args.parent / "phases" / base.PHASE / "principal" / name
        base.check_selected_fields(path / "test_selected_fields.npz", reference / "test_selected_fields.npz")
        endpoints[name] = {str(h): metrics["macro_by_horizon"][str(h)]["model"] for h in (1, 100)}
        results[name] = endpoints[name]["100"]
    completed = {"status": "complete", "completed_training_runs": 3, "completed_test_runs": 3}
    suite.atomic_json(args.output / "study_summary.json", {
        **completed, "phase": base.PHASE, "weight": 0.01, "project_mean_uy": False,
        "training_flux_observable": OBSERVABLE, "steps_per_seed": 60700, "primary_horizons": [1, 100],
        "by_run": results, "by_run_primary_horizons": endpoints,
    })
    suite.atomic_json(worker_status, {**completed, "job_id": budget.job_id})
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=ROOT / "generated/factorial_study")
    parser.add_argument("--coarse-manifest", type=Path, default=ROOT / "data_full/manifest.json")
    parser.add_argument("--native-manifest", type=Path, default=ROOT / "data_native_metadata/manifest.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-plan", action="store_true")
    mode.add_argument("--freeze-plan", action="store_true")
    mode.add_argument("--train-seed", type=int, choices=base.SEEDS)
    mode.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    plan, protocol, configs, controls = inputs(args)
    if args.check_plan:
        print(json.dumps(plan, indent=2))
        return
    args.output = args.output.resolve()
    base.require(not args.output.is_relative_to(args.parent.resolve())
                 and not args.parent.resolve().is_relative_to(args.output), "Output overlaps parent")
    plan_path = args.output / "principal_run_plan.json"
    if args.freeze_plan:
        with lock(args.output / ".plan.lock"):
            base.freeze(plan_path, plan)
        print(f"Frozen three matched runs: {plan_path}", flush=True)
        return
    base.require(plan_path.exists() and base.read(plan_path) == plan,
                 "Run --freeze-plan before launching workers; frozen identities must match")
    base.require(os.environ.get("SLURM_JOB_ID", "").isdecimal()
                 and int(os.environ.get("GPU_JOB_BUDGET_SECONDS", 0)) > 0,
                 "A budgeted Slurm allocation is required")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, suite.signal_stop)
    worker = "evaluation" if args.evaluate else f"train_{args.train_seed}"
    worker_dir = args.output / "workers" / worker
    worker_status = args.output / "status.json" if args.evaluate else worker_dir / "status.json"
    with lock(worker_dir / ".worker.lock"):
        if args.evaluate and (args.output / "study_summary.json").exists():
            base.require(base.read(args.output / "study_summary.json").get("status") == "complete",
                         "Unexpected existing study summary")
        ledger = worker_dir / "gpu_budget_ledger.json"
        prior = base.read(args.parent / "gpu_budget_ledger.json")
        # The shared scheduler handles admission across concurrent workers. Keep each
        # worker's checkpoint clock and resume ledger separate to avoid write races.
        if not ledger.exists():
            suite.atomic_json(ledger, prior)
        budget = suite.AllocationBudget(ledger, prior["limit_seconds"], prior_jobs=prior["jobs"])
        suite.atomic_json(worker_status, {"status": worker, "job_id": budget.job_id})
        try:
            if args.evaluate:
                done = evaluate(args, plan, protocol, configs, controls, budget, worker_status)
            else:
                done = train(args, plan, protocol, configs, controls, budget, worker_status)
            if not done:
                raise SystemExit(2)
        except Exception as exc:
            suite.atomic_json(worker_status, {"status": "interrupted" if suite.STOP_REQUESTED else "failed",
                                             "error": str(exc), "job_id": budget.job_id})
            raise
        finally:
            budget.save()


if __name__ == "__main__":
    main()
