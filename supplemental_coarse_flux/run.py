"""Matched, post hoc coarse FNO experiment at flux-loss weight 0.1."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "factorial_study"))
import train_suite as suite
from stage_native import digest_file


PHASE = "fno_coarse"
SEEDS = (20261116, 20261117, 20261118)
POLICY = "Post hoc sensitivity at fixed lambda=0.1; no retuning or selection."
PARENT_PLAN_SHA = "c782aaf6a5a6080d54a75f07b7a19c9b7f44b50cf5c692b1dc33a02c2d9f8871"
PROTOCOL = ROOT / "factorial_study/protocol.json"
ENV_KEYS = ("gpu_name", "device", "torch_version", "numpy_version", "python_version", "cuda_runtime", "precision")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def freeze(path, record):
    if path.exists():
        require(read(path) == record, f"Frozen record has changed: {path}")
    else:
        suite.atomic_json(path, record)


def paired_inputs(args):
    base_plan = args.parent / "principal_run_plan.json"
    require(suite.sha(base_plan) == PARENT_PLAN_SHA, "Original factorial plan digest mismatch")
    plan = read(base_plan)
    execution_file = args.parent / "execution_config.json"
    require(suite.sha(execution_file) == plan["execution_config_sha256"], "Original execution digest mismatch")
    execution = read(execution_file)
    for path, key in ((PROTOCOL, "protocol_sha256"), (Path(suite.__file__), "trainer_sha256"),
                      (ROOT / "factorial_study/models.py", "model_source_sha256")):
        require(suite.sha(path) == execution[key], f"Original source mismatch: {path}")
    phase_records = {p["id"]: p for p in execution["phases"]}
    for phase, path in ((PHASE, args.coarse_manifest), ("fno_native", args.native_manifest)):
        require(suite.sha(path) == phase_records[phase]["manifest_sha256"], f"{phase} manifest changed")
    protocol = read(PROTOCOL)
    phase = next(p for p in protocol["phases"] if p["id"] == PHASE)
    effective = suite.effective_protocol(protocol, phase, args.coarse_manifest, execution["resolved_per_run_ceiling_seconds"])
    phase_dir = args.parent / "phases" / PHASE
    gate = read(phase_dir / "test_gate.json")
    require(gate["all_phase_runs_complete"] and gate["phase_run_count"] == 12 and
            gate["principal_plan_sha256"] == PARENT_PLAN_SHA, "Original coarse test gate mismatch")
    base_specs = {e["name"]: e["spec"] for e in plan["phases"][PHASE]}
    configs, controls, runs = {}, {}, {}
    for seed in SEEDS:
        name = f"flux_seed{seed}"
        base = phase_dir / "principal" / name
        config, control = read(base / "frozen_config.json"), read(base / "training_summary.json")
        spec = base_specs[name]
        require(spec == config["spec"] == control["spec"] and spec["variant"] == "flux" and
                spec["seed"] == seed and spec["lambda_flux"] == 0.01 and spec["project_mean_uy"] is False,
                f"Wrong original comparison arm: {name}")
        require(control["status"] == "complete" and spec["steps"] == control["steps_completed"] ==
                control["last_validation_step"] == 60700, f"Incomplete original control: {name}")
        require(all(config[k] == effective[k] for k in ("model", "optimization", "validation")),
                f"Original configuration changed: {name}")
        configs[name], controls[name] = config, control
        runs[name] = {**spec, "lambda_flux": 0.1, "lambda_policy": POLICY, "stage": "supplemental"}
    return effective, execution, configs, controls, runs


def initialize_catalogs(args, effective):
    coarse = suite.Catalog(args.coarse_manifest, effective)
    for record in coarse.records:
        if suite.STOP_REQUESTED:
            raise InterruptedError("Stopped while verifying coarse data")
        require(digest_file(coarse.base / record["path"]) == record["sha256"], f"Data digest mismatch: {record['id']}")
    # The frozen coarse evaluator reads native q(t), its training scale and the
    # trajectory join from this manifest. All field arrays it opens are coarse.
    native = read(args.native_manifest)
    native_ref = SimpleNamespace(
        path=args.native_manifest,
        by_physical_key={(float(r["rayleigh"]), float(r["amplitude"]), int(r["group_id"])): r
                         for r in native["trajectories"]},
        q_scale={float(ra): max(item["std"], effective["optimization"]["flux_scale_floor"])
                 for ra, item in native["normalization"]["q_by_rayleigh"].items()},
    )
    suite.validate_cross_grid(coarse, native_ref)
    return coarse


def check_selected_fields(new_path, control_path):
    with zipfile.ZipFile(new_path) as new, zipfile.ZipFile(control_path) as control:
        require(set(new.namelist()) == set(control.namelist()), "Selected-field members differ")
        for name in ("reference.npy", "persistence.npy", "trajectory_ids.npy", "origin.npy", "horizons.npy", "channel_std.npy"):
            def member_digest(archive):
                digest = hashlib.sha256()
                with archive.open(name) as member:
                    for chunk in iter(lambda: member.read(4 * 1024 * 1024), b""):
                        digest.update(chunk)
                return digest.digest()
            require(member_digest(new) == member_digest(control), f"Selected-field comparison changed: {name}")


def run(args, budget):
    effective, execution, configs, controls, runs = paired_inputs(args)
    device = suite.torch.device("cuda")
    require(suite.torch.cuda.is_available(), "CUDA is required")
    suite.torch.set_num_threads(min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", "6"))))
    suite.torch.backends.cudnn.benchmark = False
    coarse = initialize_catalogs(args, effective)
    base_prov = suite.provenance(coarse, effective, PROTOCOL, device)
    for name, config in configs.items():
        for key in (*ENV_KEYS, "manifest_sha256", "dataset_hash", "phase_id", "effective_phase_protocol_sha256",
                    "protocol_sha256", "trainer_sha256", "model_source_sha256"):
            require(base_prov[key] == config["provenance"][key], f"{name} baseline mismatch: {key}")
        require(coarse.norm == config["normalization"], f"{name} normalization mismatch")

    effective["optimization"].update(lambda_flux=0.1, lambda_policy=POLICY)
    provenance = suite.provenance(coarse, effective, PROTOCOL, device)
    provenance.update(supplemental_driver_sha256=suite.sha(__file__),
                      parent_effective_phase_protocol_sha256=base_prov["effective_phase_protocol_sha256"])
    plan_path = args.output / "principal_run_plan.json"
    freeze(plan_path, {"phase": PHASE, "study": POLICY, "parent_plan_sha256": PARENT_PLAN_SHA,
                       "supplemental_driver_sha256": provenance["supplemental_driver_sha256"],
                       "effective_phase_protocol_sha256": provenance["effective_phase_protocol_sha256"],
                       "coarse_manifest_sha256": suite.sha(args.coarse_manifest),
                       "native_reference_manifest_sha256": suite.sha(args.native_manifest), "runs": runs})
    def status(stage, **fields):
        suite.atomic_json(args.output / "status.json", {"status": stage, "job_id": budget.job_id, **fields})

    validation = suite.fixed_validation_data(coarse, effective)
    trained = {}
    for name, spec in runs.items():
        root = args.output / "principal" / name
        status("training", run=name, previously_verified=list(trained))
        # Check the original seed-to-weight identity before the expensive run.
        suite.seed_all(spec["seed"])
        initial = suite.create_model(coarse, effective, device, spec)
        require(suite.state_sha(initial) == controls[name]["initialization_sha256"], f"Initialization differs: {name}")
        del initial
        summary = suite.train_run(root, spec, coarse, effective, provenance, device, budget, validation, 2)
        if summary["status"] != "complete":
            status("partial", stage_name="training", run=name, steps_completed=summary["steps_completed"])
            return False
        control = controls[name]
        require(all(summary[k] == control[k] for k in ("steps_completed", "steps_planned", "last_validation_step",
                    "initialization_sha256", "sampler_seed", "sampler_next_sample")), f"Pairing mismatch: {name}")
        best = suite.load_checkpoint(root / "best.pt")
        require(summary["spec"] == spec == best["config"]["spec"] and summary["best_step"] == best["step"] and
                summary["best_checkpoint_sha256"] == suite.sha(root / "best.pt"), f"Checkpoint mismatch: {name}")
        trained[name] = summary["best_checkpoint_sha256"]
        del best
    del validation
    freeze(args.output / "test_gate.json", {"all_phase_runs_complete": True, "phase_run_count": len(trained),
            "principal_plan_sha256": suite.sha(plan_path), "checkpoints": trained, "new_tests_after_all_training": True})
    reference_dir = args.parent / "phases" / PHASE / "principal"
    results = {}
    for name in runs:
        status("evaluation", run=name, previously_verified=list(results))
        root = args.output / "principal" / name
        metrics = suite.evaluate(root, coarse, effective, device, budget, split="test", save_fields=True)
        require(metrics["checkpoint_sha256"] == trained[name] and metrics["origin"] == 99 and
                metrics["horizons"] == [1, 10, 50, 100] and metrics["autoregressive_field_updates"] == 5000,
                f"Evaluation mismatch: {name}")
        fields = "test_selected_fields.npz"
        check_selected_fields(root / fields, reference_dir / name / fields)
        results[name] = metrics["macro_by_horizon"]["100"]["model"]
    suite.atomic_json(args.output / "study_summary.json", {"status": "complete", "phase": PHASE, "weight": 0.1,
                      "project_mean_uy": False, "steps_per_seed": 60700, "primary_horizon": 100,
                      "completed_training_runs": 3, "completed_test_runs": 3, "by_run": results})
    status("complete", completed_training_runs=3, completed_test_runs=3)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=ROOT / "generated/factorial_study")
    parser.add_argument("--coarse-manifest", type=Path, default=ROOT / "data_full/manifest.json")
    parser.add_argument("--native-manifest", type=Path, default=ROOT / "data_native_metadata/manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "generated/coarse_flux_0p1")
    parser.add_argument("--check-plan", action="store_true", help="Validate frozen metadata only, without writing files or using a GPU.")
    args = parser.parse_args()
    if args.check_plan:
        *_, specs = paired_inputs(args)
        print(json.dumps(specs, indent=2))
        return
    args.output = args.output.resolve()
    require(args.output != args.parent.resolve() and not args.output.is_relative_to(args.parent.resolve()) and
            not args.parent.resolve().is_relative_to(args.output), "Supplemental output overlaps parent study")
    require(os.environ.get("SLURM_JOB_ID") and os.environ.get("GPU_JOB_BUDGET_SECONDS"), "A budgeted Slurm job is required")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, suite.signal_stop)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(args.parent / "gpu_budget_ledger.json")
        ledger = args.output / "gpu_budget_ledger.json"
        if not ledger.exists():
            suite.atomic_json(ledger, prior)
        jobs = set(prior["jobs"])
        jobs.update(p.name for p in (args.output / "allocations").glob("*") if p.name.isdecimal())
        budget = suite.AllocationBudget(ledger, prior["limit_seconds"], prior_jobs=sorted(jobs))
        try:
            if not run(args, budget):
                raise SystemExit(2)
        except Exception as exc:
            suite.atomic_json(args.output / "status.json", {"status": "interrupted" if suite.STOP_REQUESTED else "failed",
                             "error": str(exc), "job_id": budget.job_id})
            raise
        finally:
            budget.save()


if __name__ == "__main__":
    main()
