"""Matched, post hoc A/B experiment under one new noise-group split."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "factorial_study"))
sys.path.insert(0, str(ROOT / "source" / "analysis"))
import train_suite as suite
import training_flux_baselines as baselines
import fold_data

ORIGINAL = ROOT / "generated/factorial_study"
PROTOCOL = ROOT / "factorial_study/protocol.json"
OUTPUT = ROOT / "generated/robustness_extensions"
PLAN_SHA = "c782aaf6a5a6080d54a75f07b7a19c9b7f44b50cf5c692b1dc33a02c2d9f8871"
SEEDS = (20261116, 20261117, 20261118)
STEPS = 60700
GPU_SECONDS = 7 * 3600 + 15 * 60
ARMS = ("field", "flux")


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def freeze(path, record):
    if path.exists():
        require(read(path) == record, f"Frozen record changed: {path}")
    else:
        suite.atomic_json(path, record)


def get_plan(args, manifest, device):
    parent_path = ORIGINAL / "principal_run_plan.json"
    require(suite.sha(parent_path) == PLAN_SHA, "Original frozen plan changed")
    parent = read(parent_path)
    execution_path = ORIGINAL / "execution_config.json"
    require(suite.sha(execution_path) == parent["execution_config_sha256"], "Original execution record changed")
    execution = read(execution_path)
    for key, path in (("trainer_sha256", Path(suite.__file__)), ("protocol_sha256", PROTOCOL),
                      ("model_source_sha256", ROOT / "factorial_study/models.py")):
        require(suite.sha(path) == execution[key], f"Original digest mismatch: {path}")
    source = next(p for p in execution["phases"] if p["id"] == "fno_coarse")
    require(suite.sha(args.coarse_manifest) == source["manifest_sha256"], "Parent coarse manifest changed")
    base = fold_data.configure_protocol(read(PROTOCOL), args.fold)
    phase = next(p for p in base["phases"] if p["id"] == "fno_coarse")
    protocol = suite.effective_protocol(base, phase, manifest, execution["resolved_per_run_ceiling_seconds"])
    protocol.update(variants=list(ARMS), phase_role="post hoc coarse-grid split robustness")
    protocol["principal"].update(variants=list(ARMS), run_count=6)
    catalog = suite.Catalog(manifest, protocol)
    native_reference = fold_data.make_native_flux_reference(manifest)
    suite.validate_cross_grid(catalog, native_reference)
    prov = suite.provenance(catalog, protocol, PROTOCOL, device)
    prov.update(fold=args.fold, fold_driver_sha256=suite.sha(__file__),
                fold_data_source_sha256=suite.sha(fold_data.__file__), parent_plan_sha256=PLAN_SHA)
    specs = {}
    for row in parent["phases"]["fno_coarse"]:
        spec = row["spec"]
        arm = spec["variant"]
        if arm in ARMS:
            require(spec["steps"] == STEPS and spec["unroll_steps"] == 4 and not spec["project_mean_uy"]
                    and spec["lambda_flux"] == (0.0 if arm == "field" else 0.01), "Unmatched original run")
            specs[row["name"]] = dict(spec, stage="post_hoc_noise_fold", global_reserve_seconds=240)
    require(set(specs) == {f"{arm}_seed{seed}" for seed in SEEDS for arm in ARMS}, "Wrong fold run matrix")
    # Host and allocation ID can change on resumption. Scientific choices and environment stay pinned.
    environment = {key: prov[key] for key in ("gpu_name", "device", "torch_version", "numpy_version",
                                              "python_version", "cuda_runtime", "precision")}
    record = {"fold": args.fold, "seeds": list(SEEDS), "runs": specs, "environment": environment,
              "sources": {key: value for key, value in prov.items() if key.endswith("sha256")},
              "training_flux_baseline_source_sha256": suite.sha(baselines.__file__),
              "native_flux_reference_sha256": suite.sha(native_reference.path),
              "dataset_hash": catalog.manifest["dataset_hash"], "normalization": catalog.norm,
              "groups": {split: sorted({r["group_id"] for r in rows}) for split, rows in catalog.by_split.items()},
              "cumulative_fold_gpu_seconds": GPU_SECONDS, "phase_test_gate": "lock all six best checkpoints before evaluation"}
    freeze(args.output / "principal_run_plan.json", record)
    return protocol, catalog, prov, specs


def verify_training(path, spec, summary):
    hist = read(path / "history.json")
    require([r["step"] for r in hist] == list(range(0, STEPS + 1, 100)), "Incomplete validation history")
    require(all(math.isfinite(r[k]) for r in hist for k in ("validation_field_mse", "validation_flux_scaled_mse")),
            "Nonfinite validation scores")
    best = min(hist, key=lambda row: row["validation_field_mse"])
    saved = suite.load_checkpoint(path / "best.pt")
    require(saved["config"]["spec"] == summary["spec"] == spec
            and saved["step"] == summary["best_step"] == best["step"]
            and saved["validation_field_mse"] == summary["best_four_step_validation_field_mse"] == best["validation_field_mse"]
            and summary["best_checkpoint_sha256"] == suite.sha(path / "best.pt"), f"Invalid selected checkpoint: {path}")
    require(summary["steps_completed"] == summary["steps_planned"] == summary["last_validation_step"] == STEPS
            and summary["sampler_seed"] == spec["seed"] and summary["sampler_next_sample"] == 8 * STEPS,
            f"Training schedule mismatch: {path}")


def run(args, budget):
    status_path = args.output / "status.json"
    def status(stage, **details):
        suite.atomic_json(status_path, {"status": stage, "fold": args.fold, "job_id": budget.job_id, **details})

    status("preparing_data")
    manifest = fold_data.prepare_fold(args.coarse_manifest, args.fold_data, args.fold)
    device = suite.torch.device("cuda")
    require(suite.torch.cuda.is_available(), "Fold training requires CUDA")
    suite.torch.set_num_threads(min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", "6"))))
    suite.torch.backends.cudnn.benchmark = False
    protocol, catalog, prov, specs = get_plan(args, manifest, device)
    suite.atomic_json(args.output / "provenance" / f"job_{budget.job_id}.json", prov)
    validation = suite.fixed_validation_data(catalog, protocol)
    require(len(validation) == 200, "Expected 50 validation trajectories at four target indices")
    checkpoints = {}
    paired_init = {}
    principal = args.output / "principal"
    for name, spec in specs.items():
        path = principal / name
        status("training", run=name, verified_runs=list(checkpoints))
        summary = suite.train_run(path, spec, catalog, protocol, prov, device, budget, validation, args.workers)
        if summary["status"] != "complete":
            status("partial", run=name, steps_completed=summary["steps_completed"], verified_runs=list(checkpoints))
            return False
        verify_training(path, spec, summary)
        seed = spec["seed"]
        require(paired_init.setdefault(seed, summary["initialization_sha256"]) == summary["initialization_sha256"],
                f"Paired initialization mismatch: {seed}")
        checkpoints[name] = summary["best_checkpoint_sha256"]
    del validation
    plan_hash = suite.sha(args.output / "principal_run_plan.json")
    freeze(args.output / "test_gate.json", {"all_phase_runs_complete": True, "phase_run_count": len(checkpoints),
           "principal_plan_sha256": plan_hash, "checkpoints": checkpoints, "new_tests_after_all_training": True})

    results = {}
    empirical = None
    for name in specs:
        status("evaluation", run=name, verified_tests=list(results))
        path = principal / name
        metrics = suite.evaluate(path, catalog, protocol, device, budget, split="test", save_fields=True)
        require(metrics["checkpoint_sha256"] == checkpoints[name] and metrics["split"] == "test"
                and metrics["horizons"] == [1, 10, 50, 100] and metrics["origin"] == 99
                and metrics["autoregressive_field_updates"] == 5000, f"Wrong test coverage: {name}")
        with zipfile.ZipFile(path / "test_selected_fields.npz") as archive:
            require(archive.testzip() is None, f"Corrupt field archive: {name}")
        cases, details = baselines.long_study(manifest, path / "test_metrics.json", "q_coarse")
        baseline = baselines.aggregate(cases)
        for horizon, row in baseline.items():
            for method in ("model", "persistence"):
                recorded = metrics["macro_by_horizon"][horizon][method]
                require(row[method]["status"] == recorded["status"], f"Baseline status mismatch: {name}")
                if recorded["status"] == "finite":
                    require(math.isclose(row[method]["q_w1_train_scaled"], recorded["scaled_w1"],
                                         rel_tol=1e-6, abs_tol=1e-9), f"Recomputed W1 mismatch: {name}")
        study_baseline = {h: {key: row[key] for key in ("persistence", "train_time_ra_empirical_distribution")}
                          for h, row in baseline.items()}
        if empirical is None:
            empirical = study_baseline
        require(empirical == study_baseline, f"Baseline mismatch across seeds or arms: {name}")
        suite.atomic_json(path / "training_flux_baselines.json", {"audit": details, "macro_by_horizon": baseline, "cases": cases})
        results[name] = metrics["macro_by_horizon"]["100"]["model"]
    differences = []
    for seed in SEEDS:
        a, b = (results[f"{arm}_seed{seed}"] for arm in ARMS)
        finite = a["status"] == b["status"] == "finite"
        differences.append({"seed": seed, "status": "finite" if finite else "nonfinite_rollout",
                            "w1_improvement_A_minus_B": a["scaled_w1"] - b["scaled_w1"] if finite else None,
                            "relative_field_change_B_over_A_minus_one": b["field_nrmse"] / max(a["field_nrmse"], 1e-12) - 1 if finite else None})
    all_finite = all(r["status"] == "finite" for r in differences)
    improvements = [r["w1_improvement_A_minus_B"] for r in differences]
    changes = [r["relative_field_change_B_over_A_minus_one"] for r in differences]
    decision = all_finite and sum(i > 0 for i in improvements) >= 2 and statistics.median(improvements) > 0 and statistics.median(changes) <= .05
    suite.atomic_json(args.output / "study_summary.json", {"status": "complete", "fold": args.fold,
        "principal_plan_sha256": plan_hash, "test_gate_sha256": suite.sha(args.output / "test_gate.json"),
        "completed_training_runs": 6, "completed_test_runs": 6, "primary_horizon": 100, "by_run": results,
        "paired_seed_contrasts": differences, "all_finite": all_finite, "descriptive_guardrail_satisfied": decision,
        "baseline_macro_by_horizon": empirical, "allocated_gpu_seconds_at_summary": budget.used,
        "scope": "Post hoc held-group sensitivity. Training groups overlap across splits."})
    status("complete", completed_training_runs=6, completed_test_runs=6)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=("fold_01", "fold_23"), required=True)
    parser.add_argument("--coarse-manifest", type=Path, default=ROOT / "data_full/manifest.json")
    parser.add_argument("--fold-data", type=Path, default=OUTPUT / "fold_data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.coarse_manifest = args.coarse_manifest.resolve()
    args.fold_data = args.fold_data.resolve()
    args.output = (args.output or OUTPUT / args.fold).resolve()
    require(args.output.name == args.fold and not args.output.is_relative_to(ORIGINAL.resolve())
            and not ORIGINAL.resolve().is_relative_to(args.output), "Incorrect output directory for fold")
    require(bool(os.environ.get("SLURM_JOB_ID")), "A single-GPU Slurm job is required for training")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, suite.signal_stop)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The per-fold ledger reconciles previous attempts with sacct, including interrupted runs.
        attempts = sorted(p.name for p in (args.output / "allocations").glob("*") if p.name.isdecimal())
        budget = suite.AllocationBudget(args.output / "gpu_budget_ledger.json", GPU_SECONDS, prior_jobs=attempts)
        try:
            if not run(args, budget):
                raise SystemExit(2)
        except Exception as exc:
            suite.atomic_json(args.output / "status.json", {"status": "interrupted" if suite.STOP_REQUESTED else "failed",
                             "error": str(exc), "fold": args.fold, "job_id": budget.job_id})
            raise
        finally:
            budget.save()


if __name__ == "__main__":
    main()
