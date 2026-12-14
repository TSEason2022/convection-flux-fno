"""Paired covariance-loss retraining on the two existing coarse noise-group rotations."""

import argparse
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
from unittest.mock import patch

import fold_train as fold
import fluctuating_flux as cov

suite = fold.suite
require = fold.require
ROOT = fold.ROOT
OUT = ROOT / "generated/covariance_flux_rotations"


def design(label):
    parent = fold.OUTPUT / label
    parent_plan = fold.read(parent / "principal_run_plan.json")
    parent_hash = suite.sha(parent / "principal_run_plan.json")
    parent_gate = fold.read(parent / "test_gate.json")
    manifest = fold.OUTPUT / "fold_data" / label / "manifest.json"
    reference = manifest.with_name("native_flux_reference.json")
    source = parent_plan["sources"]
    require(parent_gate["principal_plan_sha256"] == parent_hash
            and parent_gate["all_phase_runs_complete"] and parent_gate["phase_run_count"] == 6
            and parent_plan["groups"] == fold.fold_data.FOLDS[label]
            and sorted(parent_plan["seeds"]) == list(fold.SEEDS)
            and source["parent_plan_sha256"] == fold.PLAN_SHA
            and source["manifest_sha256"] == suite.sha(manifest)
            and parent_plan["native_flux_reference_sha256"] == suite.sha(reference),
            f"Fold identity or completed reference experiment changed: {label}")
    training = {}
    comparators = {}
    new_specs = {}
    for seed in fold.SEEDS:
        paired = []
        for arm, weight in (("field", 0.0), ("flux", 0.01)):
            name = f"{arm}_seed{seed}"
            path = parent / "principal" / name
            summary = fold.read(path / "training_summary.json")
            config = fold.read(path / "frozen_config.json")
            test = fold.read(path / "test_metrics.json")
            spec = parent_plan["runs"][name]
            require(summary["status"] == "complete" and spec == summary["spec"] == config["spec"]
                    and spec["seed"] == seed and spec["lambda_flux"] == weight
                    and not spec["project_mean_uy"] and spec["steps"] == 60700 and spec["unroll_steps"] == 4
                    and config["normalization"] == parent_plan["normalization"]
                    and source["manifest_sha256"] == config["provenance"]["manifest_sha256"] == test["manifest_sha256"]
                    and test["checkpoint_sha256"] == summary["best_checkpoint_sha256"] == parent_gate["checkpoints"][name]
                    and test["split"] == "test" and test["origin"] == 99 and test["horizons"] == [1, 10, 50, 100],
                    f"Changed comparator: {label}/{name}")
            paired.append(summary)
            comparators[name] = {"best_checkpoint_sha256": summary["best_checkpoint_sha256"],
                                 "initialization_sha256": summary["initialization_sha256"],
                                 "training_summary_sha256": suite.sha(path / "training_summary.json"),
                                 "test_metrics_sha256": suite.sha(path / "test_metrics.json")}
            if arm == "flux":
                training[name] = summary
                new_specs[name] = dict(spec, stage="post_hoc_fluctuating_flux",
                                       lambda_policy=cov.POLICY, flux_loss_observable=cov.OBSERVABLE)
        require(all(paired[0][key] == paired[1][key] for key in cov.PAIR_KEYS), f"Unmatched seed: {label}/{seed}")
    plan = {"study": "Covariance loss with uncorrected feedback under rotated test groups.",
            "fold": label, "groups": parent_plan["groups"], "phase": "fno_coarse",
            "parent_plan_sha256": fold.PLAN_SHA, "parent_fold_plan_sha256": parent_hash,
            "coarse_manifest_sha256": suite.sha(manifest), "native_reference_manifest_sha256": suite.sha(reference),
            "extension_driver_sha256": suite.sha(__file__), "shared_driver_sha256": suite.sha(cov.__file__),
            "training_flux_observable": cov.OBSERVABLE, "comparators": comparators, "runs": new_specs,
            "normalization": parent_plan["normalization"], "primary_horizons": [1, 100],
            "checkpoint_selection": "Lowest four-step validation field MSE, including initialization.",
            "feedback": "Uncorrected predictions for all four channels at every step.",
            "loss": "Field MSE + 0.01 times squared horizontal-covariance error divided by squared fold-specific full-flux training SD.",
            "test_scoring": "Full physical flux, origin 99 and horizons 1, 10, 50, 100, five equally weighted regimes.",
            "test_gate": "All three fold-specific checkpoints are locked before held-out evaluation."}
    return plan, training, manifest, parent


def setup(label, manifest, parent, plan):
    require(suite.torch.cuda.is_available(), "A CUDA allocation is required")
    device = suite.torch.device("cuda")
    suite.torch.backends.cudnn.benchmark = False
    suite.torch.set_num_threads(min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", 6))))
    args = SimpleNamespace(fold=label, coarse_manifest=ROOT / "data_full/manifest.json", output=parent)
    # This constructs the original rotated-fold catalog and verifies its already-frozen plan.
    protocol, catalog, provenance, _ = fold.get_plan(args, manifest, device)
    old_effective = provenance["effective_phase_protocol_sha256"]
    protocol["optimization"].update(flux_loss_observable=cov.OBSERVABLE, lambda_policy=cov.POLICY)
    provenance.update(suite.provenance(catalog, protocol, fold.PROTOCOL, device))
    provenance.update(extension_driver_sha256=plan["extension_driver_sha256"],
                      shared_driver_sha256=plan["shared_driver_sha256"],
                      parent_fold_plan_sha256=plan["parent_fold_plan_sha256"],
                      parent_effective_phase_protocol_sha256=old_effective)
    return protocol, catalog, device, provenance


def train(seed, out, plan, controls, budget, setting):
    name = f"flux_seed{seed}"
    spec = plan["runs"][name]
    path = out / "principal" / name
    protocol, catalog, device, provenance = setting
    suite.seed_all(seed)
    initial = suite.create_model(catalog, protocol, device, spec)
    require(not initial.project_mean_uy and suite.state_sha(initial) == controls[name]["initialization_sha256"],
            f"Initial model differs from fold-matched control: {name}")
    del initial
    validation = suite.fixed_validation_data(catalog, protocol)
    require(len(validation) == 200, "Unexpected validation set size")
    with patch.object(suite, "losses", cov.training_losses):
        summary = suite.train_run(path, spec, catalog, protocol, provenance, device, budget, validation, 2)
    require(summary["status"] == "complete", f"Partial training at {summary['steps_completed']} updates: {name}")
    fold.verify_training(path, spec, summary)
    digest = cov.checked_training(path, spec, controls[name])
    return {"run": name, "best_checkpoint_sha256": digest, "steps_completed": summary["steps_completed"]}


def test(out, parent, plan, controls, budget, setting):
    protocol, catalog, device, _ = setting
    principal = out / "principal"
    check = {name: cov.checked_training(principal / name, spec, controls[name]) for name, spec in plan["runs"].items()}
    fold.freeze(out / "test_gate.json", {"all_phase_runs_complete": True, "phase_run_count": len(check),
                "principal_plan_sha256": suite.sha(out / "principal_run_plan.json"),
                "checkpoints": check, "new_tests_after_all_training": True})
    endpoints = {}
    for name, digest in check.items():
        path = principal / name
        metrics = suite.evaluate(path, catalog, protocol, device, budget, split="test", save_fields=True)
        ref = parent / "principal" / name
        control = fold.read(ref / "test_metrics.json")
        require(all(metrics[key] == control[key] for key in ("manifest_sha256", "reference_manifest_sha256",
                    "split", "origin", "horizons", "autoregressive_field_updates", "field_nrmse_definition", "w1_definition", "flux_definition"))
                and metrics["checkpoint_sha256"] == digest, f"Test procedure changed: {name}")
        cov.base.check_selected_fields(path / "test_selected_fields.npz", ref / "test_selected_fields.npz")
        endpoints[name] = {str(h): metrics["macro_by_horizon"][str(h)]["model"] for h in (1, 100)}
    complete = {"completed_training_runs": 3, "completed_test_runs": 3}
    suite.atomic_json(out / "study_summary.json", {**complete, "status": "complete", "fold": plan["fold"],
                      "phase": "fno_coarse", "training_flux_observable": cov.OBSERVABLE,
                      "weight": 0.01, "project_mean_uy": False, "steps_per_seed": 60700,
                      "primary_horizons": [1, 100], "by_run_primary_horizons": endpoints,
                      "by_run": {name: result["100"] for name, result in endpoints.items()}})
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=sorted(fold.fold_data.FOLDS), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze-plan", action="store_true")
    group.add_argument("--train-seed", type=int, choices=fold.SEEDS)
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    out = OUT / args.fold
    plan, controls, manifest, parent = design(args.fold)
    plan_path = out / "principal_run_plan.json"
    if args.freeze_plan:
        with cov.lock(out / ".plan.lock"):
            fold.freeze(plan_path, plan)
        print(f"{plan_path}: {suite.sha(plan_path)}")
        return
    require(fold.read(plan_path) == plan, "Frozen design differs")
    worker = "evaluation" if args.evaluate else f"train_{args.train_seed}"
    worker_dir = out / "workers" / worker
    status = out / "status.json" if args.evaluate else worker_dir / "status.json"
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, suite.signal_stop)
    with cov.lock(worker_dir / ".worker.lock"):
        require(os.environ.get("SLURM_JOB_ID", "").isdecimal() and int(os.environ["GPU_JOB_BUDGET_SECONDS"]) > 0,
                "Run from a budgeted HPC3 Slurm job")
        require(not status.exists() or fold.read(status)["status"] != "complete", "Worker already complete")
        budget = suite.AllocationBudget(worker_dir / "gpu_budget_ledger.json", fold.GPU_SECONDS)
        suite.atomic_json(status, {"status": worker, "job_id": budget.job_id, "fold": args.fold})
        try:
            setting = setup(args.fold, manifest, parent, plan)
            if args.evaluate:
                result = test(out, parent, plan, controls, budget, setting)
            else:
                result = train(args.train_seed, out, plan, controls, budget, setting)
            suite.atomic_json(status, {**result, "status": "complete", "job_id": budget.job_id, "fold": args.fold})
        except Exception as error:
            suite.atomic_json(status, {"status": "interrupted" if suite.STOP_REQUESTED else "failed",
                                       "job_id": budget.job_id, "error": str(error), "fold": args.fold})
            raise
        finally:
            budget.save()


if __name__ == "__main__":
    main()
