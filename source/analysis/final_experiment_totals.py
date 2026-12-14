"""Rebuild the 45-model baseline table and the final GPU ledger from local records."""

import csv
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from all_models_baseline_comparison import PROJECT, SEEDS, agree, model_rows, read, require, test_scores
from experiment_compute import save

GENERATED = PROJECT / "generated"
STUDY = GENERATED / "covariance_flux_0p01"
OUTPUT = GENERATED / "report_analysis"
RECEIPT = (GENERATED / "hpc3_retrieval/covariance_flux_0p01/receipts"
           / "20261206T002937Z-2c1d3b26/retrieval.json")


def append_covariance_models(rows, study, fold, groups):
    controls = {r["seed"]: r for r in rows if r["split"] == fold and r["variant"] == "flux"
                and r["grid"] == "256x64" and r["lambda_flux"] == .01 and not r["mean_flow_correction"]}
    plan_path = study / "principal_run_plan.json"
    plan = read(plan_path)
    gate = read(study / "test_gate.json")
    require(gate["principal_plan_sha256"] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
            and gate["phase_run_count"] == 3 and gate["all_phase_runs_complete"]
            and gate["new_tests_after_all_training"], "Incomplete covariance checkpoint gate")
    require(set(controls) == set(SEEDS), "Missing paired full-flux controls")
    for seed in SEEDS:
        name = f"flux_seed{seed}"
        run = study / "principal" / name
        source = run / "test_metrics.json"
        train, test = read(run / "training_summary.json"), read(source)
        spec = plan["runs"][name]
        require(train["spec"] == spec
                and (spec["seed"], spec["lambda_flux"], spec["project_mean_uy"]) == (seed, .01, False)
                and spec["flux_loss_observable"] == "horizontal_covariance"
                and train["steps_completed"] == spec["steps"] == 60700 and train["status"] == "complete"
                and gate["checkpoints"][name] == test["checkpoint_sha256"] == train["best_checkpoint_sha256"]
                and test["manifest_sha256"] == plan["coarse_manifest_sha256"]
                and test["split"] == "test" and test["origin"] == 99, f"Run identity mismatch: {source}")
        control = controls[seed]
        field, flux = test_scores(test, "model", groups, source)
        persistence_field, persistence_flux = test_scores(test, "persistence", groups, source)
        agree(control["persistence_scaled_flux_w1"], persistence_flux, source)
        agree(control["persistence_field_nrmse"], persistence_field, source)
        rows.append(dict(control, study="fluctuating_flux", model_field_nrmse=field,
                         model_scaled_flux_w1=flux, lower_field_error_than_persistence=field < persistence_field,
                         lower_flux_w1_than_persistence=flux < persistence_flux,
                         lower_flux_w1_than_training_distribution=flux < control["training_distribution_scaled_flux_w1"],
                         source=source.relative_to(PROJECT).as_posix()))


def all_baselines():
    rows = list(model_rows(PROJECT))
    require(len(rows) == 42, "Expected all 42 earlier training runs")
    append_covariance_models(rows, STUDY, "original", [8, 9])
    require(len({r["source"] for r in rows}) == len(rows) == 45, "Expected 45 unique held-out tests")
    return rows


def final_ledger():
    prior_source = OUTPUT / "experiment_compute.json"
    prior = read(prior_source)
    jobs = {}
    for job, row in prior["jobs"].items():
        require(row["finished"] and row["allocated_gpus"] == 1, f"Unexpected prior allocation {job}")
        jobs[job] = dict(task=row["task"], state=row["state"], exit=row["exit_code"],
                         gpu_seconds=row["actual_gpu_seconds"], source=prior_source.relative_to(PROJECT).as_posix())
    prior_seconds = sum(job["gpu_seconds"] for job in jobs.values())
    agree(prior_seconds / 3600, prior["actual_gpu_hours_as_of_snapshot"], prior_source)
    receipt = read(RECEIPT)
    allocation = receipt["allocation"]
    require(receipt["group"] == STUDY.name and allocation["ready"]
            and allocation["job_id"] == read(STUDY / "status.json")["job_id"], "Evaluation receipt mismatch")
    workers = allocation["training_accounting"]
    require({r["name"] for r in workers} == {f"rb-covflux-{s}" for s in SEEDS}
            and {r["id"] for r in workers} == set(allocation["training_job_ids"])
            and allocation["job_id"] == allocation["accounting"]["id"],
            "Covariance allocation identities differ")
    for row in [*workers, allocation["accounting"]]:
        job = row["id"]
        require(job not in jobs and row["state"] == "COMPLETED" and row["exit"] == "0:0"
                and int(row["seconds"]) > 0, f"Duplicate or incomplete single-GPU allocation {job}")
        jobs[job] = dict(task=row.get("name", "rb-covflux-eval"), state=row["state"], exit=row["exit"],
                         gpu_seconds=int(row["seconds"]), source=RECEIPT.relative_to(PROJECT).as_posix())
    require(len(jobs) == 20, "Expected 16 previous and four covariance-loss allocations")
    total = sum(job["gpu_seconds"] for job in jobs.values())
    return dict(command=".venv/bin/python -B source/analysis/final_experiment_totals.py",
                definition="Elapsed scheduler seconds per independent single-A30 allocation. Includes pilots, "
                           "unsuccessful attempts, evaluation and allocated idle time. Concurrent jobs are counted separately.",
                allocation_count=len(jobs), earlier_gpu_seconds=prior_seconds, covariance_gpu_seconds=total-prior_seconds,
                total_gpu_seconds=total, total_gpu_hours=total/3600, allocations=jobs)


def main():
    rows = all_baselines()
    ledger = final_ledger()
    fields = ("lower_field_error_than_persistence", "lower_flux_w1_than_persistence",
              "lower_flux_w1_than_training_distribution")
    ledger["horizon_100"] = {field: sum(row[field] for row in rows) for field in fields}
    ledger["horizon_100"]["models"] = len(rows)
    ledger["horizon_100"]["table"] = "generated/report_analysis/final_model_baselines.csv"
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", encoding="utf8", newline="", dir=OUTPUT, delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, OUTPUT / "final_model_baselines.csv")
    save(OUTPUT / "final_compute.json", ledger)
    print(f"{len(rows)} models, {ledger['total_gpu_seconds']} GPU-seconds, "
          f"{ledger['allocation_count']} allocations, wins {[ledger['horizon_100'][k] for k in fields]}")


if __name__ == "__main__":
    main()
