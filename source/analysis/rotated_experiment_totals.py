"""Extend the 45-model inventory with two completed, receipt-verified covariance triads."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from all_models_baseline_comparison import PROJECT, SEEDS, read, require
from experiment_compute import save
from final_experiment_totals import all_baselines, append_covariance_models, final_ledger

ROTATIONS = Path("generated/covariance_flux_rotations")
FOLDS = {"fold_01": [0, 1], "fold_23": [2, 3]}


def receipt_for_fold(root, fold):
    group = f"covariance_flux_rotations_{fold}"
    directory = root / "generated/hpc3_retrieval" / group / "receipts"
    state = read(root / ROTATIONS / fold / "status.json")
    receipts = []
    for path in sorted(directory.glob("*/retrieval.json")):
        receipt = read(path)
        alloc = receipt["allocation"]
        if (receipt["group"] == group and str(alloc["job_id"]) == str(state["job_id"])
                and alloc["ready"] and not alloc.get("partial_receipt")
                and not receipt.get("conflicting_project_paths")
                and len(alloc.get("training_job_ids", [])) == len(SEEDS)):
            receipts.append(path)
    require(receipts, f"No complete retrieval receipt for {fold} and job {state['job_id']}")
    hashes = {read(path)["remote_manifest_sha256"] for path in receipts}
    require(len(hashes) == 1, f"Conflicting inventories for {fold} and job {state['job_id']}")
    path = receipts[-1]
    remote = (path.parent / "REMOTE_SHA256.txt").read_bytes()
    require(remote == (path.parent / "LOCAL_SHA256.txt").read_bytes()
            and hashlib.sha256(remote).hexdigest() in hashes, f"Invalid manifest for {path}")
    return path


def accounting_for_fold(fold, allocations):
    receipt = receipt_for_fold(PROJECT, fold)
    alloc = read(receipt)["allocation"]
    workers = alloc["training_accounting"]
    require(len(workers) == len(set(alloc["training_job_ids"])) == len(SEEDS)
            and {r["id"] for r in workers} == set(alloc["training_job_ids"])
            and alloc["accounting"]["id"] == alloc["job_id"], f"Unmatched Slurm accounting in {fold}")
    for row in [*workers, alloc["accounting"]]:
        job = row["id"]
        require(job not in allocations and row["state"] == "COMPLETED" and row["exit"] == "0:0"
                and int(row["seconds"]) > 0, f"Duplicate or incomplete allocation {job}")
        tres = dict(item.split("=", 1) for item in row["alloc_tres"].split(","))
        require(tres.get("gres/gpu") == "1", f"Expected a single GPU in Slurm allocation {job}")
        allocations[job] = dict(task=row["name"], state=row["state"], exit=row["exit"],
                                gpu_seconds=int(row["seconds"]), allocated_tres=row["alloc_tres"],
                                source=receipt.relative_to(PROJECT).as_posix())


def historical_cluster_inputs():
    """Read the checksummed 45-fit release inputs on the reporting node."""
    folder = PROJECT / "generated/report_analysis"
    table = folder / "final_model_baselines.csv"
    old_ledger = folder / "final_compute.json"
    for path, sha in ((table, "7f53588e1aa7dbf4ac5b88b266ee1edad3ed0abcfcd79dfdb3baf6e2a8388ee8"),
                      (old_ledger, "a1a5c02492bc43c17aed3958989e711b01bc3ab61a1ca551d6daf2217094a1ca")):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, f"Unexpected historical input {path}")
    with table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in row:
            if key in ("seed", "steps_trained", "horizon"):
                row[key] = int(row[key])
            elif key == "mean_flow_correction" or key.startswith("lower_"):
                require(row[key] in ("True", "False"), f"Invalid truth value in {key}")
                row[key] = row[key] == "True"
            elif key not in ("study", "split", "grid", "test_groups", "variant", "source"):
                row[key] = float(row[key])
    return rows, read(old_ledger)


def scheduler_accounting(fold, allocations, output):
    submission = read(PROJECT / ROTATIONS / fold / "submission.json")
    jobs = {r["job_id"]: r for r in submission["jobs"]}
    require(len(jobs) == 4, "Expected three training jobs and a held-out test")
    fmt = "JobIDRaw,JobName%80,State%45,ExitCode,ElapsedRaw,AllocTRES%200,NodeList%100"
    command = ["sacct", "-X", "-n", "-P", "-j", ",".join(jobs), "--format=" + fmt]
    raw = subprocess.check_output(command, text=True)
    keys = ("id", "name", "state", "exit", "seconds", "alloc_tres", "node")
    rows = [dict(zip(keys, line.split("|"))) for line in raw.splitlines() if line.strip()]
    require({r["id"] for r in rows} == set(jobs) and len(rows) == len(jobs), f"Missing Slurm results: {fold}")
    output.mkdir(exist_ok=True, parents=True)
    path = output / (fold + "_sacct.json")
    for r in rows:
        job = r["id"]
        tres = dict(item.split("=", 1) for item in r["alloc_tres"].split(","))
        require(job not in allocations and r["name"] == jobs[job]["name"] and tres.get("gres/gpu") == "1"
                and r["state"] == "COMPLETED" and r["exit"] == "0:0" and int(r["seconds"]) > 0,
                f"Unverified allocation {job}: {r}")
        allocations[job] = dict(task=r["name"], state=r["state"], exit=r["exit"],
                                gpu_seconds=int(r["seconds"]), allocated_tres=r["alloc_tres"],
                                source=path.relative_to(PROJECT).as_posix())
    save(path, {"fold": fold, "command": command, "accounting": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", choices=FOLDS, nargs="+", default=list(FOLDS))
    parser.add_argument("--cluster", action="store_true", help="Read live Slurm accounting on HPC3 and the frozen 45-model inventory.")
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds):
        parser.error("Each selected fold must be unique")
    rows, ledger = historical_cluster_inputs() if args.cluster else (all_baselines(), final_ledger())
    output = PROJECT / ROTATIONS / ("cluster_release" if args.cluster else "analysis")
    allocations = ledger["allocations"]
    earlier = ledger["total_gpu_seconds"]
    for fold in args.folds:
        groups = FOLDS[fold]
        append_covariance_models(rows, PROJECT / ROTATIONS / fold, fold, groups)
        if args.cluster:
            scheduler_accounting(fold, allocations, output)
        else:
            accounting_for_fold(fold, allocations)
    require(len(rows) == len({r["source"] for r in rows}) == 45 + len(SEEDS)*len(args.folds),
            "Incomplete or duplicated held-out tests")
    total = sum(job["gpu_seconds"] for job in allocations.values())
    output.mkdir(exist_ok=True, parents=True)
    table = output / "all_model_baselines.csv"
    fields = ("lower_field_error_than_persistence", "lower_flux_w1_than_persistence",
              "lower_flux_w1_than_training_distribution")
    wins = {field: sum(row[field] for row in rows) for field in fields}
    ledger.update(command=".venv/bin/python -B source/analysis/rotated_experiment_totals.py --folds " + " ".join(args.folds)
                          + (" --cluster" if args.cluster else ""),
                  included_rotation_folds=args.folds,
                  definition="Elapsed Slurm seconds for unique single-GPU allocations. Includes earlier pilots, "
                             "failed attempts and evaluations. Concurrent allocations are counted separately.",
                  allocation_count=len(allocations), prior_45_model_ledger_gpu_seconds=earlier,
                  added_rotation_gpu_seconds=total-earlier, total_gpu_seconds=total, total_gpu_hours=total/3600,
                  horizon_100=dict(wins, models=len(rows), table=table.relative_to(PROJECT).as_posix()))
    with NamedTemporaryFile(mode="w", encoding="utf8", newline="", dir=output, delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, table)
    save(output / "compute.json", ledger)
    print(f"{len(rows)} models, {len(allocations)} allocations, {total} GPU-seconds")
    print(json.dumps(ledger["horizon_100"], indent=2))


if __name__ == "__main__":
    main()
