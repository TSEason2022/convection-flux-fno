"""Summarize project GPU allocations and the wall timers saved by the experiments.

Run at the project root. To update the scheduler snapshot on HPC3, pass --refresh.
From an authenticated laptop, add --ssh-host USER@HPC3 --control-path SOCKET.
Without --refresh the calculation uses the previously saved Slurm records.
"""

import argparse
import csv
import io
import json
import os
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path


EXTENSIONS = {
    "rb-coarse-lambda0p1": "coarse_flux_0p1",
    "rb-official-well": "official_well_baseline",
    "rb-x-corrected0p1": "corrected_0p1",
    "rb-x-fold01": "fold_01",
    "rb-x-fold23": "fold_23",
    "rb-x-probes": "rollout_probes_and_checkpoint_selection",
    "rb-x-solenoidal": "project_velocity",
}
COLUMNS = "JobIDRaw JobName State ExitCode Submit Start End ElapsedRaw TimelimitRaw ReqTRES AllocTRES".split()
FORMAT = "JobIDRaw,JobName%80,State%40,ExitCode,Submit,Start,End,ElapsedRaw,TimelimitRaw,ReqTRES%160,AllocTRES%160"


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def slurm_snapshot(args, parent_jobs):
    def query(*filters):
        cmd = ["sacct", "-X", "-n", "-P", *filters, "--format=" + FORMAT]
        if args.ssh_host:
            ssh = ["ssh", "-o", "BatchMode=yes"]
            if args.control_path:
                ssh.extend(["-S", str(args.control_path.expanduser())])
            cmd = ssh + [args.ssh_host, shlex.join(cmd)]
        return subprocess.check_output(cmd, text=True, timeout=60)

    # Search by stable job names as well as known IDs so retries and jobs killed
    # before creating local markers still appear in accounting.
    text = query("-j", ",".join(sorted(parent_jobs)))
    text += query("-S", "2026-11-15", "--name=" + ",".join(EXTENSIONS))
    by_id = {}
    for row in csv.DictReader(io.StringIO(text), fieldnames=COLUMNS, delimiter="|"):
        job = row["JobIDRaw"]
        if not job.isdecimal() or row.get("AllocTRES") is None:
            raise ValueError(f"Malformed allocation row: {row}")
        if job in by_id and by_id[job] != row:
            raise ValueError(f"Conflicting scheduler rows for {job}")
        by_id[job] = row
    missing = set(parent_jobs) - set(by_id)
    if missing:
        raise ValueError(f"Scheduler accounting unavailable for original job IDs {sorted(missing)}")
    return {"collected_utc": datetime.now(timezone.utc).isoformat(), "columns": FORMAT,
            "records": list(by_id.values())}


def gpu_count(tres):
    parts = dict(item.split("=", 1) for item in tres.split(",") if "=" in item)
    # Some clusters publish both a generic GPU count and a count per device type.
    if "gres/gpu" in parts:
        return int(parts["gres/gpu"])
    return sum(int(value) for key, value in parts.items() if key.startswith("gres/gpu:"))


def allocations(snapshot, parent_jobs):
    result = {}
    for r in snapshot["records"]:
        job = r["JobIDRaw"]
        if job in result:
            raise ValueError(f"Duplicate job ID {job} in scheduler snapshot")
        task = parent_jobs[job] if job in parent_jobs else EXTENSIONS[r["JobName"]]
        started = r["Start"] not in ("", "Unknown", "None")
        ended = r["End"] not in ("", "Unknown", "None")
        elapsed = int(r["ElapsedRaw"])
        gpus = gpu_count(r["AllocTRES"])
        if elapsed and (not started or not gpus):
            raise ValueError(f"Cannot determine billable GPU allocation time for {job}")
        wait = None
        if started and r["Submit"] not in ("", "Unknown", "None"):
            wait = (datetime.fromisoformat(r["Start"]) - datetime.fromisoformat(r["Submit"])).total_seconds()
        result[job] = {"task": task, "state": r["State"], "exit_code": r["ExitCode"], "finished": ended,
                       "allocated_gpus": gpus, "actual_gpu_seconds": elapsed * gpus,
                       "queue_seconds_before_start": wait,
                       "granted_gpu_seconds_limit": int(r["TimelimitRaw"]) * 60 * gpu_count(r["ReqTRES"])}
    return result


def run_timers(principal):
    train = [read(p) for p in sorted(principal.glob("*/training_summary.json"))]
    train = [r for r in train if r["status"] == "complete"]
    tests = [read(p) for p in sorted(principal.glob("*/test_metrics.json"))]
    tests = [r for r in tests if r["split"] == "test"]
    return {"completed_training_records": len(train), "test_records": len(tests),
            "training_with_validation_seconds": sum(r["run_seconds"] for r in train) if train else None,
            "test_evaluation_seconds": sum(r["evaluation_seconds"] for r in tests) if tests else None,
            "test_inference_seconds_within_evaluation": sum(r["inference_seconds"] for r in tests) if tests else None}


def components(generated):
    parent = generated / "factorial_study/phases"
    ext = generated / "robustness_extensions"
    paths = {phase: parent / phase for phase in ("fno_coarse", "fno_native")}
    paths.update({key: ext / key for key in ("corrected_0p1", "fold_01", "fold_23")})
    paths["coarse_flux_0p1"] = generated / "coarse_flux_0p1"
    timers = {name: run_timers(root / "principal") for name, root in paths.items()}
    official = generated / "official_well_baseline/final_summary.json"
    official_summary = read(official) if official.is_file() else {}
    timers["official_well_baseline"] = {"completed_test_windows": official_summary.get("evaluated_windows"),
        "evaluation_seconds_final_invocation": official_summary.get("timing_seconds_this_invocation")}
    shards = [read(p) for p in sorted((ext / "rollout_probes/shards").glob("*.json"))]
    timers["rollout_probes_and_checkpoint_selection"] = {"recorded_probe_shards": len(shards),
        "probe_evaluation_seconds": sum(r["duration_seconds"] for r in shards) if shards else None,
        "checkpoint_selection_complete": (ext / "checkpoint_selection/results.json").is_file(),
        "checkpoint_selection_separate_duration_seconds": None}
    velocity_path = ext / "project_velocity/status.json"
    velocity = read(velocity_path) if velocity_path.is_file() else {}
    timers["project_velocity"] = {"artifact_status": velocity.get("status"),
                                  "completed_shards": velocity.get("completed_shards"),
                                  "separate_evaluation_seconds": None}
    return timers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, default=Path("generated"))
    parser.add_argument("--snapshot", type=Path, help="Raw scheduler records; default under report_analysis")
    parser.add_argument("--output", type=Path, help="Summary JSON; default under report_analysis")
    parser.add_argument("--refresh", action="store_true", help="Collect fresh read-only Slurm accounting")
    parser.add_argument("--ssh-host", help="Optional HPC3 SSH destination for --refresh")
    parser.add_argument("--control-path", type=Path, help="Optional SSH control socket for --refresh")
    args = parser.parse_args()
    dest = args.generated / "report_analysis"
    snapshot_path = args.snapshot or dest / "slurm_gpu_snapshot.json"
    output_path = args.output or dest / "experiment_compute.json"
    original = read(args.generated / "factorial_study/submission_history.json")
    parent_jobs = {job: "prior_pilots_staging_and_smokes" for job in original["prior_job_ids"]}
    for run in original["submissions"]:
        if run.get("job_id") and run["kind"] == "production":
            parent_jobs[run["job_id"]] = "original_24"
    if args.refresh:
        save(snapshot_path, slurm_snapshot(args, parent_jobs))
    snapshot = read(snapshot_path)
    jobs = allocations(snapshot, parent_jobs)
    total = sum(r["actual_gpu_seconds"] for r in jobs.values())
    finished = sum(r["actual_gpu_seconds"] for r in jobs.values() if r["finished"])
    task_usage = {}
    for task in sorted({r["task"] for r in jobs.values()}):
        rows = [r for r in jobs.values() if r["task"] == task]
        task_usage[task] = {"allocation_count": len(rows), "all_allocations_finished": all(r["finished"] for r in rows),
                            "actual_gpu_hours": sum(r["actual_gpu_seconds"] for r in rows) / 3600}
    summary = {"scheduler_snapshot_utc": snapshot["collected_utc"], "jobs": jobs,
               "actual_gpu_hours_as_of_snapshot": total / 3600,
               "gpu_hours_of_finished_allocations": finished / 3600,
               "actual_use_by_task": task_usage,
               "application_seconds": components(args.generated),
               "interpretation": [
                   "GPU hours count ElapsedRaw times allocated GPUs once per independent Slurm allocation (including failed attempts). Queue waits and unused time limits are excluded.",
                   "Application seconds are elapsed wall timers inside allocations. Training includes its validation and checkpointing. Test inference is part of test evaluation. Do not add these timers to allocated GPU hours.",
                   "Application timers cover locally available results; null means unrecorded. Official timing covers the final invocation including input checks. Probe timings cover individual shards. Checkpoint selection shares the probes allocation.",
               ]}
    save(output_path, summary)
    print(f"{len(jobs)} allocations, {total:.0f} GPU-seconds as of {snapshot['collected_utc']}; {output_path}")


if __name__ == "__main__":
    main()
