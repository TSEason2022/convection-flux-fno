"""Fail-closed Slurm submission and resume accounting for the authorized factorial study.

Archived implementation. Job IDs are aliases. Use train.py for local training.
The submission history survives even a controller failure before its first save.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

LIMIT = 216000
SCHEDULER_TERMINATION_RESERVE = 120  # HPC3 KillWait=60s; retain another 60s margin.
MANDATORY_PRIOR = ("10000001", "10000002", "10000003", "10000004", "10000006", "10000007")
PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "generated/factorial_study"
NATIVE = PROJECT / "data_native_metadata/manifest.json"
TERMINAL = {"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path):
    return json.loads(Path(path).read_text())


def job_id(value):
    value = str(value)
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise RuntimeError("Expected a plain, non-array Slurm job ID: " + value)
    return value


def finite_seconds(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise RuntimeError("Invalid elapsed allocation time")
    return math.ceil(value)


def command(argv):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=45)
    if result.returncode:
        raise RuntimeError("Command failed: " + repr(argv) + "\n" + result.stderr.strip())
    return result.stdout


@contextlib.contextmanager
def exclusive(path):
    with Path(path).open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another submission/controller owns " + str(path)) from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def source_hashes(project):
    paths = ["protocol.json", "train_suite.py", "models.py", "train.sbatch", "submit_factorial.py", "stage_native.py", "acquire_native.py", "smoke.sbatch", "smoke_suite.py"]
    return {name: hashlib.sha256((Path(project) / "factorial_study" / name).read_bytes()).hexdigest() for name in paths}


def check_protocol(path):
    protocol = read_json(path)
    budget = protocol["budget"]
    if budget["total_gpu_seconds"] != LIMIT or budget["total_gpu_hours"] != 60:
        raise RuntimeError("This helper only permits the authorized cumulative 216000-second limit")
    return protocol


def validate_scope(args):
    if args.project.resolve() != PROJECT.resolve() or args.output.resolve() != OUTPUT.resolve():
        raise RuntimeError("This cumulative authorization is pinned to the canonical project/output; an alternative directory cannot reset accounting")


def initial_history(output):
    return {"schema_version": 1, "limit_seconds": LIMIT, "output": str(Path(output).resolve()),
            "prior_job_ids": list(MANDATORY_PRIOR), "jobs": {}, "submissions": [],
            "consumed_high_watermark_seconds": 0}


def validate_history(history, output):
    if history.get("schema_version") != 1 or history.get("limit_seconds") != LIMIT:
        raise RuntimeError("Submission history budget/schema differs; refusing reset")
    if history.get("output") != str(Path(output).resolve()):
        raise RuntimeError("Output directory differs from immutable submission history")
    if not isinstance(history.get("jobs"), dict) or not isinstance(history.get("submissions"), list):
        raise RuntimeError("Malformed submission history")


def collected_jobs(history, ledger, extra):
    ids = set(MANDATORY_PRIOR) | set(map(job_id, extra))
    ids.update(map(job_id, history.get("prior_job_ids", [])))
    ids.update(map(job_id, history["jobs"]))
    for entry in history["submissions"]:
        if entry.get("job_id"):
            ids.add(job_id(entry["job_id"]))
        ids.update(map(job_id, entry.get("prior_job_ids", [])))
    if ledger is not None:
        if ledger.get("limit_seconds") != LIMIT:
            raise RuntimeError("Controller ledger limit differs; refusing budget reset")
        if not isinstance(ledger.get("jobs"), dict):
            raise RuntimeError("Malformed GPU ledger")
        ids.update(map(job_id, ledger["jobs"]))
    return sorted(ids, key=int)


def parse_accounting(text, requested):
    records = {}
    for line in text.splitlines():
        cells = line.strip().split("|")
        if len(cells) < 6 or cells[0] not in requested:
            continue  # Excludes batch/extern step records to avoid double counting.
        ident, state, elapsed, tres, start, end = cells[:6]
        if ident in records:
            raise RuntimeError("Ambiguous sacct allocation records for " + ident)
        state = state.split()[0].rstrip("+")
        if state not in TERMINAL:
            raise RuntimeError("Prior job is not terminal in sacct: " + ident + " " + state)
        seconds = finite_seconds(elapsed)
        values = dict(item.split("=", 1) for item in tres.split(",") if "=" in item)
        count = int(values.get("gres/gpu", "0"))
        if count != 1:
            never_started = seconds == 0 and count == 0 and start in ("", "Unknown", "None")
            if not never_started:
                raise RuntimeError("Expected one allocated GPU or an unstarted zero-use job: " + ident)
        if count == 1 and (start in ("", "Unknown", "None") or end in ("", "Unknown", "None")):
            raise RuntimeError("Incomplete terminal accounting timestamps for " + ident)
        records[ident] = {"sacct_elapsed_seconds": seconds, "gpu_count": count,
                          "state": state, "start": start, "end": end, "alloc_tres": tres}
    missing = set(requested) - records.keys()
    if missing:
        raise RuntimeError("Authoritative sacct accounting missing for: " + ", ".join(sorted(missing)))
    return records


def reconcile(history, ledger, extra=(), run=command):
    ids = collected_jobs(history, ledger, extra)
    active = run(["squeue", "--noheader", "--user=" + getpass.getuser(), "--format=%i|%T"])
    for line in active.splitlines():
        parts = line.strip().split("|")
        if parts[0] in ids:
            raise RuntimeError("Prior study job remains active: " + line.strip())
    output = run(["sacct", "--noheader", "--parsable2", "--allocations", "--jobs=" + ",".join(ids),
                  "--format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End"])
    records = parse_accounting(output, set(ids))
    for ident, record in records.items():
        old = finite_seconds(history["jobs"].get(ident, {}).get("credited_seconds", 0))
        logged = finite_seconds((ledger or {}).get("jobs", {}).get(ident, {}).get("allocated_seconds", 0))
        record["credited_seconds"] = max(record["sacct_elapsed_seconds"], old, logged)
        record["reconciled_at"] = now()
    total = max(sum(record["credited_seconds"] for record in records.values()),
                finite_seconds(history.get("consumed_high_watermark_seconds", 0)),
                finite_seconds((ledger or {}).get("allocated_gpu_seconds", 0)))
    remaining_minutes = max(0, (LIMIT - total - SCHEDULER_TERMINATION_RESERVE) // 60)
    history.update(jobs=records, prior_job_ids=ids, consumed_high_watermark_seconds=total,
                   last_reconciled_at=now())
    return total, remaining_minutes, ids


def trainer_arguments(args, ids):
    result = ["--protocol", str(args.project / "factorial_study/protocol.json"),
              "--coarse-manifest", str(args.coarse_manifest),
              "--output", str(args.output), "--device", "cuda", "--workers", "2"]
    for ident in ids:
        result.extend(["--prior-job", ident])
    return result


def sbatch_arguments(args, minutes, token, ids):
    if minutes < 1:
        raise RuntimeError("Less than one whole minute remains; submission refused")
    result = ["sbatch", "--parsable", "--job-name=rbfactorial-" + token,
            "--partition=gpu", "--account=" + os.environ.get("SLURM_ACCOUNT", "unconfigured"), "--nodes=1", "--ntasks=1",
            "--cpus-per-task=8", "--gres=gpu:A30:1", "--mem=64G", "--time=" + str(minutes),
            "--tmp=128G", "--constraint=fastscratch",
            "--no-requeue", "--signal=B:TERM@120", "--open-mode=append",
            "--chdir=" + str(args.project),
            "--output=" + str(args.output / "logs/study-%j.out"),
            "--error=" + str(args.output / "logs/study-%j.err"),
            "--export=ALL,GPU_JOB_BUDGET_SECONDS=" + str(minutes * 60) + ",RBFACTORIAL_SUBMISSION_TOKEN=" + token,
            ]
    if args.dependency:
        result.append("--dependency=afterok:" + job_id(args.dependency))
    script = "smoke.sbatch" if args.smoke else "train.sbatch"
    return [*result, str(args.project / "factorial_study" / script), str(args.output),
            str(args.native_manifest.parent), str(args.coarse_manifest), *trainer_arguments(args, ids)]


def successful_smoke(history, args, hashes):
    """Require a terminal, source-identical, complete real-data smoke allocation."""
    protocol = check_protocol(args.project / "factorial_study/protocol.json")
    expected = {p["id"] + "/" + arm for p in protocol["phases"] for arm in p["variants"]}
    for entry in reversed(history["submissions"]):
        if entry.get("kind") != "smoke" or entry.get("status") != "submitted":
            continue
        ident = entry.get("job_id")
        if not ident or history["jobs"].get(ident, {}).get("state") != "COMPLETED":
            continue
        path = args.output / "smoke" / ("job_" + ident) / "all_smokes_summary.json"
        if not path.is_file():
            continue
        summary = read_json(path)
        checks = summary.get("checks", {})
        if (summary.get("status") == "PASS" and summary.get("slurm_job_id") == ident
                and summary.get("source_hashes") == hashes
                and set(checks) == expected
                and all(value.get("status") == "PASS" for value in checks.values())):
            return ident
    raise RuntimeError("Production requires a COMPLETED, source-identical, all-arm/all-grid real-data smoke; use --smoke first")


def submit(args):
    validate_scope(args)
    args.output.mkdir(parents=True, exist_ok=True)
    history_path = args.output / "submission_history.json"
    with exclusive(args.output / ".submission.lock"), exclusive(args.output / ".suite.lock"):
        check_protocol(args.project / "factorial_study/protocol.json")
        history = read_json(history_path) if history_path.exists() else initial_history(args.output)
        validate_history(history, args.output)
        hashes = source_hashes(args.project)
        changed_sources = bool(history.get("source_hashes") and history["source_hashes"] != hashes)
        production_frozen = history.get("production_source_hashes") or any(
            entry.get("kind", "production") == "production" for entry in history["submissions"])
        if changed_sources and (production_frozen or not args.smoke or not args.revise_smoke_sources):
            raise RuntimeError("Submitted source/protocol changed; production is immutable, or use an explicit audited pre-production smoke revision")
        if changed_sources and not args.source_revision_reason.strip():
            raise RuntimeError("A pre-production smoke source revision requires --source-revision-reason")
        unresolved = [s for s in history["submissions"] if s["status"] in ("submission_pending", "submission_uncertain")]
        if unresolved:
            raise RuntimeError("Unresolved submission intent; inspect scheduler for job name " + unresolved[0]["job_name"]
                               + "; then attach its ID using --recover-job ID. Do not reset history.")
        ledger_path = args.output / "gpu_budget_ledger.json"
        ledger = read_json(ledger_path) if ledger_path.exists() else None
        consumed, minutes, ids = reconcile(history, ledger, args.prior_job)
        if args.smoke:
            minutes = min(minutes, args.smoke_max_minutes)
        else:
            passed_smoke = successful_smoke(history, args, hashes)
            if args.dependency and args.dependency != passed_smoke:
                raise RuntimeError("Production dependency must match the validated smoke allocation " + passed_smoke)
            args.dependency = passed_smoke
        if minutes < 1:
            raise RuntimeError("Cumulative budget exhausted (or under one minute remains)")
        token = uuid.uuid4().hex[:12]
        argv = sbatch_arguments(args, minutes, token, ids)
        preview = {"mode": "submit" if args.submit else "dry-run", "kind": "smoke" if args.smoke else "production", "limit_seconds": LIMIT,
                   "preproduction_smoke_source_revision": changed_sources,
                   "consumed_gpu_seconds": consumed, "allocated_minutes_if_submitted": minutes,
                   "maximum_total_seconds": consumed + minutes * 60, "prior_job_ids": ids,
                   "scheduler_termination_reserve_seconds": SCHEDULER_TERMINATION_RESERVE,
                   "output": str(args.output), "sbatch_argv": argv}
        print(json.dumps(preview, indent=2), flush=True)
        if not args.submit:
            return
        (args.output / "logs").mkdir(parents=True, exist_ok=True)
        if changed_sources:
            history.setdefault("smoke_source_revisions", []).append({"at": now(),
                "old_source_hashes": history["source_hashes"], "new_source_hashes": hashes,
                "reason": args.source_revision_reason.strip(),
                "consumed_gpu_seconds": consumed, "prior_job_ids": ids})
        history["source_hashes"] = hashes
        if not args.smoke:
            history["production_source_hashes"] = hashes
        entry = {"token": token, "job_name": "rbfactorial-" + token, "status": "submission_pending",
                 "kind": "smoke" if args.smoke else "production",
                 "source_hashes": hashes,
                 "created_at": now(), "allocation_minutes": minutes, "prior_job_ids": ids,
                 "scheduler_termination_reserve_seconds": SCHEDULER_TERMINATION_RESERVE,
                 "consumed_before_seconds": consumed, "dependency": args.dependency, "sbatch_argv": argv}
        history["submissions"].append(entry)
        # Write intent BEFORE crossing the external side-effect boundary. A crash can
        # never silently authorize a second allocation; unresolved intents block.
        atomic_json(history_path, history)
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
            entry["sbatch_returncode"] = result.returncode
            entry["sbatch_stdout"] = result.stdout.strip()
            entry["sbatch_stderr"] = result.stderr.strip()
            match = re.fullmatch(r"([1-9][0-9]*)(?:;[^\s;]+)?", result.stdout.strip())
            if match:
                ident = job_id(match.group(1))
                entry.update(job_id=ident, status="submitted", submitted_at=now())
                history["jobs"][ident] = {"credited_seconds": 0, "accounting_pending": True}
                atomic_json(history_path, history)
                print(json.dumps({"submitted_job_id": ident, "history": str(history_path)}), flush=True)
                if result.returncode:
                    raise RuntimeError("sbatch returned nonzero after a job ID; ID retained, inspect scheduler")
            else:
                entry["status"] = "submission_uncertain"
                atomic_json(history_path, history)
                raise RuntimeError("sbatch did not return an unambiguous job ID; intent retained; do not retry blindly")
        except BaseException as exc:
            if entry["status"] == "submission_pending":
                entry.update(status="submission_uncertain", exception=repr(exc))
                atomic_json(history_path, history)
            raise


def recover(args):
    validate_scope(args)
    history_path = args.output / "submission_history.json"
    with exclusive(args.output / ".submission.lock"), exclusive(args.output / ".suite.lock"):
        history = read_json(history_path)
        validate_history(history, args.output)
        pending = [s for s in history["submissions"] if s["status"] in ("submission_pending", "submission_uncertain")]
        if len(pending) != 1:
            raise RuntimeError("Recovery requires exactly one unresolved submission intent")
        ident = job_id(args.recover_job)
        result = command(["sacct", "--noheader", "--parsable2", "--allocations", "--jobs=" + ident,
                          "--format=JobIDRaw,JobName%100,User,Account"])
        rows = [row.split("|") for row in result.splitlines() if row.split("|")[0] == ident]
        if len(rows) != 1 or rows[0][1:4] != [pending[0]["job_name"], getpass.getuser(), os.environ.get("SLURM_ACCOUNT", "unconfigured")]:
            raise RuntimeError("Recovery job does not match pending submission name/user/account")
        pending[0].update(job_id=ident, status="submitted", recovered_at=now())
        history["jobs"].setdefault(ident, {"credited_seconds": 0, "accounting_pending": True})
        atomic_json(history_path, history)
        print(json.dumps({"recovered_job_id": ident, "new_job_submitted": False}))


def verify_launch(args):
    validate_scope(args)
    token = os.environ.get("RBFACTORIAL_SUBMISSION_TOKEN", "")
    ident = job_id(os.environ.get("SLURM_JOB_ID", ""))
    if not token or int(os.environ.get("SLURM_RESTART_COUNT", "0")):
        raise RuntimeError("Only helper-submitted, non-requeued allocations may launch")
    # An immediately scheduled job can start before sbatch returns to the parent.
    for attempt in range(20):
        history = read_json(args.output / "submission_history.json")
        validate_history(history, args.output)
        entries = [s for s in history["submissions"] if s["token"] == token]
        if len(entries) == 1 and entries[0].get("job_id") == ident:
            break
        time.sleep(1)
    else:
        raise RuntimeError("Allocation is not durably recorded in submission history")
    if entries[0]["status"] != "submitted" or entries[0].get("source_hashes", history["source_hashes"]) != source_hashes(args.project):
        raise RuntimeError("Submission status or source hashes differ at launch")
    check_protocol(args.project / "factorial_study/protocol.json")
    if int(os.environ.get("GPU_JOB_BUDGET_SECONDS", "0")) != entries[0]["allocation_minutes"] * 60:
        raise RuntimeError("Per-job budget differs from immutable scheduler request")
    print(json.dumps({"launch_verified": ident, "token": token, "limit_seconds": LIMIT}), flush=True)


if __name__ == "__main__":
    raise SystemExit("This historical launcher uses anonymized job IDs. Use train.py for local training.")
