"""Accounted real-data smoke checks for every frozen factorial arm and grid.

Run only through submit_factorial.py --smoke; this is execution validation,
not a principal scientific comparison or permission to change the protocol.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from submit_factorial import (LIMIT, MANDATORY_PRIOR, atomic_json, collected_jobs,
                              exclusive, read_json, source_hashes, validate_history)
from train_suite import AllocationBudget
from stage_native import (SMOKE_ROW_ID, complete_manifest, digest_file,
                          verify_cache_row)


def training_source(path):
    manifest = read_json(path)
    if manifest.get("status") == "partial_smoke":
        frozen_path = Path(manifest["source_frozen_manifest"])
        if digest_file(frozen_path) != manifest["source_manifest_sha256"]:
            raise RuntimeError("Partial smoke source metadata identity changed")
        frozen = read_json(frozen_path)
        complete_manifest(frozen, [200, 4, 512, 128])
        record = next(r for r in frozen["trajectories"] if r["id"] == SMOKE_ROW_ID)
        if (manifest.get("n_trajectories") != 1 or manifest.get("trajectories") != [record]
                or manifest.get("source_dataset_hash") != frozen["dataset_hash"]
                or manifest.get("normalization") is not None
                or manifest.get("source_audit_sha256") != frozen["audit_sha256"]
                or any(manifest.get(k) != frozen[k] for k in ("channels", "x", "y"))):
            raise RuntimeError("Partial smoke does not match its one frozen training row")
        selected, _ = verify_cache_row(path.parent, record)
    elif manifest.get("status") == "complete":
        complete_manifest(manifest, [200, 4, 256, 64])
        record = next(r for r in manifest["trajectories"] if r["id"] == SMOKE_ROW_ID)
        selected = path.parent / record["path"]
        if digest_file(selected) != record["sha256"]:
            raise RuntimeError("Coarse smoke training trajectory SHA256 changed")
    else:
        raise RuntimeError("Smoke requires complete coarse data or an explicitly verified partial native smoke")
    if record["split"] != "train" or record["group_id"] != 0 or float(record["rayleigh"]) != 1e6:
        raise RuntimeError("Smoke source is not the fixed declared TRAIN row")
    if not selected.is_file():
        raise RuntimeError("Smoke training trajectory missing: " + str(selected))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coarse-manifest", type=Path, required=True)
    parser.add_argument("--native-manifest", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prior-job", action="append", default=[])
    args = parser.parse_args()
    ident = os.environ.get("SLURM_JOB_ID", "")
    if not ident.isdigit() or not os.environ.get("RBFACTORIAL_SUBMISSION_TOKEN"):
        raise RuntimeError("Smoke must run in a recorded helper allocation")
    root = args.output.resolve()
    history = read_json(root / "submission_history.json")
    validate_history(history, root)
    project = args.protocol.resolve().parents[1]
    hashes = source_hashes(project)
    if hashes != history["source_hashes"]:
        raise RuntimeError("Submitted smoke sources changed")
    protocol = read_json(args.protocol)
    destination = root / "smoke" / ("job_" + ident)
    destination.mkdir(parents=True, exist_ok=True)
    prior = set(collected_jobs(history, read_json(root / "gpu_budget_ledger.json"), args.prior_job))
    prior.update(MANDATORY_PRIOR)
    prior.discard(ident)
    child = None

    def terminate(signum=signal.SIGTERM, frame=None):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                pass  # Scheduler owns final cleanup; do not issue SIGKILL.
        raise RuntimeError("Smoke interrupted or allocation budget exhausted")

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    with exclusive(root / ".suite.lock"):
        budget = AllocationBudget(root / "gpu_budget_ledger.json", LIMIT,
                                  prior_jobs=sorted(prior, key=int))
        checks = {}
        try:
            for phase in protocol["phases"]:
                manifest = args.native_manifest if phase["resolution"] == [512, 128] else args.coarse_manifest
                data = training_source(manifest)
                for arm in phase["variants"]:
                    if budget.should_stop(120):
                        terminate()
                    name = phase["id"] + "/" + arm
                    output = destination / phase["id"] / arm
                    command = [sys.executable, "-u", str(project / "factorial_study/train_suite.py"),
                               "--protocol", str(args.protocol), "--smoke-test", "--phase", phase["id"],
                               "--smoke-arm", arm, "--smoke-data", str(data),
                               "--coarse-manifest", str(args.coarse_manifest), "--native-manifest", str(args.native_manifest),
                               "--output", str(output), "--device", "cuda", "--workers", "0"]
                    for prior_id in sorted(prior, key=int):
                        command.extend(["--prior-job", prior_id])
                    print("REAL_DATA_FACTORIAL_SMOKE " + name, flush=True)
                    child = subprocess.Popen(command, start_new_session=True)
                    while child.poll() is None:
                        budget.save()
                        if budget.should_stop(120):
                            terminate()
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            continue
                    if child.returncode:
                        raise RuntimeError("Smoke child failed: " + name + " exit=" + str(child.returncode))
                    result = read_json(output / "smoke_result.json")
                    if result.get("status") != "PASS":
                        raise RuntimeError("Smoke failed: " + name)
                    checks[name] = result
            summary = {"status": "PASS", "evidence": "Real-data execution checks only; not scientific training results",
                       "slurm_job_id": ident, "source_hashes": hashes, "checks": checks,
                       "allocation_accounting": "Whole one-GPU allocation counted once in shared submission history and ledger",
                       "allocated_gpu_seconds_total": budget.used,
                       "native_data_scope": "one frozen-hash TRAIN trajectory; explicitly partial smoke",
                       "full_native_dataset_ready_for_production": False}
            atomic_json(destination / "all_smokes_summary.json", summary)
            print("ALL_FACTORIAL_SMOKES_PASS " + ident, flush=True)
        except BaseException as exc:
            atomic_json(destination / "failure.json", {"status": "failed", "error": repr(exc),
                        "checks_completed": list(checks), "slurm_job_id": ident})
            raise
        finally:
            budget.save()


if __name__ == "__main__":
    main()
