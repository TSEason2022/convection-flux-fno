"""Restage immutable native data into Slurm-managed TMPDIR; retain metadata in HOME.

Native acquisition and verification run inside the allocated GPU job and count
toward the global 60h cap. Full native arrays stay on node scratch; a bounded,
frozen-hash partial cache in HOME supplies smoke data and seeds later staging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from submit_factorial import LIMIT, MANDATORY_PRIOR, PROJECT, atomic_json, collected_jobs, exclusive, job_id, now, read_json, validate_history

MINIMUM_FREE_BYTES = 65_000_000_000
IDENTITY_FIELDS = ("id", "sha256", "rayleigh", "amplitude", "group_id", "split", "times", "q_native", "q_coarse", "source_url", "source_row")
RAW_HASH_KEY = "raw_arrays_sha256_b_velocity_pressure"
SMOKE_ROW_ID = "ra1e6_amp02_group00"


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def manifest_identity(manifest):
    identity = {"trajectories": [{key: row[key] for key in IDENTITY_FIELDS} for row in manifest["trajectories"]],
                **{key: manifest[key] for key in ("channels", "normalization", "x", "y", "audit_sha256")}}
    return hashlib.sha256(canonical(identity)).hexdigest()


def complete_manifest(manifest, shape):
    if manifest.get("status") != "complete" or manifest.get("group_audit_passed") is not True:
        raise RuntimeError("A complete, group-audited manifest is required")
    if manifest.get("shape_per_trajectory") != shape or len(manifest["trajectories"]) != 250:
        raise RuntimeError("Wrong native/coarse trajectory shape or count")
    if manifest_identity(manifest) != manifest.get("dataset_hash"):
        raise RuntimeError("Manifest dataset identity is not valid")


def counterpart_audit(native, coarse):
    complete_manifest(native, [200, 4, 512, 128])
    complete_manifest(coarse, [200, 4, 256, 64])
    nrows = {row["id"]: row for row in native["trajectories"]}
    crows = {row["id"]: row for row in coarse["trajectories"]}
    if len(nrows) != 250 or nrows.keys() != crows.keys() or native["channels"] != coarse["channels"]:
        raise RuntimeError("Native/coarse trajectory identities or channels differ")
    keys = ("id", "source_url", "source_row", "rayleigh", "prandtl", "amplitude", "group_id", "split", "times", RAW_HASH_KEY, "q_native")
    for ident, row in nrows.items():
        for key in keys:
            if row[key] != crows[ident][key]:
                raise RuntimeError("Native/coarse source counterpart mismatch: " + ident + " / " + key)
    return {"status": "PASS", "trajectories_verified": 250,
            "coarse_dataset_hash": coarse["dataset_hash"], "native_dataset_hash": native["dataset_hash"],
            "verified_fields": list(keys), "evidence": "computed source identity check, not a model result"}


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def verify_cache_row(cache, row):
    """A cached file is reusable only when bytes AND frozen row identity match."""
    import numpy as np
    cache = Path(cache).resolve()
    path = (cache / row["path"]).resolve()
    if not path.is_relative_to(cache):
        raise RuntimeError("Cached trajectory path escapes its root")
    receipt_path = cache / "receipts" / (row["id"] + ".json")
    if not path.is_file() or not receipt_path.is_file():
        raise RuntimeError("Required verified cached trajectory/receipt missing: " + row["id"])
    receipt = read_json(receipt_path)
    for key in (*IDENTITY_FIELDS, RAW_HASH_KEY, "prandtl", "path"):
        if receipt.get(key) != row.get(key):
            raise RuntimeError("Cached trajectory identity differs: " + row["id"] + " / " + key)
    if digest_file(path) != row["sha256"]:
        raise RuntimeError("Cached trajectory SHA256 differs: " + row["id"])
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != (200, 4, 512, 128) or array.dtype != np.float32:
        raise RuntimeError("Cached native trajectory has wrong shape/dtype")
    del array
    return path, receipt


def seed_cache(destination, frozen, cache, budget, deadline, selected_ids=None):
    """Copy a bounded verified cache into ephemeral scratch; never mark it full."""
    destination = Path(destination).resolve()
    cache = Path(cache).resolve()
    rows = [r for r in frozen["trajectories"] if selected_ids is None or r["id"] in selected_ids]
    if selected_ids is not None and {r["id"] for r in rows} != set(selected_ids):
        raise RuntimeError("Requested smoke row is absent from frozen metadata")
    verified = []
    for row in rows:
        if selected_ids is None and not (cache / "receipts" / (row["id"] + ".json")).exists():
            continue
        if time.monotonic() >= deadline or budget.should_stop(120):
            raise RuntimeError("Cache staging reached its accounted deadline")
        source, receipt = verify_cache_row(cache, row)
        target = (destination / row["path"]).resolve()
        if not target.is_relative_to(destination):
            raise RuntimeError("Destination trajectory path escapes scratch")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".cache-copy.tmp")
        try:
            shutil.copyfile(source, temporary)
            if digest_file(temporary) != row["sha256"]:
                raise RuntimeError("Cached trajectory changed during copy: " + row["id"])
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        atomic_json(destination / "receipts" / (row["id"] + ".json"), receipt)
        verified.append(row["id"])
        budget.save()
    if time.monotonic() >= deadline or budget.should_stop(120):
        raise RuntimeError("Cache staging reached its accounted deadline")
    return verified


def partial_smoke_manifest(frozen, row, frozen_path):
    if row["id"] != SMOKE_ROW_ID or row["split"] != "train" or row["group_id"] != 0:
        raise RuntimeError("Smoke must use the fixed training-only native trajectory")
    return {"schema_version": 1, "status": "partial_smoke", "n_trajectories": 1,
            "expected_full_trajectories": 250, "group_audit_passed": True,
            "channels": frozen["channels"], "x": frozen["x"], "y": frozen["y"],
            "shape_per_trajectory": [200, 4, 512, 128], "trajectories": [row],
            "normalization": None, "source_dataset_hash": frozen["dataset_hash"],
            "source_frozen_manifest": str(Path(frozen_path).resolve()),
            "source_manifest_sha256": digest_file(frozen_path),
            "source_audit_sha256": frozen["audit_sha256"],
            "note": "One frozen-hash TRAIN trajectory for execution checks only; not a complete scientific dataset."}


def stage_smoke_subset(args, budget):
    ident = job_id(os.environ.get("SLURM_JOB_ID", ""))
    scratch = Path(os.environ.get("TMPDIR", "")).resolve()
    if not os.environ.get("TMPDIR") or not scratch.is_dir() or not str(scratch).startswith("/tmp/"):
        raise RuntimeError("Smoke requires Slurm-managed TMPDIR")
    destination = scratch / "data_native"
    metadata = args.metadata_root.resolve()
    if metadata.is_relative_to(scratch):
        raise RuntimeError("Frozen metadata must remain outside ephemeral scratch")
    args.receipt_root.mkdir(parents=True, exist_ok=True)
    receipt_path = args.receipt_root / ("staging_" + ident + ".json")
    started = time.monotonic()
    receipt = {"job_id": ident, "status": "registered_partial_smoke", "started_at": now(),
               "data_root": str(destination), "cache_root": str(args.smoke_cache.resolve()),
               "counts_toward_gpu_budget": True, "source_sha256": digest_file(__file__)}
    atomic_json(receipt_path, receipt)
    try:
        frozen_path = metadata / "manifest.json"
        frozen = read_json(frozen_path)
        counterpart_audit(frozen, read_json(args.coarse_manifest))
        row = next(r for r in frozen["trajectories"] if r["id"] == SMOKE_ROW_ID)
        manifest = partial_smoke_manifest(frozen, row, frozen_path)
        if shutil.disk_usage(scratch).free < 1_000_000_000:
            raise RuntimeError("Smoke scratch requires at least1GB free")
        verified = seed_cache(destination, frozen, args.smoke_cache, budget,
                              started + args.timeout_seconds, selected_ids={SMOKE_ROW_ID})
        atomic_json(destination / "manifest.json", manifest)
        receipt.update(status="complete_smoke_subset", verified_training_rows=verified,
                       source_dataset_hash=frozen["dataset_hash"],
                       partial_manifest_sha256=digest_file(destination / "manifest.json"),
                       elapsed_seconds=time.monotonic()-started,
                       full_250_scientific_dataset_complete=False)
        atomic_json(receipt_path, receipt)
        print(json.dumps(receipt, indent=2), flush=True)
    except BaseException as exc:
        receipt.update(status="failed", error=repr(exc), elapsed_seconds=time.monotonic()-started)
        atomic_json(receipt_path, receipt)
        raise


def run_acquisition(argv, timeout_seconds, budget):
    process = subprocess.Popen(argv, start_new_session=True)
    old_handler = signal.getsignal(signal.SIGTERM)

    def terminate(signum=None, frame=None):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass  # Slurm owns final allocation cleanup; never issue SIGKILL here.
        raise RuntimeError("Native staging interrupted or timed out; child group received TERM")

    signal.signal(signal.SIGTERM, terminate)
    try:
        deadline = time.monotonic() + timeout_seconds
        while True:
            budget.save()
            if time.monotonic() >= deadline or budget.should_stop(120):
                terminate()
            try:
                code = process.wait(timeout=min(5, max(.1, deadline-time.monotonic())))
                break
            except subprocess.TimeoutExpired:
                continue
        if code:
            raise RuntimeError("Native acquisition failed with exit code " + str(code))
    finally:
        signal.signal(signal.SIGTERM, old_handler)


def stage_data(args, budget):
    ident = job_id(os.environ.get("SLURM_JOB_ID", ""))
    if int(os.environ.get("SLURM_RESTART_COUNT", "0")):
        raise RuntimeError("Native staging refuses Slurm requeue; use a new accounted job")
    tmp_value = os.environ.get("TMPDIR")
    if not tmp_value:
        raise RuntimeError("Slurm TMPDIR is missing; it must not be replaced manually")
    scratch = Path(tmp_value).resolve()
    if not scratch.is_dir() or not str(scratch).startswith("/tmp/"):
        raise RuntimeError("Expected an existing Slurm-managed /tmp/... directory")
    destination = scratch / "data_native"
    metadata = args.metadata_root.resolve()
    if metadata == destination or metadata.is_relative_to(scratch):
        raise RuntimeError("Frozen metadata must be outside ephemeral scratch")
    args.receipt_root.mkdir(parents=True, exist_ok=True)
    metadata.mkdir(parents=True, exist_ok=True)
    receipt_path = args.receipt_root / ("staging_" + ident + ".json")
    started = time.monotonic()
    receipt = {"job_id": ident, "started_at": now(), "status": "registered_before_staging",
               "scratch_root": str(scratch), "data_root": str(destination), "metadata_root": str(metadata),
               "timeout_seconds": args.timeout_seconds, "counts_toward_gpu_budget": True,
               "coarse_manifest": str(args.coarse_manifest.resolve()), "source_sha256": digest_file(__file__)}
    atomic_json(receipt_path, receipt)
    try:
        with exclusive(metadata / ".staging.lock"):
            free = shutil.disk_usage(scratch).free
            if free < MINIMUM_FREE_BYTES:
                raise RuntimeError(f"Native staging needs >=65GB free scratch; found {free} bytes")
            receipt["initial_free_scratch_bytes"] = free
            coarse = read_json(args.coarse_manifest)
            complete_manifest(coarse, [200, 4, 256, 64])
            destination.mkdir(parents=True, exist_ok=True)
            frozen_manifest = metadata / "manifest.json"
            frozen_audit = metadata / "audit.json"
            if frozen_manifest.exists() != frozen_audit.exists():
                raise RuntimeError("Incomplete frozen metadata pair; manual reconciliation required")
            if frozen_audit.exists():
                # Audit identity participates in the dataset hash. Reuse exact bytes;
                # acquire_native still verifies each row's source arrays and file SHA.
                atomic_bytes(destination / "audit.json", frozen_audit.read_bytes())
            if frozen_manifest.exists() and args.smoke_cache.is_dir():
                frozen = read_json(frozen_manifest)
                counterpart_audit(frozen, coarse)
                receipt["verified_cache_rows_seeded"] = seed_cache(
                    destination, frozen, args.smoke_cache, budget, started + args.timeout_seconds)
                atomic_json(receipt_path, receipt)
            argv = [sys.executable, "-u", str(Path(__file__).with_name("acquire_native.py")),
                    "--output", str(destination), "--workers", str(args.workers)]
            receipt.update(status="acquiring", acquisition_argv=argv)
            atomic_json(receipt_path, receipt)
            allowed = min(args.timeout_seconds-(time.monotonic()-started), budget.remaining-120,
                          budget.job_limit-(budget.base+time.monotonic()-budget.started)-120)
            if allowed <= 0:
                raise RuntimeError("No accounted staging time remains")
            receipt["effective_timeout_seconds"] = allowed
            atomic_json(receipt_path, receipt)
            run_acquisition(argv, allowed, budget)
            native = read_json(destination / "manifest.json")
            result = counterpart_audit(native, coarse)
            # Verify all final file bytes again; cached or newly downloaded files
            # must match the recorded native identity before a trainer can use them.
            for row in native["trajectories"]:
                if time.monotonic() - started >= args.timeout_seconds or budget.should_stop(120):
                    raise RuntimeError("Staging/verification exceeded its configured accounted limit")
                path = destination / row["path"]
                if not path.resolve().is_relative_to(destination.resolve()):
                    raise RuntimeError("Native manifest contains an unsafe trajectory path")
                if digest_file(path) != row["sha256"]:
                    raise RuntimeError("Native file hash mismatch: " + row["id"])
                budget.save()
            if frozen_manifest.exists():
                frozen = read_json(frozen_manifest)
                complete_manifest(frozen, [200, 4, 512, 128])
                if frozen["dataset_hash"] != native["dataset_hash"] or frozen["audit_sha256"] != native["audit_sha256"]:
                    raise RuntimeError("Restaged data differs from immutable native dataset identity")
                counterpart_audit(frozen, coarse)
            else:
                atomic_bytes(frozen_audit, (destination / "audit.json").read_bytes())
                atomic_bytes(frozen_manifest, (destination / "manifest.json").read_bytes())
                atomic_json(metadata / "counterpart_audit.json", result)
            # Restore byte-identical metadata, including command/runtime fields, so
            # source and manifest hashes are invariant across node/job restarts.
            atomic_bytes(destination / "manifest.json", frozen_manifest.read_bytes())
            atomic_bytes(destination / "audit.json", frozen_audit.read_bytes())
            receipt.update(status="complete", completed_at=now(), elapsed_seconds=time.monotonic()-started,
                           native_dataset_hash=native["dataset_hash"], verified_file_count=250,
                           frozen_manifest_sha256=digest_file(frozen_manifest), counterpart_audit=result)
            atomic_json(receipt_path, receipt)
            print(json.dumps(receipt, indent=2), flush=True)
    except BaseException as exc:
        receipt.update(status="failed", elapsed_seconds=time.monotonic()-started, error=repr(exc))
        atomic_json(receipt_path, receipt)
        raise


def stage(args):
    # Import on the allocated node only. Register current ID before any download,
    # so failed staging remains part of cumulative accounting on the next attempt.
    from train_suite import AllocationBudget
    ident = job_id(os.environ.get("SLURM_JOB_ID", ""))
    if not os.environ.get("GPU_JOB_BUDGET_SECONDS"):
        raise RuntimeError("GPU_JOB_BUDGET_SECONDS must match this allocation's walltime")
    args.budget_output.mkdir(parents=True, exist_ok=True)
    with exclusive(args.budget_output / ".suite.lock"):
        priors = set(MANDATORY_PRIOR) | set(args.prior_job)
        history_path = args.budget_output / "submission_history.json"
        if history_path.exists():
            history = read_json(history_path)
            validate_history(history, args.budget_output)
            priors.update(collected_jobs(history, None, []))
        priors.discard(ident)
        budget = None
        old_handler = signal.getsignal(signal.SIGTERM)
        def interrupted(signum, frame):
            raise RuntimeError("Native staging received TERM")
        signal.signal(signal.SIGTERM, interrupted)
        try:
            budget = AllocationBudget(args.budget_output / "gpu_budget_ledger.json", LIMIT, prior_jobs=sorted(priors, key=int))
            budget.save()
            if args.smoke_only:
                stage_smoke_subset(args, budget)
            else:
                stage_data(args, budget)
        finally:
            if budget is not None:
                budget.save()
            signal.signal(signal.SIGTERM, old_handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-manifest", type=Path, default=PROJECT / "data_full/manifest.json")
    parser.add_argument("--metadata-root", type=Path, default=PROJECT / "data_native_metadata")
    parser.add_argument("--receipt-root", type=Path, default=PROJECT / "generated/native_staging")
    parser.add_argument("--budget-output", type=Path, required=True,
                        help="durable controller output; use a separate output for standalone smoke staging")
    parser.add_argument("--prior-job", type=job_id, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--smoke-only", action="store_true", help="One fixed verified cached TRAIN row; never a complete scientific manifest")
    parser.add_argument("--smoke-cache", type=Path, default=PROJECT / "data_native_smoke_cache")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or not 1 <= args.timeout_seconds <= 7200:
        parser.error("workers must be1..8 and timeout must be1..7200 seconds")
    stage(args)


if __name__ == "__main__":
    main()
