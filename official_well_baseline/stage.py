"""Stage the frozen Well test split and author checkpoint using only the standard library."""

import argparse
import concurrent.futures
from datetime import datetime, timezone
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


MANIFEST = Path(__file__).with_name("source_manifest.json")
MANIFEST_SHA256 = "5eb5c52593da0673114c0fc7df47b2d4872db129ae53852750ceeaa66c38db63"
BLOCK_BYTES = 4 * 1024 * 1024


def load_manifest():
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Frozen source manifest SHA-256 mismatch")
    return json.loads(raw)


def ssl_context():
    context = ssl.create_default_context()
    if not context.get_ca_certs() and Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    return context


def file_matches(path, record):
    if not path.is_file() or path.stat().st_size != record["size"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(BLOCK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest() == record["sha256"]


def read_range(url, partial, offset, size, context):
    # A fresh redirect prevents reuse of expired Xet signatures after interruption.
    query = urllib.parse.urlencode({"download": "true", "stage_request": time.time_ns()})
    headers = {"Accept-Encoding": "identity", "User-Agent": "well-baseline-stage/1"}
    if offset:
        headers["Range"] = "bytes={}-".format(offset)
    request = urllib.request.Request(url + "?" + query, headers=headers)
    with urllib.request.urlopen(request, timeout=90, context=context) as response:
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if match is None:
                raise ValueError("Invalid HTTP Content-Range")
            start, end, total = map(int, match.groups())
            if start != offset or not start <= end < total or total != size:
                raise ValueError("Server returned an inconsistent byte range")
        elif response.status == 200:
            # A server may ignore a range and send the entire object.
            start, end = 0, size - 1
        else:
            raise ValueError("Unexpected HTTP status {}".format(response.status))
        expected = end - start + 1
        declared = response.headers.get("Content-Length")
        if declared is not None and int(declared) != expected:
            raise ValueError("Unexpected response length")
        received = 0
        with partial.open("ab" if start else "wb") as output:
            for chunk in iter(lambda: response.read(BLOCK_BYTES), b""):
                received += len(chunk)
                if received > expected:
                    raise ValueError("Response exceeds the declared range")
                output.write(chunk)
        if received != expected:
            raise http.client.IncompleteRead(b"", expected - received)


def stage_file(record, sources, root, context):
    target = root / record["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if file_matches(target, record):
            return "verified existing"
        raise ValueError("Existing file fails verification; preserve or move it before retrying: " + str(target))
    repo = sources[record["source"]]
    prefix = "datasets/" if repo["repo_type"] == "dataset" else ""
    url = "https://huggingface.co/{}{}/resolve/{}/{}".format(
        prefix, repo["repo_id"], repo["revision"], urllib.parse.quote(record["repo_path"])
    )
    partial = target.with_name(target.name + ".part")
    failures = 0
    while True:
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= record["size"]:
            if file_matches(partial, record):
                partial.replace(target)
                return "downloaded and verified"
            partial.unlink()
            failures += 1
            if failures >= 3:
                raise ValueError("Repeated checksum mismatch for " + str(target))
            print("Restarting mismatched partial file " + target.name, flush=True)
            continue
        try:
            read_range(url, partial, offset, record["size"], context)
        except (urllib.error.URLError, http.client.HTTPException, socket.timeout, ConnectionError) as exc:
            failures += 1
            if failures >= 7:
                raise
            print("Retry {} for {} from byte {} ({})".format(
                failures, target.name, partial.stat().st_size if partial.exists() else 0,
                type(exc).__name__), file=sys.stderr, flush=True)
            time.sleep(min(30, 2 ** (failures - 1)))


def write_receipt(path, receipt):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        try:
            json.dump(receipt, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink()
            raise
    os.replace(f.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Test data and checkpoint cache directory")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent file downloads (default 4)")
    parser.add_argument("--receipt", type=Path, help="Additional durable path for the complete verification receipt")
    parser.add_argument("--verify-only", action="store_true", help="Validate a staged copy without network access")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    manifest = load_manifest()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    context = None if args.verify_only else ssl_context()
    with (root / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {}
            for record in manifest["files"]:
                if args.verify_only:
                    task = pool.submit(file_matches, root / record["path"], record)
                else:
                    task = pool.submit(stage_file, record, manifest["sources"], root, context)
                pending[task] = record
            for i, task in enumerate(concurrent.futures.as_completed(pending), 1):
                record = pending[task]
                outcome = task.result()
                if outcome is False:
                    raise ValueError("File missing or checksum mismatch: " + record["path"])
                print("[{}/{}] {} {}".format(i, len(pending), record["path"],
                      "verified" if args.verify_only else outcome), flush=True)
        receipt = dict(manifest, status="complete", source_manifest_sha256=MANIFEST_SHA256,
                       file_count=len(manifest["files"]), total_bytes=sum(f["size"] for f in manifest["files"]),
                       verified_at_utc=datetime.now(timezone.utc).isoformat())
        local_receipt = root / "stage_manifest.json"
        write_receipt(local_receipt, receipt)
        if args.receipt and args.receipt.resolve() != local_receipt:
            write_receipt(args.receipt, receipt)
        print("Verified {} files ({} bytes); {}".format(receipt["file_count"], receipt["total_bytes"], local_receipt))


if __name__ == "__main__":
    main()
