"""Multi-origin and fixed-weight deployment tests specified in rollout_probes_design.json."""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
from collections import defaultdict

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN = ROOT / "factorial_study"
sys.path.insert(0, str(FROZEN))
from train_suite import Catalog, atomic_json, create_model, effective_protocol, field_metrics, load_checkpoint, sha
from models import project_horizontal_mean_uy


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def number(value):
    return float(value) if np.isfinite(value) else None


def check(events, name, actual, expected, tolerance):
    row = events.setdefault(name, {"checked": 0, "failed": 0, "maximum_absolute_difference": 0.0})
    row["checked"] += 1
    if actual is None or expected is None or not np.isfinite(actual) or not np.isfinite(expected):
        row["failed"] += 1
        return
    difference = abs(float(actual) - float(expected))
    row["maximum_absolute_difference"] = max(row["maximum_absolute_difference"], difference)
    if difference > tolerance["atol"] + tolerance["rtol"] * abs(float(expected)):
        row["failed"] += 1


def summarize(rows):
    """One regime, all ambient test trajectories or one noise group."""
    scale = rows[0]["q_training_sd"]
    if not all(r["finite"] for r in rows):
        return {"field_nrmse": None, "scaled_w1": None, "scaled_paired_mae": None}
    q = np.asarray([r["q_pred"] for r in rows])
    truth = np.asarray([r["q_ref"] for r in rows])
    return {
        "field_nrmse": float(np.mean([r["field_nrmse"] for r in rows])),
        "scaled_w1": float(np.mean(np.abs(np.sort(q) - np.sort(truth))) / scale),
        "scaled_paired_mae": float(np.mean(np.abs(q - truth)) / scale),
    }


def aggregate(rows):
    keys = ("arm", "seed", "origin", "policy", "horizon", "predictor")
    regimes = defaultdict(list)
    for row in rows:
        prefix = tuple(row[k] for k in keys)
        for group in ("all", str(row["noise_group"])):
            regimes[prefix + (group, row["rayleigh"])].append(row)
    by_ra, bins = [], defaultdict(list)
    for key, records in sorted(regimes.items()):
        expected = 10 if key[-2] == "all" else 5
        if len(records) != expected or len({r["trajectory"] for r in records}) != expected:
            raise ValueError("Incomplete or duplicated trajectory ensemble " + str(key))
        metrics = summarize(records)
        entry = {**dict(zip(keys, key)), "noise_group": key[-2], "rayleigh": key[-1],
                 "test_trajectories": expected, "all_finite": all(r["finite"] for r in records), **metrics}
        by_ra.append(entry)
        bins[key[:-1]].append(entry)
    by_seed = []
    for key, entries in sorted(bins.items()):
        if len(entries) != 5:
            raise ValueError("Incomplete set of Rayleigh regimes " + str(key))
        good = all(v["all_finite"] for v in entries)
        macro = {m: float(np.mean([v[m] for v in entries])) if good else None
                 for m in ("field_nrmse", "scaled_w1", "scaled_paired_mae")}
        by_seed.append({**dict(zip(keys, key)), "noise_group": key[-1],
                        "test_trajectories": sum(v["test_trajectories"] for v in entries),
                        "all_finite": good, **macro})
    return by_ra, by_seed


def measure_rows(prefix, samples, pred, truth, std, scale, predictor):
    finite = np.isfinite(pred).all(axis=(1, 2, 3))
    if not np.isfinite(truth).all():
        raise ValueError("Nonfinite test reference")
    results = []
    for i, record in enumerate(samples):
        # Keep failed trajectories in the ensemble. Their aggregate must stay undefined.
        good = bool(finite[i])
        calc = field_metrics(pred[i:i+1], truth[i:i+1], std) if good else {}
        actual = truth[i].astype(np.float64)
        results.append({**prefix, "predictor": predictor, "rayleigh": int(record["rayleigh"]),
                        "noise_group": int(record["group_id"]), "amplitude": record["amplitude"],
                        "trajectory": record["id"], "q_training_sd": scale, "finite": good,
                        "field_nrmse": number(calc["nrmse"][0]) if good else None,
                        "q_pred": number(calc["q_pred"][0]) if good else None,
                        "q_ref": float(np.mean(actual[0] * actual[2])),
                        "q_covariance": number(calc["q_covariance_component"][0]) if good else None,
                        "mean_uy_rms": number(calc["horizontal_mean_uy_rms"][0]) if good else None})
    return results


def endpoint_check(events, raw, corrected, truth, std, scale, tolerance):
    # Independent physical-space endpoint subtraction in float64, not the model's projection code.
    expected = raw.astype(np.float64)
    expected[:, 2] -= expected[:, 2].mean(axis=-2, keepdims=True)
    offline = field_metrics(expected, truth, std)
    online = field_metrics(corrected, truth, std)
    for a, b in zip(offline["q_pred"], online["q_pred"]):
        check(events, "endpoint_projection_scaled_flux", a / scale, b / scale, tolerance)
    for a, b in zip(offline["nrmse"], online["nrmse"]):
        check(events, "endpoint_projection_field_nrmse", a, b, tolerance)
    for channel in range(4):
        error = np.max(np.abs(expected[:, channel] - corrected[:, channel])) / std[channel]
        check(events, "endpoint_normalized_field_channel_" + str(channel), error, 0.0, tolerance)


@torch.no_grad()
def replay(model, catalog, device, arm, seed, origin, policy, design):
    window = design["intervention_windows_inclusive"][policy]
    horizons = set(design["horizons"])
    mean = torch.tensor(catalog.mean, device=device).reshape(1, 4, 1, 1)
    std = torch.tensor(catalog.std, device=device).reshape(1, 4, 1, 1)
    rows, events = [], {}
    for ra in catalog.rayleighs:
        records = [r for r in catalog.by_split["test"] if float(r["rayleigh"]) == ra]
        for i in range(0, len(records), 2):
            samples = records[i:i+2]
            arrays = [catalog.mmap(r) for r in samples]
            context_np = np.stack([a[origin-3:origin+1] for a in arrays])
            context = torch.from_numpy((context_np - catalog.mean[None, None, :, None, None])
                                       / catalog.std[None, None, :, None, None]).to(device)
            condition = torch.full((len(samples),), math.log10(ra), device=device)
            for h in range(1, max(horizons) + 1):
                pred = model(context, condition)
                if policy == "only_final" and h == 100:
                    raw = (pred * std + mean).cpu().numpy()
                if window and window[0] <= h <= window[1]:
                    pred = project_horizontal_mean_uy(pred, model.normalization_mean, model.normalization_std)
                context = torch.cat((context[:, 1:], pred[:, None]), dim=1)
                if h not in horizons:
                    continue
                truth = np.stack([a[origin+h] for a in arrays])
                physical = (pred * std + mean).cpu().numpy()
                if policy == "only_final" and h == 100:
                    endpoint_check(events, raw, physical, truth, catalog.std, catalog.q_scale[ra],
                                   design["within_replay_projection_tolerances"])
                prefix = {"arm": arm, "seed": seed, "origin": origin, "policy": policy, "horizon": h}
                for name, values in (("model", physical), ("persistence", context_np[:, -1])):
                    rows.extend(measure_rows(prefix, samples, values, truth, catalog.std, catalog.q_scale[ra], name))
    return rows, events


def check_original(events, rows, official, design):
    tol = design["stored_original_metric_tolerances"]
    by_ra, macro = aggregate(rows)
    for r in macro:
        if r["noise_group"] == "all" and r["horizon"] in official["horizons"]:
            target = official["macro_by_horizon"][str(r["horizon"])][r["predictor"]]
            for m in ("scaled_w1", "field_nrmse"):
                check(events, r["predictor"] + "_original_macro_" + m, r[m], target[m], tol)
    for r in by_ra:
        if r["noise_group"] == "all" and r["horizon"] in official["horizons"]:
            regime = official["by_rayleigh"][str(r["rayleigh"])]
            target = regime["horizons"][str(r["horizon"])][r["predictor"]]
            for m, expected in (("scaled_w1", target["q_w1_train_scaled"]),
                                ("field_nrmse", target["field_nrmse"]),
                                ("scaled_paired_mae", target["q_mae"] / regime["q_scale_training"])):
                check(events, r["predictor"] + "_original_regime_" + m, r[m], expected, tol)
    for r in rows:
        if r["horizon"] in official["horizons"]:
            group = official["by_rayleigh"][str(r["rayleigh"])]
            target = group["horizons"][str(r["horizon"])][r["predictor"]]["per_trajectory"]
            item = next(v for v in target if v["id"] == r["trajectory"])
            check(events, "original_trajectory_field", r["field_nrmse"], item["field_nrmse"], tol)
            for k, q in (("q_pred", "q_prediction"), ("q_ref", "q_reference")):
                value = None if r[k] is None else r[k] / r["q_training_sd"]
                check(events, "original_trajectory_scaled_" + k, value, item[q] / r["q_training_sd"], tol)


def run(args):
    design_path = HERE / "rollout_probes_design.json"
    design = read(design_path)
    original = read(FROZEN / "protocol.json")
    sources = {"protocol": FROZEN / "protocol.json", "trainer": FROZEN / "train_suite.py",
               "model_source": FROZEN / "models.py", "manifest": args.manifest}
    source_hashes = {k: sha(p) for k, p in sources.items()}
    if any(v != design[k + "_sha256"] for k, v in source_hashes.items()):
        raise RuntimeError("Frozen source or data manifest mismatch")
    phase = next(p for p in original["phases"] if p["id"] == design["phase"])
    protocol = effective_protocol(original, phase, args.manifest, 8055)
    catalog = Catalog(args.manifest, protocol)
    if catalog.manifest["dataset_hash"] != design["dataset_sha256"]:
        raise ValueError("Unexpected coarse dataset")
    device = torch.device(args.device)
    torch.set_num_threads(min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", 6))))
    torch.backends.cudnn.benchmark = False
    source_dir = args.factorial_output / "phases" / design["phase"] / "principal"
    identity = {"design": sha(design_path), "probe_source": sha(__file__), **source_hashes}
    shards = args.output / "shards"
    shards.mkdir(exist_ok=True)
    runs = []
    for seed in design["training_seeds"]:
        for arm in design["arms"]:
            directory = source_dir / f"{arm}_seed{seed}"
            official = read(directory / "test_metrics.json")
            summary = read(directory / "training_summary.json")
            cp_sha = sha(directory / "best.pt")
            if (summary["status"] != "complete" or cp_sha != summary["best_checkpoint_sha256"]
                    or cp_sha != official["checkpoint_sha256"] or official["origin"] != 99
                    or official["manifest_sha256"] != identity["manifest"] or official["split"] != "test"):
                raise ValueError(f"Frozen training or evaluation mismatch at {directory}")
            checkpoint = load_checkpoint(directory / "best.pt")
            spec = checkpoint["config"]["spec"]
            if (spec["variant"], spec["seed"], spec["phase_id"]) != (arm, seed, design["phase"]):
                raise ValueError(f"Unexpected checkpoint configuration at {directory}")
            model = create_model(catalog, protocol, device, spec)
            model.load_state_dict(checkpoint["model"])
            model.eval()
            for origin in design["origins"]:
                policies = ["as_trained"]
                if arm == design["timing_arm"] and origin == design["timing_origin"]:
                    policies = list(design["intervention_windows_inclusive"])
                baseline = None
                for policy in policies:
                    key = f"{arm}_{seed}_{origin}_{policy}"
                    local_id = {**identity, "checkpoint": cp_sha, "test_metrics": sha(directory / "test_metrics.json"),
                                "task": key}
                    path = shards / (key + ".json")
                    if path.exists():
                        data = read(path)
                        if data["identity"] != local_id:
                            raise RuntimeError(f"Cached result has incompatible provenance at {path}")
                    else:
                        started = time.monotonic()
                        rows, events = replay(model, catalog, device, arm, seed, origin, policy, design)
                        if policy == "as_trained" and origin == 99:
                            check_original(events, rows, official, design)
                        if policy != "as_trained":
                            compare_policies(events, rows, baseline, official, design, policy)
                        data = {"identity": local_id, "duration_seconds": time.monotonic()-started,
                                "audits": events, "rows": rows}
                        atomic_json(path, data)
                    runs.append(data)
                    if policy == "as_trained":
                        baseline = data["rows"]
                    atomic_json(args.output / "status.json", {"status": "running", "completed_shards": len(runs),
                                "latest_shard": key, "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    all_rows = [row for data in runs for row in data["rows"]]
    regimes, seeds = aggregate(all_rows)
    write_csv(args.output / "by_trajectory.csv", all_rows)
    write_csv(args.output / "by_regime.csv", regimes)
    write_csv(args.output / "per_seed.csv", seeds)
    audits = [{"task": d["identity"]["task"], "check": k, **v} for d in runs for k, v in d["audits"].items()]
    write_csv(args.output / "verification.csv", audits)
    failed_checks = sum(row["failed"] for row in audits)
    status = {"status": "complete" if not failed_checks else "complete_with_failed_checks",
              "completed_shards": len(runs), "failed_audit_comparisons": failed_checks,
              "nonfinite_trajectory_metrics": sum(not r["finite"] for r in all_rows), "identity": identity,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "device": str(device),
              "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "torch_version": str(torch.__version__), "numpy_version": np.__version__}
    atomic_json(args.output / "status.json", status)
    print(json.dumps(status), flush=True)


def compare_policies(events, rows, baseline, official, design, policy):
    lookup = {(r["horizon"], r["trajectory"], r["predictor"]): r for r in baseline}
    start = design["intervention_windows_inclusive"][policy][0]
    tol = design["within_replay_projection_tolerances"]
    for r in rows:
        other = lookup[r["horizon"], r["trajectory"], r["predictor"]]
        scale = r["q_training_sd"]
        if r["horizon"] < start or r["predictor"] == "persistence":
            check(events, "unchanged_path_field", r["field_nrmse"], other["field_nrmse"], tol)
            a = None if r["q_pred"] is None else r["q_pred"] / scale
            b = None if other["q_pred"] is None else other["q_pred"] / scale
            check(events, "unchanged_path_scaled_q", a, b, tol)
        elif policy == "only_final" and r["horizon"] == 100:
            details = official["by_rayleigh"][str(r["rayleigh"])]["horizons"]["100"]["model"]["per_trajectory"]
            source = next(v for v in details if v["id"] == r["trajectory"])
            a = None if r["q_pred"] is None else r["q_pred"] / scale
            check(events, "endpoint_against_original_scaled_q_covariance", a,
                  source["q_covariance_component"] / scale, design["stored_original_metric_tolerances"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data_full/manifest.json")
    parser.add_argument("--factorial-output", type=Path, default=ROOT / "generated/factorial_study")
    parser.add_argument("--output", type=Path, default=ROOT / "generated/robustness_extensions/rollout_probes")
    parser.add_argument("--device", default="cuda")
    opts = parser.parse_args()
    opts.output.mkdir(parents=True, exist_ok=True)
    with (opts.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(opts)
        except Exception as exc:
            atomic_json(opts.output / "failure.json", {"error": repr(exc), "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
            raise
