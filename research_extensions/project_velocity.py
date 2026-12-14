"""Exploratory fixed-weight velocity interventions on the original coarse test set."""
import argparse
from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch
import rollout_probes as probes
import solenoidal
from stage_native import digest_file


ROOT = probes.ROOT
SOURCE = Path(__file__).resolve()
REPLAY_DESIGN = SOURCE.with_name("rollout_probes_design.json")
SEEDS = (20261116, 20261117, 20261118)
POLICIES = ("none", "horizontal_mean", "solenoidal")
HORIZONS = (1, 10, 25, 50, 100)
ORIGIN = 99
REFERENCE_DIAGNOSTICS = ("reference_div_rms", "reference_wall_normal_rms", "reference_ke",
                         "reference_projected_div_rms", "reference_projected_wall_normal_rms",
                         "reference_velocity_change_rms", "reference_field_change_nrmse",
                         "reference_flux_change_train_scaled", "reference_ke_change_relative")
PREDICTION_DIAGNOSTICS = ("prediction_div_rms", "prediction_wall_normal_rms", "prediction_ke",
                          "kinetic_energy_relative_error", "velocity_correction_rms")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rms(t):
    return t.double().flatten(1).square().mean(1).sqrt()


def volume_rms(t, operator):
    weights = operator.cell_heights.double()
    return ((t.double().square() @ (weights / weights.sum())).flatten(1).mean(1)).sqrt()


def ke(fields):
    return 0.5 * fields[:, 1:3].double().square().sum(1).mean((-2, -1))


def flux(fields):
    return (fields[:, 0].double() * fields[:, 2].double()).mean((-2, -1))


def reference_after_policy(fields, policy, operator):
    if policy == "none":
        return fields
    if policy == "horizontal_mean":
        corrected = fields.clone()
        corrected[:, 2] -= fields[:, 2].mean(-2, keepdim=True)
        return corrected
    if policy == "solenoidal":
        return operator(fields)
    raise ValueError(policy)


def correct_prediction(z, mean, std, policy, operator):
    if policy == "none":
        return z
    if policy == "horizontal_mean":
        return probes.project_horizontal_mean_uy(z, mean.reshape(-1), std.reshape(-1))
    if policy == "solenoidal":
        fields = z * std + mean
        corrected = z.clone()
        corrected[:, 1:3] = (operator(fields[:, 1:3]) - mean[:, 1:3]) / std[:, 1:3]
        return corrected
    raise ValueError(policy)


def diagnostics(physical, raw, truth, projected_truth, std, operator, scale):
    ref_ke = ke(truth)
    pred_ke = ke(physical)
    change = projected_truth.double() - truth.double()
    result = {
        "reference_div_rms": volume_rms(operator.divergence(truth), operator),
        "reference_wall_normal_rms": rms(operator.wall_normal(truth)),
        "reference_ke": ref_ke,
        "reference_projected_div_rms": volume_rms(operator.divergence(projected_truth), operator),
        "reference_projected_wall_normal_rms": rms(operator.wall_normal(projected_truth)),
        "reference_velocity_change_rms": volume_rms(change[:, 1:3], operator),
        "reference_field_change_nrmse": rms(change / std.double()),
        "reference_flux_change_train_scaled": (flux(projected_truth) - flux(truth)) / scale,
        "reference_ke_change_relative": (ke(projected_truth) - ref_ke) / ref_ke.clamp_min(1e-12),
        "prediction_div_rms": volume_rms(operator.divergence(physical), operator),
        "prediction_wall_normal_rms": rms(operator.wall_normal(physical)),
        "prediction_ke": pred_ke,
        "kinetic_energy_relative_error": (pred_ke - ref_ke).abs() / ref_ke.clamp_min(1e-12),
        "velocity_correction_rms": volume_rms(physical[:, 1:3].double() - raw[:, 1:3].double(), operator),
    }
    return {k: v.cpu().numpy() for k, v in result.items()}


def inputs(catalog):
    batches = []
    for ra in catalog.rayleighs:
        records = [r for r in catalog.by_split["test"] if float(r["rayleigh"]) == ra]
        require(len(records) == 10, f"Unexpected test count for Ra {ra}")
        for i in range(0, len(records), 2):
            pair = records[i:i + 2]
            arrays = [catalog.mmap(r) for r in pair]
            context = np.stack([a[ORIGIN - 3:ORIGIN + 1] for a in arrays])
            z = (context - catalog.mean[None, None, :, None, None]) / catalog.std[None, None, :, None, None]
            targets = {h: np.stack([a[ORIGIN + h] for a in arrays]) for h in HORIZONS}
            batches.append((ra, pair, torch.from_numpy(z), targets))
    return batches


@torch.inference_mode()
def replay(model, operator, catalog, batches, device, seed, policy):
    mean = torch.as_tensor(catalog.mean, device=device)[None, :, None, None]
    std = torch.as_tensor(catalog.std, device=device)[None, :, None, None]
    rows = []
    for ra, pair, history, targets in batches:
        context = history.to(device)
        condition = torch.full((len(pair),), math.log10(ra), device=device)
        for h in range(1, max(HORIZONS) + 1):
            raw = model(context, condition)
            z = correct_prediction(raw, mean, std, policy, operator)
            context = torch.cat((context[:, 1:], z[:, None]), dim=1)
            if h not in targets:
                continue
            physical = z * std + mean
            truth = torch.from_numpy(targets[h]).to(device)
            projected_truth = reference_after_policy(truth, policy, operator)
            require(torch.equal(projected_truth[:, (0, 3)], truth[:, (0, 3)]),
                    "Reference intervention changed buoyancy or pressure")
            extra = diagnostics(physical, raw * std + mean, truth, projected_truth, std, operator, catalog.q_scale[ra])
            prefix = {"arm": "flux", "seed": seed, "origin": ORIGIN, "policy": policy, "horizon": h}
            batch = probes.measure_rows(prefix, pair, physical.cpu().numpy(), targets[h], catalog.std,
                                        catalog.q_scale[ra], "model")
            for index, row in enumerate(batch):
                row.update({k: probes.number(v[index]) for k, v in extra.items()})
                require(all(row[k] is not None for k in REFERENCE_DIAGNOSTICS), "Nonfinite reference diagnostics")
            rows.extend(batch)
    return rows


def compare_prior(rows, path, identity, design):
    previous = probes.read(path)
    pid = previous["identity"]
    for key in ("checkpoint", "manifest", "test_metrics", "protocol", "trainer", "model_source"):
        require(pid[key] == identity[key], f"Prior replay provenance differs on {key}: {path}")
    require(pid["design"] == identity["replay_design_sha256"] and
            pid["probe_source"] == identity["replay_source_sha256"] and pid["task"] == path.stem,
            "Prior replay source, design or task differs")
    lookup = {(r["horizon"], r["trajectory"]): r for r in previous["rows"] if r["predictor"] == "model"}
    events = {}
    for r in rows:
        other = lookup[(r["horizon"], r["trajectory"])]
        require(r["finite"] == other["finite"], "Prior replay trajectory finite flag differs")
        if r["finite"]:
            for key in ("field_nrmse", "q_pred", "q_ref"):
                scale = 1 if key == "field_nrmse" else r["q_training_sd"]
                probes.check(events, f"prior_{key}", r[key] / scale, other[key] / scale,
                             design["stored_original_metric_tolerances"])
    return events


def aggregate(rows):
    by_ra, by_seed = probes.aggregate(rows)
    indices = defaultdict(list)
    for row in rows:
        for group in ("all", str(row["noise_group"])):
            for ra in (row["rayleigh"], None):
                indices[row["seed"], row["policy"], row["horizon"], group, ra].append(row)
    for row in by_ra + by_seed:
        members = indices[row["seed"], row["policy"], row["horizon"], row["noise_group"], row.get("rayleigh")]
        for key in REFERENCE_DIAGNOSTICS + PREDICTION_DIAGNOSTICS:
            values = [r[key] for r in members]
            valid = key in REFERENCE_DIAGNOSTICS or row["all_finite"]
            row[key] = float(np.mean(values)) if valid and None not in values else None
    return by_ra, by_seed


def run(args):
    design = probes.read(REPLAY_DESIGN)
    frozen = probes.FROZEN
    paths = {"protocol": frozen / "protocol.json", "model_source": frozen / "models.py",
             "trainer": frozen / "train_suite.py", "manifest": args.manifest}
    hashes = {k: probes.sha(v) for k, v in paths.items()}
    require(all(v == design[k + "_sha256"] for k, v in hashes.items()), "Frozen source or manifest mismatch")
    original = probes.read(paths["protocol"])
    phase = next(p for p in original["phases"] if p["id"] == "fno_coarse")
    protocol = probes.effective_protocol(original, phase, args.manifest, 8055)
    catalog = probes.Catalog(args.manifest, protocol)
    require(catalog.manifest["dataset_hash"] == design["dataset_sha256"] and catalog.manifest["prandtl"] == 1,
            "Wrong physical dataset")
    require(len(catalog.by_split["test"]) == 50 and len(catalog.rayleighs) == 5, "Test coverage differs")
    for r in catalog.by_split["test"]:
        require(digest_file(catalog.base / r["path"]) == r["sha256"], "Test trajectory digest mismatch: " + r["id"])
    device = torch.device(args.device)
    torch.set_num_threads(min(6, int(os.environ.get("SLURM_CPUS_PER_TASK", 6))))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    op = solenoidal.SolenoidalProjector(catalog.manifest["x"], catalog.manifest["y"]).to(device=device, dtype=torch.float32)
    batches = inputs(catalog)
    base_id = {**hashes, "runner_sha256": probes.sha(__file__), "operator_sha256": probes.sha(solenoidal.__file__),
               "replay_source_sha256": probes.sha(probes.__file__), "replay_design_sha256": probes.sha(REPLAY_DESIGN),
               "horizons": list(HORIZONS), "origin": ORIGIN, "dtype": "float32", "device": str(device),
               "torch": str(torch.__version__), "numpy": np.__version__,
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "design": "Fixed unprojected B (.01) checkpoints; post hoc deployment interventions without retuning.",
               "diagnostics": "Divergence and velocity-change RMS use control-volume heights; wall-normal RMS uses both extrapolated walls and all x equally. Field NRMSE, flux, and relative kinetic-energy error retain the original grid-point averaging. Reference interventions are diagnostic only; every score uses the original reference."}
    shards = args.output / "shards"
    shards.mkdir(exist_ok=True)
    all_rows, audits = [], []
    for seed in SEEDS:
        base = args.factorial_output / "phases/fno_coarse/principal" / f"flux_seed{seed}"
        checkpoint = base / "best.pt"
        cp_hash = probes.sha(checkpoint)
        train, tested = probes.read(base / "training_summary.json"), probes.read(base / "test_metrics.json")
        require(train["status"] == "complete" and train["steps_completed"] == train["last_validation_step"] == 60700
                and cp_hash == train["best_checkpoint_sha256"] == tested["checkpoint_sha256"]
                and tested["split"] == "test" and tested["origin"] == ORIGIN
                and tested["manifest_sha256"] == hashes["manifest"], "Original training/test identity differs")
        ck = probes.load_checkpoint(checkpoint)
        spec = ck["config"]["spec"]
        require(ck["step"] == train["best_step"] == tested["selected_step"] and spec == train["spec"] and
                (spec["variant"], spec["project_mean_uy"], spec["lambda_flux"], spec["phase_id"], spec["seed"]) ==
                ("flux", False, 0.01, "fno_coarse", seed), "Original B checkpoint configuration differs")
        model = probes.create_model(catalog, protocol, device, spec)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        del ck
        for policy in POLICIES:
            identity = {**base_id, "checkpoint": cp_hash, "test_metrics": probes.sha(base / "test_metrics.json"),
                        "policy": policy, "seed": seed}
            path = shards / f"{policy}_{seed}.json"
            if path.exists():
                shard = probes.read(path)
                require(shard["identity"] == identity, f"Cached shard has changed identity: {path}")
                rows = shard["rows"]
            else:
                rows = replay(model, op, catalog, batches, device, seed, policy)
                probes.atomic_json(path, {"identity": identity, "rows": rows})
            expected = {(h, r["id"]) for h in HORIZONS for r in catalog.by_split["test"]}
            require(len(rows) == 250 and {(r["horizon"], r["trajectory"]) for r in rows} == expected,
                    "Incomplete or duplicated rollout rows")
            if policy != "solenoidal":
                previous = "as_trained" if policy == "none" else "each_step"
                prior_path = args.probe_output / "shards" / f"flux_{seed}_{ORIGIN}_{previous}.json"
                checks = compare_prior(rows, prior_path, identity, design)
                if policy == "none":
                    probes.check_original(checks, rows, tested, design)
                audits.extend({"seed": seed, "policy": policy, "check": k, **v} for k, v in checks.items())
            all_rows.extend(rows)
            status = {"status": "running", "completed_shards": len(all_rows) // 250, "latest_shard": path.name}
            probes.atomic_json(args.output / "status.json", status)
            print(json.dumps(status), flush=True)
    by_ra, by_seed = aggregate(all_rows)
    for name, records in (("by_trajectory", all_rows), ("by_regime", by_ra), ("per_seed", by_seed),
                          ("verification", audits)):
        probes.write_csv(args.output / (name + ".csv"), records)
    failed = sum(x["failed"] for x in audits)
    projected = [r for r in all_rows if r["policy"] == "solenoidal"]
    residuals = {}
    for label, prefix in (("predictions", "prediction"), ("references", "reference_projected")):
        finite = projected if label == "references" else [r for r in projected if r["finite"]]
        residuals[label] = {"evaluated_rows": len(finite),
                            "max_trajectory_div_rms": max((r[prefix + "_div_rms"] for r in finite), default=None),
                            "max_trajectory_wall_normal_rms": max((r[prefix + "_wall_normal_rms"] for r in finite), default=None)}
    status = {"status": "complete_with_failed_checks" if failed else "complete", "completed_shards": 9,
              "trajectory_horizon_rows": len(all_rows), "failed_audit_comparisons": failed,
              "nonfinite_trajectory_horizons": sum(not row["finite"] for row in all_rows),
              "solenoidal_residuals_on_evaluation_device": residuals,
              "identity": base_id, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    probes.atomic_json(args.output / "status.json", status)
    print(json.dumps(status), flush=True)
    require(not failed, "Controls differ from stored reference runs; inspect verification.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data_full/manifest.json")
    parser.add_argument("--factorial-output", type=Path, default=ROOT / "generated/factorial_study")
    parser.add_argument("--probe-output", type=Path, default=ROOT / "generated/robustness_extensions/rollout_probes")
    parser.add_argument("--output", type=Path, default=ROOT / "generated/robustness_extensions/project_velocity")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as exc:
            probes.atomic_json(args.output / "failure.json", {"error": repr(exc), "job": os.environ.get("SLURM_JOB_ID")})
            raise
