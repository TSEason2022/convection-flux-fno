"""Validation-only checkpoint selection for the twelve already trained coarse FNOs.

From the project root on HPC3:
    .venv-hpc3/bin/python -u research_extensions/checkpoint_selection.py
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "factorial_study"))
import train_suite as suite

ORIGIN, HORIZON = 99, 100
ARM_NAMES = ("field", "flux", "projected_field", "projected_flux")
SEEDS = (20261116, 20261117, 20261118)
# Dimensionless normalized metrics, allowing deployment-level floating-point differences.
ATOL, RTOL = 2e-4, 2e-4


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f"Frozen evidence differs at {path}")
    else:
        suite.atomic_json(path, value)


def make_inputs(catalog, split):
    """Open fields for only the requested split; callers gate the test split."""
    batches = []
    for ra in catalog.rayleighs:
        records = [r for r in catalog.by_split[split] if r["rayleigh"] == ra]
        if len(records) != 10:
            raise ValueError(f"Expected ten trajectories for {split}, Ra={ra}")
        for i in range(0, len(records), 2):  # identical batching to train_suite.evaluate
            pair = records[i:i+2]
            arrays = [catalog.mmap(r) for r in pair]
            history = np.stack([a[ORIGIN-3:ORIGIN+1] for a in arrays])
            norm_history = (history - catalog.mean[None,None,:,None,None]) / catalog.std[None,None,:,None,None]
            target = np.stack([a[ORIGIN+HORIZON] for a in arrays])
            batches.append((ra, pair, torch.from_numpy(norm_history), target))
    return batches


def aggregate(by_ra, scales):
    result = {}
    for ra, rows in by_ra.items():
        if any(row["q_prediction"] is None for row in rows):
            result[ra] = {"scaled_w1": None, "field_nrmse": None}
        else:
            predicted = np.sort([r["q_prediction"] for r in rows])
            truth = np.sort([r["q_reference"] for r in rows])
            result[ra] = {"scaled_w1": float(np.mean(np.abs(predicted-truth)) / scales[float(ra)]),
                          "field_nrmse": float(np.mean([r["field_nrmse"] for r in rows]))}
    macro = {metric: (None if any(v[metric] is None for v in result.values()) else
                      float(np.mean([v[metric] for v in result.values()])))
             for metric in ("scaled_w1", "field_nrmse")}
    return {"macro": macro, "by_rayleigh": result, "trajectories_by_rayleigh": by_ra}


@torch.inference_mode()
def evaluate(path, info, config, inputs, catalog, protocol, device):
    weights = suite.load_checkpoint(path)
    if weights["step"] != info["step"] or ("config" in weights and weights["config"] != config):
        raise ValueError(f"Frozen configuration or step mismatch at {path}")
    model = suite.create_model(catalog, protocol, device, config["spec"])
    model.load_state_dict(weights["model"])
    model.eval()
    del weights
    mean = torch.as_tensor(catalog.mean, device=device)[None,:,None,None]
    std = torch.as_tensor(catalog.std, device=device)[None,:,None,None]
    rows = {}
    for ra, records, history, reference in inputs:
        ctx = history.to(device)
        condition = torch.full((len(records),), math.log10(ra), device=device)
        for _ in range(HORIZON):
            pred = model(ctx, condition)
            ctx = torch.cat((ctx[:,1:], pred[:,None]), dim=1)
        physical = (pred * std + mean).cpu().numpy()
        measures = suite.field_metrics(physical, reference, catalog.std)
        for i, record in enumerate(records):
            finite = bool(np.isfinite(physical[i]).all())
            rows.setdefault(str(int(ra)), []).append({
                "id": record["id"], "group": record["group_id"], "amplitude": record["amplitude"],
                "q_reference": float(measures["q_reference"][i]),
                "q_prediction": float(measures["q_pred"][i]) if finite else None,
                "field_nrmse": float(measures["nrmse"][i]) if finite else None})
    return aggregate(rows, catalog.q_scale)


def shard(output, split, name, label, context, info, inputs, cfg, cat, proto, device):
    path = output / split / name / (label + ".json")
    identity = {"context": context, "split": split, "run": name, "candidate": info}
    if path.exists():
        saved = read(path)
        if saved["identity"] != identity or digest(saved["results"]) != saved["results_digest"]:
            raise ValueError(f"Cached result or identity changed at {path}")
        return saved["results"]
    results = evaluate(Path(info["path"]), info, cfg, inputs, cat, proto, device)
    suite.atomic_json(path, {"identity": identity,"results": results,"results_digest": digest(results)})
    print(split, name, label, results["macro"], flush=True)
    return results


def choose(candidates):
    # If both are nonfinite, retain the original and disclose failure.
    best = candidates["best"]["macro"]["scaled_w1"]
    latest = candidates["latest"]["macro"]["scaled_w1"]
    return "latest" if latest is not None and (best is None or latest < best) else "best"


def paired_change(a, b):
    if any(v is None for v in (*a.values(), *b.values())):
        return {"w1_improvement": None, "relative_field_change": None}
    return {"w1_improvement": a["scaled_w1"]-b["scaled_w1"],
            "relative_field_change": b["field_nrmse"]/a["field_nrmse"]-1 if a["field_nrmse"] else None}


def paired_seeds(rows):
    if any(x["w1_improvement"] is None or x["relative_field_change"] is None for x in rows):
        return {"status":"nonfinite", "meets_descriptive_guardrail":False}
    w = np.asarray([x["w1_improvement"] for x in rows])
    f = np.asarray([x["relative_field_change"] for x in rows])
    return {"status":"finite", "seed_count":len(rows), "w1_improved_seed_count":int(sum(w>0)),
            "median_w1_improvement":float(np.median(w)), "median_relative_field_change":float(np.median(f)),
            "meets_descriptive_guardrail":bool(sum(w>0)>=2 and np.median(w)>0 and np.median(f)<=.05)}


def verify_anchor(metrics_file, expected, manifest_hash, replay, scales):
    original = read(metrics_file)
    if (original["checkpoint_sha256"] != expected["sha256"] or original["selected_step"] != expected["step"]
        or original["split"] != "test" or original["origin"] != ORIGIN or HORIZON not in original["horizons"]
        or original["manifest_sha256"] != manifest_hash):
        raise ValueError(f"Original test identity mismatch at {metrics_file}")
    errors = []
    def compare(new, old):
        if new is None or not np.isclose(new, old, atol=ATOL, rtol=RTOL):
            raise ValueError(f"Original endpoint did not reproduce at {metrics_file}: {new} vs {old}")
        errors.append(abs(new-old))
    original_macro = original["macro_by_horizon"][str(HORIZON)]["model"]
    for metric in replay["macro"]:
        compare(replay["macro"][metric], original_macro[metric])
    if set(original["by_rayleigh"]) != set(replay["by_rayleigh"]):
        raise ValueError(f"Ra support mismatch at {metrics_file}")
    for ra, new in replay["by_rayleigh"].items():
        old = original["by_rayleigh"][ra]["horizons"][str(HORIZON)]["model"]
        compare(new["scaled_w1"], old["q_w1_train_scaled"])
        compare(new["field_nrmse"], old["field_nrmse"])
        old_rows = {r["id"]:r for r in old["per_trajectory"]}
        rows = replay["trajectories_by_rayleigh"][ra]
        if set(old_rows) != {r["id"] for r in rows}:
            raise ValueError(f"Trajectory identities differ at {ra}")
        for row in rows:
            ref = old_rows[row["id"]]
            if row["group"] != ref["noise_group"] or row["amplitude"] != ref["amplitude"] or row["q_reference"] != ref["q_reference"]:
                raise ValueError(f"Original truth or identity mismatch at {row['id']}")
            compare(row["field_nrmse"], ref["field_nrmse"])
            scale = scales[float(ra)]
            compare(row["q_prediction"]/scale, ref["q_prediction"]/scale)
    return {"test_metrics_sha256":suite.sha(metrics_file), "max_absolute_normalized_error":max(errors),
            "checks":len(errors), "archived_best_test":{k:original_macro[k] for k in replay["macro"]}}


def run(args):
    output, study = args.output, args.study
    protocol_file = ROOT / "factorial_study/protocol.json"
    proto = read(protocol_file)
    phase = next(p for p in proto["phases"] if p["id"] == "fno_coarse")
    effective = suite.effective_protocol(proto,phase,args.manifest,8055)
    cat = suite.Catalog(args.manifest, effective)
    manifest_hash = suite.sha(cat.path)
    original_gate = read(study / "phases/fno_coarse/test_gate.json")
    if not (original_gate["all_phase_runs_complete"] and original_gate["phase_run_count"] == 12 and
            original_gate["principal_plan_sha256"] == suite.sha(study / "principal_run_plan.json")):
        raise ValueError("Original coarse phase provenance failed")
    principal = study / "phases/fno_coarse/principal"
    configs, candidates = {}, {}
    identities = {"protocol_sha256":suite.sha(protocol_file), "manifest_sha256":manifest_hash,
                  "dataset_hash":cat.manifest["dataset_hash"], "trainer_sha256":suite.sha(ROOT/"factorial_study/train_suite.py"),
                  "model_source_sha256":suite.sha(ROOT/"factorial_study/models.py")}
    for arm in ARM_NAMES:
        for seed in SEEDS:
            name = f"{arm}_seed{seed}"
            folder = principal / name
            cfg, train = read(folder/"frozen_config.json"),read(folder/"training_summary.json")
            if any(cfg["provenance"][k] != v for k,v in identities.items()):
                raise ValueError(f"Data or original implementation changed: {name}")
            if (cfg["spec"]["phase_id"] != "fno_coarse" or cfg["spec"]["variant"] != arm or cfg["spec"]["seed"] != seed
                or train["status"] != "complete" or train["spec"] != cfg["spec"]
                or train["steps_completed"] != train["steps_planned"] or train["last_validation_step"] != train["steps_completed"]):
                raise ValueError(f"Original training was inconsistent: {name}")
            configs[name] = cfg
            candidates[name] = {label:{"path":str(folder/(label+".pt")), "step":train[step_key],
                                      "sha256":suite.sha(folder/(label+".pt")), "frozen_config_sha256":suite.sha(folder/"frozen_config.json")}
                                for label,step_key in (("best","best_step"),("latest","steps_completed"))}
            if candidates[name]["best"]["sha256"] != train["best_checkpoint_sha256"]:
                raise ValueError(f"Original field-selected checkpoint changed: {name}")
    device = torch.device(args.device)
    contract = {"scope":"Post-hoc method sensitivity on the original ensemble; 3 training seeds, 2 validation and 2 test noise groups. Only original field-selected and final saved checkpoints.",
                "selection":"min validation macro 100-step scaled W1, original best wins exact ties; finite beats nonfinite, both nonfinite retains original with failure disclosed",
                "origin":ORIGIN,"horizon":HORIZON,"batch_size":2,"validation_groups":[6,7],"test_groups":[8,9],
                "common_field_guardrail":0.05,"absolute_tolerance":ATOL,"relative_tolerance":RTOL,
                "source_sha256":suite.sha(__file__),"provenance":identities,"candidate_ids":candidates,
                "torch":str(torch.__version__),"device":torch.cuda.get_device_name(device) if device.type=="cuda" else str(device)}
    freeze(output/"design.json",contract)
    context = digest(contract)
    inputs = make_inputs(cat,"val")
    choices, validation = {}, {}
    for name, pair in candidates.items():
        val = {k:shard(output,"val",name,k,context,v,inputs,configs[name],cat,effective,device) for k,v in pair.items()}
        chosen = choose(val)
        choices[name] = chosen
        validation[name] = {"chosen":chosen,"chosen_sha256":pair[chosen]["sha256"],
                            "candidates":{k:{"checkpoint":pair[k],"macro":d["macro"],"by_rayleigh":d["by_rayleigh"],
                                             "results_digest":digest(d)} for k,d in val.items()}}
    gate_path = output/"validation_selections.json"
    freeze(gate_path,{"design_digest":context,"all_12_scores_locked":len(choices)==12,"selection":validation})
    # Only past this point may test fields or the original test metrics be accessed.
    test_context = digest({"design":context,"sealed_selections":suite.sha(gate_path)})
    inputs = make_inputs(cat,"test")
    rows = {}
    for name, pair in candidates.items():
        test = {k:shard(output,"test",name,k,test_context,v,inputs,configs[name],cat,effective,device) for k,v in pair.items()}
        anchor = verify_anchor(principal/name/"test_metrics.json",pair["best"],manifest_hash,test["best"],cat.q_scale)
        chosen = choices[name]
        rows[name] = {"chosen":chosen, "anchor":anchor, "best":test["best"]["macro"],"latest":test["latest"]["macro"],
                      "selected":test[chosen]["macro"], "change_vs_best":paired_change(test["best"]["macro"],test[chosen]["macro"]),
                      "by_rayleigh":{ra:{"best":test["best"]["by_rayleigh"][ra],"latest":test["latest"]["by_rayleigh"][ra],
                                         "selected":test[chosen]["by_rayleigh"][ra]} for ra in test["best"]["by_rayleigh"]}}
    decisions = {arm:paired_seeds([rows[f"{arm}_seed{s}"]["change_vs_best"] for s in SEEDS]) for arm in ARM_NAMES}
    comparisons = {}
    for mode in ("best","selected"):
        comparisons[mode] = {}
        for control, intervention in (("field","flux"),("projected_field","projected_flux"),("field","projected_field"),("flux","projected_flux")):
            paired = [paired_change(rows[f"{control}_seed{s}"][mode],rows[f"{intervention}_seed{s}"][mode]) for s in SEEDS]
            comparisons[mode][f"{intervention}_vs_{control}"] = {"by_seed":dict(zip(SEEDS,paired)),**paired_seeds(paired)}
    summary = {"status":"complete","slurm_job_id":os.getenv("SLURM_JOB_ID"),"validation_gate_sha256":suite.sha(gate_path),
               "runs":rows,"latest_selected":sum(v=="latest" for v in choices.values()),"n_runs":len(rows),
               "selected_vs_best_by_arm":decisions,"factorial_simple_contrasts_by_policy":comparisons}
    suite.atomic_json(output/"results.json",summary)
    print(f"{len(rows)} pairs evaluated; {summary['latest_selected']} final checkpoints selected.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=Path("data_full/manifest.json"))
    parser.add_argument("--study",type=Path,default=Path("generated/factorial_study"))
    parser.add_argument("--output",type=Path,default=Path("generated/robustness_extensions/checkpoint_selection"))
    parser.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/".selection.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
