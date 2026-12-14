"""Reproduce the endpoint checkpoint sensitivity tables from the saved CPU-readable evidence."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ARMS = ("field", "flux", "projected_field", "projected_flux")
SEEDS = (20261116, 20261117, 20261118)
PAIRS = (("field","flux"), ("projected_field","projected_flux"), ("field","projected_field"), ("flux","projected_flux"))
METRICS = ("scaled_w1", "field_nrmse")
RAS = tuple(str(10**n) for n in range(6, 11))


def read(path):
    return json.loads(path.read_bytes())


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def compare(metrics, expected):
    for k in METRICS:
        a, b = metrics[k], expected[k]
        if a is None or b is None:
            require(a is b, f"Nonfinite status mismatch for {k}")
        else:
            require(math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12),f"{k}: {a} != {b}")


def recalculate(shard, records, scales):
    data = shard["results"]
    require(digest(data) == shard["results_digest"],"Shard digest mismatch")
    by_ra = {}
    for ra in RAS:
        rows = data["trajectories_by_rayleigh"][ra]
        expected = {i for i,r in records.items() if r["rayleigh"] == int(ra)}
        require(len(rows)==10 and {r["id"] for r in rows}==expected,f"Missing or duplicate trajectories at Ra={ra}")
        for r in rows:
            truth = records[r["id"]]
            require(r["group"]==truth["group_id"] and r["amplitude"]==truth["amplitude"],"Wrong trajectory group")
            require(math.isclose(r["q_reference"],truth["q_coarse"][199],rel_tol=1e-10,abs_tol=1e-12),
                    f"Unexpected reference flux at {r['id']}")
        if any(r["q_prediction"] is None or r["field_nrmse"] is None for r in rows):
            by_ra[ra] = dict.fromkeys(METRICS)
        else:
            p = sorted(r["q_prediction"] for r in rows)
            y = sorted(r["q_reference"] for r in rows)
            by_ra[ra] = {"scaled_w1":mean(abs(a-b) for a,b in zip(p,y))/scales[ra],
                         "field_nrmse":mean(r["field_nrmse"] for r in rows)}
        compare(by_ra[ra],data["by_rayleigh"][ra])
    macro = {k:(None if any(r[k] is None for r in by_ra.values()) else mean(r[k] for r in by_ra.values()))
             for k in METRICS}
    compare(macro,data["macro"])
    return macro


def effects(paired):
    if any(row["w1_improvement"] is None or row["relative_field_change"] is None for row in paired):
        return {"status":"nonfinite","guardrail":False}
    w = [r["w1_improvement"] for r in paired]
    f = [r["relative_field_change"] for r in paired]
    return {"status":"finite","n_improved":sum(x>0 for x in w),"median_w1_improvement":median(w),
            "median_relative_field_change":median(f),"guardrail":sum(x>0 for x in w)>=2 and median(w)>0 and median(f)<=0.05}


def delta(control, intervention):
    if any(x is None for x in (*control.values(),*intervention.values())):
        return {"w1_improvement":None,"relative_field_change":None}
    return {"w1_improvement":control["scaled_w1"]-intervention["scaled_w1"],
            "relative_field_change":intervention["field_nrmse"]/control["field_nrmse"]-1}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=Path("generated/robustness_extensions/checkpoint_selection"))
    parser.add_argument("--manifest",type=Path,default=Path("generated/full_data_manifest.json"))
    parser.add_argument("--output",type=Path,default=Path("generated/robustness_analysis/checkpoint_selection"))
    args=parser.parse_args()
    source=args.inputs
    design=read(source/"design.json")
    gate=read(source/"validation_selections.json")
    saved=read(source/"results.json")
    require(gate["design_digest"]==digest(design) and gate["all_12_scores_locked"],"Invalid validation gate")
    gate_hash=file_sha(source/"validation_selections.json")
    require(saved["validation_gate_sha256"]==gate_hash and saved["status"]=="complete","Invalid test result gate")
    require(design["provenance"]["manifest_sha256"]==file_sha(args.manifest),"Data manifest changed")
    require(design["origin"]==99 and design["horizon"]==100,"Unexpected evaluation endpoint")
    manifest=read(args.manifest)
    records={s:{r["id"]:r for r in manifest["trajectories"] if r["split"]==s} for s in ("val","test")}
    scales={ra:v["scale"] for ra,v in manifest["normalization"]["q_by_rayleigh"].items()}
    contexts={"val":digest(design),"test":digest({"design":digest(design),"sealed_selections":gate_hash})}
    rows=[]
    by_model={}
    latest_by_arm={a:0 for a in ARMS}
    for arm in ARMS:
        for seed in SEEDS:
            name=f"{arm}_seed{seed}"
            scores={}
            for split in ("val","test"):
                for label in ("best","latest"):
                    shard=read(source/split/name/(label+".json"))
                    candidate=design["candidate_ids"][name][label]
                    require(shard["identity"]=={"run":name,"candidate":candidate,"split":split,"context":contexts[split]},
                            f"Incorrect shard identity: {split}/{name}/{label}")
                    scores[split,label]=recalculate(shard,records[split],scales)
                    if split=="val":
                        candidate_record=gate["selection"][name]["candidates"][label]
                        require(candidate_record["results_digest"]==shard["results_digest"] and candidate_record["checkpoint"]==candidate,
                                f"Validation evidence mismatch: {name}/{label}")
            # Apply the original exact tie rule to the verified unrounded validation scores.
            val_best,val_latest=(gate["selection"][name]["candidates"][c]["macro"]["scaled_w1"] for c in ("best","latest"))
            chosen="latest" if val_latest is not None and (val_best is None or val_latest<val_best) else "best"
            require(chosen==gate["selection"][name]["chosen"]==saved["runs"][name]["chosen"],f"Selection mismatch: {name}")
            require(gate["selection"][name]["chosen_sha256"]==design["candidate_ids"][name][chosen]["sha256"],"Chosen hash mismatch")
            latest_by_arm[arm]+=int(chosen=="latest")
            original=scores["test","best"]
            selected=scores["test",chosen]
            compare(selected,saved["runs"][name]["selected"])
            by_model[arm,seed]={"original":original,"selected":selected}
            row={"arm":arm,"seed":seed,"chosen":chosen,"best_step":design["candidate_ids"][name]["best"]["step"],
                 "last_step":design["candidate_ids"][name]["latest"]["step"]}
            for (split,label),values in scores.items():
                for k in METRICS:
                    row[f"{split}_{label}_{k}"]=values[k]
            row.update(delta(original,selected))
            rows.append(row)
    summaries={}
    contrast_rows=[]
    def record(kind,label,pairs):
        paired=[]
        for s,(a,b) in zip(SEEDS,pairs):
            change=delta(a,b)
            paired.append(change)
            contrast_rows.append({"policy":kind,"comparison":label,"seed":s,**change})
        summaries[f"{kind}/{label}"]=effects(paired)
    for arm in ARMS:
        record("selection_policy_change",arm,[(by_model[arm,s]["original"],by_model[arm,s]["selected"]) for s in SEEDS])
    interaction={}
    for mode in ("original","selected"):
        for a,b in PAIRS:
            record(mode,f"{b}_vs_{a}",[(by_model[a,s][mode],by_model[b,s][mode]) for s in SEEDS])
        seed_values={}
        for seed in SEEDS:
            a,b,c,d=(by_model[arm,seed][mode]["scaled_w1"] for arm in ARMS)
            seed_values[seed]=None if None in (a,b,c,d) else (d-c)-(b-a)
        finite=all(x is not None for x in seed_values.values())
        nneg=sum(v is not None and v<0 for v in seed_values.values())
        med=median(seed_values.values()) if finite else None
        interaction[mode]={"by_seed":seed_values,"median":med,"negative_seed_count":nneg,
                           "joint_success":bool(finite and nneg>=2 and med<0 and summaries[mode+"/projected_flux_vs_projected_field"]["guardrail"])}
    out={"status":"verified","job":saved["slurm_job_id"],"gate_sha256":gate_hash,
         "latest_selected_by_arm":latest_by_arm,"total_latest":sum(latest_by_arm.values()),
         "seed_comparisons":summaries,"interaction":interaction,
         "calculation":"Pure Python sorted flux samples per Ra, macro equal-weight mean; positive W1 improvement=control minus intervention; positive relative field change=increased field error."}
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/"checkpoint_selection_runs.csv",rows)
    write_csv(args.output/"checkpoint_selection_paired.csv",contrast_rows)
    (args.output/"checkpoint_selection_summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
