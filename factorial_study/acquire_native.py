#!/usr/bin/env python3
"""Resumable native-grid acquisition for the accounted factorial Pr=1 study.

Production: python factorial_study/acquire_native.py --output ./data_native --workers 4
Small smoke: python factorial_study/acquire_native.py --smoke
Production staging is charged inside the accounted GPU allocation. This preserves the original float32 native grid;
the schema's q_coarse field means stored-grid flux and equals q_native here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import aiohttp
import fsspec
import h5py
import numpy as np

BASE = "https://sdsc-users.flatironinstitute.org/~polymathic/data/the_well/datasets/rayleigh_benard_uniform/data"
RAYLEIGHS = (1000000, 10000000, 100000000, 1000000000, 10000000000)
SPLITS = ("train", "valid", "test")
AMPLITUDES = (.2, .4, .6, .8, 1.)
CHANNELS = ("buoyancy", "velocity_x", "velocity_y", "pressure")
SHAPE = (200, 4, 512, 128)
CORRELATION_THRESHOLD = .999
# These anchors were measured in the completed pilot, not inferred seed labels.
# Each identifies amplitude=1 at Ra=1e6, Pr=1. Their order preserves pilot groups.
ANCHORS = (("train",33),("test",3),("train",34),("valid",4),("train",35),
           ("train",36),("test",4),("train",38),("train",39),("train",37))


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".partial.{os.getpid()}.{threading.get_ident()}")
    with tmp.open("wb") as stream:
        stream.write(canonical_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_url(ra, split):
    exponent = int(round(np.log10(ra)))
    prefix = "rayleigh_benard" if split == "valid" else "rayleigh_benard_uniform"
    return f"{BASE}/{split}/{prefix}_Rayleigh_1e{exponent}_Prandtl_1.hdf5"


def open_remote(url, timeout):
    return fsspec.open(url, "rb", block_size=524288, cache_type="readahead",
        client_kwargs={"timeout": aiohttp.ClientTimeout(total=timeout, connect=min(30, timeout), sock_read=timeout)}).open()


def retry_call(action, attempts, label):
    for attempt in range(attempts):
        try:
            return action()
        except Exception as exc:
            if attempt + 1 == attempts:
                raise
            delay = min(60, 2 ** (attempt + 1))
            print(f"RETRY {label} {attempt+1}/{attempts}: {type(exc).__name__}: {exc}; waiting {delay}s", flush=True)
            time.sleep(delay)


def fingerprint(b):
    b = np.asarray(b, dtype=np.float64)
    if b.shape != (512, 128) or not np.isfinite(b).all():
        raise ValueError("Invalid initial buoyancy frame")
    amplitude = float(2 * b[:, 1:-1].mean())
    residual = (b - b.mean(axis=0, keepdims=True)).ravel()
    norm = np.linalg.norm(residual)
    if norm < 1e-8:
        raise ValueError("Initial buoyancy has no detectable noise fingerprint")
    return amplitude, residual / norm


def get_reference(args):
    refs = []
    for split, row in ANCHORS:
        def read():
            with open_remote(source_url(RAYLEIGHS[0],split),args.timeout) as ff, h5py.File(ff,"r") as f:
                return f["t0_fields/buoyancy"][row,0]
        amplitude, residual = fingerprint(retry_call(read,args.retries,f"anchor {split}/{row}"))
        if abs(amplitude - 1) > 1e-3:
            raise ValueError("Pilot anchor amplitude changed")
        refs.append(residual)
    refs = np.stack(refs)
    cross = float(np.max(np.abs(refs @ refs.T - np.eye(10))))
    if cross > .1:
        raise ValueError(f"Pilot anchors do not identify ten distinct groups: max correlation {cross}")
    return refs, cross


def audit_source(ra, split, refs, args):
    url = source_url(ra,split)
    with open_remote(url,args.timeout) as ff, h5py.File(ff,"r") as f:
        n = len(f["t0_fields/buoyancy"])
        expected_n = 40 if split == "train" else 5
        if n != expected_n or f["t0_fields/buoyancy"].shape[1:] != (200,512,128):
            raise ValueError(f"Unexpected shape at {url}")
        if f["t0_fields/pressure"].shape != (n,200,512,128) or f["t1_fields/velocity"].shape != (n,200,512,128,2):
            raise ValueError("Unexpected pressure/velocity shape")
        if float(f.attrs["Rayleigh"]) != ra or float(f.attrs["Prandtl"]) != 1:
            raise ValueError("Unexpected physical parameters")
        grids = {k:f[f"dimensions/{k}"][:].astype(float) for k in ("x","y","time")}
        if len(grids["time"]) != 200 or not np.all(np.diff(grids["time"])>0):
            raise ValueError("Invalid time coordinates")
        for k in ("x","y"):
            delta = np.diff(grids[k])
            if not np.isfinite(grids[k]).all() or not np.allclose(delta,delta.mean(),rtol=1e-4,atol=1e-7):
                raise ValueError(f"Nonuniform {k} grid at {url}")
        metadata = {"url":url,"rayleigh":ra,"official_split":split,"n_trajectories":n,
                    "declared_dataset_name":str(f.attrs["dataset_name"]),
                    "file_bytes":int(ff.size),"times":grids["time"].tolist(),
                    "native_x":grids["x"].tolist(),"native_y":grids["y"].tolist(),
                    "dt_min":float(np.diff(grids["time"]).min()),"dt_max":float(np.diff(grids["time"]).max())}
        rows = []
        for row in range(n):
            amp, residual = fingerprint(f["t0_fields/buoyancy"][row,0])
            corr = refs @ residual
            group = int(corr.argmax())
            if corr[group] <= CORRELATION_THRESHOLD or int(np.sum(corr > CORRELATION_THRESHOLD)) != 1:
                raise ValueError(f"Ambiguous/unmatched noise group: Ra={ra} {split}[{row}], correlations={corr}")
            amplitude = round(amp * 5) / 5
            if amplitude not in AMPLITUDES or abs(amp-amplitude)>1e-3:
                raise ValueError(f"Unexpected amplitude {amp}")
            custom_split = "train" if group < 6 else "val" if group < 8 else "test"
            identifier = f"ra1e{int(round(np.log10(ra)))}_amp{int(round(amplitude*10)):02d}_group{group:02d}"
            rows.append({"id":identifier,"path":f"trajectories/{identifier}.npy",
                "shape":list(SHAPE),"dtype":"float32","rayleigh":ra,"log10_rayleigh":float(np.log10(ra)),
                "prandtl":1.,"amplitude":amplitude,"amplitude_estimate":amp,"group_id":group,
                "split":custom_split,"source_url":url,"source_row":row,"official_split":split,
                "times":grids["time"].tolist(),"noise_reference_correlation":float(corr[group])})
    return metadata,rows


def build_audit(args):
    audit_path = args.output / "audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        if audit.get("acquisition_schema_version") != 1 or audit.get("status") != "audit_complete":
            raise ValueError("Incompatible cached audit; choose a new output directory")
        validate_audit(audit)
        print("Resuming frozen audited dataset",flush=True)
        return audit
    refs,cross = get_reference(args)
    sources,trajectories=[],[]
    for ra in RAYLEIGHS:
        for split in SPLITS:
            metadata,rows=retry_call(lambda:audit_source(ra,split,refs,args),args.retries,f"audit {ra}/{split}")
            sources.append(metadata); trajectories.extend(rows)
            print(f"AUDIT Ra={ra} {split}: {len(rows)} trajectories matched to pilot noise groups",flush=True)
    trajectories.sort(key=lambda r:(r["rayleigh"],r["amplitude"],r["group_id"]))
    x=np.asarray(sources[0]["native_x"])
    y=np.asarray(sources[0]["native_y"])
    for source in sources:
        if not np.allclose(source["native_x"],sources[0]["native_x"],rtol=0,atol=1e-7) or not np.allclose(source["native_y"],sources[0]["native_y"],rtol=0,atol=1e-7):
            raise ValueError("Spatial grids differ across source files")
    audit={"acquisition_schema_version":1,"status":"audit_complete","sources":sources,
           "trajectories":trajectories,"x":x.tolist(),"y":y.tolist(),
           "group_reference_anchors":[{"group_id":i,"rayleigh":1000000,"official_split":s,"source_row":r} for i,(s,r) in enumerate(ANCHORS)],
           "group_reference_max_abs_cross_correlation":cross,"correlation_threshold":CORRELATION_THRESHOLD,
           "group_definition":"Initial buoyancy minus horizontal mean, flattened, L2-normalized; cosine match to measured pilot anchors. IDs are not numeric simulator seeds.",
           "frozen_split":{"train":[0,1,2,3,4,5],"val":[6,7],"test":[8,9]},
           "split_seed":None,"group_audit_scope":"All five Rayleigh regimes at Pr=1, all five amplitudes, all ten noise groups"}
    validate_audit(audit)
    audit["audit_sha256"]=hashlib.sha256(canonical_bytes(audit)).hexdigest()
    atomic_json(audit_path,audit)
    return audit


def validate_audit(audit):
    if "audit_sha256" in audit:
        unhashed={k:v for k,v in audit.items() if k!="audit_sha256"}
        if hashlib.sha256(canonical_bytes(unhashed)).hexdigest()!=audit["audit_sha256"]:
            raise ValueError("Cached audit checksum mismatch")
    rows=audit["trajectories"]
    if len(audit["x"])!=SHAPE[2] or len(audit["y"])!=SHAPE[3] or any(r["shape"]!=list(SHAPE) for r in rows):
        raise ValueError("Cached audit uses a different spatial grid")
    if audit["group_reference_max_abs_cross_correlation"]>=.1:
        raise ValueError("Noise reference groups are not distinct")
    if len(rows)!=250 or len({r["id"] for r in rows})!=250:
        raise ValueError("Audit does not contain 250 unique trajectories")
    expected={(ra,a,g) for ra in RAYLEIGHS for a in AMPLITUDES for g in range(10)}
    if {(r["rayleigh"],r["amplitude"],r["group_id"]) for r in rows}!=expected:
        raise ValueError("Missing/duplicate Rayleigh-amplitude-noise combinations")
    for r in rows:
        expected_split="train" if r["group_id"]<6 else "val" if r["group_id"]<8 else "test"
        if r["split"]!=expected_split or r["noise_reference_correlation"]<=CORRELATION_THRESHOLD:
            raise ValueError("Changed group split or low-confidence noise match")
    if {s:sum(r["split"]==s for r in rows) for s in ("train","val","test")}!={"train":150,"val":50,"test":50}:
        raise ValueError("Incorrect split sizes")


def coarsen(a):
    """Schema-compatible conversion; native study performs no coarsening."""
    if a.ndim!=3 or a.shape[1:]!=(512,128):
        raise ValueError("Native conversion expects [T,512,128]")
    return np.asarray(a,dtype=np.float32)


def valid_receipt(row,args):
    path=args.output/row["path"]
    receipt_path=args.output/"receipts"/(row["id"]+".json")
    if not path.exists() or not receipt_path.exists():
        return None
    try:
        receipt=json.loads(receipt_path.read_text())
        for key in ("id","path","source_url","source_row","group_id","split","rayleigh","amplitude"):
            if receipt[key]!=row[key]:
                return None
        arr=np.load(path,mmap_mode="r",allow_pickle=False)
        if arr.shape!=SHAPE or arr.dtype!=np.dtype("float32"):
            return None
        del arr
        if sha256_file(path)!=receipt["sha256"]:
            return None
        if len(receipt["q_native"])!=200 or len(receipt["q_coarse"])!=200 or not np.isfinite(receipt["q_native"]+receipt["q_coarse"]).all():
            return None
        return receipt
    except (OSError,ValueError,KeyError):
        return None


def acquire_one(row,args):
    existing=valid_receipt(row,args)
    if existing is not None:
        return existing,"resumed"
    def perform():
        started=time.monotonic()
        with open_remote(row["source_url"],args.timeout) as ff,h5py.File(ff,"r") as f:
            # Each read is one contiguous trajectory, ~52/105/52MB. No full raw file is stored.
            b=f["t0_fields/buoyancy"][row["source_row"]]
            v=f["t1_fields/velocity"][row["source_row"]]
            p=f["t0_fields/pressure"][row["source_row"]]
        h=hashlib.sha256()
        for a in (b,v,p):
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite source values: {row['id']}")
            h.update(a.tobytes())
        fields=np.stack((coarsen(b),coarsen(v[...,0]),coarsen(v[...,1]),coarsen(p)),axis=1)
        q_native=np.mean(b.astype(np.float64)*v[...,1],axis=(1,2))
        q_coarse=np.mean(fields[:,0].astype(np.float64)*fields[:,2],axis=(1,2))
        if fields.shape!=SHAPE or not np.isfinite(fields).all():
            raise ValueError("Invalid native fields")
        if not np.array_equal(q_native,q_coarse):
            raise ValueError("Native and stored-grid flux differ without coarsening")
        raw_bytes=int(b.nbytes+v.nbytes+p.nbytes)
        del b,v,p
        path=args.output/row["path"]
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.name+f".partial.{os.getpid()}.{threading.get_ident()}")
        mapped=np.lib.format.open_memmap(temporary,mode="w+",dtype=np.float32,shape=SHAPE)
        mapped[:]=fields
        mapped.flush()
        del mapped,fields
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        checksum=sha256_file(temporary)
        os.replace(temporary,path)
        receipt=dict(row,sha256=checksum,raw_arrays_sha256_b_velocity_pressure=h.hexdigest(),
                     q_native=q_native.tolist(),q_coarse=q_coarse.tolist(),
                     raw_payload_bytes=raw_bytes,elapsed_seconds=time.monotonic()-started,
                     file_bytes=path.stat().st_size,status="complete",finite_verified=True)
        atomic_json(args.output/"receipts"/(row["id"]+".json"),receipt)
        return receipt,"acquired"
    return retry_call(perform,args.retries,row["id"])


def compute_normalization(rows,args):
    count=0
    mean=np.zeros(4,dtype=np.float64)
    m2=np.zeros(4,dtype=np.float64)
    q_by_ra={str(ra):[] for ra in RAYLEIGHS}
    for row in rows:
        if row["split"]!="train":
            continue
        array=np.load(args.output/row["path"],mmap_mode="r",allow_pickle=False)
        for start in range(20,200,25):
            block=np.asarray(array[start:min(start+25,200)],dtype=np.float64)
            block_mean=block.mean(axis=(0,2,3))
            block_count=block.shape[0]*block.shape[2]*block.shape[3]
            centered=block-block_mean[None,:,None,None]
            block_m2=np.sum(centered*centered,axis=(0,2,3))
            new_count=count+block_count
            delta=block_mean-mean
            m2+=block_m2+delta*delta*count*block_count/new_count
            mean+=delta*block_count/new_count
            count=new_count
        del array
        q_by_ra[str(row["rayleigh"])].extend(row["q_coarse"][20:200])
    raw_std=np.sqrt(m2/count)
    all_q=np.concatenate([np.asarray(q_by_ra[str(ra)]) for ra in RAYLEIGHS])
    q_std=float(all_q.std(ddof=0))
    return {"channel_mean":mean.tolist(),"channel_std":np.maximum(raw_std,1e-8).tolist(),
            "channel_std_unfloored":raw_std.tolist(),"channel_scale_floor":1e-8,
            "q_mean":float(all_q.mean()),"q_std":q_std,"q_scale":max(q_std,1e-8),
            "q_scale_floor":1e-8,"q_by_rayleigh":{ra:{"mean":float(np.mean(v)),"std":float(np.std(v)),"scale":max(float(np.std(v)),1e-8),"n_frames":len(v)} for ra,v in q_by_ra.items()},
            "q_std_by_rayleigh":{str(float(ra)):float(np.std(v)) for ra,v in q_by_ra.items()},
            "q_scale_by_rayleigh":{str(float(ra)):max(float(np.std(v)),1e-8) for ra,v in q_by_ra.items()},
            "scope":"Frames20..199 inclusive of150 training trajectories only; no validation/test values used",
            "frame_start_inclusive":20,"frame_stop_exclusive":200,
            "variance_ddof":0,"channel_values_per_channel":count,"n_training_frames":len(all_q),
            "accumulation":"float64 blockwise Chan/Welford merge"}


def smoke(args):
    """Read only one initial frame plus HDF5 metadata; no full study files created."""
    url=source_url(RAYLEIGHS[0],"train")
    with open_remote(url,args.timeout) as ff,h5py.File(ff,"r") as f:
        b=f["t0_fields/buoyancy"][33,0]
        amp,fp=fingerprint(b)
        coarse=coarsen(b[None])
        if coarse.shape!=(1,512,128) or not np.array_equal(coarse[0],b):
            raise ValueError("Native-grid identity smoke failed")
        t=f["dimensions/time"][:]
        result={"status":"smoke_passed","source_url":url,"source_shape":list(f["t0_fields/buoyancy"].shape),
                "coarse_shape":list(coarse.shape),"anchor_amplitude":amp,"fingerprint_norm":float(np.linalg.norm(fp)),
                "time_min":float(t.min()),"time_max":float(t.max()),"dt_min":float(np.diff(t).min()),"dt_max":float(np.diff(t).max()),
                "native_frame_payload_bytes":int(b.nbytes)}
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("data_native"))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--timeout",type=float,default=180)
    parser.add_argument("--retries",type=int,default=5)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--max-trajectories",type=int,default=None,
        help="Acquire only the first N audited trajectories as an end-to-end smoke; writes status partial_smoke and no normalization. Full run resumes these files.")
    args=parser.parse_args()
    if args.workers<1 or args.retries<1 or args.timeout<=0:
        parser.error("workers,retries,timeout must be positive")
    if args.max_trajectories is not None and not 1<=args.max_trajectories<=250:
        parser.error("max-trajectories must be between1 and250")
    if args.smoke:
        smoke(args)
        return
    started=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    audit=build_audit(args)
    if args.audit_only:
        print("Full cross-Rayleigh grouping audit completed; data acquisition not requested",flush=True)
        return
    previous_manifest=args.output/"manifest.json"
    if args.max_trajectories is not None and args.max_trajectories<250 and previous_manifest.exists():
        if json.loads(previous_manifest.read_text()).get("status")=="complete":
            raise ValueError("Refusing to replace an already complete dataset with a partial smoke manifest")
    # A preparing status prevents the dependent trainer from using partial data.
    atomic_json(previous_manifest,{"schema_version":1,"status":"preparing","audit_sha256":audit["audit_sha256"]})
    completed=[]
    selected=audit["trajectories"][:args.max_trajectories]
    # Spawn avoids inheriting fsspec event loops and bypasses h5py's global thread lock.
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures={pool.submit(acquire_one,row,args):row["id"] for row in selected}
        for future in as_completed(futures):
            record,mode=future.result()
            completed.append(record)
            atomic_json(args.output/"progress.json",{"status":"preparing","complete":len(completed),"total":250,"last_id":record["id"],"elapsed_seconds":time.monotonic()-started})
            print(f"{len(completed):03d}/250 {mode} {record['id']}",flush=True)
    completed.sort(key=lambda r:(r["rayleigh"],r["amplitude"],r["group_id"]))
    if len(completed)<250:
        partial={"schema_version":1,"status":"partial_smoke","n_trajectories":len(completed),
                 "group_audit_passed":True,
                 "expected_full_trajectories":250,"audit_sha256":audit["audit_sha256"],
                 "channels":list(CHANNELS),"x":audit["x"],"y":audit["y"],
                 "trajectories":completed,"normalization":None,
                 "note":"Shape/loader smoke artifact only; do not train the study until a complete manifest with training-only normalization exists."}
        atomic_json(previous_manifest,partial)
        atomic_json(args.output/"progress.json",{"status":"partial_smoke","complete":len(completed),"total":250})
        print(json.dumps({"status":"partial_smoke","n_trajectories":len(completed),"first_path":completed[0]["path"]}),flush=True)
        return
    print("Computing train-only normalization",flush=True)
    normalization=compute_normalization(completed,args)
    identity={"trajectories":[{k:r[k] for k in ("id","sha256","rayleigh","amplitude","group_id","split","times","q_native","q_coarse","source_url","source_row")} for r in completed],
              "channels":list(CHANNELS),"normalization":normalization,"x":audit["x"],"y":audit["y"],"audit_sha256":audit["audit_sha256"]}
    manifest={"schema_version":1,"status":"complete","dataset":"The Well rayleigh_benard_uniform",
              "group_audit_passed":True,
              "group_audit_min_match_correlation":min(r["noise_reference_correlation"] for r in completed),
              "group_audit_max_abs_reference_cross_correlation":audit["group_reference_max_abs_cross_correlation"],
              "dataset_hash":hashlib.sha256(canonical_bytes(identity)).hexdigest(),"audit_sha256":audit["audit_sha256"],
              "channels":list(CHANNELS),"shape_per_trajectory":list(SHAPE),"dtype":"float32",
              "n_trajectories":250,"split_counts":{"train":150,"val":50,"test":50},
              "rayleigh_values":list(RAYLEIGHS),"prandtl":1.,"amplitudes":list(AMPLITUDES),
              "x":audit["x"],"y":audit["y"],"normalization":normalization,"trajectories":completed,
              "coarsening":"None: original uniform512x128 grid, float32 storage; q_coarse is the stored-grid flux and equals q_native",
              "q_definition":"Arithmetic spatial mean of buoyancy*vertical_velocity on each declared grid; nondimensional; not Nusselt number",
              "group_definition":audit["group_definition"],"group_audit_scope":audit["group_audit_scope"],"frozen_split":audit["frozen_split"],
              "time_note":"Per-source physical snapshot times retained per trajectory; nominal interval0.25 has small measured jitter; forecast horizons expressed in frame steps",
              "test_exposure_note":"The earlier pilot evaluated amplitude1,Ra1e6,groups8/9; the final test split therefore includes previously inspected trajectories. Treat final evaluation as exploratory, not pristine preregistered confirmation.",
              "evidence":"computed data preparation; no claim about model performance","solver":"not applicable",
              "command":" ".join(sys.argv),"elapsed_seconds":time.monotonic()-started,
              "source_script_sha256":sha256_file(__file__),"raw_selected_payload_bytes":sum(r["raw_payload_bytes"] for r in completed),
              "output_array_bytes":sum(r["file_bytes"] for r in completed)}
    atomic_json(previous_manifest,manifest)
    atomic_json(args.output/"progress.json",{"status":"complete","complete":250,"total":250,"dataset_hash":manifest["dataset_hash"]})
    print(json.dumps({k:manifest[k] for k in ("status","n_trajectories","dataset_hash","elapsed_seconds")}),flush=True)


if __name__=="__main__":
    main()
