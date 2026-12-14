"""CPU-only solenoidal operator checks and fixed-reference perturbation audit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from solenoidal import SolenoidalProjector


def maxabs(a):
    return float(torch.max(torch.abs(a)))


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_hash(f)


def stream_hash(file):
    digest = hashlib.sha256()
    for piece in iter(lambda: file.read(1 << 20), b""):
        digest.update(piece)
    return digest.hexdigest()


def dense_check(nx):
    # Independent full velocity-to-constraint matrix in real physical space.
    x = (np.arange(nx) + 0.25) * 4 / nx
    y = np.array([0.028, 0.123, 0.371, 0.632, 0.841, 0.967])
    ny = len(y)
    h = np.diff(np.r_[0, (y[1:] + y[:-1]) / 2, 1])
    nxny = nx * ny
    def constraints(vector):
        u, v = vector.reshape(2, nx, ny)
        low = v[:, 0] - y[0] * (v[:, 1] - v[:, 0]) / (y[1] - y[0])
        high = v[:, -1] + (1 - y[-1]) * (v[:, -1] - v[:, -2]) / (y[-1] - y[-2])
        faces = np.column_stack((low, (v[:, 1:] + v[:, :-1]) * 0.5, high))
        dx_u = (3*u - 4*np.roll(u, 1, axis=0) + np.roll(u, 2, axis=0)) / (2*(4/nx))
        return np.r_[(dx_u + np.diff(faces, axis=1)/h).ravel(), low, high]
    c = np.column_stack([constraints(e) for e in np.eye(2*nxny)])
    weight = np.sqrt(np.tile(h, 2 * nx))
    _, singular, vh = np.linalg.svd(c / weight, full_matrices=True)
    rank = np.count_nonzero(singular > 1e-12 * singular[0])
    null = vh[rank:].T
    data = np.random.default_rng(70 + nx).standard_normal(2*nxny)
    expected = (null @ (null.T @ (weight * data))) / weight
    op = SolenoidalProjector(x, y)
    result = op(torch.from_numpy(data.reshape(2, nx, ny))).numpy().ravel()
    assert null.shape[1] == ny + (nx-1)*(ny-2)
    err = float(np.max(np.abs(result - expected)))
    assert err < 1e-11
    return {"shape": [2, nx, ny], "rank": int(rank), "null_dimension": null.shape[1],
            "independent_weighted_nullspace_projection_max_error": err}


def random_and_manufactured(op, x, y, dtype):
    op = op.to(dtype=dtype)
    gen = torch.Generator().manual_seed(20261204)
    a = torch.randn(3, 4, len(x), len(y), generator=gen, dtype=dtype)
    b = torch.randn(a.shape, generator=gen, dtype=dtype)
    pa, pb = op(a), op(b)
    def dot(first, second):
        return torch.sum(first[:, 1:3] * second[:, 1:3] * op.cell_heights)
    scale = torch.sqrt(dot(a, a) * dot(b, b))
    inner = float((dot(pa, b)-dot(a, pb)).abs()/scale)
    orthogonal = float(dot(a-pa, pa).abs()/torch.sqrt(dot(a-pa, a-pa)*dot(pa, pa)))
    # A discrete curl from a smooth streamfunction supported away from the
    # walls is exactly solenoidal since the independent x/y differences commute.
    g = np.maximum(1 - ((y-0.5)/0.35)**2, 0)**3
    psi = np.sin((2*np.pi/4)*x)[:, None]*g[None, :]
    faces = np.column_stack((np.zeros(len(x)), 0.5*(psi[:, 1:]+psi[:, :-1]), np.zeros(len(x))))
    h = np.diff(np.r_[0, (y[1:]+y[:-1])/2, 1])
    u = np.diff(faces, axis=1) / h
    v = -(3*psi-4*np.roll(psi, 1, axis=0)+np.roll(psi, 2, axis=0))/(2*op.dx)
    curl = torch.as_tensor(np.stack((u, v)), dtype=dtype)
    shear = torch.zeros_like(curl)
    shear[0] = torch.as_tensor(0.6+y, dtype=dtype)
    transverse = torch.zeros_like(curl)
    transverse[1] = 1
    alternating = torch.zeros_like(curl)
    alternating[0] = torch.as_tensor((-1.0)**np.arange(len(x)), dtype=dtype)[:, None]
    metrics = {
        "max_divergence": maxabs(op.divergence(pa)), "max_wall_flux": maxabs(op.wall_normal(pa)),
        "max_idempotence_error": maxabs(op(pa)-pa), "weighted_adjoint_relative_error":inner,
        "weighted_correction_image_cosine_abs":orthogonal,
        "max_buoyancy_pressure_change":maxabs(pa[:, [0, 3]]-a[:, [0, 3]]),
        "discrete_curl_fixed_field_max_error":maxabs(op(curl)-curl),
        "tangential_wall_shear_fixed_field_max_error":maxabs(op(shear)-shear),
        "vertical_constant_removed_max_residual":maxabs(op(transverse)),
        "horizontal_nyquist_dx_amplitude":maxabs(op.divergence(alternating)),
    }
    tolerances = (1e-9, 1e-10) if dtype == torch.float64 else (5e-4, 2e-5)
    assert metrics["max_divergence"] < tolerances[0]
    assert max(value for key, value in metrics.items() if key not in
               ("max_divergence", "horizontal_nyquist_dx_amplitude")) < tolerances[1]
    assert abs(metrics["horizontal_nyquist_dx_amplitude"]-4/op.dx) < tolerances[0]
    metrics["divergence_tolerance"], metrics["remaining_tolerance"] = tolerances
    return metrics


def fixed_reference(op, path):
    with np.load(path, allow_pickle=False) as archive:
        idx = archive["horizons"].tolist().index(100)
        ref = torch.from_numpy(archive["reference"][:, idx].astype(np.float64))
        ids = archive["trajectory_ids"].tolist()
    assert len(ids) == len(set(ids)) == 50
    out = op(ref)
    h = op.cell_heights
    def rms(f):
        return float(torch.sqrt(torch.mean(torch.sum(f.square()*h, dim=-1)/h.sum())))
    per_velocity_diff = torch.sum((out[:, 1:3]-ref[:, 1:3]).square()*h, dim=(1, 2, 3))
    per_velocity_energy = torch.sum(ref[:, 1:3].square()*h, dim=(1, 2, 3))
    def flux(f):
        return torch.mean(f[:, 0]*f[:, 2], dim=(-2, -1))
    summary = {"shape":list(ref.shape), "origin":99, "horizon":100, "target_frame":199,
               "reference_div_rms":rms(op.divergence(ref)), "projected_div_rms":rms(op.divergence(out)),
               "reference_wall_rms":float(op.wall_normal(ref).square().mean().sqrt()),
               "projected_wall_rms":float(op.wall_normal(out).square().mean().sqrt()),
               "relative_velocity_change_pooled":float((per_velocity_diff.sum()/per_velocity_energy.sum()).sqrt()),
               "relative_velocity_change_median_trajectory":float(torch.quantile((per_velocity_diff/per_velocity_energy).sqrt(), .5)),
               "physical_flux_mean_absolute_change":float((flux(ref)-flux(out)).abs().mean())}
    assert summary["projected_div_rms"] < 1e-10 and summary["projected_wall_rms"] < 1e-12
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("generated/full_data_manifest.json"))
    parser.add_argument("--fields", type=Path, default=Path("generated/factorial_study/phases/fno_coarse/principal/flux_seed20261116/test_selected_fields.npz"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_text())
    x, y = (np.array(manifest[key]) for key in ("x","y"))
    assert (len(x), len(y)) == (256,64)
    op = SolenoidalProjector(x,y)
    result = {
        "evidence": "computed CPU projection checks; no training",
        "operator": "finite-volume weighted velocity orthogonal projection; periodic backward second-order x, y face flux differences, linearly extrapolated zero-normal walls",
        "command": " ".join([sys.executable, *sys.argv]), "seed":20261204,
        "torch":str(torch.__version__), "numpy":np.__version__,
        "sha256":{str(p):sha256(p) for p in (args.manifest,args.fields,Path(__file__),Path(__file__).with_name("solenoidal.py"))},
        "coordinate_endpoints":{"x":[x[0],x[-1]],"y":[y[0],y[-1]],"y_walls":[0,1]},
        "dense_direct_odd_even":[dense_check(nx) for nx in (7,8)],
        "manufactured_and_random":{str(dtype):random_and_manufactured(SolenoidalProjector(x,y),x,y,dtype) for dtype in (torch.float64,torch.float32)},
        "heldout_reference":fixed_reference(op,args.fields), "status":"PASS",
    }
    content = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content+"\n")
    else:
        print(content)


if __name__ == "__main__":
    main()
