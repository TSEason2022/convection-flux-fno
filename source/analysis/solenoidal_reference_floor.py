"""Check the coarse-grid projector against unmodified held-out reference fields.

Run from the project root with
    .venv/bin/python source/analysis/solenoidal_reference_floor.py

The reference is the 100-step target, frame 199, from each of 50 trajectories.
Only one seed's field archive is needed because all seeds have the same targets.
The independent solver forms the whole velocity constraint matrix at each
horizontal mode and projects with its right singular vectors.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_extensions.solenoidal import SolenoidalProjector


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference(grid):
    archive = (ROOT / "generated/factorial_study/phases" / grid / "principal"
               / "field_seed20261116/test_selected_fields.npz")
    with np.load(archive, allow_pickle=False) as data:
        if int(data["origin"].item()) != 99 or data["horizons"].tolist() != [1, 10, 50, 100]:
            raise ValueError(f"Unexpected evaluation origin or horizons in {archive}")
        return data["reference"][:, -1].astype(np.float64), data["trajectory_ids"], archive


def wall_geometry(y):
    faces = np.r_[0.0, (y[:-1] + y[1:]) / 2, 1.0]
    heights = np.diff(faces)
    face_map = np.zeros((len(y) + 1, len(y)))
    interior = np.arange(1, len(y))
    face_map[interior, interior - 1] = face_map[interior, interior] = 0.5
    face_map[0, :2] = np.array([y[1], -y[0]]) / (y[1] - y[0])
    face_map[-1, -2:] = np.array([y[-1] - 1.0, 1.0 - y[-2]]) / (y[-1] - y[-2])
    return heights, face_map[[0, -1]], np.diff(face_map, axis=0) / heights[:, None]


def reference_project(velocity, dx, heights, walls, dy):
    batch, _, nx, ny = velocity.shape
    weights = np.sqrt(np.tile(heights, 2))
    fourier = np.fft.rfft(velocity, axis=2, norm="ortho")
    projected = np.empty_like(fourier)
    for k in range(nx // 2 + 1):
        shift = np.exp(-2j * np.pi * k / nx)
        delta_x = (3 - 4 * shift + shift**2) / (2 * dx)
        constraints = np.block([[delta_x * np.eye(ny), dy], [np.zeros_like(walls), walls]])
        _, singular, vh = np.linalg.svd(constraints / weights, full_matrices=False)
        rows = vh[singular > 1e-12 * singular[0]]
        physical = fourier[:, :, k].reshape(batch, 2 * ny)
        correction = ((physical * weights) @ rows.T) @ rows.conj() / weights
        projected[:, :, k] = (physical - correction).reshape(batch, 2, ny)
    return np.fft.irfft(projected, n=nx, axis=2, norm="ortho")


def residual(velocity, dx, heights, walls, dy):
    ux, uy = velocity[:, 0], velocity[:, 1]
    div = (3 * ux - 4 * np.roll(ux, 1, axis=1) + np.roll(ux, 2, axis=1)) / (2 * dx) + uy @ dy.T
    return {
        "divergence_volume_weighted_rms": float(np.sqrt(np.mean(np.sum(div**2 * heights, axis=-1)))),
        "extrapolated_wall_normal_rms": float(np.sqrt(np.mean((uy @ walls.T)**2))),
    }


def main():
    manifest_files = [ROOT / "generated/full_data_manifest.json", ROOT / "generated/native_metadata/manifest.json"]
    coarse_grid, native_grid = [json.loads(p.read_text()) for p in manifest_files]
    x, y = np.array(coarse_grid["x"]), np.array(coarse_grid["y"])
    xn, yn = np.array(native_grid["x"]), np.array(native_grid["y"])
    np.testing.assert_allclose(x, xn.reshape(-1, 2).mean(axis=1), atol=1e-7, rtol=0)
    np.testing.assert_allclose(y, yn.reshape(-1, 2).mean(axis=1), atol=1e-7, rtol=0)
    coarse, ids, coarse_path = reference("fno_coarse")
    native, native_ids, native_path = reference("fno_native")
    np.testing.assert_array_equal(ids, native_ids)
    if coarse.shape != (50, 4, 256, 64) or native.shape != (50, 4, 512, 128):
        raise ValueError("Unexpected dimensions")
    averaged = native.reshape(50, 4, 256, 2, 64, 2).mean(axis=(3, 5)).astype(np.float32)
    np.testing.assert_array_equal(averaged, coarse)
    heights, walls, dy = wall_geometry(y)
    dx = (x[-1] - x[0]) / (len(x) - 1)
    v = coarse[:, 1:3]
    projected = reference_project(v, dx, heights, walls, dy)
    delta = projected - v
    delta_energy = np.sum(delta**2 * heights, axis=(1, 2, 3))
    original_energy = np.sum(v**2 * heights, axis=(1, 2, 3))
    per_trajectory = np.sqrt(delta_energy / original_energy)
    dflux = np.mean(coarse[:, 0] * delta[:, 1], axis=(1, 2))
    result = {
        "status": "passed", "command": ".venv/bin/python source/analysis/solenoidal_reference_floor.py",
        "evidence": "offline computed reference-target diagnostic; post hoc, no training",
        "trajectories": len(ids), "horizon": 100, "target_frame": 199, "coarse_shape": list(coarse.shape),
        "source_seed_for_shared_targets": 20261116, "noise_groups": [8, 9],
        "coarse_first_last_xy": {"x": x[[0,-1]].tolist(), "y": y[[0,-1]].tolist()},
        "native_first_last_xy": {"x": xn[[0,-1]].tolist(), "y": yn[[0,-1]].tolist()},
        "max_error_coarse_vs_native_block_mean_after_float32_rounding": float(abs(averaged - coarse).max()),
        "outer_sample_row_uy_rms": {"native": float(np.sqrt(np.mean(native[:, 2, :, [0, -1]]**2))),
                                    "coarse": float(np.sqrt(np.mean(v[:, 1, :, [0, -1]]**2)))},
        "reference_residual": residual(v, dx, heights, walls, dy),
        "independent_projected_residual": residual(projected, dx, heights, walls, dy),
        "pooled_relative_velocity_change_l2_volume_weighted": float(np.sqrt(delta_energy.sum()/original_energy.sum())),
        "relative_velocity_change_by_trajectory_min_median_max": np.quantile(per_trajectory, [0, 0.5, 1]).tolist(),
        "physical_flux_change_mae": float(np.abs(dflux).mean()), "physical_flux_change_abs_max": float(abs(dflux).max()),
        "solver": "NumPy weighted SVD of full constraints per Fourier mode, singular-value rtol=1e-12",
        "operator_check": {}, "inputs_sha256": {str(f.relative_to(ROOT)): digest(f) for f in
            [*manifest_files, coarse_path, native_path, ROOT / "research_extensions/solenoidal.py"]},
    }
    torch.set_num_threads(1)
    for dtype, atol in [(torch.float64, 1e-12), (torch.float32, 2e-6)]:
        op = SolenoidalProjector(x, y).to(dtype=dtype, device="cpu")
        u = torch.tensor(coarse, dtype=dtype)
        with torch.no_grad():
            output = op(u)
        np.testing.assert_array_equal(output[:, [0, 3]].numpy(), u[:, [0, 3]].numpy())
        actual = output[:, 1:3].double().numpy()
        np.testing.assert_allclose(actual, projected, atol=atol, rtol=0)
        result["operator_check"][str(dtype)] = {"max_abs_velocity_difference": float(abs(actual - projected).max()),
            "atol": atol, "rtol": 0, "residual": residual(actual, dx, heights, walls, dy)}
    output_path = ROOT / "generated/report_analysis/solenoidal_reference_floor.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
