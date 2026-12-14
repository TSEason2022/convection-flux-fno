"""Offline grid-aware diagnostics; does not select models or alter training.

Use the exact grid matching the stored physical predictions. The divergence
operator has a nonzero reference discretization floor and is not an exact PDE
residual. Coarse outer cells are not the Dirichlet walls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_grid(x, y, shape, edge_rows):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or (len(x), len(y)) != tuple(shape):
        raise ValueError("Coordinate dimensions do not match stored fields")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite coordinates")
    if len(x) < 4 or edge_rows < 1 or len(y) <= 2 * edge_rows:
        raise ValueError("Grid too small for requested interior/boundary bands")
    if not ((np.diff(x) > 0).all() and (np.diff(y) > 0).all()):
        raise ValueError("Coordinates must be strictly increasing")
    if not np.allclose(np.diff(x), np.diff(x).mean(), rtol=1e-4, atol=1e-7):
        raise ValueError("Spectral horizontal derivative requires uniform x")
    return x, y


def divergence(fields, x, y):
    """Physical fields [..., channel, x, y], channel order b,ux,uy,p."""
    ux, uy = fields[..., 1, :, :], fields[..., 2, :, :]
    k = 2 * np.pi * np.fft.fftfreq(len(x), d=float(np.diff(x).mean()))
    # The real part assigns the even-grid Nyquist derivative its real-grid zero.
    dx = np.fft.ifft(np.fft.fft(ux, axis=-2) * (1j * k[:, None]), axis=-2).real
    return dx + np.gradient(uy, y, axis=-1, edge_order=2)


def summarize(prediction, reference, x, y, channel_std, horizons, edge_rows=2):
    p, r = np.asarray(prediction, dtype=float), np.asarray(reference, dtype=float)
    if p.shape != r.shape or p.ndim != 5 or p.shape[2] != 4:
        raise ValueError("Expected matching [context,horizon,4,x,y] physical fields")
    if len(horizons) != p.shape[1] or len(set(horizons)) != len(horizons):
        raise ValueError("Horizon labels do not match prediction dimensions")
    x, y = check_grid(x, y, p.shape[-2:], edge_rows)
    std = np.asarray(channel_std, dtype=float)
    if std.shape != (4,) or not np.isfinite(std).all() or not (std > 0).all():
        raise ValueError("Need four positive finite training-channel scales")
    bands = np.r_[0:edge_rows, len(y)-edge_rows:len(y)]
    output = {}
    for j, horizon in enumerate(horizons):
        valid_p = np.isfinite(p[:, j]).all(axis=(1, 2, 3))
        valid_r = np.isfinite(r[:, j]).all(axis=(1, 2, 3))
        entry = {
            "nonfinite_prediction_contexts": int((~valid_p).sum()),
            "nonfinite_reference_contexts": int((~valid_r).sum()),
            "context_count": len(p),
            "failed_prediction_indices": np.flatnonzero(~valid_p).tolist(),
            "failed_reference_indices": np.flatnonzero(~valid_r).tolist(),
        }
        if not (valid_p.all() and valid_r.all()):
            entry.update(status="nonfinite_fields", metrics=None,
                         no_failed_cases_discarded=True)
            output[str(horizon)] = entry
            continue
        dp, dr = divergence(p[:, j], x, y), divergence(r[:, j], x, y)
        v, vr = p[:, j, 1:3], r[:, j, 1:3]
        scale = std[None, 1:3, None, None]
        interior = slice(edge_rows, -edge_rows)
        values = {
            "divergence_RMS_prediction_interior": np.sqrt(np.mean(dp[..., interior]**2)),
            "divergence_RMS_reference_interior": np.sqrt(np.mean(dr[..., interior]**2)),
            "divergence_RMS_prediction_minus_reference_interior": np.sqrt(np.mean((dp[..., interior]-dr[..., interior])**2)),
            "near_wall_band_velocity_RMS_error": np.sqrt(np.mean((v[..., bands]-vr[..., bands])**2)),
            "near_wall_band_reference_velocity_RMS": np.sqrt(np.mean(vr[..., bands]**2)),
            "near_wall_band_velocity_normalized_RMS_error": np.sqrt(np.mean(((v[..., bands]-vr[..., bands])/scale)**2)),
            "interior_velocity_normalized_RMS_error": np.sqrt(np.mean(((v[..., interior]-vr[..., interior])/scale)**2)),
        }
        if not all(np.isfinite(val) for val in values.values()):
            entry.update(status="nonfinite_derived_metrics", metrics=None,
                         no_failed_cases_discarded=True)
        else:
            entry.update(status="finite", metrics={k: float(v) for k, v in values.items()})
        output[str(horizon)] = entry
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True,
                        help="Exact-grid NPZ (pilot.npz) or expanded manifest JSON with x,y")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--edge-rows", type=int, default=2)
    args = parser.parse_args()
    if args.output.resolve() in (args.fields.resolve(), args.grid.resolve()):
        raise ValueError("Output must not overwrite an input")
    with np.load(args.fields, allow_pickle=False) as a:
        horizons = a["horizons"].tolist() if "horizons" in a else list(range(1, a["prediction"].shape[1]+1))
        std = a["channel_std"] if "channel_std" in a else a["std"]
        if args.grid.suffix == ".json":
            grid = json.loads(args.grid.read_text())
            x, y = grid["x"], grid["y"]
        else:
            with np.load(args.grid, allow_pickle=False) as grid:
                x, y = grid["x"], grid["y"]
        result = {
            "evidence": "computed exploratory offline diagnostics; no training/model selection",
            "command": f".venv/bin/python source/analysis/kinematic_diagnostics.py --fields {args.fields} --grid {args.grid} --output {args.output} --edge-rows {args.edge_rows}",
            "source_sha256": sha256(Path(__file__)),
            "input_sha256": {str(p): sha256(p) for p in (args.fields, args.grid)},
            "dimensions": list(a["prediction"].shape),
            "horizons": horizons,
            "grid": {"shape": [len(x), len(y)], "x_spacing": float(np.diff(x).mean()),
                     "y_min": float(min(y)), "y_max": float(max(y)),
                     "interior_excluded_rows_each_side": args.edge_rows},
            "channel_order": ["b", "ux", "uy", "p"],
            "aggregation": "RMS is sqrt(mean(square)) pooled with equal weight over all saved contexts and applicable grid cells/channels; it is not mean of per-context RMS. Inputs are physical fields converted to float64 for analysis.",
            "interpretation": "Same discretization applied to prediction and reference. Spectral periodic dx and second-order nonperiodic dy; nonzero reference floor is retained. These are grid diagnostics, not exact PDE residuals. Outer bands are stored-grid cell centers, not hard wall constraints. Contexts are not necessarily independent.",
            "by_horizon": summarize(a["prediction"], a["reference"], x, y, std, horizons, args.edge_rows),
        }
        if "trajectory_ids" in a:
            result["trajectory_ids"] = a["trajectory_ids"].tolist()
        if "origin" in a:
            result["origin"] = int(a["origin"])
        elif "origins" in a:
            result["context_origins_in_source"] = a["origins"].tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"output": str(args.output), "horizons": horizons,
                      "status": "finite" if all(x["status"] == "finite" for x in result["by_horizon"].values()) else "nonfinite_flagged"}))


if __name__ == "__main__":
    main()
