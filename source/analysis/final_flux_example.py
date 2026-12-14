"""Plot a fixed held-out field pair used to illustrate spatially averaged flux.

From the project root:
  python source/analysis/final_flux_example.py --extract  # from archived full fields
  python source/analysis/final_flux_example.py            # from the portable case
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "generated/factorial_study/phases/fno_coarse/principal/flux_seed20261116"
MANIFEST = ROOT / "generated/full_data_manifest.json"
OUTPUT = ROOT / "generated/report_analysis"
TRAJECTORY = "ra1e8_amp06_group08"
HORIZON = 100


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def physical_flux(frame):
    return frame[0].astype(np.float64) * frame[2].astype(np.float64)


def extract(case):
    fields = RUN / "test_selected_fields.npz"
    metrics_file = RUN / "test_metrics.json"
    metrics = json.loads(metrics_file.read_text())
    manifest = json.loads(MANIFEST.read_text())
    spec = json.loads((RUN / "frozen_config.json").read_text())["spec"]
    source = next(row for row in manifest["trajectories"] if row["id"] == TRAJECTORY)
    manifest_hash = digest(MANIFEST)
    if (manifest_hash != metrics["manifest_sha256"] or source["split"] != "test"
            or manifest["channels"] != ["buoyancy", "velocity_x", "velocity_y", "pressure"]):
        raise ValueError("Test split, manifest identity, or channel order differs.")
    if (spec["seed"], spec["lambda_flux"], spec["project_mean_uy"]) != (20261116, 0.01, False):
        raise ValueError("Unexpected training configuration.")
    with np.load(fields, allow_pickle=False) as z:
        i, = np.flatnonzero(z["trajectory_ids"] == TRAJECTORY)
        j, = np.flatnonzero(z["horizons"] == HORIZON)
        origin = int(z["origin"])
        reference = z["reference"][i, j].copy()
        prediction = z["prediction"][i, j].copy()
    point = next(row for row in metrics["by_rayleigh"]["100000000"]["horizons"]["100"]
                 ["model"]["per_trajectory"] if row["id"] == TRAJECTORY)
    for frame, archived_q in [(reference, point["q_reference"]), (prediction, point["q_prediction"])]:
        np.testing.assert_allclose(physical_flux(frame).mean(), archived_q, rtol=1e-12, atol=1e-14)
    metadata = {
        "trajectory": TRAJECTORY, "split": "test", "rayleigh": source["rayleigh"],
        "amplitude": source["amplitude"], "noise_group": source["group_id"],
        "seed": spec["seed"], "lambda_flux": spec["lambda_flux"], "mean_uy_projection": False,
        "selection": "Middle Rayleigh number and amplitude; first test noise group and training seed.",
        "origin": origin, "horizon": HORIZON, "target_frame": origin + HORIZON,
        "target_time": source["times"][origin + HORIZON],
        "layout": ["channel", "x", "y"], "channels": manifest["channels"],
        "reference_q": point["q_reference"], "prediction_q": point["q_prediction"],
        "fields_path": str(fields.relative_to(ROOT)), "fields_sha256": digest(fields),
        "metrics_path": str(metrics_file.relative_to(ROOT)), "metrics_sha256": digest(metrics_file),
        "manifest_path": str(MANIFEST.relative_to(ROOT)), "manifest_sha256": manifest_hash,
    }
    np.savez_compressed(case, reference=reference, prediction=prediction,
                        x=manifest["x"], y=manifest["y"], metadata=json.dumps(metadata, indent=2))


def plot(case, output):
    with np.load(case, allow_pickle=False) as sample:
        reference, prediction = sample["reference"], sample["prediction"]
        x, y = sample["x"], sample["y"]
        metadata = json.loads(str(sample["metadata"].item()))
    for frame in (reference, prediction):
        if frame.shape != (4, len(x), len(y)) or frame.dtype != np.float32:
            raise ValueError("Expected a float32 frame with four physical fields on (x, y).")
    dx, dy = np.diff(x).mean(), np.diff(y).mean()
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("Coordinates must increase in the physical x and y directions.")
    # Extend one cell periodically across the horizontal seam. Clip vertical half-cells at the walls.
    extent = (x[0] - dx/2, x[-1] + 1.5*dx, y[0] - dy/2, y[-1] + dy/2)
    fluxes = [physical_flux(frame) for frame in (reference, prediction)]
    q = [flux.mean() for flux in fluxes]
    np.testing.assert_allclose(q, [metadata["reference_q"], metadata["prediction_q"]],
                               rtol=1e-12, atol=1e-14)
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 8.5, "pdf.fonttype": 42})
    width, height = 6.60, 2.37
    fig = plt.figure(figsize=(width, height), facecolor="white")
    def box(x_pos, y_pos, w, h):
        return [x_pos/width, y_pos/height, w/width, h/height]

    columns = [(r"Vertical velocity $u_y$", [reference[2], prediction[2]], 0.75),
               (r"Local flux $b\,u_y$", fluxes, 0.45)]
    # Both rows in a column use the same physical scale and aspect ratio.
    for col, (title, maps, limit) in enumerate(columns):
        if max(np.abs(values).max() for values in maps) > limit:
            raise ValueError("A shared color scale would clip a field.")
        x_pos = (0.90, 3.88)[col]
        panel_width = 2.15
        panel_height = panel_width / 4
        norm = Normalize(vmin=-limit, vmax=limit)
        for row, (values, bottom) in enumerate(zip(maps, [1.42, 0.48])):
            ax = fig.add_axes(box(x_pos, bottom, panel_width, panel_height))
            display = np.concatenate((values, values[:1]), axis=0)
            # The monotonic lightness scale preserves the field ordering in a grayscale copy.
            im = ax.imshow(display.T, cmap="cividis", norm=norm, origin="lower",
                           interpolation="nearest", extent=extent, aspect="equal")
            ax.set(xlim=(0, 4), ylim=(0, 1), xticks=[0, 2, 4], yticks=[0, 1])
            ax.tick_params(labelsize=8.3, length=2, width=0.55, pad=2, labelbottom=(row==1),
                           labelleft=(col==0), bottom=(row==1), left=(col==0))
            if not row:
                ax.set_title(title, fontsize=10, pad=6, loc="center")
            else:
                ax.set_xlabel(r"$x$", fontsize=8.3, labelpad=0)
            if col == 0 and row == 0:
                ax.text(-0.035, 1.13, r"$y$", transform=ax.transAxes, ha="right",
                        va="bottom", fontsize=8.3)
            for spine in ax.spines.values():
                spine.set(color="0.50", linewidth=0.5)
        cax=fig.add_axes(box(x_pos+panel_width+0.09, 0.48, 0.075, 1.42+panel_height-0.48))
        cb=fig.colorbar(im, cax=cax, ticks=[-limit, 0, limit])
        cb.ax.tick_params(labelsize=8.3, length=2, width=0.55, pad=2)
        cb.outline.set_linewidth(0.5)
    fig.text(.015, 2.09/height, r"$q_{\mathrm{c}}=\langle b\,u_y\rangle$", fontsize=8.4, va="center")
    for row, (label, bottom) in enumerate(zip(["Reference", "Prediction"], [1.42, .48])):
        ypos=bottom+panel_height/2
        fig.text(.015, (ypos+.075)/height, label, fontsize=9, va="center")
        fig.text(.015, (ypos-.095)/height, rf"$q_{{\mathrm{{c}}}}={q[row]:.5f}$", fontsize=8.3, va="center")
    fig.savefig(output/"flux_example.pdf", facecolor="white")
    fig.savefig(output/"flux_example.png", dpi=280, facecolor="white")
    plt.close(fig)
    print(f"{metadata['trajectory']} at h={HORIZON}: reference q_c={q[0]:.16g}, prediction q_c={q[1]:.16g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="build portable sample from full run")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--case", type=Path, help="portable NPZ path (default in output directory)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    case = args.case if args.case is not None else args.output_dir / "flux_example_case.npz"
    if args.extract:
        case.parent.mkdir(parents=True, exist_ok=True)
        extract(case)
    plot(case, args.output_dir)


if __name__ == "__main__":
    main()
