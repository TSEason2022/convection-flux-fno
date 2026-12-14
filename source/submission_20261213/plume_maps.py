"""Plot matched local buoyancy transport for one held-out trajectory.

Run with --extract to refresh the portable b and u_y fields from the full archive.
The default CPU path uses only plume_case.npz, NumPy and Matplotlib.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GENERATED = Path(__file__).resolve().parents[2] / "generated"
RUN = GENERATED / "coarse_flux_0p1/principal/flux_seed20261116"
OUT = GENERATED / "submission_20261213"
CASE = OUT / "plume_case.npz"
TRAJECTORY = "ra1e8_amp06_group08"
HORIZONS = (1, 100)
LIMIT = 0.05


def extract():
    snapshots = RUN / "test_selected_fields.npz"
    test = json.loads((RUN / "test_metrics.json").read_text())
    training = json.loads((RUN / "training_summary.json").read_text())
    spec = training["spec"]
    if (spec["seed"], spec["lambda_flux"], spec["project_mean_uy"]) != (20261116, 0.1, False):
        raise ValueError("Expected the uncorrected full-flux model at weight 0.1")
    if training["best_checkpoint_sha256"] != test["checkpoint_sha256"] or test["split"] != "test":
        raise ValueError("Expected held-out scores for the validation-selected checkpoint")

    with np.load(snapshots, allow_pickle=False) as data:
        i, = np.flatnonzero(data["trajectory_ids"] == TRAJECTORY)
        indices = [data["horizons"].tolist().index(h) for h in HORIZONS]
        if int(data["origin"]) != test["origin"] or test["origin"] != 99:
            raise ValueError("Expected forecasts from frame 99")
        # Axes are source, horizon, physical channel (b, u_y), x and y.
        fields = np.stack([data[key][i, indices][:, (0, 2)] for key in ("reference", "prediction")])

    with (GENERATED / "reviewer_diagnostics/plume_matched_trajectories.csv").open() as stream:
        correlations = {int(row["horizon"]): float(row["pearson_xy"]) for row in csv.DictReader(stream)
                        if row["id"] == TRAJECTORY and row["corrected"] == "False"
                        and row["seed"] == str(spec["seed"]) and row["lambda_flux"] == "0.1"}
    scores = test["by_rayleigh"]["100000000"]["horizons"]
    records = [next(row for row in scores[str(h)]["model"]["per_trajectory"]
                    if row["id"] == TRAJECTORY) for h in HORIZONS]
    with snapshots.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    np.savez_compressed(CASE, fields=fields, trajectory=TRAJECTORY, horizons=HORIZONS,
                        seed=spec["seed"], weight=spec["lambda_flux"], snapshot_sha256=digest,
                        checkpoint_sha256=test["checkpoint_sha256"],
                        spatial_r=[correlations[h] for h in HORIZONS],
                        reference_flux=[row["reference_q_covariance_component"] for row in records],
                        predicted_flux=[row["q_covariance_component"] for row in records])


def checked_maps():
    with np.load(CASE, allow_pickle=False) as data:
        np.testing.assert_equal(data["horizons"], HORIZONS)
        if (data["trajectory"].item(), data["seed"].item(), data["weight"].item()) != (TRAJECTORY, 20261116, 0.1):
            raise ValueError("Unexpected case metadata")
        fields = data["fields"].astype(np.float64)
        if fields.shape != (2, 2, 2, 256, 64) or not np.isfinite(fields).all():
            raise ValueError("Invalid saved buoyancy and vertical velocity")
        fluctuations = fields - fields.mean(axis=-2, keepdims=True)
        maps = fluctuations[:, :, 0] * fluctuations[:, :, 1]
        np.testing.assert_allclose(maps.mean(axis=(-2, -1)),
                                   [data["reference_flux"], data["predicted_flux"]],
                                   atol=1e-12, rtol=0)
        r = [np.corrcoef(pair.reshape(2, -1))[0, 1] for pair in maps.transpose(1, 0, 2, 3)]
        np.testing.assert_allclose(r, data["spatial_r"], atol=1e-12, rtol=0)
        print(f"{TRAJECTORY}, step 1 and 100 spatial correlations: {r[0]:.8f}, {r[1]:.8f}")
        print(f"Color saturation at ±{LIMIT}: {np.mean(np.abs(maps) > LIMIT):.3%} of pixels")
    return maps


def plot(maps):
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.linewidth": 0.45, "axes.edgecolor": "#52565b",
                         "xtick.labelsize": 8, "ytick.labelsize": 8})
    width, height = 5.5, 2.14
    fig = plt.figure(figsize=(width, height))
    panel = 2.17
    for row, label in enumerate(("Reference", "Prediction")):
        y = 1.365 - row * 0.65
        fig.text(0.55 / width, (y + panel / 8) / height, label, ha="right", va="center")
        for column, h in enumerate(HORIZONS):
            x = 0.88 + column * (panel + 0.21)
            ax = fig.add_axes([x / width, y / height, panel / width, panel / (4 * height)])
            # The centers of the first coarse cells are x=1/256, y=1/254.
            # Repeat the periodic seam and crop at the two physical walls.
            values = np.pad(maps[row, column], ((0, 1), (0, 0)), mode="wrap")
            image = ax.imshow(values.T, origin="lower", aspect="equal", interpolation="nearest",
                              extent=(-1 / 256, 4 + 3 / 256, -1 / 254, 1 + 1 / 254),
                              cmap="RdBu_r", vmin=-LIMIT, vmax=LIMIT)
            ax.set(xlim=(0, 4), ylim=(0, 1), xticks=range(5), yticks=(0, 1))
            ax.tick_params(length=2, width=0.45, pad=1.8, bottom=bool(row), labelbottom=bool(row),
                           left=not column, labelleft=not column)
            if row == 0:
                ax.set_title(f"Step {h}", fontsize=10, pad=4)
            else:
                ax.set_xlabel("$x$", labelpad=0)
            if column == 0:
                ax.text(-0.062, 0.5, "$y$", transform=ax.transAxes, va="center", ha="center")

    scale = fig.add_axes([1.67 / width, 0.195 / height, 2.88 / width, 0.08 / height])
    bar = fig.colorbar(image, cax=scale, orientation="horizontal", extend="both",
                       ticks=(-0.05, -0.025, 0, 0.025, 0.05))
    bar.set_ticklabels(["−0.05", "−0.025", "0", "0.025", "0.05"])
    bar.ax.tick_params(length=2, width=0.45, pad=1.5)
    fig.text(1.40 / width, 0.235 / height, r"$b' u_y'$", ha="right", va="center", fontsize=10)
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"plume_maps.{extension}", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Refresh the case from full snapshots")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.extract:
        extract()
    plot(checked_maps())
