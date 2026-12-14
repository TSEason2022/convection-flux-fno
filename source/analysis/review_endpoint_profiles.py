"""Resolve saved 100-step convective flux into horizontal-mean profiles by height."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from verify_weight_response import Deviations, FIELDS, HORIZONS, SEEDS, read_endpoint, require

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "generated"
OUT = GEN / "reviewer_diagnostics/time_transport_endpoint_profile"
WEIGHTS = (0.0, 0.01, 0.1)


def axes_profiles(arrays, field):
    endpoint = read_endpoint(arrays, field)
    b, u = endpoint[:, 0], endpoint[:, 2]
    b_bar, u_bar = b.mean(axis=1), u.mean(axis=1)
    return ((b*u).mean(axis=1), b_bar*u_bar,
            ((b-b_bar[:, None])*(u-u_bar[:, None])).mean(axis=1))


def evaluate(run, weight, corrected, seed, manifest, ids_to_ra, errors):
    record = json.loads((run / "test_metrics.json").read_text())
    training = json.loads((run / "training_summary.json").read_text())
    spec = training["spec"]
    require((spec["lambda_flux"], spec["project_mean_uy"], spec["seed"]) == (weight, corrected, seed),
            f"Unexpected run identity {run}")
    require(record["split"] == "test" and record["origin"] == 99 and record["horizons"] == HORIZONS
            and training["best_checkpoint_sha256"] == record["checkpoint_sha256"], f"Wrong endpoint {run}")
    with np.load(run / "test_selected_fields.npz", allow_pickle=False) as z:
        ids = z["trajectory_ids"].tolist()
        require(len(ids) == 50 and set(ids) == set(ids_to_ra) and list(z["horizons"]) == HORIZONS
                and z["origin"].item() == 99, f"Wrong saved field identity {run}")
        values = {label: axes_profiles(z, label) for label in ("prediction", "reference", "persistence")}
    for label, (total, fixed, fluct) in values.items():
        errors.check("profile_closure", total, fixed+fluct, (run, label))
    data, scores, trajectories = [], [], []
    for key, section in record["by_rayleigh"].items():
        ra = int(key)
        take = np.array([i for i, name in enumerate(ids) if ids_to_ra[name] == ra])
        require(len(take) == 10, f"Unexpected regime size {run}/{key}")
        scale = section["q_scale_training"]
        errors.check("training_scale", scale, manifest["normalization"]["q_by_rayleigh"][key]["scale"], (run, ra))
        model, mean_flow, stripped = (column[take] for column in values["prediction"])
        reference, reference_mean, _ = (column[take] for column in values["reference"])
        persistence = values["persistence"][0][take]
        originals = section["horizons"]["100"]
        for method, pred in (("model", model), ("persistence", persistence)):
            raw = originals[method]
            archived_cases = {r["id"]: r for r in raw["per_trajectory"]}
            for i, j in enumerate(take):
                row = archived_cases[ids[j]]
                errors.check("profile_mean_vs_trajectory_q", pred[i].mean(), row["q_prediction"], (run, ids[j], method))
                errors.check("profile_mean_vs_trajectory_q", reference[i].mean(), row["q_reference"], (run, ids[j], method))
                if method == "model":
                    errors.check("profile_mean_vs_trajectory_terms", [mean_flow[i].mean(), stripped[i].mean()],
                                 [row["q_mean_flow_component"], row["q_covariance_component"]], (run, ids[j]))
            score = np.abs(np.sort(pred.mean(axis=1))-np.sort(reference.mean(axis=1))).mean()/scale
            errors.check("profile_mean_vs_regime_w1", score, raw["q_w1_train_scaled"], (run, ra, method))
        label = dict(lambda_flux=weight, mean_flow_correction=corrected, seed=seed, rayleigh=ra)
        raw_profiles = dict(q_reference=reference, q_prediction=model, q_prediction_zero_mode=mean_flow,
                            q_prediction_stripped=stripped, q_persistence=persistence,
                            q_reference_zero_mode=reference_mean)
        for y_index, height in enumerate(manifest["y"]):
            values_at_height = {name: float(p[:, y_index].mean()) for name, p in raw_profiles.items()}
            data.append(dict(**label, y=height, q_training_sd=scale, **values_at_height))
        for method, pred in (("model", model), ("terminal_stripped", stripped), ("persistence", persistence)):
            diff = (pred-reference)/scale
            for case, error in zip(take, np.abs(diff).mean(axis=1), strict=True):
                trajectories.append(dict(**label, estimator=method, trajectory=ids[case],
                                         paired_profile_mae_scaled=float(error)))
            scores.append(dict(**label, estimator=method,
                               paired_profile_mae_scaled=float(np.abs(diff).mean()),
                               mae_of_ensemble_mean_profile_scaled=float(np.abs(diff.mean(axis=0)).mean()),
                               paired_volume_q_mae_scaled=float(np.abs(diff.mean(axis=1)).mean()),
                               volume_q_w1_scaled=float(np.abs(np.sort(pred.mean(axis=1))
                                                             - np.sort(reference.mean(axis=1))).mean()/scale)))
    return data, scores, trajectories


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def figure(records, regimes):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(regimes), figsize=(10.3, 3.7), sharey=True, sharex=True)
    colors = ("#181818", "#ae4b27", "#16708b")
    keys = ("q_reference", "q_prediction", "q_prediction_stripped")
    labels = ("Reference", "Forecast", "Forecast after mean-flow removal")
    styles = ("-", "-", "--")
    for ax, ra in zip(axes, regimes):
        eligible = [r for r in records if r["rayleigh"] == ra and r["lambda_flux"] == .1
                    and not r["mean_flow_correction"]]
        for key, color, style in zip(keys, colors, styles):
            curves = [[r[key]/r["q_training_sd"] for r in eligible if r["seed"] == seed] for seed in SEEDS]
            y = [r["y"] for r in eligible if r["seed"] == SEEDS[0]]
            for v in curves[1:]:
                if key == "q_reference":
                    np.testing.assert_array_equal(v, curves[0])
            if key != "q_reference":
                ax.fill_betweenx(y, np.min(curves, axis=0), np.max(curves, axis=0), color=color,
                                 alpha=0.12, linewidth=0)
            ax.plot(np.mean(curves, axis=0), y, color=color, ls=style, lw=1.55)
        ax.axvline(0, color="#aaa", lw=.6, zorder=-2)
        ax.grid(axis="y", color="#e2e2e2", lw=.6)
        ax.set_ylim(0, 1)
        ax.set_title(rf"$Ra=10^{{{round(np.log10(ra))}}}$", fontsize=12)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel(r"Height $y/H$")
    fig.subplots_adjust(left=.058, right=.995, top=.78, bottom=.21, wspace=.14)
    fig.legend([Line2D([], [], color=c, ls=s, lw=1.7) for c, s in zip(colors, styles)],
               labels, loc="upper center", ncols=3, frameon=False)
    fig.text(.52,.08, r"Horizontal mean convective flux $\langle b u_y\rangle_x/s_{Ra}$",
             ha="center", fontsize=12)
    fig.text(.52,.012, r"Frame 199 after 100 forecast steps, $\lambda=0.1$, coarse grid. "
             "Bands span three training seeds. Each seed averages ten test trajectories per regime.",
             ha="center", fontsize=9)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT.with_suffix(suffix), dpi=200)
    plt.close(fig)


def main():
    manifest_path = GEN / "full_data_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    require(manifest["channels"] == FIELDS and manifest["shape_per_trajectory"] == [200,4,256,64],
            "Unexpected physical grid or channel order")
    held_out = {r["id"]: int(r["rayleigh"]) for r in manifest["trajectories"] if r["split"] == "test"}
    require(len(held_out) == 50 and len(manifest["y"]) == 64, "Unexpected sample")
    records, scores, trajectories, checkpoints = [], [], [], []
    errors = Deviations()
    for weight in WEIGHTS:
        for corrected in (False, True):
            parent = GEN / "factorial_study/phases/fno_coarse"
            if weight == .1:
                parent = GEN / ("robustness_extensions/corrected_0p1" if corrected else "coarse_flux_0p1")
            arm = ("projected_" if corrected else "") + ("field" if weight == 0 else "flux")
            for seed in SEEDS:
                path = parent / "principal" / f"{arm}_seed{seed}"
                profile, assessment, cases = evaluate(path, weight, corrected, seed, manifest, held_out, errors)
                records.extend(profile)
                scores.extend(assessment)
                trajectories.extend(cases)
                metrics = json.loads((path / "test_metrics.json").read_text())
                checkpoints.append({"source": str(path.relative_to(ROOT)), "seed": seed,
                                    "checkpoint_sha256": metrics["checkpoint_sha256"]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_csv(OUT.with_suffix(".csv"), records)
    write_csv(OUT.with_name(OUT.name+"_scores.csv"), scores)
    trajectory_file = OUT.with_name(OUT.name+"_trajectories.csv")
    write_csv(trajectory_file, trajectories)
    figure(records, sorted(set(held_out.values())))
    macro = []
    for weight in WEIGHTS:
        for corrected in (False, True):
            for method in ("model", "terminal_stripped", "persistence"):
                rows = [r for r in scores if (r["lambda_flux"], r["mean_flow_correction"], r["estimator"])
                        == (weight, corrected, method)]
                macro.append(dict(lambda_flux=weight, mean_flow_correction=corrected, estimator=method,
                                  **{k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k.endswith("_scaled")}))
    receipt = dict(evidence="computed", command=".venv/bin/python -B source/analysis/review_endpoint_profiles.py",
                   status="all archived scalar checks passed", source_manifest_sha256=hashlib.sha256(
                       manifest_path.read_bytes()).hexdigest(), field_axes=["trajectory","forecast step","channel","x","y"],
                   dimensions=[50,4,4,256,64], origin=99, target_frame=199, horizon=100, seeds=SEEDS,
                   method="At each height and in each trajectory compute arithmetic means over x. All factors "
                   "come from the same saved float32 physical field, promoted to float64 before multiplying. "
                   "Subtract the horizontal means of b and u_y separately before computing their covariance. "
                   "Each output curve averages ten held-out trajectories per Rayleigh and seed. "
                   "Height samples are the dataset's 64 block-average coordinates. Volume q uses the stored "
                   "arithmetic average across these 64 rows. The paired profile MAE takes absolute error at each "
                   "trajectory and height before averaging. The model and stripped forecast share all earlier states. "
                   "Only convective transport is computed. A total heat balance also needs the diffusive flux. "
                   "A single target time cannot establish a time-averaged balance.",
                   solver="CPU NumPy float64 reductions", absolute_tolerance=1e-12, relative_tolerance=0,
                   max_absolute_check_errors=dict(errors.maxima),
                   profile_rows=len(records), score_rows=len(scores), checkpoints=checkpoints, macro=macro,
                   trajectory_rows=len(trajectories),
                   trajectory_sha256=hashlib.sha256(trajectory_file.read_bytes()).hexdigest())
    OUT.with_suffix(".json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"errors": dict(errors.maxima), "macro": macro[-6:]}))


if __name__ == "__main__":
    main()
