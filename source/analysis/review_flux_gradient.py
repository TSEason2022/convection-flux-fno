"""Measure output-space geometry of the physical convective-flux Jacobian."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from verify_weight_response import ATOL, FIELDS, HORIZONS, ORIGIN, SEEDS, read_json, require

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "generated/reviewer_diagnostics"
WEIGHTS = (0.0, 0.01, 0.1)
GRID = (256, 64)


def geometry(field):
    """One ratio per trajectory and horizon; field shape is (n,h,x,y)."""
    profile = field.mean(axis=-2, keepdims=True)
    residual = field - profile
    total = (field**2).mean(axis=(-2, -1))
    zero = (profile**2).mean(axis=(-2, -1))
    nonzero = (residual**2).mean(axis=(-2, -1))
    require(np.all(np.isfinite(total)) and np.all(total > 0), "Invalid field norm")
    # Direct derivative along the zero/nonzero horizontal output direction:
    # Dq[dv] = mean(b * dv). The results coincide with projected squared norms.
    total_error = np.max(np.abs((zero + nonzero) / total - 1))
    dot_error = np.max(np.abs((field * profile).mean(axis=(-2, -1)) - zero) / total)
    residual_error = np.max(np.abs((field * residual).mean(axis=(-2, -1)) - nonzero) / total)
    leak = np.max((residual.mean(axis=-2)**2).mean(axis=-1) / total)
    error = float(max(total_error, dot_error, residual_error))
    require(error < ATOL and leak < ATOL, "Projection or derivative identity mismatch")
    return zero / total, total, error, float(leak)


def read_fields(folder, seedspec, heldout, reference_hashes):
    seed, weight, corrected = seedspec
    metrics = read_json(folder / "test_metrics.json")
    training = read_json(folder / "training_summary.json")
    spec = training["spec"]
    require((spec["seed"], spec["lambda_flux"], spec["project_mean_uy"]) == seedspec,
            "Mismatched treatment")
    require(metrics["origin"] == ORIGIN and metrics["horizons"] == HORIZONS and
            metrics["split"] == "test" and metrics["checkpoint_sha256"] == training["best_checkpoint_sha256"]
            and training["steps_completed"] == 60700, "Mismatched inference protocol")
    with np.load(folder / "test_selected_fields.npz", allow_pickle=False) as z:
        ids = z["trajectory_ids"].tolist()
        require(set(ids) == set(heldout) and len(ids) == len(heldout), "Unexpected trajectories")
        require(z["origin"].item() == ORIGIN and z["horizons"].tolist() == HORIZONS, "Wrong times")
        pred = z["prediction"]
        ref = z["reference"]
    require(ref.shape == pred.shape == (50, 4, 4, *GRID) and
            ref.dtype == pred.dtype == np.float32, "Wrong raw field dimensions or dtype")
    ref_digest = hashlib.sha256(ref[np.argsort(ids)].tobytes()).hexdigest()
    require(reference_hashes.setdefault("test_reference", ref_digest) == ref_digest, "Reference changed")
    q_ref = np.array([[heldout[k]["q_coarse"][ORIGIN + h] for h in HORIZONS] for k in ids])
    return ids, pred, ref, q_ref, metrics


def measure(tensor, ids, heldout, q_ref, metrics, source, seed, weight, corrected, channel_std):
    b = tensor[:, :, 0].astype(np.float64)
    vy = tensor[:, :, 2].astype(np.float64)
    v_share, b_energy, e1, l1 = geometry(b)
    b_share, vy_energy, e2, l2 = geometry(vy)
    # With c fixed at the archived snapshot's global mean buoyancy, q_cen =
    # mean[(b-c) vy] has an equivalent reference under zero mean flow. Removing c
    # keeps any vertically varying mean stratification. It changes an unconstrained
    # forecast's q by -c*mean(vy), so this is a different diagnostic and loss.
    centered_b = b - b.mean(axis=(-2, -1), keepdims=True)
    centered_v_share, _, e3, l3 = geometry(centered_b)
    # q also has a buoyancy derivative. These two contributions use the coordinates
    # of the standardized network output, not a concatenation of physical units.
    v_grad_energy = channel_std[2]**2 * b_energy
    b_grad_energy = channel_std[0]**2 * vy_energy
    v0_of_joint = v_share * v_grad_energy / (v_grad_energy + b_grad_energy)
    q = (b * vy).mean(axis=(-2, -1))
    result = []
    for i, key in enumerate(ids):
        ra = int(heldout[key]["rayleigh"])
        s = metrics["by_rayleigh"][str(ra)]["q_scale_training"]
        for j, h in enumerate(HORIZONS):
            scalar = 0.
            if source == "model":
                saved = metrics["by_rayleigh"][str(ra)]["horizons"][str(h)]["model"]["per_trajectory"]
                target = next(item for item in saved if item["id"] == key)
                require(abs(target["q_prediction"] - q[i, j]) < ATOL and
                        abs(target["q_reference"] - q_ref[i, j]) < ATOL, "Flux mismatch")
                scalar = 2 * weight * (q[i, j] - q_ref[i, j]) / s**2
            else:
                require(abs(q[i, j] - q_ref[i, j]) < ATOL, "Reference flux mismatch")
            # Physical velocity gradient squared, summed over all spatial outputs.
            # For corrected runs these two energies describe the independent-state
            # derivative before applying the chain rule through the fixed projection.
            norm2 = scalar**2 * b_energy[i, j] / np.prod(GRID)
            result.append(dict(source=source, seed=seed, lambda_flux=weight, correction=corrected,
                               trajectory=key, rayleigh=ra, horizon=h,
                               velocity_component_k0_fraction=v_share[i, j],
                               global_centered_b_velocity_k0_fraction=centered_v_share[i, j],
                               buoyancy_component_k0_fraction=b_share[i, j],
                               velocity_k0_fraction_of_joint_standardized_jacobian=v0_of_joint[i, j],
                               independent_velocity_loss_gradient_norm2=norm2,
                               independent_velocity_loss_gradient_k0_norm2=norm2 * v_share[i, j]))
    return result, max(e1, e2, e3), max(l1, l2, l3)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for ra in ("all", row["rayleigh"]):
            group = tuple(row[k] for k in ("source", "seed", "lambda_flux", "correction", "horizon"))
            groups[group + (ra,)].append(row)
    result = []
    for (source, seed, weight, corrected, h, ra), values in groups.items():
        v = np.array([r["velocity_component_k0_fraction"] for r in values])
        b = np.array([r["buoyancy_component_k0_fraction"] for r in values])
        centered = np.array([r["global_centered_b_velocity_k0_fraction"] for r in values])
        joint = np.array([r["velocity_k0_fraction_of_joint_standardized_jacobian"] for r in values])
        energy = sum(r["independent_velocity_loss_gradient_norm2"] for r in values)
        zero = sum(r["independent_velocity_loss_gradient_k0_norm2"] for r in values)
        result.append(dict(source=source, seed=seed, lambda_flux=weight, correction=corrected,
                           horizon=h, rayleigh=ra, n=len(values),
                           mean_velocity_k0_fraction_of_joint_standardized_jacobian=joint.mean(),
                           mean_global_centered_b_velocity_k0_fraction=centered.mean(),
                           mean_velocity_component_k0_fraction=v.mean(), min_velocity_fraction=v.min(),
                           max_velocity_fraction=v.max(), mean_buoyancy_component_k0_fraction=b.mean(),
                           independent_velocity_loss_gradient_k0_pooled_fraction=zero / energy if energy else "",
                           precorrection_velocity_loss_gradient_k0_pooled_fraction=
                           (0. if corrected else zero / energy) if energy else ""))
    return result


def main():
    manifest = read_json(ROOT / "generated/full_data_manifest.json")
    require(manifest["channels"] == FIELDS, "Unexpected channel order")
    heldout = {r["id"]: r for r in manifest["trajectories"] if r["split"] == "test"}
    require({r["group_id"] for r in heldout.values()} == {8, 9}, "Unexpected noise groups")
    channel_std = np.asarray(manifest["normalization"]["channel_std"], dtype=np.float32).astype(np.float64)
    all_rows, sources, reference_hashes = [], [], {}
    max_error = max_leak = 0.
    for corrected in (False, True):
        for weight in WEIGHTS:
            arm = ("projected_" if corrected else "") + ("field" if weight == 0 else "flux")
            base = "factorial_study/phases/fno_coarse"
            if weight == 0.1:
                base = "robustness_extensions/corrected_0p1" if corrected else "coarse_flux_0p1"
            for seed in SEEDS:
                folder = ROOT / "generated" / base / "principal" / f"{arm}_seed{seed}"
                ids, pred, ref, q_ref, metrics = read_fields(folder, (seed, weight, corrected),
                                                            heldout, reference_hashes)
                if not all_rows:
                    rows, max_error, max_leak = measure(ref, ids, heldout, q_ref, metrics,
                                                       "reference", None, None, None, channel_std)
                    all_rows.extend(rows)
                rows, err, leak = measure(pred, ids, heldout, q_ref, metrics, "model",
                                          seed, weight, corrected, channel_std)
                all_rows.extend(rows)
                max_error, max_leak = max(max_error, err), max(max_leak, leak)
                sources.append(dict(path=str(folder.relative_to(ROOT)), checkpoint=metrics["checkpoint_sha256"]))
    OUT.mkdir(exist_ok=True, parents=True)
    samples, summary = OUT / "flux_gradient_by_trajectory.csv", OUT / "flux_gradient_by_regime.csv"
    write_csv(samples, all_rows)
    write_csv(summary, summarize(all_rows))
    result = {
        "evidence": "computed on recovered physical held-out states; direct differential of scalar flux only",
        "status": "pass", "command": ".venv/bin/python -B source/analysis/review_flux_gradient.py",
        "seeds": SEEDS, "channels": FIELDS, "grid": GRID, "origin_frame": ORIGIN,
        "horizons": HORIZONS, "unique_trajectories": len(heldout), "weights": WEIGHTS,
        "per_treatment_seeds": 3, "correction": [False, True], "noise_groups": [8, 9],
        "training_channel_std": channel_std.tolist(),
        "solver": "binary64 spatial averages and orthogonal horizontal-mean projection",
        "flux_abs_tolerance": ATOL, "projection_relative_tolerance": ATOL,
        "max_projection_norm_or_directional_derivative_relative_difference": max_error,
        "max_remaining_horizontal_mean_energy_relative_to_unprojected_field_energy": max_leak,
        "definition": "velocity_component_k0_fraction = mean_y(mean_x(b)^2)/mean_xy(b^2), "
                      "for J_v = b/(nx*ny). buoyancy_component_k0_fraction swaps b and vy. "
                      "Trajectory means weight each differential equally. Pooled loss fractions weight "
                      "each state by squared velocity derivative of lambda*(qhat-q)^2/s_Ra^2. "
                      "For lambda=0 and references the loss gradient vanishes; blank denotes undefined. "
                      "The precorrection quantity applies P=I-mean_x to the direct gradient. "
                      "All fractions refer only to the indicated output channel. Within-channel "
                      "constant standardization does not affect mode fractions. The joint quantity is "
                      "sigma_v^2*mean_y(bbar^2)/(sigma_v^2*mean(b^2)+sigma_b^2*mean(vy^2)), i.e. "
                      "the velocity zero mode contribution to the combined independent-state Jacobian "
                      "in standardized network output coordinates. The globally centered diagnostic uses "
                      "q_cen=mean[(b-mean_xy(b))*vy]. This preserves the vertically varying buoyancy "
                      "profile and defines a different unconstrained flux. Its velocity Jacobian "
                      "fraction is computed exactly as above after subtracting that scalar offset.",
        "scope": "Test-state Jacobian geometry does not measure training gradients, optimizer choices, "
                 "parameter Jacobians, or gradients through future rollout steps.",
        "reference_position_sorted_f32_sha256": reference_hashes["test_reference"],
        "sample_records": len(all_rows), "outputs": {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                                    for p in (samples, summary)}, "sources": sources,
    }
    receipt = OUT / "flux_gradient_verification.json"
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
