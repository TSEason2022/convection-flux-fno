"""Compare the location and amplitude of matched local fluctuation-flux maps."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from verify_weight_response import HORIZONS, ORIGIN, SEEDS

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "generated"
OUT = GEN / "reviewer_diagnostics"
ATOL = 1e-12
AXES = (-2, -1)
MEASURES = ("pearson_xy", "pearson_within_layers", "relative_map_rmse",
            "paired_scalar_abs_error_scaled")


def fluctuation_maps(fields):
    b = np.asarray(fields[:, 0], dtype=np.float64)
    u = np.asarray(fields[:, 2], dtype=np.float64)
    bp = b - b.mean(axis=-2, keepdims=True)
    up = u - u.mean(axis=-2, keepdims=True)
    product = bp * up
    # Reapply the instantaneous mean-flow intervention and recompute the map.
    stripped = bp * (up - up.mean(axis=-2, keepdims=True))
    return product, float(np.max(np.abs(stripped - product)))


def pearson(p, t, center_axes):
    left = p - p.mean(axis=center_axes, keepdims=True)
    right = t - t.mean(axis=center_axes, keepdims=True)
    ls = np.sqrt((left ** 2).mean(axis=AXES))
    rs = np.sqrt((right ** 2).mean(axis=AXES))
    good = (ls > ATOL) & (rs > ATOL)
    return np.divide((left * right).mean(axis=AXES), ls * rs,
                     out=np.full(len(p), np.nan), where=good)


def map_scores(p, t, scales):
    err = p - t
    rms = np.sqrt((t ** 2).mean(axis=AXES))
    return {
        "pearson_xy": pearson(p, t, AXES),
        "pearson_within_layers": pearson(p, t, -2),
        "relative_map_rmse": np.divide(np.sqrt((err ** 2).mean(axis=AXES)), rms,
                                       out=np.full(len(p), np.nan), where=rms > ATOL),
        "paired_scalar_abs_error_scaled": np.abs(err.mean(axis=AXES)) / scales,
    }


def sources():
    for corrected in (False, True):
        for lam in (0., .01, .1):
            study = GEN / "factorial_study/phases/fno_coarse"
            if lam == .1:
                study = GEN / ("robustness_extensions/corrected_0p1" if corrected else "coarse_flux_0p1")
            arm = ("projected_" if corrected else "") + ("field" if lam == 0 else "flux")
            for seed in SEEDS:
                yield lam, corrected, seed, study / "principal" / f"{arm}_seed{seed}"


def csv_out(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_correlations(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = (
        ("persistence", "", "", "Persistence", "#68696c", ":"),
        ("prediction", False, 0., r"$\lambda=0$", "#336b82", "-"),
        ("prediction", False, .1, r"$\lambda=0.1$", "#b34920", "-"),
        ("prediction", True, 0., r"$\lambda=0$, corrected", "#367451", "--"),
    )
    regimes = sorted({r["rayleigh"] for r in rows if r["rayleigh"] != "macro"})
    with plt.rc_context({"font.family": "serif", "font.size": 9, "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        fig, (time_ax, regime_ax) = plt.subplots(1, 2, figsize=(7, 3.15), sharey=True)
        for method, corrected, weight, label, color, style in settings:
            subset = [r for r in rows if r["model"] == method and
                      r["corrected"] == corrected and r["lambda_flux"] == weight]
            avg = [np.mean([r["pearson_xy"] for r in subset if r["horizon"] == h and
                            r["rayleigh"] == "macro"]) for h in HORIZONS]
            time_ax.plot(np.log10(HORIZONS), avg, style, marker="o", markersize=3.5,
                         label=label, color=color, linewidth=1.5)
            endpoint = [r for r in subset if r["horizon"] == 100 and r["rayleigh"] != "macro"]
            curve = [np.mean([r["pearson_xy"] for r in endpoint if r["rayleigh"] == ra]) for ra in regimes]
            regime_ax.plot(np.log10(regimes), curve, style, marker="o", markersize=3.5,
                           color=color, linewidth=1.5)
            if weight == 0.1:
                regime_ax.scatter(np.log10([r["rayleigh"] for r in endpoint]),
                                  [r["pearson_xy"] for r in endpoint], marker="o", s=17,
                                  edgecolor=color, facecolor="none", linewidth=.7, zorder=3)
        time_ax.set_xticks(np.log10(HORIZONS), [str(h) for h in HORIZONS])
        time_ax.set_xlabel("Forecast horizon (steps)")
        time_ax.set_ylabel("Matched spatial correlation")
        regime_ax.set_xticks(np.log10(regimes), [rf"$10^{{{int(np.log10(ra))}}}$" for ra in regimes])
        regime_ax.set_xlabel("Rayleigh number")
        time_ax.set_title("(a) Across forecast horizons", loc="left", fontsize=10)
        regime_ax.set_title("(b) At 100 steps", loc="left", fontsize=10)
        for ax in (time_ax, regime_ax):
            ax.axhline(0, color="0.70", linewidth=.6, zorder=0)
            ax.grid(axis="y", linewidth=.5, color="0.88")
            ax.set_axisbelow(True)
            ax.tick_params(direction="out", length=3)
        handles, labels = time_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", frameon=False, ncol=4,
                   bbox_to_anchor=(.51, 1.), fontsize=8)
        fig.subplots_adjust(left=.088,right=.985,top=.77,bottom=.24,wspace=.16)
        fig.text(.088,.04,"Open circles show each training seed at "+r"$\lambda=0.1$"+
                 ". Lines join means across seeds.",fontsize=8)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / ("plume_matched_correlation."+ext), dpi=200)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = GEN / "full_data_manifest.json"
    doc = json.loads(manifest.read_text())
    held = {r["id"]: r for r in doc["trajectories"] if r["split"] == "test"}
    if len(held) != 50 or {r["group_id"] for r in held.values()} != {8, 9}:
        raise ValueError("Expected two held-out groups of 25 trajectories.")
    by_ra = {int(float(k)): v for k,v in doc["normalization"]["q_scale_by_rayleigh"].items()}
    all_rows = []
    checkpoints = []
    common_ref = None
    max_strip = max_scalar = 0.
    for lam, corrected, seed, path in sources():
        meta = json.loads((path / "test_metrics.json").read_text())
        train = json.loads((path / "training_summary.json").read_text())
        cfg = train["spec"]
        if (cfg["seed"],cfg["lambda_flux"],cfg["project_mean_uy"],train["best_checkpoint_sha256"]) != (
                seed,lam,corrected,meta["checkpoint_sha256"]):
            raise ValueError(f"Wrong selected model at {path}")
        if meta["origin"] != ORIGIN or meta["split"] != "test" or meta["horizons"] != HORIZONS:
            raise ValueError("Wrong target times")
        with np.load(path / "test_selected_fields.npz", allow_pickle=False) as stored:
            ids = stored["trajectory_ids"].tolist()
            if len(ids) != len(set(ids)) or set(ids) != set(held):
                raise ValueError("Unexpected trajectories")
            np.testing.assert_equal(stored["horizons"],HORIZONS)
            np.testing.assert_equal(stored["origin"],ORIGIN)
            rr = np.array([int(held[k]["rayleigh"]) for k in ids])
            scales = np.array([by_ra[k] for k in rr])
            ref = stored["reference"]
            digest = hashlib.sha256(ref[np.argsort(ids)].tobytes()).hexdigest()
            first = common_ref is None
            if first:
                common_ref = digest
            if digest != common_ref:
                raise ValueError("Reference maps differ across runs")
            ref_maps = [fluctuation_maps(ref[:,j])[0] for j in range(len(HORIZONS))]
            del ref
            for key in (["persistence", "prediction"] if first else ["prediction"]):
                fields = stored[key]
                if fields.shape != (50,4,4,256,64) or fields.dtype != np.float32:
                    raise ValueError(f"Unexpected shape or dtype at {path}")
                for j,h in enumerate(HORIZONS):
                    obs, err = fluctuation_maps(fields[:,j])
                    if not np.isfinite(obs).all():
                        raise ValueError(f"Nonfinite map at {path}/{h}")
                    max_strip = max(err,max_strip)
                    t = ref_maps[j]
                    measures = map_scores(obs, t, scales)
                    for ra in sorted(set(rr)):
                        use = np.flatnonzero(rr == ra)
                        if len(use) != 10:
                            raise ValueError("Unexpected per-regime test panel")
                        method = "model" if key == "prediction" else "persistence"
                        raw = meta["by_rayleigh"][str(ra)]["horizons"][str(h)][method]["per_trajectory"]
                        check = {row["id"]: row for row in raw}
                        for val,k in [(obs, "q_covariance_component"),(t,"reference_q_covariance_component")]:
                            archive = [check[ids[i]][k] for i in use]
                            max_scalar = max(max_scalar, float(np.max(np.abs(val[use].mean(axis=AXES)-archive))))
                    for i, ident in enumerate(ids):
                        all_rows.append(dict(model=key, corrected=corrected if key=="prediction" else "",
                            lambda_flux=lam if key=="prediction" else "", seed=seed if key=="prediction" else "",
                            horizon=h, rayleigh=rr[i], id=ident, noise_group=held[ident]["group_id"],
                            amplitude=held[ident]["amplitude"],
                            **{k:float(v[i]) for k,v in measures.items()}))
        checkpoints.append({"path":str(path.relative_to(ROOT)),"sha256":meta["checkpoint_sha256"]})
    if max_strip > ATOL or max_scalar > ATOL:
        raise ValueError(f"Terminal projection or flux reconstruction mismatch {max_strip}, {max_scalar}")
    group_columns = ["model","corrected","lambda_flux","seed","horizon","rayleigh"]
    groups = defaultdict(list)
    for row in all_rows:
        key = tuple(row[k] for k in group_columns)
        groups[key].append(row)
        groups[key[:-1]+("macro",)].append(row)
    grouped_rows = []
    undefined = {k:0 for k in MEASURES}
    for k in MEASURES:
        undefined[k] = sum(not np.isfinite(r[k]) for r in all_rows)
    for key, collection in groups.items():
        row = dict(zip(group_columns, key))
        row["trajectories"] = len(collection)
        for k in MEASURES:
            finite = [r[k] for r in collection if np.isfinite(r[k])]
            row[k] = float(np.mean(finite)) if finite else None
            row[k+"_n"] = len(finite)
        grouped_rows.append(row)
    csv_out("plume_matched_trajectories.csv", all_rows)
    csv_out("plume_matched_summary.csv", grouped_rows)
    draw_correlations(grouped_rows)
    receipt = dict(evidence="computed",status="pass",command=".venv/bin/python -B source/analysis/review_plume_pairing.py",
        grid=[256,64],seeds=list(SEEDS),origin=ORIGIN,horizons=HORIZONS,
        split="original 8/9",trajectories=50,checkpoints=checkpoints,
        input="test_selected_fields.npz physical float32; float64 reductions",
        truth_sha256_sorted_ids_float32=common_ref,atol=ATOL,rtol=0,undefined_values=undefined,
        max_change_map_after_terminal_strip=max_strip,max_discrepancy_archived_scalar_flux=max_scalar,
        map="F'=(b-mean_x(b))*(u_y-mean_x(u_y)), 50 matched test trajectories at each horizon. Persistence uses the final input frame.",
        pearson_xy="Per trajectory, Pearson over x and y after subtracting a single global map mean separately from prediction and reference.",
        pearson_within_layers="For each map remove its own horizontal mean at each height, then take the spatial cosine across x,y. This discounts alignment due solely to a common vertical flux profile.",
        relative_map_rmse="Per trajectory RMS(F'pred-F'ref) / RMS(F'ref).",
        paired_scalar_abs_error_scaled="abs(mean_xy(F'pred)-mean_xy(F'ref)) divided by regime training flux SD.",
        aggregation="Arithmetic mean of per-trajectory metrics; 10 trajectories per regime, 50 for macro. Pearson is undefined for RMS after centering <= 1e-12. Relative RMSE is undefined for reference RMS <= 1e-12. Counts accompany each summary.",
        files=["plume_matched_trajectories.csv","plume_matched_summary.csv","plume_matched_correlation.pdf","plume_matched_correlation.png"],
        outputs={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in
                 ("plume_matched_trajectories.csv", "plume_matched_summary.csv")})
    (OUT/"plume_matched_receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(len(all_rows),len(grouped_rows),max_strip,max_scalar,undefined)


if __name__ == "__main__":
    main()
