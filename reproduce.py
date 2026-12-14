"""Recompute the final report's figures and tables from the archived experiment records."""

import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "source/analysis"
SCRIPTS = (
    "factorial_flux_baseline.py",
    "plot_factorial_final.py",
    "final_regime_results.py",
    "final_horizon_analysis.py",
    "report_regime_effects.py",
    "final_flux_mechanism.py",
    "final_secondary_diagnostics.py",
    "experiment_compute.py",
    "final_regime_contrast_figure.py",
    "final_flux_example.py",
    "plot_coarse_lambda_tradeoff.py",
    "coarse_lambda_paired_summary.py",
    "coarse_lambda_by_rayleigh.py",
    "full_coarse_weight_response.py",
    "coarse_weight_horizons.py",
    "high_weight_flux_mechanism.py",
    "flux_distribution_shift.py",
    "cross_fold_flux.py",
    "verify_fold_baselines.py",
    "all_models_baseline_comparison.py",
    "final_experiment_totals.py",
    "rollout_timing_effects.py",
    "velocity_projection_results.py",
    "checkpoint_selection_effects.py",
    "official_protocol_by_field.py",
    "review_matched_tradeoffs.py",
    "review_flux_scaling.py",
    "rebuild_cospectrum_bands.py",
    "plot_flux_cospectrum.py",
    "rebuild_spatial_evidence.py",
)


def matches(expected, actual):
    if expected == actual:
        return True
    try:
        return math.isclose(float(expected), float(actual), rel_tol=1e-10, abs_tol=1e-12)
    except ValueError:
        return False


def verify_tables():
    reference = ROOT / "reference"
    tables = sorted(reference.rglob("*.csv"))
    if not tables:
        raise ValueError("The reference tables are missing. Use the complete report archive.")
    for table in tables:
        relative_path = table.relative_to(reference)
        with table.open(newline="") as expected, (ROOT / relative_path).open(newline="") as actual:
            reference_rows = csv.reader(expected)
            rebuilt_rows = csv.reader(actual)
            for number, (left, right) in enumerate(zip(reference_rows, rebuilt_rows, strict=True), 1):
                if len(left) != len(right) or not all(matches(a, b) for a, b in zip(left, right)):
                    raise ValueError(f"{relative_path} differs from the reference in row {number}")
    print(f"Verified {len(tables)} reference tables.", flush=True)
    for tex in reference.rglob("*.tex"):
        rebuilt = ROOT / tex.relative_to(reference)
        if tex.read_bytes() != rebuilt.read_bytes():
            raise ValueError(f"Rebuilt LaTeX table differs from the reference: {rebuilt}")
    ledger = Path("generated/report_analysis/final_compute.json")
    if json.loads((reference / ledger).read_text()) != json.loads((ROOT / ledger).read_text()):
        raise ValueError("Rebuilt GPU allocations or model win counts differ from the reference.")


def main():
    if not (ROOT / "reference/generated").is_dir() or not (ROOT / "generated/full_data_manifest.json").is_file():
        sys.exit("Run python restore.py in a fresh checkout before reproducing the analyses.")
    environment = dict(os.environ, MPLBACKEND="Agg")
    for script in SCRIPTS:
        subprocess.run([sys.executable, str(ANALYSIS / script)], cwd=ROOT, env=environment, check=True)
    # The original HPC figure was drawn with Matplotlib 3.5.1. Keep that reference
    # under its historical name and use the CPU rebuild's 3.11.2 rendering in the paper.
    for extension in ("pdf", "png"):
        figure = f"coarse_weight_response.{extension}"
        shutil.copyfile(ROOT / "generated/robustness_analysis" / figure,
                        ROOT / "generated/report_analysis" / figure)
    subprocess.run([sys.executable, str(ANALYSIS / "covariance_loss_comparison.py"), "--compact"],
                   cwd=ROOT, env=environment, check=True)
    subprocess.run([sys.executable, str(ANALYSIS / "plot_flux_objective_comparison.py")],
                   cwd=ROOT, env=environment, check=True)
    subprocess.run(
        [sys.executable, str(ANALYSIS / "final_flux_mechanism.py"), "--supplement", "generated/coarse_flux_0p1"],
        cwd=ROOT, env=environment, check=True,
    )
    subprocess.run(
        [sys.executable, str(ANALYSIS / "verify_official_replay.py"), "--output",
         "generated/robustness_analysis/official_replay_verification.json"],
        cwd=ROOT, env=environment, check=True,
    )
    rotation_results = Path("generated/covariance_flux_rotations/analysis")
    rotation_ref = ROOT / "reference" / rotation_results / "compute.json"
    folds = []
    if rotation_ref.is_file():
        expected_ledger = json.loads(rotation_ref.read_text())
        folds = expected_ledger["included_rotation_folds"]
        for script in ("covariance_rotations_comparison.py", "rotated_experiment_totals.py"):
            subprocess.run([sys.executable, str(ANALYSIS / script), "--folds", *folds], cwd=ROOT,
                           env=environment, check=True)
        if json.loads((ROOT / rotation_results / "compute.json").read_text()) != expected_ledger:
            raise ValueError("Rebuilt rotated allocation ledger or model baseline counts differ from reference.")
        measured = rotation_ref.parent
        # The full scientific run also verified raw fields. The compact rebuild
        # records its own invocation and verifies the same per-trajectory scores.
        reference_audit = json.loads((measured / "audit.json").read_text())
        rebuilt_audit = json.loads((ROOT / rotation_results / "audit.json").read_text())
        for record in (reference_audit, rebuilt_audit):
            del record["command"]
        # Only the Markdown output changed between the archived analysis and
        # its English edition. Check both source digests before comparing results.
        if reference_audit.pop("source_sha256") != "4019da13d57fe035e4c1fa1ff83e11bf1ec491cfeb3cfb7d26f4e10e9e9a0648":
            raise ValueError("Unexpected original rotation script digest.")
        if rebuilt_audit.pop("source_sha256") != "744afeebc1b52877ef8bc1700a59a3beb812b0503c415932248dab826cd97497":
            raise ValueError("Unexpected English rotation script digest.")
        if reference_audit != rebuilt_audit:
            raise ValueError("Rebuilt rotation audit differs from the measured result.")
        if (ROOT / rotation_results / "comparison.md").read_bytes() != (measured / "comparison.md").read_bytes():
            raise ValueError("Rebuilt rotation readout differs from the measured result.")
    for name in ("regime_figure.py", "plume_maps.py", "tables.py"):
        script = ROOT / "source/submission_20261213" / name
        subprocess.run([sys.executable, str(script)], cwd=ROOT, env=environment, check=True)
    verify_tables()
    print("Completed the CPU analysis. See generated/ for the rebuilt figures and tables.")


if __name__ == "__main__":
    main()
