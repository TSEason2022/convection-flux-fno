"""Summarize the three recorded one-step protocols by field and physical regime.

Run from the project root with .venv/bin/python source/analysis/official_protocol_by_field.py.
Rows average saved per-window VRMSE in float64, weighted by scored windows.
The four-field mean gives each field equal weight. No forecasts are recomputed.
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from verify_official_replay import FIELDS, MODES, audit


def main():
    root = Path(__file__).resolve().parents[2]
    records = root / "generated/official_well_baseline"
    verified = audit(records, root / "official_well_baseline/source_manifest.json")
    summary = json.loads((records / "final_summary.json").read_text())
    cells = defaultdict(list)
    for trajectory in summary["trajectories"]:
        regime = re.fullmatch(r"rayleigh_benard_Rayleigh_([^_]+)_Prandtl_([^_]+)\.hdf5",
                              trajectory["file"])
        if not regime:
            raise ValueError(f"Unrecognized test file {trajectory['file']}")
        ra, pr = map(float, regime.groups())
        scores = np.load(records / trajectory["score_file"], allow_pickle=False)
        for cell in (("all", None, None), ("Pr", pr, None), ("Ra", None, ra),
                     ("Pr_Ra", pr, ra)):
            cells[cell].append(scores)

    target = root / "generated/robustness_analysis/official_protocol_by_field.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stratum", "Pr", "Ra", "field", "trajectories", "scored_windows",
                         *MODES, "zscore_minus_raw"])
        scope_order = {"all": 0, "Pr": 1, "Ra": 2, "Pr_Ra": 3}
        for scope, pr, ra in sorted(cells, key=lambda cell: (scope_order[cell[0]], *cell[1:])):
            chunks = cells[scope, pr, ra]
            windows = np.concatenate(chunks)
            field_means = windows.mean(axis=0, dtype=np.float64)
            for field, means in zip((*FIELDS, "all_fields"),
                                    (*field_means.T, field_means.mean(axis=1))):
                if scope == "all" and field == "all_fields":
                    np.testing.assert_allclose(
                        means, [verified["modes"][m]["float64_window_mean"] for m in MODES],
                        atol=1e-12, rtol=1e-12)
                writer.writerow([scope, "" if pr is None else f"{pr:g}",
                                 "" if ra is None else f"{ra:.0f}", field, len(chunks),
                                 len(windows), *means, means[1] - means[0]])
    print(target)


if __name__ == "__main__":
    main()
