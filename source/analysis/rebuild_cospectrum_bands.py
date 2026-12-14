"""Rebuild the signed flux in each horizontal band from the archived individual modes.

Each row of the input already includes the one-sided Fourier weight and averages
ten trajectories of one Rayleigh regime. Band summation therefore takes place
before scaling by that regime's training flux standard deviation.
"""

import argparse
import csv
import gzip
import hashlib
import json
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from flux_cospectrum_review import BANDS, KEYS, OUT, ROOT, SCORES


def verified_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Archived spectral input differs from its FFT receipt: {path}")
    return data


def rebuild(output):
    audit = json.loads((OUT / "cospectrum_audit.json").read_bytes())
    modes = OUT / "cospectrum_modes.csv.gz"
    verified_bytes(modes, audit["table_sha256"][modes.name])
    scales = {}
    for grid, source in audit["sources"].items():
        manifest = json.loads(verified_bytes(ROOT / source["manifest"], source["manifest_sha256"]))
        for ra, value in manifest["normalization"]["q_scale_by_rayleigh"].items():
            scales[grid, int(float(ra))] = value

    output.parent.mkdir(parents=True, exist_ok=True)
    groups = set()
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        with gzip.open(modes, "rt", newline="") as src, stage.open("w", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.writer(dst)
            writer.writerow([*KEYS, "band", *SCORES])
            for key, modes_in_group in groupby(reader, key=itemgetter(*KEYS)):
                if key in groups:
                    raise ValueError(f"Modes repeated for {key}")
                groups.add(key)
                grid, _, _, _, _, rayleigh = key
                expected_modes = 129 if grid == "coarse" else 257
                rows = list(modes_in_group)
                if [int(r["k"]) for r in rows] != list(range(expected_modes)):
                    raise ValueError(f"Incomplete ordered spectrum for {key}")
                pred = np.array([float(r["predicted"]) for r in rows])
                ref = np.array([float(r["reference"]) for r in rows])
                scale = scales[grid, int(rayleigh)]
                for band, selection in BANDS.items():
                    p, t = pred[selection].sum(), ref[selection].sum()
                    writer.writerow([*key, band, p, t, p - t, (p - t) / scale])
        if len(groups) != 600:
            raise ValueError(f"Expected 30 models × 4 horizons × 5 regimes; found {len(groups)}")
        stage.replace(output)
    print(f"Rebuilt {len(groups) * len(BANDS)} band measurements in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "cospectrum_bands.csv")
    rebuild(parser.parse_args().output)
