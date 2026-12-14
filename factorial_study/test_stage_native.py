"""Synthetic metadata/unit checks; no downloads or real scheduler calls."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stage_native as s


def manifest(native=True):
    rows = []
    for i in range(250):
        rows.append({"id": str(i), "sha256": "native" if native else "coarse", "rayleigh": 1e6,
                     "amplitude": 1., "group_id": i % 10, "split": "train", "times": [0., .25],
                     "q_native": [.1, .2], "q_coarse": [.1, .2], "source_url": "https://example.org/data",
                     "source_row": i, "prandtl": 1., s.RAW_HASH_KEY: "same-source-bytes"})
    result = {"status": "complete", "group_audit_passed": True, "trajectories": rows,
              "shape_per_trajectory": [200, 4, 512, 128] if native else [200, 4, 256, 64],
              "channels": ["b", "ux", "uy", "p"], "normalization": {}, "x": [], "y": [], "audit_sha256": "audit"}
    result["dataset_hash"] = s.manifest_identity(result)
    return result


class StagingChecks(unittest.TestCase):
    def test_matching_source_across_resolutions(self):
        result = s.counterpart_audit(manifest(True), manifest(False))
        self.assertEqual(result["trajectories_verified"], 250)

    def test_raw_source_hash_mismatch_refused(self):
        coarse = manifest(False)
        coarse["trajectories"][3][s.RAW_HASH_KEY] = "changed-source"
        with self.assertRaisesRegex(RuntimeError, "counterpart mismatch"):
            s.counterpart_audit(manifest(True), coarse)

    def test_times_mismatch_refused_even_with_valid_own_hash(self):
        coarse = manifest(False)
        coarse["trajectories"][3]["times"] = [0., .5]
        coarse["dataset_hash"] = s.manifest_identity(coarse)
        with self.assertRaisesRegex(RuntimeError, "counterpart mismatch"):
            s.counterpart_audit(manifest(True), coarse)

    def test_bad_dataset_hash_refused(self):
        native = manifest(True)
        native["dataset_hash"] = "bad"
        with self.assertRaisesRegex(RuntimeError, "identity"):
            s.counterpart_audit(native, manifest(False))

    def test_partial_manifest_refused(self):
        native = manifest(True)
        native["status"] = "preparing"
        with self.assertRaisesRegex(RuntimeError, "complete"):
            s.counterpart_audit(native, manifest(False))

    def test_atomic_copy_preserves_exact_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            frozen = b'{"path": "old-scratch", "elapsed": 23.0}\n'
            s.atomic_bytes(path, frozen)
            self.assertEqual(path.read_bytes(), frozen)
            s.atomic_bytes(path, frozen)
            self.assertEqual(path.read_bytes(), frozen)


if __name__ == "__main__":
    unittest.main()
