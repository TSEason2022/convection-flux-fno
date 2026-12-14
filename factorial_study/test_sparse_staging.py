"""Sparse smoke cannot masquerade as complete data or bypass frozen row identity."""
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import stage_native as stage
from test_stage_native import manifest


class Budget:
    def should_stop(self, reserve):
        return False
    def save(self):
        pass


class SparseSmokeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.cache = cls.root / "cache"
        cls.frozen = manifest(True)
        row = cls.frozen["trajectories"][0]
        row.update(id=stage.SMOKE_ROW_ID, path="trajectories/" + stage.SMOKE_ROW_ID + ".npy",
                   split="train", group_id=0, rayleigh=1000000, amplitude=.2)
        path = cls.cache / row["path"]
        path.parent.mkdir(parents=True)
        array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(200, 4, 512, 128))
        array.flush(); del array
        row["sha256"] = stage.digest_file(path)
        cls.row = copy.deepcopy(row)
        cls.frozen["dataset_hash"] = stage.manifest_identity(cls.frozen)
        cls.frozen_path = cls.root / "frozen.json"
        stage.atomic_json(cls.frozen_path, cls.frozen)
        stage.atomic_json(cls.cache / "receipts" / (row["id"] + ".json"), row)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_real_npy_bytes_and_identity_pass(self):
        path, receipt = stage.verify_cache_row(self.cache, self.row)
        self.assertEqual(receipt["sha256"], self.row["sha256"])
        self.assertEqual(path, (self.cache / self.row["path"]).resolve())

    def test_receipt_source_mismatch_refused(self):
        changed = dict(self.row, source_row=999)
        with self.assertRaisesRegex(RuntimeError, "identity differs"):
            stage.verify_cache_row(self.cache, changed)

    def test_file_hash_mismatch_refused_even_if_receipt_matches(self):
        with patch.object(stage, "digest_file", return_value="corrupt"):
            with self.assertRaisesRegex(RuntimeError, "SHA256 differs"):
                stage.verify_cache_row(self.cache, self.row)

    def test_sparse_manifest_is_explicit_and_not_production_eligible(self):
        subset = stage.partial_smoke_manifest(self.frozen, self.row, self.frozen_path)
        self.assertEqual(subset["status"], "partial_smoke")
        self.assertIsNone(subset["normalization"])
        self.assertNotIn("dataset_hash", subset)
        self.assertEqual(subset["source_dataset_hash"], self.frozen["dataset_hash"])
        with self.assertRaisesRegex(RuntimeError, "complete"):
            stage.complete_manifest(subset, [200, 4, 512, 128])

    def test_test_group_cannot_be_smoke_source(self):
        with self.assertRaisesRegex(RuntimeError, "training-only"):
            stage.partial_smoke_manifest(self.frozen, dict(self.row, split="test", group_id=8), self.frozen_path)

    def test_copy_rechecks_destination_and_preserves_original(self):
        target = self.root / "copied"
        result = stage.seed_cache(target, self.frozen, self.cache, Budget(), time.monotonic()+60,
                                  selected_ids={stage.SMOKE_ROW_ID})
        self.assertEqual(result, [stage.SMOKE_ROW_ID])
        self.assertEqual(stage.digest_file(target/self.row["path"]), self.row["sha256"])
        self.assertTrue((self.cache/self.row["path"]).is_file())

    def test_expired_budget_prevents_copy(self):
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            stage.seed_cache(self.root/"no-copy", self.frozen, self.cache, Budget(), time.monotonic()-1,
                             selected_ids={stage.SMOKE_ROW_ID})
        self.assertFalse((self.root/"no-copy").exists())

    def test_sparse_smoke_loader_checks_full_metadata_and_file(self):
        from smoke_suite import training_source
        subset = stage.partial_smoke_manifest(self.frozen, self.row, self.frozen_path)
        stage.atomic_json(self.cache/"manifest.json", subset)
        self.assertEqual(training_source(self.cache/"manifest.json"), (self.cache/self.row["path"]).resolve())
        subset["trajectories"][0] = dict(self.row, split="test")
        stage.atomic_json(self.cache/"manifest.json", subset)
        with self.assertRaisesRegex(RuntimeError, "one frozen training row"):
            training_source(self.cache/"manifest.json")


if __name__ == "__main__":
    unittest.main()
