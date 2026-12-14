"""Mock scheduler checks; these tests never submit or query real Slurm jobs."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import submit_factorial as s


def accounting(ident, elapsed, gpu=1, state="COMPLETED"):
    return f"{ident}|{state}|{elapsed}|cpu=8,gres/gpu={gpu}|2026-11-15T20:00:00|2026-11-15T20:01:00\n"


class AccountingChecks(unittest.TestCase):
    def setUp(self):
        self.history = s.initial_history("/tmp/example-study")

    def fake(self, argv):
        return "" if argv[0] == "squeue" else accounting("10000003", 6) + accounting("10000004", 95) + "".join(f"{i}|COMPLETED|0||Unknown|Unknown\n" for i in s.MANDATORY_PRIOR if i not in ("10000003", "10000004"))

    def test_sum_and_floor(self):
        used, minutes, ids = s.reconcile(self.history, None, run=self.fake)
        self.assertEqual((used, minutes), (101, 3596))
        self.assertLessEqual(used + minutes * 60 + s.SCHEDULER_TERMINATION_RESERVE, 216000)
        self.assertEqual(set(ids), set(s.MANDATORY_PRIOR))

    def test_all_sources_union(self):
        self.history["jobs"]["123"] = {"credited_seconds": 2}
        self.history["submissions"].append({"job_id": "124", "prior_job_ids": ["125"]})
        ledger = {"limit_seconds": s.LIMIT, "jobs": {"126": {"allocated_seconds": 3}}}
        self.assertEqual(set(s.collected_jobs(self.history, ledger, ["127"])),
                         set(s.MANDATORY_PRIOR) | {"123", "124", "125", "126", "127"})

    def test_no_regression_in_ledger_or_history(self):
        ledger = {"limit_seconds": s.LIMIT, "jobs": {"10000004": {"allocated_seconds": 96.1}},
                  "allocated_gpu_seconds": 109.1}
        self.history["jobs"]["10000003"] = {"credited_seconds": 7}
        self.history["consumed_high_watermark_seconds"] = 108
        used, _, _ = s.reconcile(self.history, ledger, run=self.fake)
        self.assertEqual(used, 110)
        self.assertEqual(self.history["jobs"]["10000004"]["credited_seconds"], 97)

    def test_active_job_refused(self):
        with self.assertRaisesRegex(RuntimeError, "active"):
            s.reconcile(self.history, None, run=lambda argv: "10000004|PENDING\n")

    def test_missing_accounting_refused(self):
        with self.assertRaisesRegex(RuntimeError, "missing"):
            s.parse_accounting(accounting("10000003", 6), set(s.MANDATORY_PRIOR))

    def test_running_accounting_refused(self):
        with self.assertRaisesRegex(RuntimeError, "not terminal"):
            s.parse_accounting(accounting("123", 6, state="RUNNING"), {"123"})

    def test_multiple_gpus_refused(self):
        with self.assertRaisesRegex(RuntimeError, "one allocated GPU"):
            s.parse_accounting(accounting("123", 6, gpu=2), {"123"})

    def test_batch_steps_not_double_counted(self):
        result = s.parse_accounting(accounting("123", 6) + accounting("123.batch", 6), {"123"})
        self.assertEqual(len(result), 1)

    def test_cancelled_before_allocation_is_zero(self):
        result = s.parse_accounting("123|CANCELLED by 1|0||Unknown|Unknown\n", {"123"})
        self.assertEqual(result["123"]["gpu_count"], 0)

    def test_limit_reset_refused(self):
        with self.assertRaisesRegex(RuntimeError, "budget reset"):
            s.collected_jobs(self.history, {"limit_seconds": 72000, "jobs": {}}, [])

    def test_concurrent_lock_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lock"
            with s.exclusive(path):
                with self.assertRaisesRegex(RuntimeError, "owns"):
                    with s.exclusive(path):
                        pass


class SubmissionChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        a=patch.object(s, "PROJECT", self.root);a.start();self.addCleanup(a.stop)
        b=patch.object(s, "OUTPUT", self.root / "output");b.start();self.addCleanup(b.stop)
        study = self.root / "factorial_study"
        study.mkdir()
        (study / "protocol.json").write_text(json.dumps({"budget": {"total_gpu_seconds": s.LIMIT, "total_gpu_hours": 60}}))
        for name in ("train_suite.py", "models.py", "train.sbatch", "submit_factorial.py", "stage_native.py", "acquire_native.py", "smoke.sbatch", "smoke_suite.py"):
            (study / name).write_text("mock source\n")
        self.args = argparse.Namespace(output=self.root / "output", project=self.root, prior_job=[],
                                       dependency="10000005", coarse_manifest=self.root / "coarse.json",
                                       native_manifest=self.root / "native.json", submit=False, smoke=True, smoke_max_minutes=20, revise_smoke_sources=False, source_revision_reason="")
        self.history_path = self.args.output / "submission_history.json"

    def tearDown(self):
        self.temp.cleanup()

    def reconciliation(self, history, ledger, extra):
        return s.reconcile(history, ledger, extra, run=AccountingChecks().fake)

    def execute(self, sbatch_result=None):
        # Replace reconcile with a side-effect using its original implementation.
        original = s.reconcile
        fake = lambda history, ledger, extra: original(history, ledger, extra, run=AccountingChecks().fake)
        with contextlib.redirect_stdout(io.StringIO()), patch.object(s, "reconcile", side_effect=fake), \
                patch.object(s.subprocess, "run", return_value=sbatch_result) as call:
            s.submit(self.args)
        return call

    def test_default_dry_run_never_submits(self):
        call = self.execute()
        call.assert_not_called()
        self.assertFalse(self.history_path.exists())

    def test_success_retains_job_and_prior_ids(self):
        self.args.submit = True
        call = self.execute(subprocess.CompletedProcess([], 0, "999;hpc3\n", ""))
        history = s.read_json(self.history_path)
        self.assertEqual(history["submissions"][0]["job_id"], "999")
        self.assertIn("999", s.collected_jobs(history, None, []))
        argv = call.call_args.args[0]
        self.assertIn("--time=20", argv)
        self.assertIn("--gres=gpu:A30:1", argv)
        self.assertIn("--no-requeue", argv)
        self.assertEqual(argv.count("--prior-job"), 6)

    def test_ambiguous_failure_persists_intent_and_blocks_retry(self):
        self.args.submit = True
        with self.assertRaisesRegex(RuntimeError, "unambiguous"):
            self.execute(subprocess.CompletedProcess([], 1, "", "test failure"))
        self.assertEqual(s.read_json(self.history_path)["submissions"][0]["status"], "submission_uncertain")
        with self.assertRaisesRegex(RuntimeError, "Unresolved submission"):
            self.execute()

    def test_nonzero_with_job_id_still_retains_id(self):
        self.args.submit = True
        with self.assertRaisesRegex(RuntimeError, "ID retained"):
            self.execute(subprocess.CompletedProcess([], 1, "999\n", "late error"))
        self.assertIn("999", s.read_json(self.history_path)["jobs"])

    def test_submitted_source_change_refused(self):
        self.args.submit = True
        self.execute(subprocess.CompletedProcess([], 0, "999\n", ""))
        (self.root / "factorial_study/protocol.json").write_text(json.dumps({"budget": {"total_gpu_seconds": s.LIMIT, "total_gpu_hours": 60}, "changed": True}))
        with self.assertRaisesRegex(RuntimeError, "source/protocol changed"):
            self.execute()

    def passed_smoke(self):
        protocol={"budget":{"total_gpu_seconds":s.LIMIT,"total_gpu_hours":60},
                  "phases":[{"id":phase,"variants":["field","flux","projected_field","projected_flux"]}
                            for phase in ["fno_coarse","fno_native"]]}
        (self.root/"factorial_study/protocol.json").write_text(json.dumps(protocol))
        hashes=s.source_hashes(self.root)
        history=s.initial_history(self.args.output)
        history.update(source_hashes=hashes)
        history["jobs"]["999"]={"state":"COMPLETED","credited_seconds":600}
        history["submissions"]=[{"kind":"smoke","status":"submitted","job_id":"999","source_hashes":hashes}]
        self.args.output.mkdir(parents=True,exist_ok=True)
        s.atomic_json(self.history_path,history)
        path=self.args.output/"smoke/job_999/all_smokes_summary.json"
        summary={"status":"PASS","slurm_job_id":"999","source_hashes":hashes,
                 "checks":{p["id"]+"/"+arm:{"status":"PASS"} for p in protocol["phases"] for arm in p["variants"]}}
        s.atomic_json(path,summary)
        return history,hashes,path

    def test_exact_all_arm_smoke_gate(self):
        history,hashes,path=self.passed_smoke()
        self.assertEqual(s.successful_smoke(history,self.args,hashes),"999")
        summary=s.read_json(path);summary["checks"].pop("fno_native/projected_flux")
        s.atomic_json(path,summary)
        with self.assertRaisesRegex(RuntimeError,"all-arm/all-grid"):
            s.successful_smoke(history,self.args,hashes)

    def test_stale_smoke_hash_refused(self):
        history,hashes,path=self.passed_smoke()
        summary=s.read_json(path);summary["source_hashes"]["models.py"]="different"
        s.atomic_json(path,summary)
        with self.assertRaisesRegex(RuntimeError,"source-identical"):
            s.successful_smoke(history,self.args,hashes)

    def test_failed_allocation_with_pass_file_refused(self):
        history,hashes,_=self.passed_smoke();history["jobs"]["999"]["state"]="FAILED"
        with self.assertRaisesRegex(RuntimeError,"COMPLETED"):
            s.successful_smoke(history,self.args,hashes)

    def test_alternative_output_cannot_reset_budget(self):
        self.args.output=self.root/"reset-attempt"
        with self.assertRaisesRegex(RuntimeError,"canonical"):
            self.execute()
        self.assertFalse(self.args.output.exists())

    def test_explicit_preproduction_revision_preserves_old_job(self):
        history,hashes,_=self.passed_smoke()
        (self.root/"factorial_study/models.py").write_text("reviewed compatibility fix\n")
        self.args.submit=True;self.args.revise_smoke_sources=True
        self.args.source_revision_reason="Audited compatibility fix before principal training"
        with contextlib.redirect_stdout(io.StringIO()),patch.object(s,"reconcile",return_value=(4795,3518,list(s.MANDATORY_PRIOR)+["999"])),patch.object(s.subprocess,"run",return_value=subprocess.CompletedProcess([],0,"1000\n","")):
            s.submit(self.args)
        updated=s.read_json(self.history_path)
        self.assertIn("999",updated["jobs"]);self.assertIn("1000",updated["jobs"])
        self.assertEqual(updated["smoke_source_revisions"][0]["old_source_hashes"],hashes)
        self.assertEqual(updated["smoke_source_revisions"][0]["consumed_gpu_seconds"],4795)
        self.assertEqual(updated["submissions"][-1]["prior_job_ids"],list(s.MANDATORY_PRIOR)+["999"])

    def test_production_latch_refuses_even_explicit_revision(self):
        history,hashes,_=self.passed_smoke();history["production_source_hashes"]=hashes
        s.atomic_json(self.history_path,history)
        (self.root/"factorial_study/models.py").write_text("changed\n")
        self.args.revise_smoke_sources=True;self.args.source_revision_reason="cannot unfreeze"
        with self.assertRaisesRegex(RuntimeError,"production is immutable"):
            self.execute()

    def test_smoke_cannot_exceed_remaining_minutes(self):
        self.args.submit=True
        with contextlib.redirect_stdout(io.StringIO()),patch.object(s,"reconcile",return_value=(215700,3,list(s.MANDATORY_PRIOR))),patch.object(s.subprocess,"run",return_value=subprocess.CompletedProcess([],0,"1000\n","")) as call:
            s.submit(self.args)
        self.assertIn("--time=3",call.call_args.args[0])

    def test_production_route_sets_freeze_and_smoke_dependency(self):
        history,hashes,_=self.passed_smoke();self.args.smoke=False;self.args.submit=True;self.args.dependency=None
        with contextlib.redirect_stdout(io.StringIO()),patch.object(s,"reconcile",return_value=(4795,3518,list(s.MANDATORY_PRIOR)+["999"])),patch.object(s.subprocess,"run",return_value=subprocess.CompletedProcess([],0,"1001\n","")) as call:
            s.submit(self.args)
        self.assertIn("--dependency=afterok:999",call.call_args.args[0])
        self.assertIn(str(self.root/"factorial_study/train.sbatch"),call.call_args.args[0])
        self.assertEqual(s.read_json(self.history_path)["production_source_hashes"],hashes)


if __name__ == "__main__":
    unittest.main()
