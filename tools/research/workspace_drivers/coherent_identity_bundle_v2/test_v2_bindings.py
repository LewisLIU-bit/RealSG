"""Actual local recovery provenance regressions; no GT/model/API operation."""
import copy
from pathlib import Path
import unittest

from continue_coherent_cycle import read, record, validate_snapshot


class ActualRecoveryBindings(unittest.TestCase):
    def setUp(self):
        self.old = Path(__file__).resolve().parent.parent / "coherent_identity_bundle"
        self.sources = record(self.old / "recovered_core_capture_sources.json")
        recovery = read(self.sources["path"])
        self.jobs = []
        for row in recovery["controls"]:
            core = read(row["original_spec"]["path"])
            self.jobs.append(dict(core=core, core_job=dict(spec=row["original_spec"]),
                                 recovery=row, recovery_sources=self.sources))

    def test_actual_three_completed_controls_are_reusable_without_models(self):
        self.assertEqual(len(self.jobs), 3)
        for job in self.jobs:
            self.assertEqual(record(validate_snapshot(job)), job["recovery"]["stage_receipt"])

    def test_recovery_cannot_be_rebound_to_a_new_context_hash(self):
        job = copy.deepcopy(self.jobs[0])
        job["core_job"]["spec"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "original declared control"):
            validate_snapshot(job)

    def test_recovery_cannot_be_rebound_to_a_different_source(self):
        job = copy.deepcopy(self.jobs[0])
        job["core"]["source"] += "_different"
        with self.assertRaisesRegex(ValueError, "frozen control job"):
            validate_snapshot(job)


if __name__ == "__main__":
    unittest.main()
