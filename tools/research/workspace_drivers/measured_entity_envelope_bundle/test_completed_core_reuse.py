import copy
import json
from pathlib import Path
import unittest

from completed_core_reuse import validate_core_reuse
from final_package_export import sign_file


class ActualCompletedCoreReuse(unittest.TestCase):
    def setUp(self):
        directory = Path(__file__).resolve().parent.parent / "coherent_identity_bundle_v2"
        seed = json.loads((directory / "cycle_declarations/continuation_seed.json").read_text())
        plan = json.loads(Path(seed["core_plan"]["path"]).read_text())
        self.contexts = []
        for job in plan["jobs"]:
            complete_path = Path(job["target"]) / "core_capture_completion.json"
            complete = json.loads(complete_path.read_text())
            snapshot = json.loads(Path(complete["stage_receipt"]["path"]).read_text())
            spec = dict(completed_core_stage=sign_file(complete_path),
                dataset=job["dataset"], scene=job["scene"], source=complete["source"],
                inputs=dict(**snapshot["files"], manifest=snapshot["manifest"],
                            core_snapshot_receipt=complete["stage_receipt"]), runtime_sources=seed["runtime_sources"])
            self.contexts.append((spec, complete["source_request_fingerprint"]))

    def test_seven_actual_complete_controls_validate_without_model_repeat(self):
        self.assertEqual(len(self.contexts), 7)
        for spec, request in self.contexts:
            receipt = validate_core_reuse(spec, request)
            self.assertTrue(receipt["complete"])
            self.assertFalse(receipt["model_stages_repeated"])
            self.assertTrue(receipt["candidate_callback_and_canonical_publication_still_required"])

    def test_foreign_shared_request_fingerprint_cannot_reuse_actual_core(self):
        with self.assertRaisesRegex(ValueError, "actually completed same-input"):
            validate_core_reuse(self.contexts[0][0], "0" * 64)

    def test_different_source_stage_cloud_cannot_hide_behind_completion(self):
        spec, request = copy.deepcopy(self.contexts[0])
        spec["inputs"]["cloud"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Exact source-stage"):
            validate_core_reuse(spec, request)


if __name__ == "__main__":
    unittest.main()
