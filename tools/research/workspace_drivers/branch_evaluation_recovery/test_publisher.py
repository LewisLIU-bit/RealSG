import copy
import json
from pathlib import Path
import tempfile
import unittest

from publish_construction_record import publish, sha


POLICY = "opaque_declared_candidate"


def fixture(root):
    records = {}
    for key, filename in [("graph", "topology_map.json"), ("tracks", "validated_object_tracks.json"),
                          ("geometry", "final_cloud.ply"), ("instance_cloud_cleaned.ply", "instance_cloud_cleaned.ply"),
                          ("topology_map_observed.json", "topology_map_observed.json")]:
        path = root / filename; path.write_text("{}")
        records[key] = dict(path=str(path), sha256=sha(path))
    context = root / "declared_context.json"; context.write_text("{}")
    context_binding = dict(path=str(context), sha256=sha(context))
    (root / "bundle_publication_proof.json").write_text(json.dumps(dict(
        complete=True, algorithm=POLICY, context_spec=context_binding)))
    completion = dict(complete=True, algorithm=POLICY, full_pipeline_from_cached_masks=True,
        GT_in_construction=False, new_API_calls=0, training=False, target=str(root),
        context_spec_sha256=context_binding["sha256"], files=records,
        graph_sha256=records["graph"]["sha256"], tracks_sha256=records["tracks"]["sha256"],
        geometry_sha256=records["geometry"]["sha256"], dataset="opaque_dataset", scene="opaque_scene",
        source="opaque_source", source_request_fingerprint="f" * 64,
        source_frontend_files_sha256={}, runtime_sources={})
    (root / "research_completion.json").write_text(json.dumps(completion))
    return completion


class PublisherPolicyTests(unittest.TestCase):
    def test_exact_declared_completed_policy_creates_truthful_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); fixture(root)
            binding = publish(root, expected_algorithm=POLICY)
            metadata = json.loads(Path(binding["path"]).read_text())
            self.assertEqual(metadata["algorithm"], POLICY)
            self.assertFalse(metadata["historical_v19_record_fabricated"])
            self.assertFalse(metadata["AP_computed"])
            self.assertEqual(publish(root, expected_algorithm=POLICY), binding)

    def test_old_or_unknown_policy_does_not_bypass_completed_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); fixture(root)
            for policy in ("evidence_preserving_local_identity", "wrong_policy", ""):
                with self.assertRaises(ValueError):
                    publish(root, expected_algorithm=policy)
            self.assertFalse((root / "gpt_comparison.json").exists())

    def test_publication_proof_policy_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); fixture(root)
            p = root / "bundle_publication_proof.json"
            proof = json.loads(p.read_text()); proof["algorithm"] = "foreign_policy"
            p.write_text(json.dumps(proof))
            with self.assertRaises(ValueError):
                publish(root, expected_algorithm=POLICY)

    def test_completed_cloud_bytes_cannot_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); fixture(root)
            (root / "final_cloud.ply").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                publish(root, expected_algorithm=POLICY)

    def test_partial_or_GT_built_output_cannot_publish_compatibility_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); c = fixture(root)
            for field, value in [("complete", False), ("GT_in_construction", True), ("new_API_calls", 1),
                                 ("training", True), ("full_pipeline_from_cached_masks", False)]:
                candidate = copy.deepcopy(c); candidate[field] = value
                (root / "research_completion.json").write_text(json.dumps(candidate))
                with self.assertRaises(ValueError):
                    publish(root, expected_algorithm=POLICY)


if __name__ == "__main__":
    unittest.main()
