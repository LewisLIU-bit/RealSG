import copy
import json
from pathlib import Path
import tempfile
import unittest

from final_package_export import sign_file
from publish_construction_record import publish, sha

POLICY = "core_proved_measured_entity_envelopes"


def fixture(root):
    files = {}
    for key, name in [("graph", "topology_map.json"), ("tracks", "validated_object_tracks.json"),
                      ("geometry", "final_cloud.ply"), ("instance_cloud_cleaned.ply", "instance_cloud_cleaned.ply"),
                      ("topology_map_observed.json", "topology_map_observed.json")]:
        path = root / name; path.write_text("{}"); files[key] = sign_file(path)
    context = root / "frozen_context.json"; context.write_text("{}"); context_record = sign_file(context)
    (root / "bundle_publication_proof.json").write_text(json.dumps(dict(complete=True, algorithm=POLICY, context_spec=context_record)))
    completion = dict(complete=True, algorithm=POLICY, full_pipeline_from_cached_masks=True,
        GT_in_construction=False, new_API_calls=0, training=False, target=str(root),
        context_spec_sha256=context_record["sha256"], files=files, graph_sha256=files["graph"]["sha256"],
        tracks_sha256=files["tracks"]["sha256"], geometry_sha256=files["geometry"]["sha256"],
        dataset="opaque_dataset", scene="opaque_scene", source="opaque_source",
        source_request_fingerprint="f"*64, source_frontend_files_sha256={}, runtime_sources={})
    (root / "research_completion.json").write_text(json.dumps(completion))


class DynamicPublisherTests(unittest.TestCase):
    def test_exact_signed_policy_publishes_truthful_current_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root)
            record=publish(root, expected_algorithm=POLICY)
            metadata=json.loads(Path(record["path"]).read_text())
            self.assertEqual(metadata["algorithm"], POLICY)
            self.assertFalse(metadata["historical_v19_record_fabricated"])
            self.assertFalse(metadata["AP_computed"])
            self.assertEqual(publish(root, expected_algorithm=POLICY), record)

    def test_old_unknown_empty_and_foreign_policies_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root)
            for policy in ("evidence_preserving_local_identity", "wrong", ""):
                with self.assertRaises(ValueError): publish(root, expected_algorithm=policy)
            self.assertFalse((root/"gpt_comparison.json").exists())

    def test_completion_and_publication_proof_must_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root); p=root/"bundle_publication_proof.json"
            value=json.loads(p.read_text()); value["algorithm"]="foreign"; p.write_text(json.dumps(value))
            with self.assertRaises(ValueError): publish(root, expected_algorithm=POLICY)

    def test_changed_final_cloud_bytes_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root); (root/"final_cloud.ply").write_bytes(b"changed")
            with self.assertRaises(ValueError): publish(root, expected_algorithm=POLICY)

    def test_partial_gt_built_api_or_trained_completion_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); fixture(root); p=root/"research_completion.json"; original=json.loads(p.read_text())
            for key,value in [("complete",False),("GT_in_construction",True),("new_API_calls",1),
                              ("training",True),("full_pipeline_from_cached_masks",False)]:
                changed=copy.deepcopy(original); changed[key]=value; p.write_text(json.dumps(changed))
                with self.assertRaises(ValueError): publish(root, expected_algorithm=POLICY)


if __name__ == "__main__": unittest.main()
