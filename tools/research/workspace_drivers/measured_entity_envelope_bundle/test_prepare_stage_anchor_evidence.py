import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prepare_stage_anchor_evidence as cli


class GenericPreparationContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "arbitrary_dataset" / "arbitrary_capture"
        self.source.mkdir(parents=True)
        self.files = {}
        for name in ["manifest", "domain", "peer", "segments", "graph", "tracks", "cloud",
                     "recognition_provenance", "frozen_graph", "frozen_tracks", "frozen_cloud"]:
            path = self.root / (name + ".data")
            path.write_bytes(("actual_" + name).encode())
            self.files[name] = cli.sign_file(path)
        self.snapshot = self.root / "snapshot.json"
        self.snapshot.write_text("{}")
        self.producer = self.root / "producer.py"
        self.producer.write_text("# signed source")
        item = dict(dataset=self.source.parent.name, scene=self.source.name,
                    domain_kind="unlabeled_mesh", source=str(self.source),
                    **{k: self.files[k]["path"] for k in ["manifest", "domain", "peer", "segments"]},
                    input_hashes={k: self.files[k]["sha256"] for k in ["manifest", "domain", "peer", "segments"]})
        self.spec = dict(schema=cli.SCHEMA, item=item, snapshot_receipt=cli.sign_file(self.snapshot),
                         runtime_sources={"final_package_export": cli.sign_file(self.producer)},
                         construction_contract=copy.deepcopy(cli.CONTRACT))
        self.spec_path = self.root / "prep.json"
        self.save()

    def tearDown(self):
        self.temporary.cleanup()

    def save(self):
        self.spec_path.write_text(json.dumps(self.spec), encoding="utf-8")

    def fake_producer(self, item, snapshot_receipt_path, output, runtime_sources, registration_proof_record):
        output.mkdir(parents=True, exist_ok=False)
        evidence = output / "positive_anchor_evidence.npz"
        evidence.write_bytes(b"fake test artifact, never a claimed model/map result")
        receipt = dict(complete=True, GT_in_construction=False, new_API_calls=0,
                       training=False, generated_points=0, full_geometry_replay=False,
                       independent_original_views=True, dataset=item["dataset"], scene=item["scene"],
                       domain_kind=item["domain_kind"], evidence_sha256=cli.sha_file(evidence),
                       files=copy.deepcopy(self.files), frame_ids=["opaque_frame"],
                       frame_inputs=[dict(frame_id="opaque_frame", pose=self.files["manifest"],
                                          depth=self.files["domain"], original_mask=self.files["peer"],
                                          raw_mask_cache=self.files["segments"], instance_json=self.files["graph"])])
        (output / "positive_anchor_receipt.json").write_text(json.dumps(receipt))
        return receipt

    def test_generic_scene_and_cycle_names_are_not_filters(self):
        self.assertEqual(cli.validate_spec(self.spec_path), self.spec)
        with patch.object(cli, "_resolve_producer", return_value=self.fake_producer) as loader:
            receipt = cli.prepare_from_spec(self.spec_path, self.root / "isolated_output")
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(receipt["scene"], "arbitrary_capture")
        self.assertFalse(receipt["scene_whitelist"])
        self.assertFalse(receipt["cycle_name_filter"])
        self.assertFalse(receipt["model_inference"])
        self.assertFalse(receipt["scene_AP_computed"])

    def test_validate_only_never_imports_or_runs_producer(self):
        with patch.object(cli, "_resolve_producer", side_effect=AssertionError("producer run")):
            self.assertEqual(cli.main(["--spec", str(self.spec_path), "--validate-only"]), 0)

    def test_hash_tampering_blocks_before_producer_dispatch(self):
        Path(self.files["peer"]["path"]).write_bytes(b"changed")
        with patch.object(cli, "_resolve_producer", side_effect=AssertionError("producer run")):
            with self.assertRaises(ValueError):
                cli.prepare_from_spec(self.spec_path, self.root / "isolated_output")

    def test_local_contract_rejects_API_training_and_GT(self):
        for key, value in [("new_API_calls", 1), ("training", True), ("GT_used", True)]:
            changed = copy.deepcopy(self.spec)
            changed["construction_contract"][key] = value
            self.spec_path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                cli.validate_spec(self.spec_path)

    def test_output_cannot_replace_or_modify_frozen_source(self):
        for output in [self.source, self.source / "nested_output", self.root]:
            with patch.object(cli, "_resolve_producer", side_effect=AssertionError("producer run")):
                with self.assertRaises(ValueError):
                    cli.prepare_from_spec(self.spec_path, output)

    def test_changed_inputs_during_helper_execution_are_detected(self):
        def mutate(*args):
            receipt = self.fake_producer(*args)
            Path(self.files["peer"]["path"]).write_bytes(b"changed during run")
            return receipt
        with patch.object(cli, "_resolve_producer", return_value=mutate):
            with self.assertRaises(ValueError):
                cli.prepare_from_spec(self.spec_path, self.root / "isolated_output")
        self.assertFalse((self.root / "isolated_output" / "stage_anchor_preparation_cli_receipt.json").exists())

    def test_incomplete_helper_result_cannot_be_announced_as_prepared(self):
        def incomplete(*args):
            receipt = self.fake_producer(*args)
            receipt["complete"] = False
            return receipt
        with patch.object(cli, "_resolve_producer", return_value=incomplete):
            with self.assertRaises(ValueError):
                cli.prepare_from_spec(self.spec_path, self.root / "isolated_output")

    def test_receipt_input_substitution_is_rejected(self):
        def substitute(*args):
            receipt = self.fake_producer(*args)
            receipt["files"]["peer"] = self.files["cloud"]
            (args[2] / "positive_anchor_receipt.json").write_text(json.dumps(receipt))
            return receipt
        with patch.object(cli, "_resolve_producer", return_value=substitute):
            with self.assertRaises(ValueError):
                cli.prepare_from_spec(self.spec_path, self.root / "isolated_output")

    def test_signed_runtime_cannot_import_an_unrelated_producer(self):
        with self.assertRaises(ValueError):
            cli._resolve_producer(self.spec["runtime_sources"])

    def test_voxel_domain_has_no_mesh_segment_fabrication(self):
        self.spec["item"]["domain_kind"] = "observed_rgbd_voxels"
        self.spec["item"]["segments"] = None
        del self.spec["item"]["input_hashes"]["segments"]
        self.save()
        self.assertEqual(cli.validate_spec(self.spec_path)["item"]["segments"], None)
        self.spec["item"]["segments"] = self.files["segments"]["path"]
        self.save()
        with self.assertRaises(ValueError):
            cli.validate_spec(self.spec_path)


if __name__ == "__main__":
    unittest.main()
