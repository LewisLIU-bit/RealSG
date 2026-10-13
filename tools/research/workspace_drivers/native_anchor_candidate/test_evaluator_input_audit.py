"""Temporary-input tamper tests; never import or run the heavy evaluator."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from evaluator_input_audit import (
    EvaluatorInputAuditError, PINNED_EVALUATOR_WRAPPER_SHA256,
    audit_completed_evaluator_inputs, audit_then_invoke, write_audit_receipt,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def semantic_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


class EvaluatorInputAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.target = self.root / "arbitrary_scene"
        self.target.mkdir()
        self.frames = self.target / "refined_instance"
        self.frames.mkdir()
        self.graph_path = self.target / "topology_map.json"
        self.tracks_path = self.target / "validated_object_tracks.json"
        self.completion_path = self.target / "research_completion.json"
        self.frame_path = self.frames / "frame_004_updated_instance.json"
        self.wrapper = self.root / "evaluate_scan200.py"
        # Copy the real pinned wrapper as bytes. Its imports/body are never run.
        original = Path(__file__).resolve().parents[2] / "scan200_work" / "evaluate_scan200.py"
        self.wrapper.write_bytes(original.read_bytes())
        self.assertEqual(digest(self.wrapper), PINNED_EVALUATOR_WRAPPER_SHA256)
        self.graph = dict(object_nodes=dict(nodes={
            "7": dict(name="one", confidence=.8),
            "19": dict(name="two", confidence=.31),
        }))
        self.tracks = {
            "7": dict(confidence=.8, observations=[]),
            "19": dict(confidence=.31, observations=[]),
            "41": dict(confidence=.9, observations=[]),
        }
        dump(self.graph_path, self.graph)
        dump(self.tracks_path, self.tracks)
        dump(self.completion_path, dict(complete=True, graph_sha256=digest(self.graph_path)))
        # Deliberately inconsistent fallback scores must not become effective.
        dump(self.frame_path, [dict(instance_id=7, confidence=.01),
                               dict(instance_id=19, confidence=.99),
                               dict(instance_id=999, confidence=.7)])

    def assert_rejected_before_invocation(self, message, *, positive_anchor_receipt=None):
        spy = Mock(return_value="evaluation must not occur")
        with self.assertRaisesRegex(EvaluatorInputAuditError, message):
            audit_then_invoke(self.target, self.wrapper, spy,
                              positive_anchor_receipt=positive_anchor_receipt)
        spy.assert_not_called()

    def bind_changed_graph(self):
        dump(self.graph_path, self.graph)
        completion = json.loads(self.completion_path.read_text(encoding="utf-8"))
        completion["graph_sha256"] = digest(self.graph_path)
        dump(self.completion_path, completion)

    def make_native_reference(self):
        # The copied native graph omitted this score before arbitration too.
        del self.graph["object_nodes"]["nodes"]["19"]["confidence"]
        self.graph["object_nodes"]["nodes"]["19"].update(position=[0, 1, 2], shape={"size": [1, 2, 3]})
        self.bind_changed_graph()
        reference_dir = self.root / "signed_native_snapshot"
        reference_dir.mkdir()
        self.reference_graph_path = reference_dir / "pre_sage_topology_map.json"
        self.reference_tracks_path = reference_dir / "pre_sage_validated_object_tracks.json"
        self.anchor_path = reference_dir / "positive_anchor_receipt.json"
        self.reference_graph = copy.deepcopy(self.graph)
        self.reference_tracks = copy.deepcopy(self.tracks)
        dump(self.reference_graph_path, self.reference_graph)
        dump(self.reference_tracks_path, self.reference_tracks)
        self.anchor = dict(complete=True, independent_original_views=True,
                           GT_in_construction=False, dataset="scannet", scene=self.target.name,
                           native_keys=list(self.reference_graph["object_nodes"]["nodes"]),
                           files={})
        self.bind_reference_files_and_receipt()

    def bind_reference_files_and_receipt(self):
        # Test-only fixture rebinding; production code never writes inputs.
        nodes = self.reference_graph["object_nodes"]["nodes"]
        identity = dict(ordered_native_keys=list(nodes), nodes=nodes,
                        part_nodes=self.reference_graph.get("part_nodes", {}),
                        part_relations=self.reference_graph.get("part_relations", []),
                        object_relations=self.reference_graph.get("object_relations", []),
                        object_identity_aliases=self.reference_graph.get("object_identity_aliases", {}))
        self.anchor["pre_graph_identity_sha256"] = semantic_digest(identity)
        self.anchor["pre_tracks_identity_sha256"] = semantic_digest(self.reference_tracks)
        self.anchor["files"] = {
            "graph": dict(path=str(self.reference_graph_path), sha256=digest(self.reference_graph_path)),
            "tracks": dict(path=str(self.reference_tracks_path), sha256=digest(self.reference_tracks_path)),
        }
        self.bind_anchor_receipt()

    def bind_anchor_receipt(self):
        dump(self.anchor_path, self.anchor)
        completion = json.loads(self.completion_path.read_text(encoding="utf-8"))
        completion.update(anchor_receipt_sha256=digest(self.anchor_path),
                          dataset="scannet", scene=self.target.name)
        dump(self.completion_path, completion)

    def test_good_inputs_call_once_and_bind_every_eagerly_read_score_input(self):
        before = {path: path.read_bytes() for path in
                  (self.graph_path, self.tracks_path, self.completion_path,
                   self.frame_path, self.wrapper)}
        spy = Mock(return_value="evaluated")
        result, receipt = audit_then_invoke(self.target, self.wrapper, spy)
        self.assertEqual(result, "evaluated")
        spy.assert_called_once_with()
        self.assertEqual(receipt["validated_tracks_sha256"], digest(self.tracks_path))
        self.assertEqual(receipt["files"]["graph"]["sha256"], digest(self.graph_path))
        self.assertEqual(receipt["files"]["completion"]["sha256"], digest(self.completion_path))
        self.assertEqual(receipt["files"]["evaluator_wrapper"]["sha256"],
                         PINNED_EVALUATOR_WRAPPER_SHA256)
        self.assertEqual(receipt["files"]["updated_frame_confidence_inputs"][0]["sha256"],
                         digest(self.frame_path))
        self.assertTrue(receipt["score_contract"]["complete_graph_node_track_coverage"])
        self.assertFalse(receipt["score_contract"]["updated_frame_fallback_can_affect_graph_node_scores"])
        self.assertEqual(receipt["score_contract"]["extra_validated_tracks"], 1)
        self.assertFalse(receipt["GT_read"])
        self.assertFalse(receipt["primary_protocol_changed"])
        self.assertTrue(receipt["invocation_guard"]["signed_inputs_rechecked_before_callback"])
        self.assertTrue(receipt["invocation_guard"]["signed_inputs_rechecked_after_callback"])
        self.assertTrue(receipt["invocation_guard"]["result_released_only_after_checks"])
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content, f"Audit rewrote {path}")

    def test_mutation_after_audit_is_rejected_before_callback(self):
        original_audit = audit_completed_evaluator_inputs

        def audit_and_mutate(*args, **kwargs):
            receipt = original_audit(*args, **kwargs)
            self.tracks["7"]["confidence"] = .2
            dump(self.tracks_path, self.tracks)
            return receipt

        spy = Mock(return_value="must not be evaluated")
        with patch("evaluator_input_audit.audit_completed_evaluator_inputs", side_effect=audit_and_mutate):
            with self.assertRaisesRegex(EvaluatorInputAuditError, "immediately before evaluator callback"):
                audit_then_invoke(self.target, self.wrapper, spy)
        spy.assert_not_called()

    def test_callback_time_change_to_each_signed_file_rejects_returned_result(self):
        for path in (self.tracks_path, self.wrapper, self.graph_path,
                     self.completion_path, self.frame_path):
            with self.subTest(input=path.name):
                original = path.read_bytes()

                def change_input_then_finish():
                    if path == self.tracks_path:
                        changed = json.loads(original)
                        changed["7"]["confidence"] = .2
                        dump(path, changed)
                    else:
                        path.write_bytes(original + b"\n")
                    return "completed but invalid result"

                spy = Mock(side_effect=change_input_then_finish)
                with self.assertRaisesRegex(EvaluatorInputAuditError, "after evaluator callback"):
                    audit_then_invoke(self.target, self.wrapper, spy)
                spy.assert_called_once_with()
                path.write_bytes(original)

    def test_callback_time_new_fallback_file_rejects_returned_result(self):
        added = self.frames / "frame_999_updated_instance.json"

        def add_fallback_then_finish():
            dump(added, [dict(instance_id=7, confidence=.99)])
            return "completed but invalid result"

        spy = Mock(side_effect=add_fallback_then_finish)
        with self.assertRaisesRegex(EvaluatorInputAuditError, "inventory changed after evaluator callback"):
            audit_then_invoke(self.target, self.wrapper, spy)
        spy.assert_called_once_with()

    def test_inventory_mutation_after_audit_is_rejected_before_callback(self):
        original_audit = audit_completed_evaluator_inputs

        def audit_and_add_fallback(*args, **kwargs):
            receipt = original_audit(*args, **kwargs)
            dump(self.frames / "new_updated_instance.json", [dict(instance_id=7, confidence=.1)])
            return receipt

        spy = Mock(return_value="must not be evaluated")
        with patch("evaluator_input_audit.audit_completed_evaluator_inputs", side_effect=audit_and_add_fallback):
            with self.assertRaisesRegex(EvaluatorInputAuditError, "inventory changed immediately before evaluator callback"):
                audit_then_invoke(self.target, self.wrapper, spy)
        spy.assert_not_called()

    def test_track_confidence_tamper_is_rejected_without_rewriting(self):
        self.tracks["7"]["confidence"] = .8000000000001
        dump(self.tracks_path, self.tracks)
        tampered = self.tracks_path.read_bytes()
        self.assert_rejected_before_invocation("confidence mismatch")
        self.assertEqual(self.tracks_path.read_bytes(), tampered)

    def test_missing_track_fails_despite_frame_and_object_track_fallbacks(self):
        del self.tracks["19"]
        dump(self.tracks_path, self.tracks)
        dump(self.target / "object_tracks.json", {"19": dict(confidence=.31)})
        self.assert_rejected_before_invocation("coverage missing graph node")

    def test_absent_validated_track_file_cannot_use_object_tracks(self):
        self.tracks_path.unlink()
        dump(self.target / "object_tracks.json", self.tracks)
        self.assert_rejected_before_invocation("Cannot read required input")

    def test_graph_hash_tamper_is_rejected_before_score_comparison(self):
        self.graph["object_nodes"]["nodes"]["7"]["confidence"] = .2
        dump(self.graph_path, self.graph)
        self.assert_rejected_before_invocation("Graph changed after completed build")

    def test_wrapper_tamper_is_rejected_before_invocation(self):
        self.wrapper.write_bytes(self.wrapper.read_bytes() + b"\n# tampered\n")
        self.assert_rejected_before_invocation("wrapper SHA256 mismatch")

    def test_incomplete_build_rejected_before_invocation(self):
        dump(self.completion_path, dict(complete=False, graph_sha256=digest(self.graph_path)))
        self.assert_rejected_before_invocation("Completed build receipt required")

    def test_graph_requires_explicit_finite_numeric_confidence(self):
        for value in [None, True, "0.8", float("inf"), float("nan")]:
            with self.subTest(value=value):
                self.graph["object_nodes"]["nodes"]["7"]["confidence"] = value
                self.bind_changed_graph()
                self.assert_rejected_before_invocation("confidence required|Non-finite JSON")
        del self.graph["object_nodes"]["nodes"]["7"]["confidence"]
        self.bind_changed_graph()
        self.assert_rejected_before_invocation("Graph node confidence required")

    def test_track_requires_finite_confidence_even_for_unused_extra_row(self):
        for value in [None, False, "0.9", float("inf"), 10 ** 400]:
            with self.subTest(value=value):
                self.tracks["41"]["confidence"] = value
                dump(self.tracks_path, self.tracks)
                self.assert_rejected_before_invocation("confidence required|Non-finite JSON")

    def test_duplicate_track_keys_cannot_hide_score_tamper(self):
        self.tracks_path.write_text('{"7":{"confidence":0.2},"7":{"confidence":0.8},'
                                    '"19":{"confidence":0.31}}', encoding="utf-8")
        self.assert_rejected_before_invocation("Duplicate JSON object key")

    def test_malformed_eager_frame_input_rejected_before_invocation(self):
        dump(self.frame_path, [dict(instance_id=7, confidence="not a number")])
        self.assert_rejected_before_invocation("Finite numeric confidence required")

    def test_non_utf8_input_cannot_pass_for_the_unchanged_linux_wrapper(self):
        self.tracks_path.write_bytes(json.dumps(self.tracks).encode("utf-16"))
        self.assert_rejected_before_invocation("Invalid JSON input")

    def test_frame_changes_are_bound_but_cannot_replace_covered_track_scores(self):
        first = audit_completed_evaluator_inputs(self.target, self.wrapper)
        dump(self.frame_path, [dict(instance_id=7, confidence=.99),
                               dict(instance_id=19, confidence=.01)])
        second = audit_completed_evaluator_inputs(self.target, self.wrapper)
        self.assertNotEqual(first["score_inputs_sha256"], second["score_inputs_sha256"])
        self.assertEqual(first["validated_tracks_sha256"], second["validated_tracks_sha256"])
        self.assertFalse(second["score_contract"]["updated_frame_fallback_can_affect_graph_node_scores"])

    def test_missing_frame_confidence_matches_pinned_zero_default(self):
        dump(self.frame_path, [dict(instance_id=7)])
        receipt = audit_completed_evaluator_inputs(self.target, self.wrapper)
        self.assertEqual(receipt["score_contract"]["updated_frame_rows"], 1)

    def test_unchanged_signed_native_missing_graph_score_is_accepted_without_rewrite(self):
        self.make_native_reference()
        all_paths = (self.graph_path, self.tracks_path, self.completion_path, self.frame_path,
                     self.wrapper, self.anchor_path, self.reference_graph_path, self.reference_tracks_path)
        before = {path: path.read_bytes() for path in all_paths}
        spy = Mock(return_value="evaluated")
        result, receipt = audit_then_invoke(self.target, self.wrapper, spy,
                                            positive_anchor_receipt=self.anchor_path)
        self.assertEqual(result, "evaluated")
        spy.assert_called_once_with()
        contract = receipt["score_contract"]
        self.assertEqual(contract["graph_nodes_with_explicit_confidence"], 1)
        self.assertEqual(contract["graph_nodes_with_signed_native_reference"], 1)
        self.assertFalse(contract["graph_track_confidences_equal"])
        self.assertTrue(contract["explicit_graph_track_confidences_equal"])
        self.assertEqual(contract["node_score_origins"]["7"]["origin"],
                         "completed_graph_and_validated_track")
        origin = contract["node_score_origins"]["19"]
        self.assertEqual(origin["origin"], "signed_pre_arbitration_native_track")
        self.assertEqual(origin["effective_score"], .31)
        self.assertEqual(origin["anchor_receipt_sha256"], digest(self.anchor_path))
        self.assertEqual(origin["reference_tracks_sha256"], digest(self.reference_tracks_path))
        self.assertEqual(origin["reference_track_row_sha256"], semantic_digest(self.tracks["19"]))
        self.assertEqual(len(receipt["files"]["signed_score_reference_inputs"]), 3)
        self.assertFalse(contract["updated_frame_fallback_can_affect_graph_node_scores"])
        self.assertFalse(contract["scores_rewritten"])
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content, f"Audit rewrote {path}")

    def test_signed_native_reference_is_optional_and_never_inferred_from_disk(self):
        self.make_native_reference()
        self.assert_rejected_before_invocation("Graph node confidence required")

    def test_only_recomputed_position_and_shape_are_excluded_from_native_identity(self):
        self.make_native_reference()
        self.graph["object_nodes"]["nodes"]["19"].update(position=[2, 3, 4], shape={"size": [3, 4, 5]})
        self.bind_changed_graph()
        receipt = audit_completed_evaluator_inputs(self.target, self.wrapper,
                                                   positive_anchor_receipt=self.anchor_path)
        origin = receipt["score_contract"]["node_score_origins"]["19"]
        self.assertEqual(origin["native_graph_identity_excluded_fields"], ["position", "shape"])
        self.assertNotEqual(origin["reference_graph_node_sha256"], origin["current_graph_node_sha256"])
        self.graph["object_nodes"]["nodes"]["19"]["geometry_provenance"] = {"source": "changed"}
        self.bind_changed_graph()
        self.assert_rejected_before_invocation("native graph identity changed: 19",
                                              positive_anchor_receipt=self.anchor_path)

    def test_new_peer_without_graph_score_cannot_borrow_a_native_reference(self):
        self.make_native_reference()
        self.graph["object_nodes"]["nodes"]["77"] = dict(name="new peer")
        self.tracks["77"] = dict(confidence=.4, observations=[])
        self.bind_changed_graph()
        dump(self.tracks_path, self.tracks)
        self.assert_rejected_before_invocation("not a signed native identity: 77",
                                              positive_anchor_receipt=self.anchor_path)

    def test_missing_score_native_graph_identity_must_be_unchanged(self):
        self.make_native_reference()
        self.graph["object_nodes"]["nodes"]["19"]["name"] = "different identity"
        self.bind_changed_graph()
        self.assert_rejected_before_invocation("native graph identity changed: 19",
                                              positive_anchor_receipt=self.anchor_path)

    def test_missing_score_requires_exact_full_track_row_not_only_score(self):
        self.make_native_reference()
        for changed_row in (dict(confidence=.31, observations=[dict(frame="other")]),
                            dict(confidence=.31, observations=[], extra="changed"),
                            dict(confidence=.3100000000001, observations=[])):
            with self.subTest(row=changed_row):
                self.tracks["19"] = changed_row
                dump(self.tracks_path, self.tracks)
                self.assert_rejected_before_invocation("native full track row changed: 19",
                                                      positive_anchor_receipt=self.anchor_path)

    def test_explicit_graph_score_still_requires_equality_when_reference_is_supplied(self):
        self.make_native_reference()
        self.tracks["7"]["confidence"] = .2
        dump(self.tracks_path, self.tracks)
        self.assert_rejected_before_invocation("confidence mismatch: 7",
                                              positive_anchor_receipt=self.anchor_path)

    def test_full_track_row_equality_does_not_conflate_boolean_and_numeric_values(self):
        self.make_native_reference()
        self.reference_tracks["19"]["observations"] = [dict(measure=1)]
        self.tracks["19"]["observations"] = [dict(measure=True)]
        self.assertEqual(self.tracks["19"], self.reference_tracks["19"])
        dump(self.reference_tracks_path, self.reference_tracks)
        self.bind_reference_files_and_receipt()
        dump(self.tracks_path, self.tracks)
        self.assert_rejected_before_invocation("native full track row changed: 19",
                                              positive_anchor_receipt=self.anchor_path)

    def test_explicit_invalid_graph_score_cannot_use_signed_native_exception(self):
        self.make_native_reference()
        self.graph["object_nodes"]["nodes"]["19"]["confidence"] = None
        self.bind_changed_graph()
        self.assert_rejected_before_invocation("Finite numeric confidence required: graph node 19",
                                              positive_anchor_receipt=self.anchor_path)

    def test_completion_must_chain_the_supplied_anchor_receipt_bytes(self):
        self.make_native_reference()
        self.anchor_path.write_bytes(self.anchor_path.read_bytes() + b"\n")
        self.assert_rejected_before_invocation("anchor receipt differs from completed build",
                                              positive_anchor_receipt=self.anchor_path)

    def test_reference_file_tamper_is_rejected_before_invocation(self):
        self.make_native_reference()
        for path in (self.reference_graph_path, self.reference_tracks_path):
            with self.subTest(input=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                self.assert_rejected_before_invocation("Signed score-reference input changed",
                                                      positive_anchor_receipt=self.anchor_path)
                path.write_bytes(original)

    def test_native_keys_and_semantic_identity_signatures_are_required(self):
        self.make_native_reference()
        anchor_before = copy.deepcopy(self.anchor)
        for field, value, message in (
                ("native_keys", ["19", "7"], "native_keys differ"),
                ("native_keys", ["7", "7"], "native_keys differ"),
                ("pre_graph_identity_sha256", "0" * 64, "graph identity mismatch"),
                ("pre_tracks_identity_sha256", "0" * 64, "track identity mismatch"),
                ("scene", "another_scene", "scene differs"),
                ("complete", False, "Complete signed original-view")):
            with self.subTest(field=field, value=value):
                self.anchor = dict(anchor_before, **{field: value})
                self.bind_anchor_receipt()
                self.assert_rejected_before_invocation(message,
                                                      positive_anchor_receipt=self.anchor_path)

    def test_signed_reference_cannot_turn_an_explicit_native_score_into_missing_score(self):
        self.make_native_reference()
        del self.graph["object_nodes"]["nodes"]["7"]["confidence"]
        self.bind_changed_graph()
        self.assert_rejected_before_invocation("native graph identity changed: 7",
                                              positive_anchor_receipt=self.anchor_path)

    def test_signed_native_track_score_must_be_finite_numeric(self):
        self.make_native_reference()
        for value in (None, True, ".31"):
            with self.subTest(value=value):
                self.reference_tracks["19"]["confidence"] = value
                dump(self.reference_tracks_path, self.reference_tracks)
                self.bind_reference_files_and_receipt()
                self.assert_rejected_before_invocation("Finite numeric confidence required: signed native track 19",
                                                      positive_anchor_receipt=self.anchor_path)

    def test_reference_mutation_after_audit_is_rejected_before_callback(self):
        self.make_native_reference()
        original_audit = audit_completed_evaluator_inputs

        def audit_and_mutate(*args, **kwargs):
            receipt = original_audit(*args, **kwargs)
            self.reference_tracks_path.write_bytes(self.reference_tracks_path.read_bytes() + b"\n")
            return receipt

        spy = Mock(return_value="must not be evaluated")
        with patch("evaluator_input_audit.audit_completed_evaluator_inputs", side_effect=audit_and_mutate):
            with self.assertRaisesRegex(EvaluatorInputAuditError, "immediately before evaluator callback"):
                audit_then_invoke(self.target, self.wrapper, spy, positive_anchor_receipt=self.anchor_path)
        spy.assert_not_called()

    def test_callback_time_change_to_each_reference_file_rejects_result(self):
        self.make_native_reference()
        for path in (self.anchor_path, self.reference_graph_path, self.reference_tracks_path):
            with self.subTest(input=path.name):
                original = path.read_bytes()

                def change_reference_then_finish():
                    path.write_bytes(original + b"\n")
                    return "completed but invalid result"

                spy = Mock(side_effect=change_reference_then_finish)
                with self.assertRaisesRegex(EvaluatorInputAuditError, "after evaluator callback"):
                    audit_then_invoke(self.target, self.wrapper, spy, positive_anchor_receipt=self.anchor_path)
                spy.assert_called_once_with()
                path.write_bytes(original)

    def test_score_receipt_cannot_replace_any_signed_reference_file(self):
        self.make_native_reference()
        receipt = audit_completed_evaluator_inputs(self.target, self.wrapper,
                                                   positive_anchor_receipt=self.anchor_path)
        for path in (self.anchor_path, self.reference_graph_path, self.reference_tracks_path):
            with self.subTest(input=path.name):
                with self.assertRaisesRegex(EvaluatorInputAuditError, "must not replace"):
                    write_audit_receipt(receipt, path)

    def test_separate_receipt_is_preserved_and_cannot_replace_input(self):
        receipt = audit_completed_evaluator_inputs(self.target, self.wrapper)
        output = self.root / "input_audit.json"
        write_audit_receipt(receipt, output)
        first = output.read_bytes()
        write_audit_receipt(receipt, output)
        self.assertEqual(output.read_bytes(), first)
        with self.assertRaisesRegex(EvaluatorInputAuditError, "must not replace"):
            write_audit_receipt(receipt, self.tracks_path)
        altered = dict(receipt, complete=False)
        with self.assertRaisesRegex(EvaluatorInputAuditError, "Existing audit receipt differs"):
            write_audit_receipt(altered, output)
        self.assertEqual(output.read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
