"""Synthetic behavior contracts; no GT, API, dataset or replay imports."""

import unittest

import numpy as np

from final_residual_identity import (admit_final_residuals, validate_final_mask_binding,
                                    publication_identity_plan, validate_publication_binding,
                                    guard_native_semantic_part_overlap)


def fixture():
    native = np.zeros((1, 24), bool)
    native[0, :8] = True
    residual = np.zeros((1, 24), bool)
    residual[0, 8:16] = True
    labels = np.full((2, 24), -1, np.int32)
    labels[:, :8] = np.array([[101], [201]])
    labels[:, 8:16] = np.array([[102], [202]])
    expected = np.array([[101, 201]], np.int32)
    centers = np.array([[0., 0., 0.], [.2, 0., 0.]])
    raw = np.repeat(np.eye(2, dtype=bool)[None], 2, axis=0)
    audited = np.ones((2, 2), bool)
    return native, residual, labels, expected, centers, raw, audited


def invoke(values):
    return admit_final_residuals(*values, minimum_positive_points_per_view=3,
                                 minimum_fresh_points=4,
                                 minimum_corroborated_points=3)


class FinalResidualIdentityTests(unittest.TestCase):
    def test_independent_final_entity_keeps_exact_final_mask(self):
        values = fixture()
        result, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["action"], "fresh_identity")
        self.assertTrue(np.array_equal(result["fresh_masks"], values[1]))
        self.assertFalse(result["native_extensions"].any())
        self.assertFalse(result["unowned_residual"].any())
        self.assertFalse(audit["source_scores_consumed"])

    def test_whole_peer_overlap_proof_cannot_validate_unknown_final_residual(self):
        values = list(fixture())
        # Original native overlap is strongly supported; it was removed before
        # this final residual was supplied. It cannot serve as residual proof.
        values[2][:, 8:16] = -1
        result, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["action"], "abstain")
        self.assertTrue(np.array_equal(result["unowned_residual"], values[1].any(0)))
        self.assertFalse(result["fresh_masks"].any())
        self.assertTrue(np.all(result["final_residual_expected"] == -1))

    def test_same_native_extends_only_independently_supported_measured_points(self):
        values = list(fixture())
        values[2][:, 8:12] = np.array([[101], [201]])
        values[2][:, 12:16] = -1
        result, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["action"], "extend_native")
        self.assertEqual(audit["extended_measured_points"], 4)
        self.assertTrue(result["native_masks"][0, :12].all())
        self.assertFalse(result["native_masks"][0, 12:].any())
        self.assertTrue(result["unowned_residual"][12:16].all())
        self.assertEqual(len(result["fresh_masks"]), 0)

    def test_trimmed_native_overlap_does_not_turn_its_same_identity_into_a_new_node(self):
        values = list(fixture())
        values[0][:] = False
        values[2][:, 8:16] = np.array([[101], [201]])
        result, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["action"], "extend_native")
        self.assertEqual(len(result["fresh_masks"]), 0)

    def test_final_ownership_semantic_and_part_identity_are_one_bound_plan(self):
        values = fixture()
        result, audit = invoke(values)
        plan = publication_identity_plan(result, audit, ["opaque-native"], np.array([19]))
        publication_masks = np.concatenate([result["native_masks"], result["fresh_masks"]])
        validate_publication_binding(plan, publication_masks)
        # A perfect whole-peer overlap cannot transfer the native name/parts
        # onto an independently admitted fresh node.
        overlap = guard_native_semantic_part_overlap(np.ones((2, 1)), plan)
        self.assertTrue(np.array_equal(overlap, [[1.], [0.]]))
        self.assertEqual(plan["rows"][1]["default_name"], "unlabeled object")
        publication_masks[1, 8] = False
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_publication_binding(plan, publication_masks)

    def test_one_same_native_view_cannot_fall_back_to_fresh_identity(self):
        values = list(fixture())
        values[2][0, 8:16] = 101
        result, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["reason"], "insufficient_same_native_views")
        self.assertTrue(result["unowned_residual"][8:16].all())

    def test_two_possible_native_rows_abstain_without_score_or_row_tiebreak(self):
        values = list(fixture())
        values[0] = np.zeros((2, 24), bool)
        values[0][0, :4], values[0][1, 4:8] = True, True
        values[3] = np.array([[101, 201], [101, 201]], np.int32)
        values[2][:, 8:16] = np.array([[101], [201]])
        values[5] = np.repeat(np.eye(3, dtype=bool)[None], 2, axis=0)
        values[6] = np.ones((2, 3), bool)
        _, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["reason"], "ambiguous_native_identity")

    def test_distinct_carved_ids_with_common_raw_whole_are_not_new_entities(self):
        values = list(fixture())
        values[5][:] = True
        result, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["reason"], "common_original_raw_whole")
        self.assertTrue(result["unowned_residual"][8:16].all())

    def test_skipped_raw_competitor_audit_is_unknown_not_separation(self):
        values = list(fixture())
        values[6][:, 0] = False
        values[5][:, 0, :] = False
        values[5][:, :, 0] = False
        _, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["reason"], "raw_competitor_audit_unknown")

    def test_no_actual_raw_whole_is_not_fresh_entity_evidence(self):
        values = list(fixture())
        values[5][:, 1, 1] = False
        _, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["reason"], "insufficient_independent_raw_whole_audit")

    def test_close_original_camera_centers_and_crops_do_not_count_twice(self):
        values = list(fixture())
        for center in [np.array([0., 0., 0.]), np.array([.149, 0., 0.])]:
            values[4][1] = center
            _, audit = invoke(values)
            self.assertEqual(audit["decisions"][0]["reason"], "insufficient_independent_final_views")
        values[4][1] = [.15, 0, 0]
        _, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["action"], "fresh_identity")

    def test_disjoint_view_surfaces_do_not_fake_a_corroborated_core(self):
        values = list(fixture())
        values[2][0, 12:16], values[2][1, 8:12] = -1, -1
        _, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["reason"], "insufficient_corroborated_final_core")

    def test_mixed_positive_entities_abstain_even_with_a_dominant_identity(self):
        values = list(fixture())
        values[2][:, 8:13] = np.array([[102], [202]])
        values[2][:, 13:16] = np.array([[103], [203]])
        _, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["reason"], "insufficient_independent_final_views")

    def test_two_residuals_with_same_original_id_are_not_two_fresh_nodes(self):
        values = list(fixture())
        values[1] = np.zeros((2, 24), bool)
        values[1][0, 8:12], values[1][1, 12:16] = True, True
        values[5] = np.repeat(np.eye(3, dtype=bool)[None], 2, axis=0)
        values[6] = np.ones((2, 3), bool)
        result, audit = invoke(values)
        self.assertEqual(len(result["fresh_masks"]), 0)
        self.assertTrue(all(row["reason"] == "shared_original_residual_identity"
                            for row in audit["decisions"]))

    def test_point_frame_row_order_and_rigid_camera_transform_invariance(self):
        values = list(fixture())
        values[0] = np.zeros((2, 24), bool)
        values[0][0, :4], values[0][1, 4:8] = True, True
        values[3] = np.array([[101, 201], [111, 211]], np.int32)
        values[2][:, 4:8] = np.array([[111], [211]])
        values[1] = np.zeros((2, 24), bool)
        values[1][0, 8:16], values[1][1, 16:] = True, True
        values[2][:, 16:] = np.array([[103], [203]])
        values[5] = np.repeat(np.eye(4, dtype=bool)[None], 2, axis=0)
        values[6] = np.ones((2, 4), bool)
        result, audit = invoke(values)
        order = np.random.default_rng(5).permutation(24)
        frame_order, row_order = [1, 0], [1, 0]
        raw_order = [1, 0, 3, 2]
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        changed = [values[0][row_order][:, order], values[1][row_order][:, order],
                   values[2][frame_order][:, order], values[3][row_order][:, frame_order],
                   values[4][frame_order] @ rotation + [8., -2., 3.],
                   values[5][frame_order][:, raw_order][:, :, raw_order],
                   values[6][frame_order][:, raw_order]]
        other, other_audit = invoke(changed)
        inverse = np.argsort(order)
        self.assertTrue(np.array_equal(result["native_masks"], other["native_masks"][row_order][:, inverse]))
        self.assertTrue(np.array_equal(result["fresh_masks"], other["fresh_masks"][row_order][:, inverse]))
        self.assertEqual([d["action"] for d in audit["decisions"]],
                         [d["action"] for d in other_audit["decisions"]][::-1])

    def test_mask_mutation_after_validation_requires_recomputing_evidence(self):
        values = fixture()
        _, audit = invoke(values)
        validate_final_mask_binding(audit, values[0], values[1])
        changed = values[1].copy()
        changed[0, 8] = False
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_final_mask_binding(audit, values[0], changed)

    def test_original_view_support_beyond_frame_64_is_preserved(self):
        values = list(fixture())
        original_labels, original_expected = values[2].copy(), values[3].copy()
        values[2] = np.full((66, 24), -1, np.int32)
        values[2][[0, 65]] = original_labels
        values[3] = np.full((1, 66), -1, np.int32)
        values[3][:, [0, 65]] = original_expected
        values[4] = np.zeros((66, 3), float)
        values[4][65, 0] = .2
        values[5] = np.repeat(np.eye(2, dtype=bool)[None], 66, axis=0)
        values[6] = np.ones((66, 2), bool)
        _, audit = invoke(values)
        self.assertEqual(audit["decisions"][0]["positive_original_views"], [0, 65])
        self.assertEqual(audit["decisions"][0]["action"], "fresh_identity")

    def test_exclusivity_and_unknown_raw_status_are_validated(self):
        values = list(fixture())
        values[1][0, 1] = True
        with self.assertRaisesRegex(ValueError, "exclusive"):
            invoke(values)
        values = list(fixture())
        values[6][0, 1] = False
        with self.assertRaisesRegex(ValueError, "raw audit"):
            invoke(values)

    def test_full_peer_expected_and_scores_are_not_accepted_inputs(self):
        with self.assertRaises(TypeError):
            admit_final_residuals(*fixture(), peer_expected=np.ones((1, 2)))


if __name__ == "__main__":
    unittest.main()
