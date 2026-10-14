import sys
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final_residual_identity_candidate"))
from independent_adjudication import (adjudicate_final_entities, bind_source_evidence,
                                      build_independent_proposals, mask_sha256,
                                      validate_source_binding, array_sha256)


def fixture(labels, source="independent", pixels=None, centers=None):
    labels = np.asarray(labels, np.int32)
    if pixels is None:
        pixels = np.broadcast_to(np.arange(labels.shape[1], dtype=np.int64), labels.shape).copy()
        pixels[labels < 0] = -1
    if centers is None:
        centers = np.zeros((len(labels), 3), np.float64)
        centers[:, 0] = np.arange(len(labels)) * .3
    frames = [dict(frame_id=f"opaque_{i}", rgb_sha256="1" * 64,
                   pose_sha256="2" * 64, depth_sha256="3" * 64,
                   source_cache_sha256=("4" if source == "sam" else "5") * 64)
              for i in range(len(labels))]
    binding = bind_source_evidence(labels, pixels, centers, source=source,
                                   measured_domain_sha256="a" * 64,
                                   model_signature="b" * 64, frames=frames)
    return labels, pixels, centers, binding


class CorrespondenceTests(unittest.TestCase):
    def test_stable_repeated_core_retains_single_view_original_surfaces(self):
        l,p,c,b = fixture([[1]*40+[1]*60+[-1]*60, [9]*40+[-1]*60+[9]*60])
        result,audit=build_independent_proposals(l,p,c,source_binding=b)
        self.assertEqual(len(result["proposal_masks"]),1)
        self.assertEqual(result["positive_cores"].sum(),40)
        self.assertEqual(result["proposal_masks"].sum(),160)
        self.assertEqual(audit["additional_original_surface_points"],120)
        self.assertFalse(audit["single_view_surface_is_new_identity_evidence"])

    def test_surface_envelope_without_repeated_identity_core_is_rejected(self):
        l,p,c,b=fixture([[1]*120+[-1]*120,[-1]*120+[9]*120])
        result,_=build_independent_proposals(l,p,c,source_binding=b)
        self.assertEqual(len(result["proposal_masks"]),0)
        self.assertEqual(len(result["positive_cores"]),0)

    def test_positive_competing_identity_cannot_be_added_as_single_view_surface(self):
        l,p,c,b=fixture([[1]*80+[1]*20,[9]*80+[9]*20,[17]*80+[18]*20])
        result,_=build_independent_proposals(l,p,c,source_binding=b)
        self.assertEqual(result["positive_cores"].sum(),80)
        self.assertEqual(result["proposal_masks"].sum(),80)

    def test_measurement_envelope_is_invariant_to_frames_points_and_opaque_ids(self):
        l,p,c,b=fixture([[1]*40+[1]*60+[-1]*60,[9]*40+[-1]*60+[9]*60])
        baseline,_=build_independent_proposals(l,p,c,source_binding=b)
        order=np.random.default_rng(734).permutation(160)
        other=l[::-1,order].copy();other[other>0]*=13
        ll,pp,cc,bb=fixture(other,pixels=p[::-1,order],centers=c[::-1]+17)
        changed,_=build_independent_proposals(ll,pp,cc,source_binding=bb)
        self.assertTrue(np.array_equal(baseline["proposal_masks"],changed["proposal_masks"][:,np.argsort(order)]))
        self.assertTrue(np.array_equal(baseline["positive_cores"],changed["positive_cores"][:,np.argsort(order)]))

    def test_streamed_array_hash_matches_old_c_order_for_layouts_and_chunks(self):
        base = np.arange(120, dtype=np.int64).reshape(10, 12)
        for value in [base, np.asfortranarray(base), base[:, ::-2], base.T,
                      base[:0], np.array(7, dtype=np.int32), base.astype(">i8")]:
            prefix = json.dumps([value.dtype.str, list(value.shape)], separators=(",", ":")).encode()
            expected = hashlib.sha256(prefix + np.ascontiguousarray(value).tobytes()).hexdigest()
            for size in [1, 7, 16, 4096]:
                self.assertEqual(array_sha256(value, chunk_bytes=size), expected)

    def test_temporal_identity_comes_from_same_measurements_not_ids(self):
        labels = np.array([[1] * 120 + [2] * 120, [83] * 120 + [7] * 120])
        l, p, c, b = fixture(labels)
        result, audit = build_independent_proposals(l, p, c, source_binding=b)
        self.assertEqual(result["proposal_masks"].shape, (2, 240))
        self.assertTrue(result["separated_entities"][0, 1])
        self.assertTrue(np.all(result["proposal_masks"].sum(0) == 1))
        self.assertFalse(audit["exclusive_2D_IDs_alone_consumed_as_separation"])

    def test_repeated_mesh_vertices_do_not_fake_pixels(self):
        l, p, c, b = fixture([[1] * 200, [99] * 200], pixels=np.zeros((2, 200), np.int64))
        result, _ = build_independent_proposals(l, p, c, source_binding=b)
        self.assertEqual(len(result["proposal_masks"]), 0)

    def test_crop_camera_position_is_not_new_view(self):
        l, p, c, b = fixture([[1] * 120, [1] * 120], centers=np.zeros((2, 3)))
        result, _ = build_independent_proposals(l, p, c, source_binding=b)
        self.assertEqual(len(result["proposal_masks"]), 0)

    def test_unknown_and_unassigned_third_view_are_not_negative(self):
        for unknown in [-1, 0]:
            l, p, c, b = fixture([[1] * 120, [9] * 120, [unknown] * 120])
            result, _ = build_independent_proposals(l, p, c, source_binding=b)
            self.assertEqual(result["proposal_masks"].sum(), 120)

    def test_positive_other_entity_conflict_abstains_shared_points(self):
        l, p, c, b = fixture([[1] * 120, [9] * 120, [7] * 60 + [8] * 60])
        result, _ = build_independent_proposals(l, p, c, source_binding=b)
        # The first two originals agree. The last frontend branches; it does
        # not itself provide a unique reciprocal link or split the identity.
        self.assertEqual(len(result["proposal_masks"]), 1)
        self.assertEqual(result["proposal_masks"].sum(), 120)

    def test_merged_observer_is_quarantined_without_erasing_stable_branches(self):
        l, p, c, b = fixture([[1] * 120 + [2] * 120,
                              [9] * 120 + [-1] * 120,
                              [-1] * 120 + [5] * 120,
                              [7] * 240])
        result, audit = build_independent_proposals(l, p, c, source_binding=b)
        # The last entity has reciprocal links through disjoint occluded
        # originals. Transitive merging would erase two co-visible identities.
        self.assertEqual(len(result["proposal_masks"]), 2)
        self.assertEqual(result["proposal_masks"].sum(), 240)
        self.assertIn([3, 7], audit["quarantined_original_observations"])
        self.assertTrue(np.all(result["expected"][:, 3] == -1))
        self.assertFalse(result["proposal_masks"].all(1).any())

    def test_quarantining_a_single_undersegmented_view_does_not_invent_repeatability(self):
        l, p, c, b = fixture([[1] * 120 + [2] * 120, [7] * 240])
        result, audit = build_independent_proposals(l, p, c, source_binding=b)
        self.assertEqual(len(result["proposal_masks"]), 0)
        self.assertEqual(audit["quarantined_original_observations"], [])

    def test_branch_recovery_is_invariant_to_original_frame_point_and_opaque_label_order(self):
        labels = np.asarray([[1] * 120 + [2] * 120, [9] * 120 + [-1] * 120,
                             [-1] * 120 + [5] * 120, [7] * 240])
        l, p, c, b = fixture(labels)
        baseline, _ = build_independent_proposals(l, p, c, source_binding=b)
        point_order = np.random.default_rng(33).permutation(240)
        frame_order = [3, 1, 0, 2]
        ll = l[frame_order][:, point_order].copy()
        ll[ll > 0] *= 17
        pp, cc = p[frame_order][:, point_order], c[frame_order] @ np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + 5
        ll, pp, cc, bb = fixture(ll, pixels=pp, centers=cc)
        changed, _ = build_independent_proposals(ll, pp, cc, source_binding=bb)
        expected = sorted(tuple(np.flatnonzero(row)) for row in baseline["proposal_masks"])
        actual = sorted(tuple(np.flatnonzero(row[np.argsort(point_order)])) for row in changed["proposal_masks"])
        self.assertEqual(expected, actual)

    def test_signed_source_and_original_pixels_fail_closed(self):
        l, p, c, b = fixture([[1] * 120, [9] * 120])
        changed = l.copy()
        changed[0, 0] = 3
        with self.assertRaises(ValueError):
            validate_source_binding(b, changed, p, c, source="independent")
        bad_pixels = p.copy()
        bad_pixels[0, 1] = 0
        bad_labels = l.copy()
        bad_labels[0, 1] = 3
        with self.assertRaises(ValueError):
            fixture(bad_labels, pixels=bad_pixels)

    def test_point_frame_opaque_id_and_rigid_permutations(self):
        labels = np.array([[1] * 120 + [2] * 120, [8] * 120 + [9] * 120])
        l, p, c, b = fixture(labels)
        original, _ = build_independent_proposals(l, p, c, source_binding=b)
        order = np.random.default_rng(8).permutation(240)
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        changed_labels = (l[::-1, order] * 11).astype(np.int32)
        changed_pixels = p[::-1, order]
        changed_centers = c[::-1] @ rotation + np.array([40., -3., 8.])
        ll, pp, cc, bb = fixture(changed_labels, pixels=changed_pixels, centers=changed_centers)
        changed, _ = build_independent_proposals(ll, pp, cc, source_binding=bb)
        undo = np.argsort(order)
        a = sorted(tuple(np.flatnonzero(row)) for row in original["proposal_masks"])
        z = sorted(tuple(np.flatnonzero(row[undo])) for row in changed["proposal_masks"])
        self.assertEqual(a, z)


class AdjudicationTests(unittest.TestCase):
    def data(self):
        sl, sp, c, sb = fixture([[1] * 240, [5] * 240], source="sam")
        il, ip, _, ib = fixture([[8] * 120 + [9] * 120, [17] * 120 + [22] * 120])
        native = np.ones((1, 240), bool)
        residual = np.zeros((0, 240), bool)
        expected = np.array([[1, 5]], np.int64)
        raw = np.ones((2, 1, 1), bool)
        audited = np.ones((2, 1), bool)
        return native, residual, sl, sp, expected, c, raw, audited, sb, il, ip, ib

    def run_case(self, data):
        n, r, sl, sp, ne, c, raw, aud, sb, il, ip, ib = data
        return adjudicate_final_entities(n, r, sl, ne, c, raw, aud,
                                        sam_pixel_ids=sp, sam_binding=sb,
                                        independent_labels=il, independent_pixel_ids=ip,
                                        independent_binding=ib)

    def test_repeated_original_whole_conflict_splits_without_metadata(self):
        data = self.data()
        result, audit = self.run_case(data)
        self.assertEqual(audit["retired_native_indices"], [0])
        self.assertEqual(len(result["publication_masks"]), 2)
        self.assertTrue(np.all(result["publication_native_indices"] == -1))
        self.assertFalse(result["native_semantic_part_transfer"].any())
        self.assertTrue(np.all(result["publication_masks"].sum(0) == 1))
        self.assertFalse(result["unowned_measurements"].any())
        self.assertEqual(result["output_sources"], ["independent", "independent"])

    def test_SAM_unknown_conflict_does_not_authorize_replacement(self):
        data = list(self.data())
        data[2], data[3], _, data[8] = fixture([[1] * 240, [-1] * 240], source="sam")
        result, audit = self.run_case(data)
        self.assertEqual(audit["retired_native_indices"], [])
        self.assertEqual(len(result["publication_masks"]), 1)
        self.assertTrue(result["native_semantic_part_transfer"].all())

    def test_missing_independent_packet_uses_conservative_original_admission(self):
        n, r, sl, sp, ne, c, raw, aud, sb, _, _, _ = self.data()
        result, audit = adjudicate_final_entities(n, r, sl, ne, c, raw, aud,
                                                 sam_pixel_ids=sp, sam_binding=sb)
        self.assertEqual(audit["publication_masks_sha256"], mask_sha256(n))
        self.assertIsNone(audit["independent_proposals"])

    def test_independent_entity_can_enter_outside_legacy_mask_union(self):
        native = np.zeros((1, 240), bool)
        native[0, :120] = True
        residual = np.zeros((0, 240), bool)
        sl, sp, c, sb = fixture([[1] * 120 + [0] * 120, [5] * 120 + [0] * 120], source="sam")
        il, ip, _, ib = fixture([[8] * 120 + [9] * 120, [17] * 120 + [22] * 120])
        raw, audited = np.ones((2, 1, 1), bool), np.ones((2, 1), bool)
        kwargs = dict(sam_pixel_ids=sp, sam_binding=sb, independent_labels=il,
                      independent_pixel_ids=ip, independent_binding=ib)
        old, _ = adjudicate_final_entities(native, residual, sl, np.array([[1, 5]]), c, raw, audited, **kwargs)
        self.assertEqual(len(old["publication_masks"]), 1)
        result, audit = adjudicate_final_entities(native, residual, sl, np.array([[1, 5]]), c, raw, audited,
                                                  measured_domain_mask=np.ones(240, bool), **kwargs)
        self.assertEqual(len(result["publication_masks"]), 2)
        self.assertEqual(result["output_sources"], ["sam", "independent"])
        self.assertEqual(result["publication_masks"].any(0).sum(), 240)
        self.assertEqual(audit["measured_domain_scope"], "explicit_observed_domain")
        self.assertEqual(audit["measured_domain_mask_sha256"], mask_sha256(np.ones((1, 240), bool)))

    def test_measured_domain_cannot_drop_legacy_owned_points(self):
        n, r, sl, sp, ne, c, raw, aud, sb, _, _, _ = self.data()
        with self.assertRaises(ValueError):
            adjudicate_final_entities(n, r, sl, ne, c, raw, aud, sam_pixel_ids=sp,
                                      sam_binding=sb, measured_domain_mask=np.zeros(240, bool))

    def test_SAM_duplicate_pixels_cannot_admit_fresh_residual(self):
        n = np.zeros((0, 120), bool)
        r = np.ones((1, 120), bool)
        sl, sp, c, sb = fixture([[1] * 120, [5] * 120], source="sam",
                                pixels=np.zeros((2, 120), np.int64))
        raw, aud = np.ones((2, 1, 1), bool), np.ones((2, 1), bool)
        result, audit = adjudicate_final_entities(n, r, sl, np.zeros((0, 2), np.int64), c,
                                                 raw, aud, sam_pixel_ids=sp, sam_binding=sb)
        self.assertEqual(len(result["publication_masks"]), 0)
        self.assertEqual(result["unowned_measurements"].sum(), 120)
        self.assertEqual(audit["original_admission"]["decisions"][0]["reason"],
                         "insufficient_independent_original_pixel_support")

    def test_missing_independent_competitor_identity_remains_unknown(self):
        native = np.zeros((1, 240), bool)
        native[0, :120] = True
        residual = np.zeros((1, 240), bool)
        residual[0, 120:] = True
        sl, sp, c, sb = fixture([[1] * 120 + [2] * 120, [5] * 120 + [6] * 120], source="sam")
        il, ip, _, ib = fixture([[0] * 120 + [9] * 120, [0] * 120 + [22] * 120])
        raw = np.ones((2, 2, 2), bool)  # conservative original whole veto
        aud = np.ones((2, 2), bool)
        result, audit = adjudicate_final_entities(native, residual, sl, np.array([[1, 5]]), c,
                                                  raw, aud, sam_pixel_ids=sp, sam_binding=sb,
                                                  independent_labels=il, independent_pixel_ids=ip,
                                                  independent_binding=ib)
        self.assertEqual(len(result["publication_masks"]), 1)
        self.assertEqual(result["unowned_measurements"].sum(), 120)
        self.assertEqual(audit["independent_decisions"][-1]["reason"],
                         "repeated_positive_duplicate_or_original_whole")

    def test_unknown_remote_competitor_does_not_veto_positive_new_entity(self):
        native = np.zeros((1, 240), bool); native[0, :120] = True
        residual = np.zeros((0, 240), bool)
        sl, sp, c, sb = fixture([[1] * 120 + [0] * 120, [5] * 120 + [0] * 120], source="sam")
        il, ip, _, ib = fixture([[0] * 120 + [9] * 120, [0] * 120 + [22] * 120])
        result, audit = adjudicate_final_entities(native, residual, sl, np.array([[1, 5]]), c,
            np.zeros((2, 1, 1), bool), np.ones((2, 1), bool), sam_pixel_ids=sp, sam_binding=sb,
            independent_labels=il, independent_pixel_ids=ip, independent_binding=ib,
            measured_domain_mask=np.ones(240, bool))
        self.assertEqual(len(result["publication_masks"]), 2)
        self.assertTrue(np.array_equal(result["publication_masks"][0], native[0]))
        self.assertEqual(result["output_sources"], ["sam", "independent"])

    def test_repeated_positive_independent_whole_prevents_fragment_duplicate(self):
        native = np.zeros((1, 240), bool); native[0, :120] = True
        sl, sp, c, sb = fixture([[1] * 120 + [0] * 120, [5] * 120 + [0] * 120], source="sam")
        il, ip, _, ib = fixture([[9] * 240, [22] * 240])
        result, _ = adjudicate_final_entities(native, np.zeros((0, 240), bool), sl, np.array([[1, 5]]), c,
            np.zeros((2, 1, 1), bool), np.ones((2, 1), bool), sam_pixel_ids=sp, sam_binding=sb,
            independent_labels=il, independent_pixel_ids=ip, independent_binding=ib,
            measured_domain_mask=np.ones(240, bool))
        self.assertEqual(len(result["publication_masks"]), 1)
        self.assertTrue(np.array_equal(result["publication_masks"][0], native[0]))

    def test_dense_ineligible_views_do_not_bridge_disjoint_eligible_views(self):
        labels = np.array([[1] * 201, [5] * 201,
                           [9] * 100 + [-1] * 101, [-1] * 100 + [7] * 101])
        pixels = np.broadcast_to(np.arange(201), labels.shape).copy()
        pixels[:2] = 0
        pixels[labels < 0] = -1
        sl, sp, c, sb = fixture(labels, source="sam", pixels=pixels)
        raw = np.ones((4, 1, 1), bool)
        raw[:2] = False
        audited = np.array([[False], [False], [True], [True]])
        result, audit = adjudicate_final_entities(np.zeros((0, 201), bool), np.ones((1, 201), bool),
            sl, np.zeros((0, 4), np.int64), c, raw, audited, sam_pixel_ids=sp, sam_binding=sb)
        self.assertEqual(len(result["publication_masks"]), 0)
        self.assertEqual(result["unowned_measurements"].sum(), 201)
        decision = audit["original_admission"]["decisions"][0]
        self.assertEqual(decision["reason"], "insufficient_pixel_qualified_repeated_measured_core")
        self.assertEqual(decision["corroborated_final_points"], 0)

    def test_qualifying_views_need_distinct_pixels_on_the_repeated_core(self):
        labels = np.array([[1] * 100 + [1] * 16 + [-1] * 16,
                           [5] * 100 + [-1] * 16 + [5] * 16])
        pixels = np.broadcast_to(np.arange(132), labels.shape).copy()
        pixels[:, :100] = 0
        pixels[labels < 0] = -1
        sl, sp, c, sb = fixture(labels, source="sam", pixels=pixels)
        result, audit = adjudicate_final_entities(np.zeros((0, 132), bool), np.ones((1, 132), bool),
            sl, np.zeros((0, 2), np.int64), c, np.ones((2, 1, 1), bool), np.ones((2, 1), bool),
            sam_pixel_ids=sp, sam_binding=sb)
        self.assertEqual(len(result["publication_masks"]), 0)
        self.assertEqual(result["unowned_measurements"].sum(), 132)
        self.assertEqual(audit["original_admission"]["decisions"][0]["reason"],
                         "insufficient_pixel_qualified_repeated_measured_core")

    def test_sources_differing_original_RGB_are_rejected(self):
        data = list(self.data())
        ib = dict(data[-1])
        ib["frames"] = [dict(f) for f in ib["frames"]]
        ib["frames"][0]["rgb_sha256"] = "c" * 64
        from independent_adjudication import sha_json
        ib["signature"] = sha_json({k: v for k, v in ib.items() if k != "signature"})
        data[-1] = ib
        with self.assertRaises(ValueError):
            self.run_case(data)

    def test_unowned_physical_surface_is_conserved(self):
        data = list(self.data())
        data[0] = np.ones((1, 260), bool)
        data[1] = np.zeros((0, 260), bool)
        data[2], data[3], data[5], data[8] = fixture([[1] * 260, [5] * 260], source="sam")
        data[9], data[10], _, data[11] = fixture([[8] * 120 + [9] * 120 + [-1] * 20,
                                                [17] * 120 + [22] * 120 + [-1] * 20])
        result, audit = self.run_case(data)
        self.assertEqual(audit["retired_native_indices"], [0])
        self.assertEqual(result["unowned_measurements"].sum(), 20)
        self.assertTrue(np.array_equal(result["publication_masks"].any(0) | result["unowned_measurements"],
                                       data[0].any(0)))


if __name__ == "__main__":
    unittest.main()
