import unittest

import numpy as np

from final_quality import (bind_native_scores, recompute_final_quality,
                           validate_quality_binding)
from independent_adjudication import bind_source_evidence


def evidence(labels, pixels=None, centers=None):
    labels = np.asarray(labels, np.int32)
    if pixels is None:
        pixels = np.broadcast_to(np.arange(labels.shape[1]), labels.shape).astype(np.int64).copy()
        pixels[labels < 0] = -1
    if centers is None:
        centers = np.zeros((len(labels), 3), float)
        centers[:, 0] = np.arange(len(labels)) * .3
    frames = [dict(frame_id=str(i), rgb_sha256="1" * 64, pose_sha256="2" * 64,
                   depth_sha256="3" * 64, source_cache_sha256="4" * 64)
              for i in range(len(labels))]
    binding = bind_source_evidence(labels, pixels, centers, source="sam",
                                   measured_domain_sha256="a" * 64,
                                   model_signature="b" * 64, frames=frames)
    return labels, pixels, centers, binding


def quality(masks, expected, ev, **kw):
    l, p, c, b = ev
    return recompute_final_quality(masks, np.asarray(expected, np.int64), ["sam"] * len(masks),
                                   {"sam": l}, {"sam": p}, c, evidence_bindings={"sam": b}, **kw)


class FinalQualityTests(unittest.TestCase):
    def test_carved_fragment_loses_whole_entity_quality(self):
        ev = evidence([[1] * 240, [9] * 240])
        whole = np.ones((1, 240), bool)
        fragment = whole.copy()
        fragment[:, 32:] = False
        a, _ = quality(whole, [[1, 9]], ev)
        b, receipt = quality(fragment, [[1, 9]], ev)
        self.assertEqual(a[0], 1.)
        self.assertLess(b[0], .4)
        self.assertFalse(receipt["full_peer_scores_consumed"])
        self.assertFalse(receipt["scores_are_calibrated_IoU"])
        self.assertFalse(receipt["scores_are_existence_probabilities"])

    def test_signed_native_identity_score_survives_geometry_mask_refinement(self):
        ev = evidence([[1] * 240, [9] * 240])
        masks = np.ones((1, 240), bool)
        original_scores = np.array([.82764])
        binding = bind_native_scores(masks, original_scores,
                                     graph_sha256="c" * 64, tracks_sha256="d" * 64)
        kw = dict(native_reference_masks=masks, native_reference_scores=original_scores,
                  publication_native_indices=np.array([0]), native_reference_binding=binding)
        scores, receipt = quality(masks, [[1, 9]], ev, **kw)
        self.assertEqual(scores[0], original_scores[0])
        self.assertEqual(receipt["rows"][0]["score_origin"], "signed_unretired_native_identity")
        changed = masks.copy()
        changed[0, :40] = False
        scores, receipt = quality(changed, [[1, 9]], ev, **kw)
        self.assertEqual(scores[0], original_scores[0])
        self.assertNotEqual(receipt["rows"][0]["recomputed_research_score"], original_scores[0])
        self.assertEqual(receipt["rows"][0]["score_origin"], "signed_unretired_native_identity")
        self.assertTrue(receipt["native_identity_confidence_not_geometry_quality"])
        self.assertTrue(receipt["geometry_quality_recomputed_for_all_rows"])

    def test_split_or_fresh_row_does_not_inherit_native_identity_score(self):
        ev = evidence([[1] * 200, [9] * 200])
        native = np.ones((1, 200), bool)
        binding = bind_native_scores(native, [.82], graph_sha256="c" * 64, tracks_sha256="d" * 64)
        changed = native.copy(); changed[0, :8] = False
        scores, receipt = recompute_final_quality(changed, np.array([[1, 9]]), ["sam"],
            {"sam": ev[0]}, {"sam": ev[1]}, ev[2], evidence_bindings={"sam": ev[3]},
            native_reference_masks=native, native_reference_scores=[.82],
            publication_native_indices=np.array([-1]), native_reference_binding=binding)
        self.assertNotEqual(scores[0], .82)
        self.assertEqual(receipt["rows"][0]["score_origin"], "exact_final_positive_measurement_policy")

    def test_tiny_duplicate_pixels_cannot_receive_positive_rank(self):
        ev = evidence([[1] * 240, [9] * 240], pixels=np.zeros((2, 240), np.int64))
        scores, receipt = quality(np.ones((1, 240), bool), [[1, 9]], ev)
        self.assertEqual(scores[0], 0.)
        self.assertEqual(receipt["rows"][0]["original_observations"], [])

    def test_same_camera_crops_not_corroboration(self):
        ev = evidence([[1] * 240, [9] * 240], centers=np.zeros((2, 3)))
        scores, _ = quality(np.ones((1, 240), bool), [[1, 9]], ev)
        self.assertEqual(scores[0], 0.)

    def test_unknown_view_is_neutral(self):
        base = evidence([[1] * 240, [9] * 240])
        unknown = evidence([[1] * 240, [9] * 240, [-1] * 240])
        mask = np.ones((1, 240), bool)
        a, _ = quality(mask, [[1, 9]], base)
        b, _ = quality(mask, [[1, 9, -1]], unknown)
        self.assertEqual(a[0], b[0])

    def test_positive_competitor_pixels_lower_precision(self):
        ev = evidence([[1] * 160 + [2] * 80, [9] * 160 + [8] * 80])
        score, receipt = quality(np.ones((1, 240), bool), [[1, 9]], ev)
        self.assertLess(score[0], 1.)
        self.assertEqual(receipt["rows"][0]["mean_positive_identity_precision"], 2 / 3)

    def test_score_or_final_mask_mutation_rejected(self):
        ev = evidence([[1] * 240, [9] * 240])
        masks, expected = np.ones((1, 240), bool), np.array([[1, 9]], np.int64)
        scores, receipt = quality(masks, expected, ev)
        validate_quality_binding(receipt, masks, scores, expected)
        changed = masks.copy()
        changed[0, 0] = False
        with self.assertRaises(ValueError):
            validate_quality_binding(receipt, changed, scores, expected)
        with self.assertRaises(ValueError):
            validate_quality_binding(receipt, masks, scores - .01, expected)

    def test_native_score_binding_cannot_be_substituted(self):
        ev = evidence([[1] * 240, [9] * 240])
        masks = np.ones((1, 240), bool)
        binding = bind_native_scores(masks, [.8], graph_sha256="c" * 64, tracks_sha256="d" * 64)
        with self.assertRaises(ValueError):
            quality(masks, [[1, 9]], ev, native_reference_masks=masks,
                    native_reference_scores=[.95], publication_native_indices=np.array([0]),
                    native_reference_binding=binding)

    def test_point_and_view_permutation_and_rigid_invariance(self):
        ev = evidence([[1] * 160 + [2] * 80, [9] * 160 + [8] * 80])
        masks = np.ones((1, 240), bool)
        a, _ = quality(masks, [[1, 9]], ev)
        l, p, c, _ = ev
        perm = np.random.default_rng(31).permutation(240)
        rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        changed = evidence(l[::-1, perm], pixels=p[::-1, perm], centers=c[::-1] @ rotation + 70.)
        b, _ = quality(masks[:, perm], [[9, 1]], changed)
        self.assertAlmostEqual(a[0], b[0])


if __name__ == "__main__":
    unittest.main()
