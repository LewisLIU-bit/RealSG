"""Exact-final measured-evidence ranking, never inherited whole-peer quality.

Scores are an explicit, uncalibrated research ordering policy. They are NOT
estimated IoU, calibrated existence probabilities, or a reason to delete an
uncertain physical surface. Original model misses/occlusion do not count as
negative existence examples.
"""

from __future__ import annotations

import numpy as np

from independent_adjudication import (array_sha256, mask_sha256, sha_json,
                                      validate_source_binding, _hash, _independent,
                                      _unique_pixels, _corroborated)


def bind_native_scores(native_masks, scores, *, graph_sha256, tracks_sha256):
    """Bind scores whose graph/track origins were already proven by the caller."""
    scores = np.asarray(scores, np.float64)
    binding = dict(schema="eviscene.proven_native_scores.v1",
                   native_masks_sha256=mask_sha256(native_masks),
                   scores_sha256=array_sha256(scores), graph_sha256=graph_sha256,
                   tracks_sha256=tracks_sha256, provenance_verified=True)
    binding["signature"] = sha_json(binding)
    _validate_native(binding, native_masks, scores)
    return binding


def _validate_native(binding, masks, scores):
    if (not isinstance(binding, dict)
            or set(binding) != {"schema", "native_masks_sha256", "scores_sha256", "graph_sha256",
                                "tracks_sha256", "provenance_verified", "signature"}
            or binding["schema"] != "eviscene.proven_native_scores.v1"
            or binding["provenance_verified"] is not True
            or not _hash(binding["graph_sha256"]) or not _hash(binding["tracks_sha256"])
            or binding["signature"] != sha_json({k: v for k, v in binding.items() if k != "signature"})
            or binding["native_masks_sha256"] != mask_sha256(masks)
            or binding["scores_sha256"] != array_sha256(scores)
            or scores.shape != (len(masks),) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError("Exact same-stage proven native score references required")


def recompute_final_quality(publication_masks, output_expected, output_sources,
                            source_labels, source_pixel_ids, camera_centers, *,
                            evidence_bindings, native_reference_masks=None,
                            native_reference_scores=None, publication_native_indices=None,
                            native_reference_binding=None, minimum_unique_pixels=16,
                            minimum_camera_baseline_m=.15):
    """Rank final entities from positive identity precision, footprint and repeatability.

    Per supporting original view: precision compares the final row's positively
    assigned pixels with other positively assigned entities; footprint recall
    compares its pixels with the selected source entity's measured pixels in
    the WHOLE exact-domain frame. Their harmonic mean measures reciprocal
    correspondence, preventing a tiny carved fragment retaining whole-query
    quality. Unassigned source pixels are neutral rather than negative.

    The score is harmonic(mean positive pixel precision, mean measured source
    footprint recall, fraction of positively observed final points corroborated
    by separated originals). All supporting original views contribute, without
    selecting the highest frame score. No camera crop or repeated vertex creates
    a new observation. No input is an ESAM/peer score or GT-derived target.

    A native identity confidence belongs to its signed, unretired one-to-one
    upstream identity. It does not measure the final boundary IoU and therefore
    survives a geometry-only mask update. The recalculated positive precision,
    footprint recall and repeatability remain separately recorded. Split rows
    have no native reference and receive no identity-score inheritance.
    """
    masks, expected = np.asarray(publication_masks), np.asarray(output_expected)
    centers = np.asarray(camera_centers, np.float64)
    if (masks.ndim != 2 or masks.dtype != np.bool_ or not masks.shape[1]
            or np.any(masks.sum(0) > 1) or expected.shape != (len(masks), len(centers))
            or not np.issubdtype(expected.dtype, np.integer)
            or np.any(expected == 0) or np.any(expected < -1)
            or len(output_sources) != len(masks)
            or not set(output_sources) <= {"sam", "independent"}
            or minimum_unique_pixels < 1 or not np.isfinite(minimum_camera_baseline_m)
            or minimum_camera_baseline_m <= 0):
        raise ValueError("Exact exclusive final entities and original per-source identity references required")
    used_sources = set(output_sources)
    if (not used_sources <= set(source_labels) or not used_sources <= set(source_pixel_ids)
            or not used_sources <= set(evidence_bindings)):
        raise ValueError("Every output row needs its actual source evidence packet")
    domain_signature, common_frames = None, None
    for source in sorted(used_sources):
        labels, pixels = np.asarray(source_labels[source]), np.asarray(source_pixel_ids[source])
        binding = evidence_bindings[source]
        validate_source_binding(binding, labels, pixels, centers, source=source)
        if labels.shape != (len(centers), masks.shape[1]):
            raise ValueError("Ranking source evidence differs from final measured domain")
        frames = [{k: v for k, v in f.items() if k != "source_cache_sha256"} for f in binding["frames"]]
        if domain_signature is not None and (domain_signature != binding["measured_domain_sha256"]
                                              or common_frames != frames):
            raise ValueError("Ranking sources differ in originals or measured coordinate domain")
        domain_signature, common_frames = binding["measured_domain_sha256"], frames
    reference_args = [native_reference_masks, native_reference_scores, publication_native_indices, native_reference_binding]
    reference = any(value is not None for value in reference_args)
    if reference and not all(value is not None for value in reference_args):
        raise ValueError("Partial native score provenance is not sufficient")
    if reference:
        rm, rs = np.asarray(native_reference_masks), np.asarray(native_reference_scores, np.float64)
        ri = np.asarray(publication_native_indices)
        _validate_native(native_reference_binding, rm, rs)
        if (rm.shape[1] != masks.shape[1] or ri.shape != (len(masks),)
                or not np.issubdtype(ri.dtype, np.integer) or np.any(ri < -1)
                or np.any(ri >= len(rm)) or len(np.unique(ri[ri >= 0])) != np.count_nonzero(ri >= 0)):
            raise ValueError("Unique native references on the same measured domain required")
    independent = _independent(centers, minimum_camera_baseline_m)
    scores, rows = np.zeros(len(masks), np.float64), []
    for row, (mask, source) in enumerate(zip(masks, output_sources)):
        labels, pixels = np.asarray(source_labels[source]), np.asarray(source_pixel_ids[source])
        observations = []
        selected_views = np.zeros(len(labels), bool)
        positively_observed = np.zeros(masks.shape[1], bool)
        for f in range(len(labels)):
            if expected[row, f] < 1:
                continue
            positive = mask & (labels[f] == expected[row, f])
            hits = _unique_pixels(positive, pixels[f])
            if hits < minimum_unique_pixels:
                continue
            assigned_final = _unique_pixels(mask & (labels[f] > 0), pixels[f])
            source_footprint = _unique_pixels(labels[f] == expected[row, f], pixels[f])
            precision, recall = hits / assigned_final, hits / source_footprint
            selected_views[f] = True
            positively_observed |= positive
            observations.append(dict(original_frame_index=f, expected_local_entity=int(expected[row, f]),
                                     positive_original_pixels=hits, final_assigned_original_pixels=assigned_final,
                                     source_measured_original_pixels=source_footprint,
                                     positive_identity_precision=precision,
                                     measured_entity_footprint_recall=recall))
        corroboration = _corroborated(labels, np.where(selected_views, expected[row], -1), independent) & mask
        if observations:
            precision = float(np.mean([v["positive_identity_precision"] for v in observations]))
            recall = float(np.mean([v["measured_entity_footprint_recall"] for v in observations]))
            repeatability = float(corroboration.sum() / max(1, positively_observed.sum()))
            components = np.asarray([precision, recall, repeatability], np.float64)
            recomputed = 0. if np.any(components <= 0) else float(len(components) / np.sum(1. / components))
        else:
            precision = recall = repeatability = recomputed = 0.
        preserved = bool(reference and ri[row] >= 0 and source == "sam")
        scores[row] = rs[int(ri[row])] if preserved else recomputed
        rows.append(dict(output_row=row, final_mask_sha256=mask_sha256(mask[None]), evidence_source=source,
                         source_signature=evidence_bindings[source]["signature"],
                         original_observations=observations,
                         positively_observed_final_points=int(positively_observed.sum()),
                         corroborated_final_points=int(corroboration.sum()),
                         mean_positive_identity_precision=precision,
                         mean_measured_entity_footprint_recall=recall,
                         separated_view_repeatability=repeatability,
                         recomputed_research_score=recomputed, published_score=float(scores[row]),
                         score_origin="signed_unretired_native_identity" if preserved else "exact_final_positive_measurement_policy",
                         native_reference_index=int(ri[row]) if reference else None))
    receipt = dict(schema="eviscene.exact_final_quality.v1", complete=True,
                   policy="harmonic_positive_precision_footprint_repeatability_v1",
                   publication_masks_sha256=mask_sha256(masks), expected_sha256=array_sha256(expected),
                   scores_sha256=array_sha256(scores), measured_domain_sha256=domain_signature,
                   source_signatures={s: evidence_bindings[s]["signature"] for s in sorted(used_sources)},
                   native_reference_signature=native_reference_binding["signature"] if reference else None,
                   rows=rows, scores_are_calibrated_IoU=False, scores_are_existence_probabilities=False,
                   full_peer_scores_consumed=False, unknown_is_negative=False,
                   native_identity_confidence_not_geometry_quality=True,
                   geometry_quality_recomputed_for_all_rows=True,
                   score_used_to_delete_measurements=False, GT_used=False, training=False,
                   minimum_unique_pixels=int(minimum_unique_pixels),
                   minimum_camera_baseline_m=float(minimum_camera_baseline_m),
                   requires_recomputation_after_any_mask_mutation=True)
    receipt["signature"] = sha_json(receipt)
    return scores, receipt


def validate_quality_binding(receipt, masks, scores, expected):
    if (receipt.get("signature") != sha_json({k: v for k, v in receipt.items() if k != "signature"})
            or receipt.get("publication_masks_sha256") != mask_sha256(masks)
            or receipt.get("scores_sha256") != array_sha256(np.asarray(scores, np.float64))
            or receipt.get("expected_sha256") != array_sha256(expected)):
        raise ValueError("Final mask, identity references or explicit score changed after evidence ranking")
