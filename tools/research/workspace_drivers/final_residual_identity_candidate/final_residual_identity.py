"""Pure, GT-free entity admission on FINAL exclusive measured residuals.

No score, full-peer mask/core/expected identity, object name, coordinate rule,
model, publisher or evaluator is an input. Original frame-local IDs are opaque.
This helper returns decisions; it does not create graph nodes or coordinates.
"""

from __future__ import annotations

import hashlib

import numpy as np


def mask_sha256(value):
    array = np.asarray(value)
    if array.ndim != 2 or array.dtype != np.bool_:
        raise ValueError("A two-dimensional bool measured mask matrix is required")
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def validate_final_mask_binding(audit, native_masks, final_residuals):
    """Fail closed if publication received a mask changed after its proof."""
    if (audit.get("final_native_masks_sha256") != mask_sha256(native_masks)
            or audit.get("final_residual_masks_sha256") != mask_sha256(final_residuals)):
        raise ValueError("Final native/residual masks changed after original-view validation")


def publication_identity_plan(result, audit, native_keys, source_peer_indices):
    """Bind cross-source ownership to allowable native name/part inheritance.

    This is a plan, not graph mutation. Each existing native retains its opaque
    key and its own metadata/part parents. Extensions add measurements to that
    same key. Fresh entities have no permission to inherit any native name or
    part through whole-peer overlap. Independently bound image naming for fresh
    entities, ranking and graph writes are explicit caller integration work.
    """
    native = result["native_masks"]
    fresh = result["fresh_masks"]
    peer_refs = np.asarray(source_peer_indices)
    if (len(native_keys) != len(native) or len(set(native_keys)) != len(native_keys)
            or peer_refs.shape != (len(audit["decisions"]),)
            or not np.issubdtype(peer_refs.dtype, np.integer)
            or np.any(peer_refs < 0) or len(np.unique(peer_refs)) != len(peer_refs)):
        raise ValueError("Unique native and original peer row references required")
    rows = [dict(output_row=i, source="native", native_index=i,
                 native_key=key, preserve_existing_name_and_part_parent=True)
            for i, key in enumerate(native_keys)]
    for offset, residual_index in enumerate(audit["fresh_residual_indices"]):
        rows.append(dict(output_row=len(native) + offset, source="fresh_residual",
                         residual_index=residual_index,
                         source_peer_index=int(peer_refs[residual_index]),
                         native_index=None, preserve_existing_name_and_part_parent=False,
                         default_name="unlabeled object"))
    final_masks = np.concatenate([native, fresh])
    transfer = np.zeros((len(final_masks), len(native)), bool)
    np.fill_diagonal(transfer[:len(native)], True)
    return dict(rows=rows, publication_masks_sha256=mask_sha256(final_masks),
                source_final_residual_masks_sha256=audit["final_residual_masks_sha256"],
                original_native_keys=list(native_keys),
                native_semantic_part_transfer=transfer.tolist(),
                extension_identity_proofs=[row for row in audit["decisions"]
                                            if row["action"] == "extend_native"],
                unowned_measured_surface_required=True,
                requires_same_stage_native_graph_tracks_binding=True,
                source_scores_inherited=False, graph_mutated=False)


def validate_publication_binding(plan, actual_masks):
    if plan.get("publication_masks_sha256") != mask_sha256(actual_masks):
        raise ValueError("Publication masks changed after entity/semantic/part proof")


def guard_native_semantic_part_overlap(actual_native_overlap, plan):
    """Use this before existing overlap-based name/part-parent publication."""
    overlap = np.asarray(actual_native_overlap, float)
    permitted = np.asarray(plan["native_semantic_part_transfer"], bool)
    if overlap.shape != permitted.shape or not np.isfinite(overlap).all():
        raise ValueError("Publisher entity rows differ from the final identity plan")
    return np.where(permitted, overlap, 0.)


def dominant_final_identity(values, minimum_points, fraction):
    """Unknown is excluded; visible unassigned pixels dilute positive support."""
    values = np.asarray(values)
    known = values[values >= 0]
    positive = known[known > 0]
    if len(positive) < minimum_points:
        return -1
    ids, counts = np.unique(positive, return_counts=True)
    maximum = counts.max()
    if (maximum < minimum_points or maximum < fraction * len(known)
            or np.count_nonzero(counts >= minimum_points) > 1
            or np.count_nonzero(counts == maximum) != 1):
        return -1
    return int(ids[np.argmax(counts)])


def _independent_pair(views, independent):
    indices = np.flatnonzero(views)
    return bool(len(indices) >= 2 and independent[np.ix_(indices, indices)].any())


def _corroborated_points(mask, labels, expected, valid_views, independent):
    """Each returned point has positive support from two separated originals."""
    vertices = np.flatnonzero(mask)
    supported = np.zeros_like(mask)
    views = np.flatnonzero(valid_views)
    for offset, left in enumerate(views):
        positive_left = labels[left, vertices] == expected[left]
        if not positive_left.any():
            continue
        for right in views[offset + 1:]:
            if independent[left, right]:
                positive = positive_left & (labels[right, vertices] == expected[right])
                supported[vertices[positive]] = True
    return supported


def admit_final_residuals(native_masks, final_residuals, frame_labels,
                          native_expected, camera_centers, raw_whole_relation,
                          raw_audited, *, minimum_positive_points_per_view=16,
                          minimum_identity_fraction=.7,
                          minimum_camera_baseline_m=.15,
                          minimum_fresh_points=100,
                          minimum_corroborated_points=16):
    """Extend a proven native identity, admit a proven fresh identity, or abstain.

    ``frame_labels[F,N]`` are recomputed from the original PNG and depth on the
    final measured point domain: -1 unknown/occluded, 0 visible unassigned, >0
    opaque original frame-local ID. ``native_expected[I,F]`` comes from the
    same-stage native tracks' original observations, never a full-peer mapping.

    ``raw_whole_relation[F,I+R,I+R]`` and ``raw_audited[F,I+R]`` must be computed
    on these exact FINAL masks from cached pre-exclusion raw SAM. A true
    diagonal means some raw mask contains that row's visible measured points.
    A false relation when either row is unaudited is unknown, not separation.

    Fresh residuals require a corroborated positive core, separated original
    views with a raw mask for the residual, no shared original local identity,
    and a completed raw whole-mask audit against every visible competitor.
    Any common raw whole with a native/other residual vetoes fresh admission;
    this is conservative abstention, not proof the candidate is unreal.

    Native extensions consist only of residual points positively supporting
    that one native original identity in two separated views. Other residual
    points stay unowned. A fresh admitted mask is exactly the validated final
    mask: the caller must revalidate after ANY further arbitration/smoothing.
    """
    native, residual = np.asarray(native_masks), np.asarray(final_residuals)
    labels, ne = np.asarray(frame_labels), np.asarray(native_expected)
    centers = np.asarray(camera_centers, float)
    raw, audited = np.asarray(raw_whole_relation), np.asarray(raw_audited)
    if (native.ndim != 2 or residual.ndim != 2
            or native.dtype != np.bool_ or residual.dtype != np.bool_
            or native.shape[1] != residual.shape[1]
            or np.any(native.sum(0) > 1) or np.any(residual.sum(0) > 1)
            or np.any(native.any(0) & residual.any(0))):
        raise ValueError("Final native and residual masks must be exclusive bool rows")
    if labels.ndim != 2 or native.shape[1] < 1:
        raise ValueError("A nonempty measured point domain and two-dimensional labels are required")
    width, frames, rows = native.shape[1], len(labels), len(native) + len(residual)
    if (labels.ndim != 2 or labels.shape[1] != width
            or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < -1)
            or ne.shape != (len(native), frames)
            or not np.issubdtype(ne.dtype, np.integer)
            or np.any(ne == 0) or np.any(ne < -1)
            or centers.shape != (frames, 3) or not np.isfinite(centers).all()
            or raw.dtype != np.bool_ or raw.shape != (frames, rows, rows)
            or audited.dtype != np.bool_ or audited.shape != (frames, rows)
            or not np.array_equal(raw, raw.transpose(0, 2, 1))
            or np.any(raw & ~(audited[:, :, None] & audited[:, None, :]))):
        raise ValueError("Aligned original-view labels, tracks and explicit raw audit required")
    if (minimum_positive_points_per_view < 1 or minimum_fresh_points < 1
            or minimum_corroborated_points < 1
            or not 0 < minimum_identity_fraction <= 1
            or not np.isfinite(minimum_camera_baseline_m)
            or minimum_camera_baseline_m <= 0):
        raise ValueError("Positive view/core thresholds and metric camera baseline required")
    independent = (np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
                   >= minimum_camera_baseline_m - 1e-12)
    np.fill_diagonal(independent, False)
    expected = np.full((len(residual), frames), -1, np.int32)
    visible_counts = np.zeros((rows, frames), np.int64)
    all_masks = np.concatenate([native, residual], axis=0)
    for row, mask in enumerate(all_masks):
        for frame in range(frames):
            visible_counts[row, frame] = np.count_nonzero(labels[frame, mask] >= 0)
    for j, mask in enumerate(residual):
        for frame in range(frames):
            expected[j, frame] = dominant_final_identity(
                labels[frame, mask], minimum_positive_points_per_view,
                minimum_identity_fraction)

    extended = native.copy()
    extensions = np.zeros_like(native)
    positive_core = np.zeros_like(residual)
    fresh_indices, decisions = [], []
    for j, mask in enumerate(residual):
        row = len(native) + j
        positive_views = expected[j] > 0
        positive_core[j] = _corroborated_points(mask, labels, expected[j], positive_views, independent)
        # The authoritative same-stage original track ID remains valid when
        # arbitration has removed its native overlap. Requiring that overlap
        # again would recreate a duplicate from its carved residual. Actual
        # residual points still need positive original PNG support in two
        # separated views before they may extend that identity.
        shared_native = ((ne > 0) & positive_views[None, :]
                         & (ne == expected[j][None, :]))
        links = [i for i in range(len(native))
                 if _independent_pair(shared_native[i], independent)]
        decision = dict(residual_index=j, final_points=int(mask.sum()),
                        final_mask_sha256=mask_sha256(mask[None]),
                        positive_original_views=np.flatnonzero(positive_views).tolist(),
                        corroborated_final_points=int(positive_core[j].sum()),
                        same_native_indices=links, action="abstain", reason="unknown_identity")
        if len(links) > 1:
            decision["reason"] = "ambiguous_native_identity"
        elif len(links) == 1:
            i = links[0]
            supported = _corroborated_points(mask, labels, ne[i], shared_native[i], independent)
            if supported.any():
                extensions[i] |= supported
                extended[i] |= supported
                decision.update(action="extend_native", reason="same_original_native_identity",
                                native_index=i, extended_measured_points=int(supported.sum()))
            else:
                decision["reason"] = "same_native_without_corroborated_residual_points"
        elif shared_native.any():
            decision["reason"] = "insufficient_same_native_views"
        elif mask.sum() < minimum_fresh_points:
            decision["reason"] = "below_fresh_point_threshold"
        elif not _independent_pair(positive_views, independent):
            decision["reason"] = "insufficient_independent_final_views"
        elif positive_core[j].sum() < minimum_corroborated_points:
            decision["reason"] = "insufficient_corroborated_final_core"
        else:
            # All visible potential competitors need an actual raw inspection.
            # A missing/undersized row cannot be mistaken for a no-whole result.
            eligible_views = positive_views & audited[:, row] & raw[:, row, row]
            competitor_unknown = False
            # An audited common whole in any original view is enough to
            # withhold a fresh identity, even if that view's PNG is ambiguous.
            others = np.arange(rows) != row
            common_whole = bool(raw[:, row, others].any())
            shared_residual_id = False
            for frame in np.flatnonzero(positive_views):
                competitors = np.flatnonzero(visible_counts[:, frame] > 0)
                competitors = competitors[competitors != row]
                if len(competitors) and not np.all(audited[frame, competitors]):
                    competitor_unknown = True
                common_whole |= bool(raw[frame, row, competitors].any())
                other = np.flatnonzero((expected[:, frame] > 0)
                                       & (expected[:, frame] == expected[j, frame]))
                shared_residual_id |= bool(np.any(other != j))
            if common_whole:
                decision["reason"] = "common_original_raw_whole"
            elif shared_residual_id:
                decision["reason"] = "shared_original_residual_identity"
            elif competitor_unknown:
                decision["reason"] = "raw_competitor_audit_unknown"
            elif not _independent_pair(eligible_views, independent):
                decision["reason"] = "insufficient_independent_raw_whole_audit"
            else:
                fresh_indices.append(j)
                decision.update(action="fresh_identity", reason="independent_final_entity_evidence")
        decisions.append(decision)

    fresh = residual[fresh_indices].copy()
    fresh = fresh.reshape(-1, width)
    represented = extensions.any(0) | fresh.any(0)
    unowned = residual.any(0) & ~represented
    if (np.any(extended.sum(0) + fresh.sum(0) > 1)
            or np.any(extensions & ~residual.any(0))
            or not np.array_equal(represented | unowned, residual.any(0))):
        raise AssertionError("Final measured surface conservation or ownership violated")
    audit = dict(policy="final_residual_original_entity_admission", decisions=decisions,
                 final_native_masks_sha256=mask_sha256(native),
                 final_residual_masks_sha256=mask_sha256(residual),
                 fresh_residual_indices=fresh_indices,
                 extended_measured_points=int(extensions.any(0).sum()),
                 unowned_measured_residual_points=int(unowned.sum()),
                 minimum_positive_points_per_view=int(minimum_positive_points_per_view),
                 minimum_identity_fraction=float(minimum_identity_fraction),
                 minimum_camera_baseline_m=float(minimum_camera_baseline_m),
                 minimum_fresh_points=int(minimum_fresh_points),
                 minimum_corroborated_points=int(minimum_corroborated_points),
                 requires_revalidation_after_mask_mutation=True,
                 full_peer_evidence_consumed=False, source_scores_consumed=False,
                 unknown_is_negative=False, GT_used=False, generated_points=0,
                 full_geometry_replay=False, new_graph_nodes_published=False)
    return dict(native_masks=extended, native_extensions=extensions,
                fresh_masks=fresh, unowned_residual=unowned,
                final_residual_expected=expected,
                final_positive_core=positive_core), audit
