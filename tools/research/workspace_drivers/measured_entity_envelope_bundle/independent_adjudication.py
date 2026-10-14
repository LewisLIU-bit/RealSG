"""GT-free adjudication using repeated original frozen entity measurements.

Positive entity correspondences are linked through the *same measured points*,
not through 2D ID equality or crop identity. Unknown/occluded observations do
not vote against existence. This is an untrained research policy, not a claim
that either frozen frontend supplies ground-truth whole-object identity.
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _update_array_bytes(digest, value, chunk_bytes):
    if not isinstance(chunk_bytes, int) or chunk_bytes < 1 or value.dtype.hasobject:
        raise ValueError("Positive byte chunks and non-object numeric array required")
    if value.nbytes == 0:
        return
    if value.flags.c_contiguous:
        chunks = [value]
    else:
        chunks = np.nditer(value, flags=["external_loop", "buffered", "zerosize_ok"],
                           op_flags=["readonly"], order="C",
                           buffersize=max(1, chunk_bytes // max(1, value.dtype.itemsize)))
    for chunk in chunks:
        block = np.ascontiguousarray(chunk)
        view = memoryview(block).cast("B")
        for offset in range(0, len(view), chunk_bytes):
            digest.update(view[offset:offset + chunk_bytes])


def array_sha256(value, *, chunk_bytes=8 * 1024 * 1024):
    value = np.asarray(value)
    prefix = json.dumps([value.dtype.str, list(value.shape)], separators=(",", ":")).encode()
    digest = hashlib.sha256(prefix)
    _update_array_bytes(digest, value, chunk_bytes)
    return digest.hexdigest()


def mask_sha256(value):
    value = np.asarray(value)
    if value.ndim != 2 or value.dtype != np.bool_:
        raise ValueError("Two-dimensional bool masks required")
    digest = hashlib.sha256()
    _update_array_bytes(digest, value, 8 * 1024 * 1024)
    return digest.hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def bind_source_evidence(labels, pixels, centers, *, source, measured_domain_sha256,
                         model_signature, frames):
    """Bind already verified upstream caches; this does not authenticate a model.

    Callers must first validate actual image-forward/cache receipts and all
    original files. The digest prevents silent changes between adjudication and
    publication; it cannot prove that fabricated inputs were never fabricated.
    """
    record = dict(schema="eviscene.original_entity_point_evidence.v1", source=source,
                  measured_domain_sha256=measured_domain_sha256,
                  labels_sha256=array_sha256(labels), pixel_ids_sha256=array_sha256(pixels),
                  camera_centers_sha256=array_sha256(np.asarray(centers, np.float64)),
                  model_signature=model_signature, frames=frames,
                  original_views=True, full_model_image_forward=True, frozen_source=True,
                  GT_used=False, new_API_calls=0, training=False)
    record["signature"] = sha_json(record)
    validate_source_binding(record, labels, pixels, centers, source=source)
    return record


def validate_source_binding(binding, labels, pixels, centers, *, source):
    labels, pixels, centers = np.asarray(labels), np.asarray(pixels), np.asarray(centers, np.float64)
    fields = {"schema", "source", "measured_domain_sha256", "labels_sha256", "pixel_ids_sha256",
              "camera_centers_sha256", "model_signature", "frames", "original_views",
              "full_model_image_forward", "frozen_source", "GT_used", "new_API_calls",
              "training", "signature"}
    if (not isinstance(binding, dict) or set(binding) != fields
            or binding["schema"] != "eviscene.original_entity_point_evidence.v1"
            or binding["source"] != source or source not in {"sam", "independent"}
            or binding["signature"] != sha_json({k: v for k, v in binding.items() if k != "signature"})
            or any(not _hash(binding[k]) for k in ["measured_domain_sha256", "model_signature"])
            or any(binding[k] is not True for k in ["original_views", "full_model_image_forward", "frozen_source"])
            or binding["GT_used"] is not False or binding["training"] is not False
            or binding["new_API_calls"] != 0
            or labels.ndim != 2 or not labels.shape[0] or not labels.shape[1]
            or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < -1) or pixels.shape != labels.shape
            or not np.issubdtype(pixels.dtype, np.integer) or np.any(pixels < -1)
            or not np.array_equal(labels < 0, pixels < 0)
            or centers.shape != (len(labels), 3) or not np.isfinite(centers).all()
            or binding["labels_sha256"] != array_sha256(labels)
            or binding["pixel_ids_sha256"] != array_sha256(pixels)
            or binding["camera_centers_sha256"] != array_sha256(centers)):
        raise ValueError("Signed exact-domain original entity evidence required")
    frames = binding["frames"]
    if (not isinstance(frames, list) or len(frames) != len(labels)
            or any(set(f) != {"frame_id", "rgb_sha256", "pose_sha256", "depth_sha256", "source_cache_sha256"}
                   or not isinstance(f["frame_id"], str) or not f["frame_id"]
                   or any(not _hash(f[k]) for k in f if k != "frame_id") for f in frames)
            or len({f["frame_id"] for f in frames}) != len(frames)):
        raise ValueError("Unique original frame identities and source file hashes required")
    # A projected original pixel must never acquire conflicting model labels.
    for row in range(len(labels)):
        known = np.flatnonzero(pixels[row] >= 0)
        if not len(known):
            continue
        order = np.argsort(pixels[row, known], kind="stable")
        p, l = pixels[row, known[order]], labels[row, known[order]]
        if np.any((p[1:] == p[:-1]) & (l[1:] != l[:-1])):
            raise ValueError("One original pixel carries inconsistent entity IDs")
    return binding


def _unique_pixels(mask, pixels):
    return len(np.unique(pixels[mask & (pixels >= 0)]))


def _entity_pixels(labels, pixels):
    selected = labels > 0
    if not selected.any():
        return {}
    pairs = np.unique(np.stack([labels[selected], pixels[selected]], axis=1), axis=0)
    local, counts = np.unique(pairs[:, 0], return_counts=True)
    return {int(k): int(v) for k, v in zip(local, counts)}


def _paired_pixels(left_labels, right_labels, pixels):
    # Count each original pixel once for EACH proposed correspondence; one
    # pixel projecting across competing identities creates ambiguity instead
    # of an order-dependent representative point.
    triples = np.unique(np.stack([left_labels, right_labels, pixels], axis=1), axis=0)
    pairs, counts = np.unique(triples[:, :2], axis=0, return_counts=True)
    return {tuple(int(x) for x in pair): int(count) for pair, count in zip(pairs, counts)}


def _pair(views, independent):
    ids = np.flatnonzero(views)
    return bool(len(ids) > 1 and independent[np.ix_(ids, ids)].any())


def _independent(centers, baseline):
    pair = np.linalg.norm(centers[:, None] - centers[None, :], axis=2) >= baseline - 1e-12
    np.fill_diagonal(pair, False)
    return pair


def _corroborated(labels, expected, independent):
    result = np.zeros(labels.shape[1], bool)
    frames = np.flatnonzero(expected > 0)
    for offset, left in enumerate(frames):
        positive = labels[left] == expected[left]
        for right in frames[offset + 1:]:
            if independent[left, right]:
                result |= positive & (labels[right] == expected[right])
    return result


def build_independent_proposals(frame_labels, pixel_ids, camera_centers, *, source_binding,
                                minimum_unique_pixels=16, minimum_camera_baseline_m=.15,
                                correspondence_fraction=.7, minimum_core_points=32):
    """Lift mutually corresponding entities through repeated actual surfaces.

    Frame-local IDs are opaque. For every separated frame pair, reciprocal
    containment is measured only where both originals have measured visibility,
    with original pixels counted once. Correspondence must be unique in BOTH
    directions; a part/whole branch is ambiguous rather than merged transitively.
    A connected identity component containing two entities from one original
    frame is rejected in its entirety. Each proposal point has positive support
    from two spatially separated ORIGINAL images in the accepted component.
    """
    labels, pixels, centers = np.asarray(frame_labels), np.asarray(pixel_ids), np.asarray(camera_centers, np.float64)
    validate_source_binding(source_binding, labels, pixels, centers, source="independent")
    if (minimum_unique_pixels < 1 or minimum_core_points < 1
            or not 0 < correspondence_fraction <= 1
            or not np.isfinite(minimum_camera_baseline_m) or minimum_camera_baseline_m <= 0):
        raise ValueError("Positive pixel/core/camera thresholds required")
    independent = _independent(centers, minimum_camera_baseline_m)
    observations = [(f, int(local)) for f in range(len(labels))
                    for local in np.unique(labels[f, labels[f] > 0])
                    if _unique_pixels(labels[f] == local, pixels[f]) >= minimum_unique_pixels]
    obs_index = {item: i for i, item in enumerate(observations)}
    neighbors = [set() for _ in observations]
    accepted_pairs = []
    branching_observations, branch_witnesses = set(), []
    for left in range(len(labels)):
        for right in range(left + 1, len(labels)):
            if not independent[left, right]:
                continue
            joint = (labels[left] >= 0) & (labels[right] >= 0)
            positive = joint & (labels[left] > 0) & (labels[right] > 0)
            if not positive.any():
                continue
            left_overlap = _paired_pixels(labels[left, positive], labels[right, positive], pixels[left, positive])
            right_overlap = _paired_pixels(labels[left, positive], labels[right, positive], pixels[right, positive])
            left_totals = _entity_pixels(labels[left, joint], pixels[left, joint])
            right_totals = _entity_pixels(labels[right, joint], pixels[right, joint])
            # Quarantine a measured whole that straddles multiple positive
            # original entities without a dominant reciprocal correspondence.
            # Its uncertainty must not erase stable evidence in other views.
            # Unknown pixels have no vote, and no frame-local ID wins a tie.
            for frame, side, totals, reverse in [
                    (left, left_overlap, left_totals, False),
                    (right, right_overlap, right_totals, True)]:
                for local, total in totals.items():
                    hits = [(a if reverse else b, count) for (a, b), count in side.items()
                            if (b if reverse else a) == local and count >= minimum_unique_pixels]
                    if len(hits) > 1 and max(count for _, count in hits) < correspondence_fraction * total:
                        branch_witnesses.append(((frame, int(local)),
                            [(left if reverse else right, int(other)) for other, _ in hits]))
            eligible = []
            for a, b in left_overlap:
                if (left, int(a)) not in obs_index or (right, int(b)) not in obs_index:
                    continue
                la, rb = left_overlap[(a, b)], right_overlap[(a, b)]
                total_a, total_b = left_totals[a], right_totals[b]
                if (min(la, rb) >= minimum_unique_pixels
                        and la >= correspondence_fraction * total_a
                        and rb >= correspondence_fraction * total_b):
                    eligible.append((int(a), int(b)))
            # No maximum-ID/index tie break: ambiguous multiple matches abstain.
            for a, b in eligible:
                if sum(x == a for x, _ in eligible) != 1 or sum(y == b for _, y in eligible) != 1:
                    continue
                i, j = obs_index[(left, a)], obs_index[(right, b)]
                neighbors[i].add(j)
                neighbors[j].add(i)
                accepted_pairs.append([left, a, right, b])
    # A single frame subdividing an otherwise repeated whole does not prove
    # undersegmentation. BOTH observed branches need their own repeated
    # reciprocal original correspondence without the proposed merged observer.
    for observer, witnesses in branch_witnesses:
        supported = []
        for witness in witnesses:
            if witness not in obs_index:
                continue
            i = obs_index[witness]
            if any(observations[j] != observer for j in neighbors[i]):
                supported.append(witness)
        if len(supported) > 1:
            branching_observations.add(observer)
    blocked = {obs_index[obs] for obs in branching_observations if obs in obs_index}
    for i in range(len(neighbors)):
        neighbors[i] = set() if i in blocked else neighbors[i] - blocked
    accepted_pairs = [pair for pair in accepted_pairs
                      if (pair[0], pair[1]) not in branching_observations
                      and (pair[2], pair[3]) not in branching_observations]
    visited, proposals, envelopes, expected_rows, rejected = set(), [], [], [], []
    for seed in range(len(observations)):
        if seed in visited:
            continue
        component, pending = set(), [seed]
        while pending:
            i = pending.pop()
            if i in component:
                continue
            component.add(i)
            pending.extend(neighbors[i] - component)
        visited |= component
        members = [observations[i] for i in component]
        if len({f for f, _ in members}) != len(members):
            rejected.append(dict(reason="cross_view_branch_identity_ambiguity", original_observations=sorted(members)))
            continue
        expected = np.full(len(labels), -1, np.int64)
        for f, local in members:
            expected[f] = local
        if not _pair(expected > 0, independent):
            continue
        core = _corroborated(labels, expected, independent)
        # Any assigned different entity in the same observed component is a
        # positive identity conflict; absent/occluded/model-unassigned is unknown.
        conflict = np.zeros(labels.shape[1], bool)
        measured_envelope = np.zeros(labels.shape[1], bool)
        for f in np.flatnonzero(expected > 0):
            conflict |= (labels[f] > 0) & (labels[f] != expected[f])
            measured_envelope |= labels[f] == expected[f]
        core &= ~conflict
        measured_envelope &= ~conflict
        if core.sum() < minimum_core_points:
            rejected.append(dict(reason="insufficient_repeated_measured_core", original_observations=sorted(members)))
            continue
        proposals.append(core)
        envelopes.append(measured_envelope)
        expected_rows.append(expected)
    cores = np.asarray(proposals, bool).reshape(-1, labels.shape[1])
    masks = np.asarray(envelopes, bool).reshape(-1, labels.shape[1])
    expected = np.asarray(expected_rows, np.int64).reshape(-1, len(labels))
    # Distinct disconnected components may still overlap in unknown views.
    # Such points stay unowned; no source/index/score wins the tie.
    ambiguous_points = masks.sum(0) > 1
    masks[:, ambiguous_points] = False
    cores[:, ambiguous_points] = False
    keep = cores.sum(1) >= minimum_core_points
    masks, cores, expected = masks[keep], cores[keep], expected[keep]
    separated = np.zeros((len(masks), len(masks)), bool)
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            both = (expected[i] > 0) & (expected[j] > 0) & (expected[i] != expected[j])
            separated[i, j] = separated[j, i] = _pair(both, independent)
    audit = dict(policy="repeated_measured_frozen_entity_correspondence_v1",
                 branch_policy="quarantine_positive_multi_entity_observers_keep_stable_other_views",
                 quarantined_original_observations=sorted(map(list, branching_observations)),
                 source_signature=source_binding["signature"], source_model_signature=source_binding["model_signature"],
                 measured_domain_sha256=source_binding["measured_domain_sha256"],
                 proposal_masks_sha256=mask_sha256(masks), expected_sha256=array_sha256(expected),
                 positive_core_masks_sha256=mask_sha256(cores),
                 envelope_policy="stable_repeated_identity_then_original_positive_measured_surface_union",
                 core_measured_points=int(cores.sum()),
                 additional_original_surface_points=int((masks & ~cores).sum()),
                 single_view_surface_is_new_identity_evidence=False,
                 accepted_original_pairs=accepted_pairs, rejected_components=rejected,
                 ambiguous_measured_points=int(ambiguous_points.sum()),
                 minimum_unique_pixels=int(minimum_unique_pixels), minimum_core_points=int(minimum_core_points),
                 correspondence_fraction=float(correspondence_fraction),
                 minimum_camera_baseline_m=float(minimum_camera_baseline_m),
                 exclusive_2D_IDs_alone_consumed_as_separation=False,
                 missing_source_is_negative=False, generated_points=0, GT_used=False)
    return dict(proposal_masks=masks, positive_cores=cores, expected=expected,
                separated_entities=separated), audit


def adjudicate_final_entities(native_masks, final_residuals, sam_labels, native_expected,
                             camera_centers, raw_whole_relation, raw_audited, *,
                             sam_pixel_ids, sam_binding, independent_labels=None,
                             independent_pixel_ids=None, independent_binding=None,
                             minimum_split_coverage=.8, minimum_fresh_points=100,
                             measured_domain_mask=None):
    """Admit exact final identities, conservatively resolve positive source conflict.

    The original helper supplies native extensions and conservative SAM-only
    admission. Independent entities may challenge a SAM whole ONLY when stable
    measured cores, reciprocal cross-view correspondence, simultaneous positive
    separation and repeated SAM-undersegmentation conflict all exist. Split
    children receive no inherited native names/parts. Uncertain actual surfaces
    remain unowned; their geometry is conserved. No further smoothing is allowed
    without repeating this adjudication on the changed masks.
    """
    from final_residual_identity import admit_final_residuals

    native, residual = np.asarray(native_masks), np.asarray(final_residuals)
    labels, pixels = np.asarray(sam_labels), np.asarray(sam_pixel_ids)
    centers, ne = np.asarray(camera_centers, np.float64), np.asarray(native_expected)
    validate_source_binding(sam_binding, labels, pixels, centers, source="sam")
    cached_independent_proposals, cached_independent_audit = None, None
    if independent_labels is not None:
        il, ip = np.asarray(independent_labels), np.asarray(independent_pixel_ids)
        validate_source_binding(independent_binding, il, ip, centers, source="independent")
        if (il.shape != labels.shape
                or independent_binding["measured_domain_sha256"] != sam_binding["measured_domain_sha256"]
                or [{k: v for k, v in f.items() if k != "source_cache_sha256"} for f in independent_binding["frames"]]
                != [{k: v for k, v in f.items() if k != "source_cache_sha256"} for f in sam_binding["frames"]]):
            raise ValueError("Independent and SAM originals or measured domains differ")
        cached_independent_proposals, cached_independent_audit = build_independent_proposals(
            il, ip, centers, source_binding=independent_binding)
    elif independent_pixel_ids is not None or independent_binding is not None:
        raise ValueError("Partial independent-source packet is not valid evidence")
    if not 0 < minimum_split_coverage <= 1 or minimum_fresh_points < 1:
        raise ValueError("Positive entity coverage and measured-size thresholds required")
    result, original_audit = admit_final_residuals(native, residual, labels, ne, centers,
                                                  raw_whole_relation, raw_audited,
                                                  minimum_fresh_points=minimum_fresh_points)
    # The earlier pure helper counts measured vertices. Final publication adds
    # an original-pixel check, so repeated mesh samples cannot manufacture two
    # independent positive images. Existing signed native geometry is retained.
    original_pair = _independent(centers, .15)
    current_native = native.copy()
    fresh, fresh_expected, accepted_original = [], [], []
    for decision in original_audit["decisions"]:
        j = decision["residual_index"]
        action = decision["action"]
        if action not in {"extend_native", "fresh_identity"}:
            continue
        expected = (ne[decision["native_index"]] if action == "extend_native"
                    else result["final_residual_expected"][j])
        supported_views = np.asarray([expected[f] > 0 and _unique_pixels(
            residual[j] & (labels[f] == expected[f]), pixels[f]) >= 16
                                     for f in range(len(labels))], bool)
        if not _pair(supported_views, original_pair):
            decision.update(action="abstain", reason="insufficient_independent_original_pixel_support")
            continue
        qualified_expected = np.where(supported_views, expected, -1)
        supported = _corroborated(labels, qualified_expected, original_pair) & residual[j]
        # Qualified views must corroborate the SAME measurements with actual
        # distinct pixels. A dense repeated-pixel view cannot bridge two
        # otherwise disjoint eligible views into a spurious positive core.
        core_pair = False
        views = np.flatnonzero(supported_views)
        for offset, left in enumerate(views):
            for right in views[offset + 1:]:
                if not original_pair[left, right]:
                    continue
                common = (residual[j] & (labels[left] == expected[left])
                          & (labels[right] == expected[right]))
                if (_unique_pixels(common, pixels[left]) >= 16
                        and _unique_pixels(common, pixels[right]) >= 16):
                    core_pair = True
                    break
            if core_pair:
                break
        decision["corroborated_final_points"] = int(supported.sum())
        if supported.sum() < 16 or not core_pair:
            decision.update(action="abstain", reason="insufficient_pixel_qualified_repeated_measured_core")
            continue
        if action == "extend_native":
            if independent_labels is None:
                decision.update(action="abstain", reason="extension_requires_positive_second_source_identity")
                continue
            # A second model must positively link the residual and the actual
            # native surface in the same separated original pair. Unknown or
            # missing independent labels abstain; they never erase natives.
            target = native[decision["native_index"]]
            same_stable_identity = False
            for expected_independent in cached_independent_proposals["expected"]:
                compatible = np.zeros(len(labels), bool)
                for f in np.flatnonzero(supported_views):
                    local = expected_independent[f]
                    if local > 0:
                        compatible[f] = (_unique_pixels(supported & (il[f] == local), ip[f]) >= 16
                            and _unique_pixels(target & (il[f] == local), ip[f]) >= 16)
                if _pair(compatible, original_pair):
                    same_stable_identity = True
                    break
            if not same_stable_identity:
                decision.update(action="abstain", reason="no_repeated_dual_source_same_identity_extension")
                continue
            current_native[decision["native_index"]] |= supported
            decision["extended_measured_points"] = int(supported.sum())
        else:
            fresh.append(residual[j].copy())
            fresh_expected.append(qualified_expected.copy())
            accepted_original.append(j)
    original_audit["fresh_residual_indices"] = accepted_original
    original_audit["unique_original_pixel_gate"] = True
    original_audit["extended_measured_points"] = int((current_native & ~native).any(0).sum())
    fresh_sources = ["sam"] * len(fresh)
    split_rows, independent_audit, source_decisions = set(), None, []
    legacy_domain = native.any(0) | residual.any(0)
    domain = legacy_domain if measured_domain_mask is None else np.asarray(measured_domain_mask)
    if (domain.dtype != np.bool_ or domain.shape != legacy_domain.shape
            or np.any(legacy_domain & ~domain)):
        raise ValueError("Declared measured domain must include every native/residual observed point")
    if independent_labels is not None:
        il, ip = np.asarray(independent_labels), np.asarray(independent_pixel_ids)
        validate_source_binding(independent_binding, il, ip, centers, source="independent")
        if (il.shape != labels.shape
                or independent_binding["measured_domain_sha256"] != sam_binding["measured_domain_sha256"]
                or [{k: v for k, v in f.items() if k != "source_cache_sha256"} for f in independent_binding["frames"]]
                != [{k: v for k, v in f.items() if k != "source_cache_sha256"} for f in sam_binding["frames"]]):
            raise ValueError("Independent and SAM originals or measured domains differ")
        proposals, independent_audit = cached_independent_proposals, cached_independent_audit
        cores, surfaces, ie = proposals["positive_cores"], proposals["proposal_masks"], proposals["expected"]
        pair = _independent(centers, .15)
        for i, mask in enumerate(current_native):
            candidates = [j for j, surface in enumerate(surfaces)
                          if np.count_nonzero(surface & mask) >= minimum_fresh_points
                          and np.count_nonzero(cores[j] & mask) >= 32
                          and np.count_nonzero(surface & mask) >= minimum_split_coverage * surface.sum()]
            if len(candidates) < 2 or not np.all(proposals["separated_entities"][np.ix_(candidates, candidates)] | np.eye(len(candidates), dtype=bool)):
                continue
            union = surfaces[candidates].any(0) & mask
            positive_domain = mask & (il > 0).any(0)
            if not positive_domain.any() or union.sum() < minimum_split_coverage * positive_domain.sum():
                source_decisions.append(dict(native_index=i, action="abstain", reason="incomplete_stable_independent_partition"))
                continue
            conflict_views = np.ones(len(labels), bool)
            for j in candidates:
                fragment = cores[j] & mask
                for f in range(len(labels)):
                    known = fragment & (labels[f] >= 0)
                    count = _unique_pixels(known & (labels[f] == ne[i, f]), pixels[f]) if ne[i, f] > 0 else 0
                    conflict_views[f] &= (ie[j, f] > 0 and count >= 16
                                          and count >= minimum_split_coverage * _unique_pixels(known, pixels[f]))
            if not _pair(conflict_views, pair):
                source_decisions.append(dict(native_index=i, action="abstain", reason="SAM_whole_conflict_not_repeated_in_originals"))
                continue
            split_rows.add(i)
            children = [surfaces[j] & mask for j in candidates]
            current_native[i] = False
            for j, child in zip(candidates, children):
                fresh.append(child)
                fresh_expected.append(ie[j].copy())
                fresh_sources.append("independent")
            source_decisions.append(dict(native_index=i, action="replace_undersegmented_identity",
                                         independent_proposal_indices=candidates,
                                         original_conflict_views=np.flatnonzero(conflict_views).tolist(),
                                         inherited_name_or_parts=False))
        # A repeated independent entity may supply a genuinely new residual
        # identity even when the SAM residual was abstained. Its complete
        # measured core must have no overlap with an already published identity,
        # and be positively distinct from every co-visible published competitor.
        represented = current_native.any(0)
        if fresh:
            represented |= np.asarray(fresh).any(0)
        available = domain & ~represented
        existing = np.concatenate([current_native, np.asarray(fresh, bool).reshape(-1, len(domain))])
        for j, surface in enumerate(surfaces):
            candidate = surface & available
            if (candidate.sum() < minimum_fresh_points or candidate.sum() < minimum_split_coverage * surface.sum()
                    or np.count_nonzero(cores[j] & candidate) < 32):
                continue
            conflict = False
            for competitor_row, competitor in enumerate(existing):
                if not competitor.any():
                    continue
                same_entity = np.zeros(len(il), bool)
                same_original_whole = np.zeros(len(il), bool)
                for f in range(len(il)):
                    expected_local = ie[j, f]
                    if expected_local > 0:
                        same_entity[f] = (_unique_pixels(candidate & (il[f] == expected_local), ip[f]) >= 16
                            and _unique_pixels(competitor & (il[f] == expected_local), ip[f]) >= 16)
                    # Positive original SAM whole corroboration prevents a
                    # connected part from being published as a fresh object.
                    # A far or unassigned competitor is neutral.
                    if competitor_row < len(current_native) and ne[competitor_row, f] > 0:
                        original_id = ne[competitor_row, f]
                        hits = _unique_pixels(candidate & (labels[f] == original_id), pixels[f])
                        known = _unique_pixels(candidate & (labels[f] >= 0), pixels[f])
                        same_original_whole[f] = (hits >= 16 and hits >= minimum_split_coverage * known
                            and _unique_pixels(competitor & (labels[f] == original_id), pixels[f]) >= 16)
                    if competitor_row < len(current_native):
                        for residual_row, original_residual in enumerate(residual):
                            overlap = candidate & original_residual
                            if (overlap.sum() >= minimum_split_coverage * candidate.sum()
                                    and raw_audited[f, competitor_row]
                                    and raw_audited[f, len(native) + residual_row]
                                    and raw_whole_relation[f, competitor_row, len(native) + residual_row]
                                    and _unique_pixels(overlap & (labels[f] >= 0), pixels[f]) >= 16):
                                same_original_whole[f] = True
                if _pair(same_entity, pair) or _pair(same_original_whole, pair):
                    conflict = True
                    break
            if conflict:
                source_decisions.append(dict(independent_proposal_index=j, action="abstain", reason="repeated_positive_duplicate_or_original_whole"))
                continue
            fresh.append(candidate)
            fresh_expected.append(ie[j].copy())
            fresh_sources.append("independent")
            represented |= candidate
            available &= ~candidate
            existing = np.concatenate([existing, candidate[None]])
            source_decisions.append(dict(independent_proposal_index=j, action="fresh_independent_identity",
                                         inherited_name_or_parts=False))
    elif independent_pixel_ids is not None or independent_binding is not None:
        raise ValueError("Partial independent-source packet is not valid evidence")
    keep_native = [i for i, row in enumerate(current_native) if row.any()]
    fresh_array = np.asarray(fresh, bool).reshape(-1, len(domain))
    publication = np.concatenate([current_native[keep_native], fresh_array])
    source_native = np.asarray(keep_native + [-1] * len(fresh), np.int64)
    expected = np.asarray([ne[i] for i in keep_native] + fresh_expected, np.int64).reshape(-1, len(labels))
    sources = ["sam"] * len(keep_native) + fresh_sources
    transfer = np.zeros((len(publication), len(native)), bool)
    for output, i in enumerate(keep_native):
        transfer[output, i] = True
    if np.any(publication.sum(0) > 1) or np.any(publication & ~domain):
        raise AssertionError("Adjudicated publication violated measured ownership")
    unowned = domain & ~publication.any(0)
    audit = dict(policy="positive_repeated_dual_source_final_identity_v1",
                 original_admission=original_audit, independent_proposals=independent_audit,
                 independent_decisions=source_decisions, retired_native_indices=sorted(split_rows),
                 publication_masks_sha256=mask_sha256(publication),
                 final_native_masks_sha256=mask_sha256(native),
                 final_residual_masks_sha256=mask_sha256(residual),
                 output_expected_sha256=array_sha256(expected), output_sources=sources,
                 source_signatures={"sam": sam_binding["signature"]},
                 measured_domain_mask_sha256=mask_sha256(domain[None]),
                 measured_domain_scope="legacy_mask_union" if measured_domain_mask is None else "explicit_observed_domain",
                 unowned_measured_points=int(unowned.sum()), preserved_measured_domain=True,
                 unknown_is_negative=False, source_scores_consumed=False, generated_points=0,
                 GT_used=False, requires_revalidation_after_mask_mutation=True)
    if independent_binding is not None:
        audit["source_signatures"]["independent"] = independent_binding["signature"]
    return dict(native_masks=current_native, fresh_masks=fresh_array,
                unowned_residual=unowned & residual.any(0), unowned_measurements=unowned,
                publication_masks=publication, publication_native_indices=source_native,
                output_expected=expected, output_sources=sources,
                native_semantic_part_transfer=transfer,
                native_extensions=current_native & ~native), audit
