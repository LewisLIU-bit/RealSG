"""Protect complete actual native surfaces; peers compete only for residuals.

Whole identity changes remain the downstream adjudicator's responsibility.
No GT, semantic category, uncalibrated peer/native score comparison or native
minimum-size filtering enters this measured ownership step.
"""
import numpy as np
from scipy.spatial import cKDTree


def provisional(native, peer, xyz, peer_core):
    native, peer, core, xyz = map(np.asarray, [native, peer, peer_core, xyz])
    if (native.dtype != bool or peer.dtype != bool or core.dtype != bool
            or native.ndim != 2 or peer.ndim != 2 or peer.shape != core.shape
            or native.shape[1] != peer.shape[1] or xyz.shape != (native.shape[1], 3)
            or not np.isfinite(xyz).all() or np.any(native.sum(0) > 1)
            or np.any(core & ~peer)):
        raise ValueError("Exclusive measured native masks and aligned positive peer cores required")
    union = native.any(0)
    residual = peer & ~union
    owner = np.full(len(xyz), -1, np.int64)
    best = np.full(len(xyz), np.inf)
    tied = np.zeros(len(xyz), bool)
    for row, mask in enumerate(residual):
        if not mask.any():
            continue
        seed = mask & core[row]
        if not seed.any():
            seed = mask
        points = np.flatnonzero(mask)
        distance = cKDTree(xyz[seed]).query(xyz[points], workers=2)[0]
        better = distance < best[points] - 1e-12
        equal = np.isclose(distance, best[points], atol=1e-12, rtol=0)
        owner[points[better]] = row; best[points[better]] = distance[better]
        tied[points[better]] = False
        tied[points[equal & ~better]] = True
    owner[tied] = -1
    masks = np.concatenate([native.copy(), np.asarray([owner == i for i in range(len(peer))], bool).reshape(-1, len(xyz))])
    if np.any(masks.sum(0) > 1) or not np.array_equal(masks[:len(native)], native):
        raise AssertionError("Peer residual assignment changed a native observation")
    state = dict(protected=native.copy(), released=np.zeros_like(native),
                 pre_publication_owner=np.where(union, np.argmax(native, axis=0),
                    np.where(owner >= 0, owner + len(native), -1)), kept=list(range(len(masks))))
    audit = dict(policy="complete_native_measurements_then_positive_residuals",
        kept=list(range(len(masks))), native_source_rows=len(native), peer_source_rows=len(peer),
        protected_native_points=int(union.sum()), released_native_points=0,
        tied_unowned_points=int(tied.sum()), native_measurements_unchanged=True,
        minimum_native_size_filter=False, cross_source_quality_used_for_ownership=False,
        GT_used=False, generated_points=0, full_geometry_replay=False,
        exclusive_point_ownership=True)
    return masks, audit, state
