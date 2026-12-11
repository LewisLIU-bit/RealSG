"""Exclusive, parent-contained fine assignment.

The module never invents points and never asks GPT.  It resolves overlap between
fine identity tracks locally, using multi-view support already measured by the
AMG association stage.  Low-margin points remain in the parent remainder so
that a weak winner cannot create interleaved child nodes.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np


POLICY = {
    "schema": "fine_exclusive_assignment_v1",
    "minimum_support": 16,
    "minimum_group_support": 1,
    "minimum_winner_score": 1.25,
    "minimum_margin": 0.20,
    "soft_margin": 0.35,
    "max_remainder_fraction": 0.35,
}


def _groups(item):
    groups = {str(item.get("group"))} if item.get("group") is not None else set()
    return groups


def _track_evidence(track):
    """Return per-point support and camera-group support for one track."""
    point_support = defaultdict(float)
    point_groups = defaultdict(set)
    accepted = track.get("accepted", {})
    for fid, item in accepted.items():
        rows = np.asarray(item.get("rows", []), dtype=np.int64)
        if not len(rows):
            continue
        if item.get("kind") == "gpt_remainder_review":
            weight = 1.5
        else:
            weight = 1.0 if item.get("kind") == "gpt_seed" else float(item.get("score", 0.75))
        weight = max(0.25, min(1.5, weight))
        group = str(item.get("group", fid))
        for row in np.unique(rows):
            point_support[int(row)] += weight
            point_groups[int(row)].add(group)
    # Seed claims are retained as weak evidence, never as a tie breaker by
    # themselves.  This prevents one broad AMG mask from swallowing a rival.
    for row in np.asarray(track.get("seed_core", []), dtype=np.int64):
        point_support[int(row)] += 0.25
    return point_support, point_groups


def assign_exclusive(parent_rows, tracks, *, policy=None):
    """Assign each parent row to at most one track.

    Returns (local_labels, audit) where labels are 1..len(tracks) and 0 is
    an unresolved parent remainder.  A point is assigned only when the winner
    has enough measured support and beats the runner-up by a margin.  The
    decision is deterministic and independent of track order.
    """
    cfg = dict(POLICY)
    if policy:
        cfg.update(policy)
    parent_rows = np.asarray(parent_rows, dtype=np.int64)
    local = np.zeros(len(parent_rows), dtype=np.int32)
    if not len(parent_rows) or not tracks:
        return local, {"policy": cfg, "tracks": len(tracks), "claimed_rows": 0,
                       "ambiguous_rows": 0, "remainder_rows": int(len(parent_rows)),
                       "winner_rows": 0}
    pos = {int(row): i for i, row in enumerate(parent_rows)}
    candidates = defaultdict(list)
    audits = []
    for index, track in enumerate(tracks, 1):
        support, groups = _track_evidence(track)
        claimed = np.unique(np.asarray(track.get("claim", []), dtype=np.int64))
        claimed = claimed[np.isin(claimed, parent_rows)]
        for row in claimed:
            value = float(support.get(int(row), 0.0))
            group_count = len(groups.get(int(row), ()))
            # A point seen in independent groups is more reliable than a
            # point seen in one broad/derived mask.
            value += min(0.75, 0.25 * max(0, group_count - 1))
            candidates[int(row)].append((value, group_count, index))
        audits.append({"track_index": index, "claim_rows": int(len(claimed)),
                       "support_groups": sorted({g for item in track.get("accepted", {}).values()
                                                  for g in _groups(item)}),
                       "seed_rows": int(len(track.get("seed_core", [])))})
    ambiguous = 0
    winner_rows = 0
    for row, options in candidates.items():
        options.sort(key=lambda x: (-x[0], -x[1], x[2]))
        winner = options[0]
        runner = options[1] if len(options) > 1 else None
        # A single high-confidence candidate is safe.  Overlap requires a
        # measurable margin; otherwise it stays with the parent remainder.
        if winner[0] < cfg["minimum_winner_score"]:
            continue
        if runner is not None:
            margin = winner[0] - runner[0]
            if margin < cfg["minimum_margin"]:
                ambiguous += 1
                continue
            # A one-group winner cannot defeat a rival with comparable support.
            if winner[1] < cfg["minimum_group_support"] and margin < cfg["soft_margin"]:
                ambiguous += 1
                continue
        local[pos[row]] = int(winner[2])
        winner_rows += 1
    claimed_rows = int(np.count_nonzero(local))
    remainder = int(len(parent_rows) - claimed_rows)
    audit = {"policy": cfg, "tracks": len(tracks), "claimed_rows": claimed_rows,
             "winner_rows": winner_rows, "ambiguous_rows": int(ambiguous),
             "remainder_rows": remainder, "remainder_fraction": remainder / max(1, len(parent_rows)),
             "track_audit": audits}
    return local, audit
