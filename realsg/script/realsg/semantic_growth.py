"""Deterministic second-pass semantic region-growth planning.

This module plans whole-region unions only. It never edits point ownership;
the pipeline integration must apply the returned groups as a lossless relabel.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SemanticGrowthResult:
    """A grouping of original region IDs; no source rows are removed."""

    groups: tuple[tuple[int, ...], ...]
    input_point_counts: Mapping[int, int]
    output_point_counts: tuple[int, ...]
    eligible_region_ids: tuple[int, ...]
    excluded_region_ids: tuple[int, ...]
    accepted_merges: tuple[Mapping[str, object], ...]
    threshold: float
    point_weight_exponent: float
    distance_weight_exponent: float


def build_semantic_merge_plan(
    *,
    region_ids: Sequence[int],
    point_counts: Mapping[int, int],
    category_names: Mapping[int, str | None],
    text_embeddings: Mapping[int, Sequence[float] | np.ndarray | None],
    feature_sources: Mapping[int, str],
    adjacency: Iterable[tuple[int, int, float]],
    threshold: float,
    max_distance: float,
    point_weight_exponent: float = 0.5,
    distance_weight_exponent: float = 2.0,
    distance_floor_m: float = 0.01,
    minimum_source_points: int = 200,
) -> SemanticGrowthResult:
    """Plan distance- and point-count-weighted semantic unions.

    `region_ids` must already be the surviving >= minimum_source_points nodes
    from the first-pass min200 owner. Smaller first-pass regions have already
    become owner=0 residual and must not be passed here. `adjacency` contains
    only 3D-neighbor pairs, as `(region_a, region_b, centroid_distance)`.
    Unknown names and description-derived text vectors do not participate: a
    usable vector must come from an explicit category name.
    The returned groups partition the input IDs, so applying them by relabeling
    preserves every source point and can only keep or increase node support.
    """
    raw_ids = tuple(int(value) for value in region_ids)
    if len(set(raw_ids)) != len(raw_ids):
        raise ValueError("region_ids must be unique")
    ids = tuple(sorted(raw_ids))
    if not ids or any(value <= 0 for value in ids):
        raise ValueError("region_ids must contain positive unique IDs")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    if not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be finite and positive")
    if not math.isfinite(point_weight_exponent) or point_weight_exponent < 0:
        raise ValueError("point_weight_exponent must be finite and nonnegative")
    if not math.isfinite(distance_weight_exponent) or distance_weight_exponent < 0:
        raise ValueError("distance_weight_exponent must be finite and nonnegative")
    if minimum_source_points <= 0:
        raise ValueError("minimum_source_points must be positive")
    if not math.isfinite(distance_floor_m) or distance_floor_m <= 0:
        raise ValueError("distance_floor_m must be finite and positive")

    counts: dict[int, int] = {}
    vectors: dict[int, np.ndarray] = {}
    for region_id in ids:
        count = int(point_counts.get(region_id, 0))
        if count < minimum_source_points:
            raise ValueError(
                f"region {region_id} has {count} points; semantic growth accepts "
                f"only first-pass min{minimum_source_points} survivors"
            )
        counts[region_id] = count
        name = " ".join(str(category_names.get(region_id) or "").split()).casefold()
        raw = text_embeddings.get(region_id)
        if (not name or name in {"unknown", "unresolved", "none"}
                or feature_sources.get(region_id) != "category_name" or raw is None):
            continue
        vector = np.asarray(raw, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all() or norm <= 1e-8:
            continue
        vectors[region_id] = vector / norm

    dimensions = {vector.size for vector in vectors.values()}
    if len(dimensions) > 1:
        raise ValueError("category-name text embeddings must share one feature space")

    edges: dict[tuple[int, int], tuple[float, float]] = {}
    for left, right, distance in adjacency:
        left, right, distance = int(left), int(right), float(distance)
        if left == right or left not in counts or right not in counts:
            raise ValueError("adjacency references an invalid region pair")
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("adjacency distances must be finite and nonnegative")
        if distance > max_distance or left not in vectors or right not in vectors:
            continue
        pair = (min(left, right), max(left, right))
        similarity = float(np.clip(np.dot(vectors[left], vectors[right]), 0.0, 1.0))
        previous = edges.get(pair)
        if previous is None or distance < previous[1]:
            edges[pair] = (similarity, distance)

    components: dict[int, set[int]] = {region_id: {region_id} for region_id in ids}
    root_of = {region_id: region_id for region_id in ids}
    accepted: list[Mapping[str, object]] = []

    def component_score(left_root: int, right_root: int) -> float | None:
        weighted_sum = weight_sum = 0.0
        for (left, right), (similarity, distance) in edges.items():
            a, b = root_of[left], root_of[right]
            if {a, b} != {left_root, right_root}:
                continue
            point_factor = (counts[left] * counts[right]) ** point_weight_exponent
            distance_factor = (distance + distance_floor_m) ** (-distance_weight_exponent)
            weight = point_factor * distance_factor
            weighted_sum += weight * similarity
            weight_sum += weight
        return weighted_sum / weight_sum if weight_sum else None

    while True:
        candidates = []
        roots = sorted(components)
        for index, left_root in enumerate(roots):
            for right_root in roots[index + 1:]:
                score = component_score(left_root, right_root)
                if score is not None and score >= threshold:
                    candidates.append((score, left_root, right_root))
        if not candidates:
            break
        score, left_root, right_root = min(candidates, key=lambda row: (-row[0], row[1], row[2]))
        left_members, right_members = components.pop(left_root), components.pop(right_root)
        merged = left_members | right_members
        new_root = min(merged)
        components[new_root] = merged
        for region_id in merged:
            root_of[region_id] = new_root
        boundary_evidence = []
        for (left, right), (similarity, distance) in sorted(edges.items()):
            if ((left in left_members and right in right_members) or
                    (right in left_members and left in right_members)):
                boundary_evidence.append({
                    "left_region_id": left, "right_region_id": right,
                    "text_cosine": similarity, "boundary_distance_m": distance,
                    "weight": ((counts[left] * counts[right]) ** point_weight_exponent
                               / (distance + distance_floor_m) ** distance_weight_exponent),
                    "left_point_count": counts[left], "right_point_count": counts[right],
                })
        accepted.append({"left_region_ids": sorted(left_members),
                         "right_region_ids": sorted(right_members),
                         "merged_region_ids": sorted(merged),
                         "weighted_semantic_affinity": float(score),
                         "boundary_evidence": boundary_evidence})

    groups = tuple(sorted((tuple(sorted(members)) for members in components.values()),
                          key=lambda row: row[0]))
    output_counts = tuple(sum(counts[region_id] for region_id in group) for group in groups)
    if sorted(region_id for group in groups for region_id in group) != list(ids):
        raise AssertionError("semantic growth must partition all input regions")
    if sum(output_counts) != sum(counts.values()):
        raise AssertionError("semantic growth must preserve total source-point support")
    if any(output_count < max(counts[region_id] for region_id in group)
           for group, output_count in zip(groups, output_counts)):
        raise AssertionError("a semantic-growth output node cannot be smaller than its members")

    eligible = tuple(sorted(vectors))
    return SemanticGrowthResult(
        groups=groups,
        input_point_counts=counts,
        output_point_counts=output_counts,
        eligible_region_ids=eligible,
        excluded_region_ids=tuple(region_id for region_id in ids if region_id not in vectors),
        accepted_merges=tuple(accepted),
        threshold=float(threshold),
        point_weight_exponent=float(point_weight_exponent),
        distance_weight_exponent=float(distance_weight_exponent),
    )


def filter_identity(owner, semantics, *, minimum_points=300, minimum_unknown_points=500):
    """Revoke small identities into the ordinary owner=0 pool; preserve all rows."""
    owner = np.asarray(owner)
    if owner.ndim != 1 or owner.dtype.kind not in "iu" or np.any(owner < 0):
        raise ValueError("Expected nonnegative integer source ownership")
    if minimum_points < 1 or minimum_unknown_points < minimum_points:
        raise ValueError("Invalid minimum identity support")
    ids, counts = np.unique(owner[owner > 0], return_counts=True)
    if {str(int(i)) for i in ids} != set(semantics):
        raise ValueError("Semantics must cover exactly the positive owner IDs")
    result = owner.copy()
    for rid, count in zip(ids, counts):
        name = str(semantics[str(int(rid))].get("name") or "unknown").strip().casefold()
        unknown = name in {"unknown", "unresolved", "none", "null", ""}
        if count < minimum_points or (unknown and count < minimum_unknown_points):
            result[owner == rid] = 0
    return result


def _region_adjacency(points: np.ndarray, owner: np.ndarray, region_ids: Sequence[int],
                      *, neighbors: int = 8, batch_size: int = 50000):
    """Build a sparse 3D boundary-neighbor graph from source-point kNN."""
    from scipy.spatial import cKDTree

    ids = np.asarray(region_ids, dtype=np.int64)
    selected = np.isin(owner, ids)
    local_points = np.asarray(points[selected], dtype=np.float64)
    local_owner = np.asarray(owner[selected], dtype=np.int64)
    tree = cKDTree(local_points)
    k = min(neighbors + 1, len(local_points))
    pair_chunks: list[np.ndarray] = []
    for start in range(0, len(local_points), batch_size):
        stop = min(start + batch_size, len(local_points))
        distances, indices = tree.query(local_points[start:stop], k=k, workers=-1)
        if k == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        left_ids = np.broadcast_to(local_owner[start:stop, None], indices.shape)
        right_ids = local_owner[indices]
        edge_distances = distances
        good = ((left_ids > 0) & (right_ids > 0) & (left_ids != right_ids)
                & (edge_distances > 0))
        if np.any(good):
            left = np.minimum(left_ids[good], right_ids[good])
            right = np.maximum(left_ids[good], right_ids[good])
            pair_chunks.append(np.column_stack((left, right, edge_distances[good])))
    if not pair_chunks:
        return []
    rows = np.concatenate(pair_chunks, axis=0)
    order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
    rows = rows[order]
    pair_change = np.ones(len(rows), dtype=bool)
    pair_change[1:] = np.any(rows[1:, :2] != rows[:-1, :2], axis=1)
    starts = np.flatnonzero(pair_change)
    min_distances = np.minimum.reduceat(rows[:, 2], starts)
    pairs = rows[starts, :2].astype(np.int64)
    return [(int(pair[0]), int(pair[1]), float(distance))
            for pair, distance in zip(pairs, min_distances)]


