"""Keep confirmed parts only under their actual final measured object owner."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np

TRANSFER_RADIUS_M = .05  # Same declared physical guard as native measured transfer.
NEAREST_TIE_TOLERANCE_M = 1e-10


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def guard_part_ownership(graph, xyz, final_ids, scene, runtime_source_binding=None):
    """Retain physical part files; unresolved ownership withholds confirmed edges.

    All original part samples must be represented by the actual parent owner
    within the unchanged 5cm physical guard. Missing, mixed or unobserved points
    stay unknown. This supplies no new semantic part label or part observation.
    """
    xyz, ids = np.asarray(xyz, np.float64), np.asarray(final_ids)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all()
            or ids.shape != (len(xyz),) or not np.issubdtype(ids.dtype, np.integer)):
        raise ValueError("Finite exact final measured domain and integer owners required")
    code_record = dict(path=str(Path(__file__).resolve()), sha256=sha(__file__))
    if runtime_source_binding is not None and runtime_source_binding != code_record:
        raise ValueError("Part ownership helper differs from the declared executed source")
    result, tree, scene = copy.deepcopy(graph), None, Path(scene).resolve()
    nodes = result["object_nodes"]["nodes"]
    parts = result.get("part_nodes", {})
    if not isinstance(parts, dict) or not isinstance(result.get("part_relations", []), list):
        raise ValueError("Native part dictionary and relation list required")
    part_records, decisions, accepted = {}, [], set()
    for key, part in parts.items():
        if (not isinstance(key, str) or not key or Path(key).name != key
                or not isinstance(part, dict) or str(part.get("id", key)) != key):
            raise ValueError("Opaque part identity and its stored node differ")
        parent, status = str(part.get("parent_id", "")), part.get("status")
        path = scene / "parts" / (key + ".points.npy")
        path = path.resolve()
        if path.parent != (scene / "parts").resolve():
            raise ValueError("Part measurement path escaped the declared part directory")
        reason, total, owned = "missing_actual_part_measurements", 0, 0
        if path.is_file():
            record = dict(path=str(path), sha256=sha(path))
            points = np.load(path, allow_pickle=False)
            if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                raise ValueError("Part file does not contain finite measured XYZ")
            if sha(path) != record["sha256"]:
                raise ValueError("Part measurements changed while being read")
            part_records[key] = record
            total = len(points)
            if total:
                if tree is None:
                    from scipy.spatial import cKDTree
                    tree = cKDTree(xyz)
                distance, nearest = tree.query(points, workers=2)
                expected = int(parent) if parent.isdecimal() and parent in nodes else None
                positive = ((distance <= TRANSFER_RADIUS_M) & (ids[nearest] == expected)
                            if expected is not None else np.zeros(total, bool))
                candidates = np.flatnonzero(positive)
                if len(candidates):
                    neighborhoods = tree.query_ball_point(points[candidates],
                        r=distance[candidates] + NEAREST_TIE_TOLERANCE_M, workers=2)
                    for index, neighbors in zip(candidates, neighborhoods):
                        if any(ids[neighbor] != expected for neighbor in neighbors):
                            positive[index] = False
                owned = int(positive.sum())
                reason = "all_measured_part_samples_owned_by_actual_parent" if owned == total else "unknown_or_mixed_final_part_ownership"
            else:
                reason = "empty_actual_part_measurements"
        if total and owned == total and parent in nodes:
            if status == "confirmed":
                accepted.add(key)
        else:
            part["status"] = "provisional"
        part["final_parent_ownership"] = dict(status="confirmed_measured_ownership" if key in accepted else "unresolved",
                                               parent_id=parent, measured_points=total, owned_by_parent=owned,
                                               reason=reason, radius_m=TRANSFER_RADIUS_M)
        decisions.append(dict(part_id=key, parent_id=parent, original_status=status,
                              published_status=part.get("status"), measured_points=total,
                              owned_by_parent=owned, reason=reason))
    old_relations, kept, withheld = result.get("part_relations", []), [], []
    for relation in old_relations:
        source, target = str(relation.get("source_id", "")), str(relation.get("target_id", ""))
        if (relation.get("description") == "part_of" and source in accepted
                and target == str(parts[source].get("parent_id", "")) and target in nodes):
            kept.append(relation)
        else:
            withheld.append(copy.deepcopy(relation))
    result["part_relations"] = kept
    for record in part_records.values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Actual part source changed after ownership validation")
    if sha(__file__) != code_record["sha256"]:
        raise ValueError("Part ownership code changed during validation")
    receipt = dict(complete=True, code=code_record, part_point_files=part_records,
                   decisions=decisions, confirmed_parts_retained=sorted(accepted),
                   withheld_relations=withheld, physical_part_files_changed=False,
                   transfer_radius_m=TRANSFER_RADIUS_M, every_measurement_requires_parent_owner=True,
                   nearest_tie_tolerance_m=NEAREST_TIE_TOLERANCE_M, ambiguous_nearest_owner_is_unknown=True,
                   no_new_part_semantics=True, GT_used=False, API_calls=0, training=False)
    return result, receipt
