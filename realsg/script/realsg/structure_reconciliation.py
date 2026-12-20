"""Deterministic fine architectural-surface reconciliation.

Fine GPT identities for continuous walls, floors, and ceilings are routing labels.
They are removed from the fine level and their measured points are returned to the
nearest compatible coarse architectural node.  Distance is the primary signal and
log point support is a secondary signal, so a huge remote surface cannot win only
because it has more points.
"""
from __future__ import annotations

import copy
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .frontend_contract import json_sha

_STRUCTURE = re.compile(r"^(wall|floor|ceiling)(?: made of .+)?$", re.I)
_COARSE_STRUCTURE = re.compile(r"^(wall|floor|ceiling)(?:(?: made of | with ).+)?$", re.I)


def surface_kind(name, *, coarse=False):
    text = " ".join(str(name or "").casefold().split())
    match = (_COARSE_STRUCTURE if coarse else _STRUCTURE).fullmatch(text)
    return match.group(1) if match else None


def _sample(points, limit=4096):
    points = np.asarray(points, dtype=np.float64)
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit, dtype=np.int64)]


def _candidate_score(fine_points, coarse_points, coarse_count, same_parent):
    """Return a stable joint distance/support score and measured distances."""
    fine = _sample(fine_points)
    coarse = _sample(coarse_points, 8192)
    tree = cKDTree(coarse)
    nearest = tree.query(fine, k=1, workers=1)[0]
    centroid_distance = float(np.linalg.norm(np.mean(fine_points, axis=0) - np.mean(coarse_points, axis=0)))
    nearest_distance = float(np.quantile(nearest, 0.10))
    # A 10 cm scale is a conservative indoor architectural tolerance.  Candidate
    # distances are also allowed to widen the scale for unusually sparse scans.
    distance_scale = max(0.10, float(np.median(nearest)), 0.5 * centroid_distance)
    distance_score = float(np.exp(-nearest_distance / distance_scale))
    if same_parent:
        distance_score = min(1.0, distance_score + 0.10)
    return distance_score, nearest_distance, centroid_distance, int(coarse_count)


def reconcile_structure_nodes(fine_owner, coarse_owner, metadata, semantics, points,
                              coarse_graph, proposal_to_native):
    """Remove structural fine nodes and reassign their rows to coarse surfaces.

    ``coarse_owner`` uses proposal IDs while ``coarse_graph`` uses native IDs.  The
    returned owners remain in the original proposal-ID space used by the hierarchy.
    """
    fine = np.asarray(fine_owner, dtype=np.int32).copy()
    coarse = np.asarray(coarse_owner, dtype=np.int64).copy()
    points = np.asarray(points)
    if fine.shape != coarse.shape or len(points) != len(fine):
        raise ValueError("Structure reconciliation owner/point shape mismatch")
    native_to_proposal = {int(v): int(k) for k, v in proposal_to_native.items()}
    nodes = coarse_graph.get("object_nodes", {}).get("nodes", {})
    candidates_by_kind = {}
    native_owner = np.zeros_like(coarse, dtype=np.int64)
    for proposal, native in proposal_to_native.items():
        native_owner[coarse == int(proposal)] = int(native)
    counts = {int(n): int(np.count_nonzero(native_owner == int(n))) for n in set(native_owner.tolist()) if int(n) > 0}
    for native_id, node in nodes.items():
        kind = surface_kind(node.get("name"), coarse=True)
        if kind:
            candidates_by_kind.setdefault(kind, []).append(int(native_id))

    result_meta = copy.deepcopy(metadata)
    result_sem = copy.deepcopy(semantics)
    # observations are intentionally handled by the caller because their sidecar
    # may be keyed by integer or string IDs in older completed runs.
    audit = []
    removed = []
    for key in sorted(list(result_meta), key=lambda x: int(x)):
        name = result_sem.get(str(key), result_sem.get(key, {})).get("name", result_meta[key].get("name", ""))
        kind = surface_kind(name)
        if not kind or int(key) not in set(np.unique(fine).tolist()):
            continue
        rows = np.flatnonzero(fine == int(key))
        if not len(rows) or not candidates_by_kind.get(kind):
            continue
        scored = []
        for native_id in candidates_by_kind[kind]:
            candidate_rows = np.flatnonzero(native_owner == native_id)
            if not len(candidate_rows):
                continue
            count = int(len(candidate_rows))
            score, nearest, centroid, _ = _candidate_score(
                points[rows], points[candidate_rows], coarse_count=count,
                same_parent=int(result_meta[key].get("parent_id", -1)) == native_to_proposal.get(native_id, -2))
            support_score = np.log1p(count)
            scored.append({"native_id": native_id, "proposal_id": native_to_proposal.get(native_id),
                           "distance_score": score, "nearest_distance_m": nearest,
                           "centroid_distance_m": centroid, "point_count": count,
                           "support_log": float(support_score)})
        scored = [row for row in scored if row["proposal_id"] is not None]
        if not scored:
            continue
        lo, hi = min(r["support_log"] for r in scored), max(r["support_log"] for r in scored)
        for row in scored:
            row["support_score"] = 1.0 if hi == lo else (row["support_log"] - lo) / (hi - lo)
            row["combined_score"] = 0.75 * row["distance_score"] + 0.25 * row["support_score"]
        winner = max(scored, key=lambda r: (r["combined_score"], r["distance_score"], r["point_count"], -r["proposal_id"]))
        target = int(winner["proposal_id"])
        fine[rows] = 0
        coarse[rows] = target
        removed.append(str(key)); result_meta.pop(key, None); result_sem.pop(str(key), None); result_sem.pop(key, None)
        audit.append({"fine_id": str(key), "name": name, "kind": kind, "point_count": int(len(rows)),
                      "target_coarse_proposal_id": target, "target_coarse_native_id": winner["native_id"],
                      "candidates": sorted(scored, key=lambda r: (-r["combined_score"], r["native_id"]))})
    return fine, coarse, result_meta, result_sem, removed, audit


def reconcile_observations(observations, removed):
    return {str(k): v for k, v in observations.items() if str(k) not in set(removed)}


def update_structure_audit(path, *, audit, removed, implementation):
    value = {"schema": "realsg_fine_architectural_surface_reconciliation_v1",
             "policy": {"distance_weight": 0.75, "point_support_weight": 0.25,
                        "distance_measure": "10th_percentile_nearest_point_distance",
                        "support_measure": "minmax_normalized_log1p_coarse_point_count",
                        "fine_name_forms": "exact wall/floor/ceiling or made of",
                        "coarse_name_forms": "exact or made of/with"},
             "removed_fine_ids": removed, "assignments": audit,
             "implementation": implementation}
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return value


def _update_coarse_native(coarse_root, coarse_owner, points, proposal_to_native, *, audit_path=None):
    """Materialize the reassigned coarse ownership in the final coarse export."""
    from .frontend_export import _fit_node_geometry, _write_ply
    from .gpt_vision import atomic_json

    root = Path(coarse_root)
    native = root / "native"
    graph_path = native / "topology_map.json"
    graph = json.loads(graph_path.read_text())
    points = np.asarray(points)
    proposal_owner = np.asarray(coarse_owner, dtype=np.int64)
    native_owner = np.zeros(len(proposal_owner), dtype=np.int32)
    for proposal, native_id in proposal_to_native.items():
        native_owner[proposal_owner == int(proposal)] = int(native_id)
    if np.any((proposal_owner > 0) & (native_owner == 0)):
        raise ValueError("Reconciled coarse owner has no native ID mapping")
    _write_ply(native / "instance_cloud.ply", points,
               np.column_stack((native_owner % 255, native_owner // 255 % 255,
                                native_owner // (255 ** 2) % 255)).astype(np.uint8))
    np.savez_compressed(native / "ownership.npz", owner=native_owner,
                        export_to_source_row=np.arange(len(native_owner), dtype=np.int64))
    for key, node in graph.get("object_nodes", {}).get("nodes", {}).items():
        rows = np.flatnonzero(native_owner == int(key))
        if not len(rows):
            continue
        center, shape, method = _fit_node_geometry(points[rows].astype(np.float64))
        node.update(position=center, box_center=(np.asarray(center) + shape["center_offset"]).tolist(),
                    shape=shape, box_method=method, point_count=int(len(rows)))
    empty_native = {str(key) for key in graph.get("object_nodes", {}).get("nodes", {})
                    if not np.any(native_owner == int(key))}
    if empty_native:
        graph["object_nodes"]["nodes"] = {
            key: value for key, value in graph["object_nodes"]["nodes"].items()
            if key not in empty_native}
        for hypothesis in graph.get("edge_hypotheses", {}).values():
            hypothesis["edges"] = {
                key: edge for key, edge in hypothesis.get("edges", {}).items()
                if str(edge.get("source_id")) not in empty_native
                and str(edge.get("target_id")) not in empty_native}
    graph.setdefault("pipeline_provenance", {})["architectural_surface_reconciliation"] = {
        "schema": "realsg_fine_architectural_surface_reconciliation_v1",
        "audit": str(audit_path) if audit_path else None}
    atomic_json(graph_path, graph)
    id_map_path = native / "id_map.json"
    if id_map_path.exists() and empty_native:
        id_map = json.loads(id_map_path.read_text())
        id_map["proposal_to_native_id"] = {
            key: value for key, value in id_map["proposal_to_native_id"].items()
            if str(value) not in empty_native}
        id_map["native_id_to_uid"] = {
            key: value for key, value in id_map["native_id_to_uid"].items()
            if str(key) not in empty_native}
        atomic_json(id_map_path, id_map)
        for name in ("semantics.json", "features.json", "observations.json"):
            path = native / name
            if path.exists():
                value = json.loads(path.read_text())
                for key in empty_native:
                    value.pop(key, None)
                atomic_json(path, value)
    # The new partition belongs to fine export, never to the frozen parent.
    np.save(root / "final_owner.npy", proposal_owner)
    manifest = native / "semantic_manifest.json"
    value = json.loads(manifest.read_text())
    value["owner_partition_sha256"] = json_sha(proposal_owner.tolist())
    atomic_json(manifest, value)
    return native_owner


def materialize_reconciliation(out, original, owner, points, proposal_to_native):
    """Derive a closed coarse view; neither original nor outdoor assets are writable here."""
    from .entity_incidence import build_measurement_support
    from .frontend_export import validate_frontend_export
    from .gpt_vision import atomic_json
    from .stage_evidence import asset
    from .stages.coarse_objects import export_objects
    from .visualization_bundle import write_native_visualization

    out, original = Path(out), Path(original)
    audit = out / 'structure_reconciliation.json'
    root = out / 'reconciled'
    if out.is_symlink() or root.is_symlink() or (out / 'export_recovery').is_symlink():
        raise ValueError('Unsafe reconciliation workspace')
    if root.exists():
        # Support manifests contain absolute paths. Keep the canonical path stable
        # and archive an interrupted derivative rather than overlaying old files.
        if (out / 'export_completion.json').exists():
            raise ValueError('Completed reconciliation requires an explicit export restart')
        history = out / 'export_recovery'
        history.mkdir(exist_ok=True)
        root.rename(Path(tempfile.mkdtemp(dir=history, prefix='prior-')) / 'reconciled')
    root.mkdir()
    coarse = root / 'coarse'
    native = coarse / 'native'
    native.mkdir(parents=True)
    # Copy only consumed inputs. A hard link would still permit truncating the
    # old PLY/NPY, and old validation receipts describe a different partition.
    for name in ('final_source_manifest.json', 'final_source_geometry.npz',
                 'final_to_input_source_rows.npy', 'removed_source_rows.npy'):
        shutil.copyfile(original / name, coarse / name)
    if (out / 'outdoor_exclusion.json').exists():
        for name in ('original_to_retained_source_rows.npy', 'retained_to_original_source_rows.npy'):
            shutil.copyfile(original / name, coarse / name)
    for name in ('topology_map.json', 'id_map.json', 'source_rgb.ply', 'source_geometry.npz',
                 'features.json', 'semantics.json', 'observations.json', 'semantic_manifest.json'):
        shutil.copyfile(original / 'native' / name, native / name)
    labels = _update_coarse_native(coarse, owner, points, proposal_to_native, audit_path=audit)
    # The input proposals remain available in the frozen native tree. Record
    # the exact support of each *new* proposal, including reassigned rows.
    provenance = json.loads((original / 'native/frontend_provenance.json').read_text())
    provenance['architectural_surface_reconciliation'] = {
        'audit': asset(audit), 'input_owner': asset(original / 'final_owner.npy')}
    mapping = json.loads((native / 'id_map.json').read_text())['proposal_to_native_id']
    arrays, proposals = {}, []
    for pid, nid in mapping.items():
        rows = np.flatnonzero(labels == int(nid))
        key = 'proposal_' + pid
        arrays[key] = arrays['native_' + str(nid)] = rows
        proposals.append(dict(proposal_id=pid, native_id=str(nid), indices_key=key,
                              raw_point_count=len(rows), provider={'method': 'structure_reconciliation'}))
    provenance['proposals'] = proposals
    atomic_json(native / 'frontend_provenance.json', provenance)
    np.savez_compressed(native / 'supports.npz', **arrays)
    del arrays
    atomic_json(native / 'validation.json', validate_frontend_export(native))
    write_native_visualization(native)
    # Relabeling cached pixels is insufficient: ambiguous depth conflicts,
    # per-region row membership and all support hashes must change together.
    build_measurement_support(coarse / 'final_source_manifest.json', owner,
                              output_dir=coarse / 'final_support')
    export_objects(native, root / 'coarse_objects')
    assets = [asset(p) for p in sorted(root.rglob('*')) if p.is_file()]
    atomic_json(root / 'completion.json', {'status': 'complete', 'audit': asset(audit), 'assets': assets})
    return coarse


def final_coarse_roots(build, original=None):
    """Resolve both layers from the same sealed export, never from directory presence."""
    from .stage_evidence import asset, nested_assets
    build = Path(build)
    out = build / 'hierarchy'
    completion = out / 'completion.json'
    if completion.is_file():
        record = json.loads(completion.read_text())
        if 'reconciled_coarse' in record:
            root = out / 'reconciled'
            marker = root / 'completion.json'
            if (root.is_symlink() or record.get('status') != 'complete'
                    or record['reconciled_coarse'] != asset(marker)):
                raise ValueError('Invalid reconciled coarse receipt')
            saved = json.loads(marker.read_text())
            if (saved.get('status') != 'complete' or not saved.get('assets')
                    or saved['audit'] != asset(out / 'structure_reconciliation.json')):
                raise ValueError('Invalid structure reconciliation binding')
            nested_assets(saved['assets'])
            return root / 'coarse', root / 'coarse_objects'
    if (out / 'outdoor_exclusion.json').exists():
        return out / 'retained_coarse', out / 'retained_coarse_objects'
    return Path(original) if original is not None else build / 'final_object_refinement', build / 'coarse_objects'
