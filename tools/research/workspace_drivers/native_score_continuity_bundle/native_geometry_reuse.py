"""Reuse actual completed native geometry ONLY when measured identity is unchanged.

The source can contain regularization or validated shape hypotheses. Those are
explicit retained sources, never labelled as fresh camera measurements.
"""
import copy
import json
from pathlib import Path

import numpy as np

from final_package_export import sign_file, verify_file
from independent_adjudication import mask_sha256


def create_reference(spec, keys, initial_native, publication, native_indices):
    binding = spec.get("completed_core_stage")
    if binding is None:
        return dict(complete=False, reason="no_actual_completed_upstream_geometry", rows={})
    completion = json.loads(verify_file(binding).read_text())
    if (completion.get("complete") is not True or completion.get("actual_full_cached_core_replay") is not True
            or completion.get("source") != spec["source"]
            or completion.get("stage_receipt") != spec["inputs"]["core_snapshot_receipt"]
            or completion.get("GT_used") is not False or completion.get("training") is not False):
        raise ValueError("Actual unchanged upstream geometry completion required")
    graph_binding, cloud_binding = completion["final_graph"], completion["final_cloud"]
    graph = json.loads(verify_file(graph_binding).read_text())
    verify_file(cloud_binding)
    rows, unchanged_masks = {}, {}
    for mask, native in zip(publication, native_indices):
        if native < 0 or not np.array_equal(mask, initial_native[int(native)]):
            continue
        key = keys[int(native)]
        node = graph["object_nodes"]["nodes"].get(key)
        if node is None or "position" not in node or "shape" not in node:
            raise ValueError("Unchanged native geometry absent from the signed actual final graph")
        center = np.asarray(node["position"], float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Finite original canonical geometry required")
        rows[key] = dict(position=copy.deepcopy(node["position"]), shape=copy.deepcopy(node["shape"]))
        unchanged_masks[key] = dict(native_index=int(native), final_mask_sha256=mask_sha256(mask[None]))
    return dict(complete=True, policy="reuse_actual_completed_shape_for_exact_unchanged_measured_identity",
        completion=binding, final_graph=graph_binding, final_cloud=cloud_binding,
        rows=rows, unchanged_masks=unchanged_masks, newly_generated_points=0, prior_geometry_is_new_camera_measurement=False,
        source_may_include_declared_regularization_or_validated_hypotheses=True,
        GT_used=False, score_inherited_from_peer=False)


def refresh_spatial_graph(graph, threshold):
    nodes = graph["object_nodes"]["nodes"]
    edges = {}
    keys = list(nodes)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            delta = np.asarray(nodes[b]["position"]) - nodes[a]["position"]
            distance = float(np.linalg.norm(delta))
            if 1e-8 < distance < threshold:
                edges[a + "_" + b] = dict(source_id=a, target_id=b, distance=distance,
                    direction=(delta / distance).tolist(), description="next to")
    for i, relation in enumerate(graph.get("object_relations", [])):
        if relation["source_id"] in nodes and relation["target_id"] in nodes:
            delta = np.asarray(nodes[relation["target_id"]]["position"]) - nodes[relation["source_id"]]["position"]
            distance = float(np.linalg.norm(delta))
            edges["object_relation_" + str(i)] = dict(**relation, distance=distance,
                direction=(delta / max(distance, 1e-8)).tolist())
    graph["edge_hypotheses"] = dict(default_hypothesis=dict(id="default_hypothesis", confidence=1., edges=edges))
    if "scene_graph" in graph:
        for key, node in nodes.items():
            graph["scene_graph"].setdefault("nodes", {})[key] = {
                **graph["scene_graph"]["nodes"].get(key, {}), **node, "node_type": "object"}
        graph["scene_graph"]["edges"] = list(edges.values()) + graph.get("part_relations", [])


def apply_reference(scene, reference, threshold):
    if not reference.get("complete"):
        return
    for name in ("completion", "final_graph", "final_cloud"):
        verify_file(reference[name])
    graph_path = Path(scene) / "topology_map.json"
    graph = json.loads(graph_path.read_text())
    for key, geometry in reference["rows"].items():
        node = graph["object_nodes"]["nodes"].get(key)
        if node is None:
            raise ValueError("Canonical publisher removed a proved unchanged native identity")
        node.update(copy.deepcopy(geometry))
    refresh_spatial_graph(graph, threshold)
    graph["geometry_provenance"]["retained_native_shape_reference"] = dict(
        final_graph=reference["final_graph"], source_cloud=reference["final_cloud"],
        node_ids=list(reference["rows"]), prior_geometry_is_new_camera_measurement=False)
    graph_path.write_text(json.dumps(graph, indent=2) + "\n")


def validate_reference(graph, reference, *, publication=None, initial_native=None, native_indices=None, row_ids=None):
    if not reference.get("complete"):
        return
    for name in ("completion", "final_graph", "final_cloud"):
        verify_file(reference[name])
    source_nodes = json.loads(verify_file(reference["final_graph"]).read_text())["object_nodes"]["nodes"]
    for key, shape in reference["rows"].items():
        source, current = source_nodes[key], graph["object_nodes"]["nodes"][key]
        if any(shape[field] != source[field] or shape[field] != current[field] for field in ("position", "shape")):
            raise ValueError("Proved unchanged native shape was mutated or detached from its actual source")
    arrays = [publication, initial_native, native_indices, row_ids]
    if any(value is not None for value in arrays):
        if any(value is None for value in arrays):
            raise ValueError("Full unchanged native ownership proof required")
        for key, binding in reference["unchanged_masks"].items():
            row = row_ids.index(key)
            native = int(native_indices[row])
            if (native != binding["native_index"] or native < 0
                    or not np.array_equal(publication[row], initial_native[native])
                    or mask_sha256(publication[row][None]) != binding["final_mask_sha256"]):
                raise ValueError("Changed ownership cannot inherit an upstream shape")
