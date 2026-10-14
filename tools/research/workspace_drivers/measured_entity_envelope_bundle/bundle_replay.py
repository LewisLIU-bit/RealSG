"""Callable isolated cached-replay/publication callback for the coherent policy.

The callback is appended after v19's final geometry stage; the ordinary
canonical publisher then runs once. Its declared post-publication guard
replaces mutable scene review and verifies the proved labels/identities/scores.
No evaluator, GT, model/API call, default registry mutation or scene whitelist.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

from final_package_export import (assert_final_masks, export_exact_final_package,
                                  load_capture_files, prepare_sam_point_evidence,
                                  sha_file, sha_json, sign_file, verify_file)
from independent_adjudication import (adjudicate_final_entities, array_sha256,
                                      bind_source_evidence, mask_sha256)
from final_quality import bind_native_scores, recompute_final_quality, validate_quality_binding
from part_ownership import guard_part_ownership
from native_geometry_reuse import create_reference, apply_reference, validate_reference


SCHEMA = "eviscene.coherent_identity_bundle.context.v2"
POLICY = "core_proved_measured_entity_envelopes"
UNOWNED_ID = 255**3 - 1
MINIMUM_CANONICAL_POINTS = 16
REQUIRED_RUNTIME = {"bundle_replay", "final_package_export", "independent_adjudication", "final_quality",
                    "final_residual_identity", "cached_original_adapter", "legacy_adapter_contract",
                    "legacy_native_anchor_residual", "legacy_publication", "source_agreement",
                    "capture_loader", "canonical_geometry", "part_ownership"}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _module(record, name):
    path = verify_file(record).resolve()
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(inspect.getsourcefile(existing)).resolve() != path:
            raise ValueError("Loaded module escaped signed runtime source: " + name)
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    try:
        spec.loader.exec_module(result)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return result


def _check_runtime_sources(spec, *, loaded=False):
    records = spec["runtime_sources"]
    if not REQUIRED_RUNTIME <= set(records):
        raise ValueError("Signed runtime closure is incomplete")
    for record in records.values():
        verify_file(record)
    actual = {"bundle_replay": Path(__file__), "final_package_export": inspect.getsourcefile(export_exact_final_package),
              "independent_adjudication": inspect.getsourcefile(adjudicate_final_entities),
              "final_quality": inspect.getsourcefile(recompute_final_quality)}
    actual["part_ownership"] = inspect.getsourcefile(guard_part_ownership)
    actual["native_geometry_reuse"] = inspect.getsourcefile(create_reference)
    from final_residual_identity import admit_final_residuals
    from cached_original_adapter import project_original
    from native_measurement_ownership import provisional
    actual.update(final_residual_identity=inspect.getsourcefile(admit_final_residuals),
                  cached_original_adapter=inspect.getsourcefile(project_original),
                  native_measurement_ownership=inspect.getsourcefile(provisional))
    for name, path in actual.items():
        if Path(path).resolve() != Path(records[name]["path"]).resolve():
            raise ValueError("Executed new bundle function came from a different path: " + name)
    if loaded:
        legacy = {
            "adapter": _module(records["legacy_adapter_contract"], "bundle_readonly_adapter_contract"),
            "proposer": _module(records["legacy_native_anchor_residual"], "bundle_readonly_native_anchor_residual"),
            "publication": _module(records["legacy_publication"], "bundle_readonly_publication"),
        }
        expected = {"load_signed_evidence": ["receipt_path", "evidence_path", "expected_files"],
                    "validate_pre_arbitration_identity": ["receipt", "graph_path", "tracks_path", "cloud_path"]}
        for name, names in expected.items():
            function = getattr(legacy["adapter"], name)
            if list(inspect.signature(function).parameters)[:len(names)] != names:
                raise ValueError("Read-only legacy identity adapter signature changed")
        if (list(inspect.signature(legacy["proposer"].propose).parameters)[:8]
                != ["primary", "primary_scores", "peer", "peer_scores", "mode", "minimum_points", "points", "native_anchor"]
                or list(inspect.signature(legacy["publication"].restore_decisive_ownership).parameters)
                != ["raw_owner", "smoothed_owner", "state"]):
            raise ValueError("Read-only legacy ownership interface changed")
        return legacy


def validate_context_spec(spec_path, require_evidence=True):
    """Read-only preflight before fusion; callback repeats it and checks live stage."""
    spec_path = Path(spec_path).resolve()
    spec = _json(spec_path)
    required = {"schema", "dataset", "scene", "domain_kind", "source", "target", "inputs",
                "anchor_receipt", "anchor_evidence", "peer_provenance", "runtime_sources",
                "independent_entity_receipts", "construction_contract", "post_publication_policy",
                "camera_info", "runtime_configuration", "independent_cache_index"}
    if (not required <= set(spec) or set(spec) - required - {"rgbd_registration_proof", "completed_core_stage"}
            or spec["schema"] != SCHEMA
            or spec["domain_kind"] not in {"unlabeled_mesh", "observed_rgbd_voxels"}
            or spec["construction_contract"] != dict(GT_used=False, new_API_calls=0, training=False)
            or spec["post_publication_policy"] != "frozen_final_entity_publication"):
        raise ValueError("Declared coherent cached-only context specification required")
    source, target = Path(spec["source"]), Path(spec["target"])
    if (not source.is_absolute() or not target.is_absolute() or source.resolve() == target.resolve()
            or source.name != spec["scene"] or target.name != spec["scene"]
            or source.parent.name != spec["dataset"] or target.parent.name != spec["dataset"]):
        raise ValueError("Separate same-dataset/same-scene source and target paths required")
    inputs = spec["inputs"]
    if not {"manifest", "domain", "peer", "graph", "tracks", "cloud", "recognition_provenance"} <= set(inputs):
        raise ValueError("Signed source/pre-stage/input closure is incomplete")
    for record in inputs.values():
        verify_file(record)
    camera_info = verify_file(spec["camera_info"])
    receipt_path = verify_file(spec["anchor_receipt"])
    receipt = _json(receipt_path)
    if (receipt.get("complete") is not True or receipt.get("GT_in_construction") is not False
            or receipt.get("new_API_calls") != 0 or receipt.get("domain_kind") != spec["domain_kind"]
            or receipt.get("dataset") != spec["dataset"] or receipt.get("scene") != spec["scene"]
            or receipt.get("files") != inputs):
        raise ValueError("Original evidence differs from the frozen source/stage/domain inputs")
    if require_evidence:
        evidence_path = verify_file(spec["anchor_evidence"])
        if sha_file(evidence_path) != receipt["evidence_sha256"]:
            raise ValueError("Signed original anchor evidence changed")
    _check_runtime_sources(spec)
    manifest, jobs, kd, kc, scale, registration = load_capture_files(
        inputs["manifest"]["path"], registration_proof_record=spec.get("rgbd_registration_proof"))
    if (Path(inputs["manifest"]["path"]).parent / manifest["camera_info"]).resolve() != camera_info.resolve():
        raise ValueError("Signed camera metadata points to a different capture")
    if manifest.get("dataset") != spec["dataset"] or manifest.get("scene_id") != spec["scene"]:
        raise ValueError("Frozen capture manifest has a different dataset/scene")
    frame_ids = [str(job["frame_id"]) for job in jobs]
    if frame_ids != receipt["frame_ids"]:
        raise ValueError("Original input frames differ from signed identity evidence")
    frames = receipt["frame_inputs"]
    if len(frames) != len(jobs):
        raise ValueError("Original view signature count differs")
    provenance = _json(inputs["recognition_provenance"]["path"])
    if (provenance.get("complete") is not True
            or list(map(str, provenance.get("expected_frame_ids", []))) != frame_ids):
        raise ValueError("Original shared recognition provenance is incomplete or differently ordered")
    rgb_hashes = {str(row["frame_id"]): row["image_sha256"] for row in provenance["frames"]}
    for job, frame in zip(jobs, frames):
        fid = job["frame_id"]
        expected = dict(pose=job["pose"], depth=job["depth"],
                        original_mask=source / "refined_instance" / (fid + ".png"),
                        raw_mask_cache=source / "sam3_cache" / (fid + ".npz"),
                        instance_json=source / "refined_instance" / (fid + "_instance.json"))
        if frame["frame_id"] != fid or set(frame) != {"frame_id", *expected}:
            raise ValueError("Original cache signature schema differs")
        for key, path in expected.items():
            if verify_file(frame[key]).resolve() != Path(path).resolve():
                raise ValueError("Signed original view points to another capture/cache")
        if sha_file(job["rgb"]) != rgb_hashes.get(fid):
            raise ValueError("Original RGB differs from frozen shared recognition request")
    with np.load(inputs["peer"]["path"], allow_pickle=False) as saved:
        peer_shape = tuple(saved["masks"].shape)
    if list(peer_shape) != receipt["peer_shape"]:
        raise ValueError("Peer measured-domain shape differs")
    peer = spec["peer_provenance"]
    if (peer.get("prediction_sha256") != inputs["peer"]["sha256"]
            or peer.get("preparation", {}).get("manifest_sha256") != inputs["manifest"]["sha256"]):
        raise ValueError("Peer provenance was not bound to the actual frozen prediction/capture")
    independent = spec["independent_entity_receipts"]
    if independent is not None:
        if not isinstance(independent, dict) or set(independent) - set(frame_ids):
            raise ValueError("Independent cached entities name unknown original frames")
        for record in independent.values():
            verify_file(record)
        if not {"independent_source_entity_evidence", "independent_entity_cache", "independent_frozen_runner"} <= set(spec["runtime_sources"]):
            raise ValueError("Independent evidence requires its full signed adapter/cache runtime closure")
        _validate_independent_cache_closure(spec)
    elif spec["independent_cache_index"] is not None:
        raise ValueError("V2 index cannot be declared without its exact original-frame receipts")
    return spec


def load_context_spec(spec_path):
    spec = validate_context_spec(spec_path, require_evidence=True)
    return spec, dict(context_spec_sha256=sha_file(spec_path), source=Path(spec["source"]),
                      target=Path(spec["target"]), domain_kind=spec["domain_kind"])


def install_context_fields(context, spec):
    context.research_bundle_spec = copy.deepcopy(spec)
    context.research_bundle_domain_kind = spec["domain_kind"]
    context.research_frozen_source = Path(spec["source"])
    context.research_mesh = Path(spec["inputs"]["domain"]["path"])
    context.research_segments = (Path(spec["inputs"]["segments"]["path"])
                                 if "segments" in spec["inputs"] else None)
    context.research_peer = Path(spec["inputs"]["peer"]["path"])
    context.research_peer_receipt = copy.deepcopy(spec["peer_provenance"])
    context.research_anchor_evidence = Path(spec["anchor_evidence"]["path"])
    context.research_anchor_receipt = Path(spec["anchor_receipt"]["path"])


def _check_active_canonical(spec, context=None):
    import pipeline_components as components
    publisher = getattr(components, "GEOMETRY_OUTPUT", None)
    if publisher is None or not callable(getattr(publisher, "publish", None)):
        raise ValueError("Declared canonical publisher is not active")
    if Path(inspect.getsourcefile(publisher.publish)).resolve() != verify_file(spec["runtime_sources"]["canonical_geometry"]).resolve():
        raise ValueError("Active canonical publisher differs from its signed source")
    configuration = spec["runtime_configuration"]
    if set(configuration) != {"box_fitting_component_sha256", "canonical_edge_threshold_m"}:
        raise ValueError("Canonical runtime configuration was not frozen")
    fitting = getattr(components, "BOX_FITTING", None)
    if fitting is not None:
        if ("active_box_fitting" not in spec["runtime_sources"]
                or Path(inspect.getsourcefile(fitting.fit)).resolve() != verify_file(spec["runtime_sources"]["active_box_fitting"]).resolve()
                or not callable(getattr(fitting, "component_sha256", None))
                or fitting.component_sha256() != configuration["box_fitting_component_sha256"]):
            raise ValueError("Active box fitting source/configuration differs from the frozen declaration")
    elif configuration["box_fitting_component_sha256"] is not None:
        raise ValueError("Declared box fitting is not active")
    if context is not None and float(context.edge_threshold) != float(configuration["canonical_edge_threshold_m"]):
        raise ValueError("Canonical relationship threshold changed after policy freeze")


def _scores_from_native(graph, tracks, keys):
    values, origins = [], []
    for key in keys:
        node = graph["object_nodes"]["nodes"][key]
        if ("confidence" in tracks.get(key, {}) and "confidence" in node
                and tracks[key]["confidence"] != node["confidence"]):
            raise ValueError("Signed native track/node confidence conflict; do not silently prioritize")
        if "confidence" in tracks.get(key, {}):
            value, origin = tracks[key]["confidence"], "signed_same_stage_native_track"
        elif "confidence" in graph["object_nodes"]["nodes"][key]:
            value, origin = graph["object_nodes"]["nodes"][key]["confidence"], "signed_same_stage_native_node"
        else:
            raise ValueError("Native score provenance is absent; do not fill a peer or arbitrary score")
        if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Signed native score is not finite in [0,1]")
        values.append(value); origins.append(origin)
    return np.asarray(values, np.float64), origins


def _owner(masks):
    owner = np.full(masks.shape[1], -1, np.int64)
    for row, mask in enumerate(masks):
        owner[mask] = row
    return owner


def _native_domain(cloud, xyz, keys, smooth=None, segments=None, tree_type=None):
    original_xyz = np.asarray(cloud.points)
    rgb = np.rint(np.asarray(cloud.colors) * 255).astype(np.int64)
    if rgb.shape != original_xyz.shape or not len(original_xyz) or not np.isfinite(original_xyz).all():
        raise ValueError("Signed pre-stage native geometry/color encoding is invalid")
    ids = rgb[:, 0] + 255 * rgb[:, 1] + 255**2 * rgb[:, 2]
    distance, index = tree_type(original_xyz).query(xyz, workers=2)
    labels = ids[index].copy()
    labels[distance > .05] = -1
    if smooth is not None:
        labels = smooth(labels, segments)
    native = np.asarray([labels == int(key) for key in keys], bool)
    return native, original_xyz, ids


def _provisional_final(native, native_scores, peer, peer_scores, xyz, evidence, legacy,
                       *, smooth=None, segments=None):
    from native_measurement_ownership import provisional
    masks, audit, state = provisional(native, peer, xyz, evidence["peer_core"])
    raw_owner = _owner(masks)
    if smooth is not None:
        final_owner, restoration = legacy["publication"].restore_decisive_ownership(
            raw_owner, smooth(raw_owner, segments), state)
    else:
        final_owner, restoration = raw_owner, dict(policy="observed_voxel_no_mesh_smoothing", restored_points=0)
    output_native = np.zeros_like(native)
    peers, residual = [], []
    for row, source_index in enumerate(audit["kept"]):
        final_mask = final_owner == row
        if source_index < len(native):
            output_native[source_index] = final_mask
        else:
            peers.append(source_index - len(native)); residual.append(final_mask)
    residual = np.asarray(residual, bool).reshape(-1, len(xyz))
    return output_native, residual, np.asarray(peers, np.int64), audit, restoration


def augment_small_native_measurements(xyz, native, residual, reference, original_xyz, original_ids,
                                      keys, *, tree_type):
    """Restore actual observed samples before ALL final proof/ranking, not after.

    Existing tiny/mesh-unrepresented native identities may retain their actual
    same-native camera samples. Samples nearest an already peer/other-native
    owned domain point remain unowned; no ownership is stolen. Conflicting or
    coincident coordinates are retained once as measured surface. Every added
    sample changes the reference mask and therefore must receive recomputed
    final quality (the reference is padded false, never a score inheritance).
    """
    native, residual, reference = map(np.asarray, [native, residual, reference])
    selected = np.flatnonzero((native.sum(1) < MINIMUM_CANONICAL_POINTS) | (reference.sum(1) < 100))
    allowed_ids = {int(keys[i]): int(i) for i in selected}
    indices = np.flatnonzero(np.isin(original_ids, list(allowed_ids)))
    if not len(indices):
        return xyz, native, residual, reference, dict(added_actual_camera_samples=0, selected_native_rows=selected.tolist())
    # Check conflicts against every source identity, including larger natives
    # not selected for retention; one coordinate cannot acquire two owners.
    unique, inverse = np.unique(np.asarray(original_xyz), axis=0, return_inverse=True)
    minimum = np.full(len(unique), np.iinfo(np.int64).max, np.int64)
    maximum = np.full(len(unique), -1, np.int64)
    np.minimum.at(minimum, inverse, original_ids); np.maximum.at(maximum, inverse, original_ids)
    selected_unique = np.unique(inverse[indices])
    unique, minimum, maximum = unique[selected_unique], minimum[selected_unique], maximum[selected_unique]
    distance, nearest = tree_type(xyz).query(unique, workers=2)
    novel = distance > 1e-8
    samples, assigned, nearest = unique[novel], np.where(minimum == maximum, minimum, -1)[novel], nearest[novel]
    if not len(samples):
        return xyz, native, residual, reference, dict(added_actual_camera_samples=0, selected_native_rows=selected.tolist())
    combined = np.concatenate([native, residual])
    owner = _owner(combined)
    extra_native = np.zeros((len(native), len(samples)), bool)
    for i in selected:
        same_identity = assigned == int(keys[i])
        compatible = (owner[nearest] < 0) | (owner[nearest] == i)
        extra_native[i] = same_identity & compatible
    expanded_xyz = np.concatenate([xyz, samples])
    expanded_native = np.concatenate([native, extra_native], axis=1)
    expanded_residual = np.concatenate([residual, np.zeros((len(residual), len(samples)), bool)], axis=1)
    expanded_reference = np.concatenate([reference, np.zeros((len(reference), len(samples)), bool)], axis=1)
    audit = dict(policy="actual_same_native_measured_samples_before_final_proof",
                 selected_native_rows=selected.tolist(), added_actual_camera_samples=len(samples),
                 added_owned_native_samples=int(extra_native.sum()),
                 added_unowned_samples=int(len(samples) - extra_native.any(0).sum()),
                 restored_geometry_requires_recomputed_quality=True, generated_points=0,
                 ownership_stolen_from_peer=False)
    return expanded_xyz, expanded_native, expanded_residual, expanded_reference, audit


def withhold_subcanonical_rows(result, audit):
    """Keep physical measurements unowned if the actual canonical minimum fails."""
    masks, refs = result["publication_masks"], result["publication_native_indices"]
    keep = masks.sum(1) >= MINIMUM_CANONICAL_POINTS
    missing_native = refs[~keep & (refs >= 0)]
    for key in ["publication_masks", "publication_native_indices", "output_expected", "native_semantic_part_transfer"]:
        result[key] = result[key][keep]
    result["output_sources"] = [source for source, accepted in zip(result["output_sources"], keep) if accepted]
    result["native_masks"][missing_native] = False
    result["unowned_measurements"] = ~result["publication_masks"].any(0)
    audit["withheld_subcanonical_native_indices"] = missing_native.tolist()
    audit["publication_masks_sha256"] = mask_sha256(result["publication_masks"])
    audit["unowned_measured_points"] = int(result["unowned_measurements"].sum())
    audit["output_expected_sha256"] = array_sha256(result["output_expected"])
    audit["output_sources"] = result["output_sources"]
    return result, audit


def write_labeled_ply(path, points, ids):
    """Real measured coordinates only; standard binary PLY including sentinel."""
    points, ids = np.asarray(points, np.float64), np.asarray(ids, np.int64)
    if points.shape != (len(ids), 3) or not np.isfinite(points).all() or np.any(ids < 0) or np.any(ids >= 255**3):
        raise ValueError("Finite measured XYZ and valid base255 identity labels required")
    records = np.empty(len(points), dtype=[("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for offset, key in enumerate(["x", "y", "z"]):
        records[key] = points[:, offset]
    records["red"], records["green"], records["blue"] = ids % 255, ids // 255 % 255, ids // 255**2
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex " + str(len(points))
              + "\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red"
              + "\nproperty uchar green\nproperty uchar blue\nend_header\n").encode()
    with Path(path).open("wb") as stream:
        stream.write(header); records.tofile(stream)


def read_labeled_ply(path):
    """Decode the exact standard format used by this immutable publisher."""
    with Path(path).open("rb") as stream:
        header = []
        for _ in range(16):
            line = stream.readline()
            header.append(line)
            if line == b"end_header\n":
                break
        expected = [b"ply\n", b"format binary_little_endian 1.0\n"]
        if header[:2] != expected or len(header) != 10 or not header[2].startswith(b"element vertex "):
            raise ValueError("Final cloud no longer uses the declared measured binary PLY format")
        count = int(header[2].split()[-1])
        if header[3:] != [b"property double x\n", b"property double y\n", b"property double z\n",
                           b"property uchar red\n", b"property uchar green\n", b"property uchar blue\n", b"end_header\n"]:
            raise ValueError("Final cloud properties changed after proof")
        dtype = [("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
        records = np.fromfile(stream, dtype=dtype, count=count)
        if len(records) != count or stream.read(1):
            raise ValueError("Measured binary PLY size differs from its declared vertex domain")
    xyz = np.column_stack([records[key] for key in ["x", "y", "z"]])
    ids = records["red"].astype(np.int64) + 255 * records["green"].astype(np.int64) + 255**2 * records["blue"].astype(np.int64)
    return xyz, ids


def _fresh_semantics(row, result, original_frames, original_labels, pixels, centers):
    # Independent children never inherit a merged SAM whole's text or parts.
    if result["output_sources"][row] != "sam":
        return dict(name="unlabeled object", text_embedding=[], visual_embedding=[]), dict(status="independent_entity_unlabeled", views=[])
    expected = result["output_expected"][row]
    votes = {}
    for frame, local in enumerate(expected):
        if local < 1:
            continue
        selected = result["publication_masks"][row] & (original_labels[frame] == local)
        if len(np.unique(pixels[frame, selected])) < 16:
            continue
        records = _json(original_frames[frame]["instance_json"]["path"])
        matches = [record for record in records if int(record.get("frame_instance_id", -1)) == local]
        if len(matches) != 1 or not matches[0].get("object_name"):
            continue
        name = matches[0]["object_name"]
        votes.setdefault(name, []).append((frame, matches[0]))
    supported = []
    for name, observations in votes.items():
        indices = [frame for frame, _ in observations]
        if len(indices) >= 2 and np.any(np.linalg.norm(centers[indices, None] - centers[None, indices], axis=2) >= .15 - 1e-12):
            supported.append((name, observations))
    if len(supported) != 1:
        return dict(name="unlabeled object", text_embedding=[], visual_embedding=[]), dict(status="no_unique_final_original_name_proof", views=[])
    name, observations = supported[0]
    example = observations[0][1]
    data = dict(name=name, text_embedding=example.get("bert_embedding", []), visual_embedding=example.get("feature", []))
    proof = dict(status="cached_image_name_supported", views=[dict(frame_id=original_frames[f]["frame_id"],
                                                                  original_local_id=int(expected[f]),
                                                                  camera_center=centers[f].tolist()) for f, _ in observations])
    return data, proof


def compose_publication(graph, tracks, keys, xyz, result, scores, quality, original_frames,
                        original_labels, pixels, centers, *, retired_native_indices=()):
    """Publish final entity ownership; retired identities retain keys in registry."""
    graph, tracks = copy.deepcopy(graph), copy.deepcopy(tracks)
    old_nodes, nodes, output_tracks = graph["object_nodes"]["nodes"], {}, {}
    masks = result["publication_masks"]
    native_indices = result["publication_native_indices"]
    transfer = result["native_semantic_part_transfer"]
    if (np.any(masks.sum(0) > 1) or scores.shape != (len(masks),)
            or transfer.shape != (len(masks), len(keys))):
        raise ValueError("Exact final ownership, score and semantic/part rows differ")
    ids = np.full(len(xyz), UNOWNED_ID, np.int64)
    rows, row_ids, next_id = [], [], max([int(key) for key in keys] + [0]) + 1
    retired = set(retired_native_indices)
    for row, mask in enumerate(masks):
        source_native = int(native_indices[row])
        if mask.sum() < MINIMUM_CANONICAL_POINTS:
            raise ValueError("Final active entity has fewer than16 measured samples; do not fabricate retention")
        if source_native >= 0:
            if source_native in retired or not transfer[row, source_native] or transfer[row].sum() != 1:
                raise ValueError("Native semantic/part ancestry is not uniquely proved")
            gid = keys[source_native]
            node, track = copy.deepcopy(old_nodes[gid]), copy.deepcopy(tracks[gid])
            proof = dict(status="existing_verified_image_identity", source_node=gid,
                         final_native_identity_proof=True)
        else:
            if transfer[row].any() or next_id >= UNOWNED_ID:
                raise ValueError("Fresh entity attempted native metadata inheritance or reserved ID")
            gid = str(next_id); next_id += 1
            node, proof = _fresh_semantics(row, result, original_frames, original_labels, pixels, centers)
            track = dict(observations=[], observed_frames=[view["frame_id"] for view in proof["views"]])
        node.update(id=gid, confidence=float(scores[row]),
                    geometry_evidence=dict(source="coherent_final_measured_entity", generated_points=0,
                                           name_evidence=proof, final_mask_sha256=mask_sha256(mask[None]),
                                           final_quality_signature=quality["signature"]))
        # Canonical recovery synchronization would otherwise mutate tracks from
        # unrelated pre-bundle updated masks after their final identity proof.
        node.pop("structural_surface_recovery", None)
        track.update(confidence=float(scores[row]), confidence_type=(
                         "signed_native_identity_confidence_not_mask_quality" if source_native >= 0
                         else "uncalibrated_final_positive_identity_evidence"),
                     point_count=int(mask.sum()), final_mask_sha256=mask_sha256(mask[None]))
        nodes[gid], output_tracks[gid], ids[mask] = node, track, int(gid)
        row_ids.append(gid)
        rows.append(dict(node_id=gid, output_row=row, source="native" if source_native >= 0 else "final_measured_entity",
                         source_index=source_native if source_native >= 0 else row,
                         points=int(mask.sum()), name_evidence=proof,
                         score_origin=quality["rows"][row]["score_origin"]))
    graph["object_nodes"]["nodes"] = nodes
    graph["object_identity_aliases"] = {}
    unresolved = graph.setdefault("unresolved_native_identities", {})
    for i, key in enumerate(keys):
        if key not in nodes:
            unresolved[key] = dict(native_node=copy.deepcopy(old_nodes[key]), native_track=copy.deepcopy(tracks[key]),
                                   status="identity_withheld_after_positive_entity_separation" if i in retired else "measured_support_below_publication_contract",
                                   inherited_by_fresh_entity=False)
    for part in graph.get("part_nodes", {}).values():
        parent = str(part.get("parent_id", ""))
        if parent and parent not in nodes:
            part["status"] = "provisional"
    graph["part_relations"] = [relation for relation in graph.get("part_relations", [])
                               if str(relation.get("target_id")) in nodes]
    graph["object_relations"] = [relation for relation in graph.get("object_relations", [])
                                 if str(relation.get("source_id")) in nodes and str(relation.get("target_id")) in nodes]
    return graph, output_tracks, ids, rows, row_ids


def _semantic_part_state(graph):
    nodes = graph["object_nodes"]["nodes"]
    fields = ["id", "name", "text_embedding", "visual_embedding", "confidence", "geometry_evidence"]
    return dict(nodes={key: {field: node.get(field) for field in fields} for key, node in nodes.items()},
                part_nodes=graph.get("part_nodes", {}), part_relations=graph.get("part_relations", []),
                object_relations=graph.get("object_relations", []),
                unresolved_native_identities=graph.get("unresolved_native_identities", {}))


def construct(context):
    spec_path = Path(context.research_bundle_spec_path)
    spec = validate_context_spec(spec_path, require_evidence=True)
    if Path(context.scene).resolve() != Path(spec["target"]).resolve():
        raise ValueError("Live callback is not in the isolated declared target")
    if (Path(context.scene) / "bundle_publication_proof.json").exists():
        raise FileExistsError("Completed/partial bundle publication cannot be overwritten")
    legacy = _check_runtime_sources(spec, loaded=True)
    _check_active_canonical(spec, context)
    import source_agreement
    for key, module in [("source_agreement", source_agreement)]:
        if Path(inspect.getsourcefile(module)).resolve() != verify_file(spec["runtime_sources"][key]).resolve():
            raise ValueError("Loaded production research helper escaped signed closure")
    for key, function in [("capture_loader", source_agreement.load_capture)]:
        if Path(inspect.getsourcefile(function)).resolve() != verify_file(spec["runtime_sources"][key]).resolve():
            raise ValueError("Loaded capture convention escaped signed source")
    receipt = _json(spec["anchor_receipt"]["path"])
    graph, tracks = legacy["adapter"].validate_pre_arbitration_identity(
        receipt, Path(context.scene) / "topology_map.json", Path(context.scene) / "validated_object_tracks.json",
        context.graph_geometry)
    keys = receipt["native_keys"]
    manifest, jobs, kd, kc, scale, registration = load_capture_files(
        spec["inputs"]["manifest"]["path"], registration_proof_record=spec.get("rgbd_registration_proof"))
    if spec["domain_kind"] == "unlabeled_mesh":
        xyz = np.asarray(source_agreement.o3d.io.read_triangle_mesh(spec["inputs"]["domain"]["path"]).vertices).copy()
        if "segments" not in spec["inputs"]:
            raise ValueError("Mesh ownership requires registered unlabeled geometric segments")
        segments = np.asarray(_json(spec["inputs"]["segments"]["path"])["segIndices"])
        if len(segments) != len(xyz):
            raise ValueError("Geometric segments differ from observed mesh vertices")
        smoother = source_agreement.smooth
    else:
        with np.load(spec["inputs"]["domain"]["path"], allow_pickle=False) as saved:
            xyz = saved["xyz"].copy()
        segments, smoother = None, None
    cloud = source_agreement.o3d.io.read_point_cloud(str(context.graph_geometry))
    reference_native, original_xyz, original_ids = _native_domain(
        cloud, xyz, keys, smoother, segments, legacy["proposer"].cKDTree)
    if mask_sha256(reference_native) != receipt["native_masks_sha256"]:
        raise ValueError("Live native measured-domain transfer differs from signed original evidence")
    expected_frames = [{key: frame[key]["path"] for key in ["pose", "depth", "original_mask", "raw_mask_cache", "instance_json"]}
                       for frame in receipt["frame_inputs"]]
    evidence, _ = legacy["adapter"].load_signed_evidence(
        spec["anchor_receipt"]["path"], spec["anchor_evidence"]["path"],
        {name: record["path"] for name, record in spec["inputs"].items()},
        dataset=spec["dataset"], scene=spec["scene"], native_keys=keys,
        frame_ids=receipt["frame_ids"], peer_shape=tuple(receipt["peer_shape"]),
        native_shape=tuple(receipt["native_shape"]), domain_kind=spec["domain_kind"],
        expected_frame_files=expected_frames)
    with np.load(spec["inputs"]["peer"]["path"], allow_pickle=False) as saved:
        peer, peer_scores = saved["masks"].copy(), saved["scores"].copy()
    native_scores, native_origins = _scores_from_native(graph, tracks, keys)
    native, residual, peers, provisional, smoothing = _provisional_final(
        reference_native, native_scores, peer, peer_scores, xyz, evidence, legacy,
        smooth=smoother, segments=segments)
    observed_name = graph.get("geometry_provenance", {}).get("observed_ply")
    if not isinstance(observed_name, str) or Path(observed_name).name != observed_name:
        raise ValueError("Native retention requires a scene-local declared observed-only camera cloud")
    observed_path = Path(context.scene) / observed_name
    observed_expected = spec["inputs"].get("observed_cloud", spec["inputs"]["cloud"])
    if not observed_path.is_file() or sha_file(observed_path) != observed_expected["sha256"]:
        raise ValueError("Live observed camera samples differ from the signed same-stage measured cloud")
    observed_cloud = source_agreement.o3d.io.read_point_cloud(str(observed_path))
    observed_xyz = np.asarray(observed_cloud.points)
    observed_rgb = np.rint(np.asarray(observed_cloud.colors) * 255).astype(np.int64)
    observed_ids = observed_rgb[:, 0] + 255 * observed_rgb[:, 1] + 255**2 * observed_rgb[:, 2]
    if observed_rgb.shape != observed_xyz.shape or not np.isfinite(observed_xyz).all():
        raise ValueError("Signed original camera observation encoding is invalid")
    xyz, native, residual, reference_native, retention = augment_small_native_measurements(
        xyz, native, residual, reference_native, observed_xyz, observed_ids, keys,
        tree_type=legacy["proposer"].cKDTree)
    original_native_identity_support = native.copy()
    scene, source = Path(context.scene), Path(spec["source"])
    pre_paths = dict(graph=scene / "pre_bundle_topology_map.json", tracks=scene / "pre_bundle_validated_object_tracks.json",
                     cloud=scene / "instance_cloud_pre_bundle.ply", observed_cloud=scene / "instance_cloud_pre_bundle_observed.ply")
    shutil.copy2(scene / "topology_map.json", pre_paths["graph"])
    shutil.copy2(scene / "validated_object_tracks.json", pre_paths["tracks"])
    shutil.copy2(context.graph_geometry, pre_paths["cloud"])
    shutil.copy2(observed_path, pre_paths["observed_cloud"])
    original_frames = []
    for job, frame in zip(jobs, receipt["frame_inputs"]):
        original_frames.append(dict(frame_id=job["frame_id"], rgb=sign_file(job["rgb"]),
                                    **{key: frame[key] for key in ["pose", "depth", "original_mask", "raw_mask_cache", "instance_json"]}))
    capture_path, capture = export_exact_final_package(
        scene / "bundle_exact_final", xyz=xyz, native_masks=native, final_residuals=residual,
        native_keys=keys, source_peer_indices=peers,
        pre_binding={key: sign_file(path) for key, path in pre_paths.items()},
        original_frames=original_frames, intrinsics_depth=kd, intrinsics_color=kc,
        depth_scale=scale, registration_proof=registration)
    sam = prepare_sam_point_evidence(capture_path, scene / "bundle_sam_evidence")
    labels = np.load(verify_file(sam["labels"]), mmap_mode="r", allow_pickle=False)
    pixels = np.load(verify_file(sam["pixel_ids"]), mmap_mode="r", allow_pickle=False)
    with np.load(verify_file(sam["arrays"]), allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    independent_data, independent_audit = _independent_evidence(spec, capture, scene)
    result, adjudication = adjudicate_final_entities(
        native, residual, labels, arrays["native_expected"], arrays["camera_centers"],
        arrays["raw_whole_relation"], arrays["raw_audited"], sam_pixel_ids=pixels,
        sam_binding=sam["source_binding"], measured_domain_mask=np.ones(len(xyz), bool), **independent_data)
    result, adjudication = withhold_subcanonical_rows(result, adjudication)
    native_shape_reference = create_reference(spec, keys, original_native_identity_support,
        result["publication_masks"], result["publication_native_indices"])
    source_labels, source_pixels, bindings = {"sam": labels}, {"sam": pixels}, {"sam": sam["source_binding"]}
    if independent_data:
        source_labels["independent"] = independent_data["independent_labels"]
        source_pixels["independent"] = independent_data["independent_pixel_ids"]
        bindings["independent"] = independent_data["independent_binding"]
    native_binding = bind_native_scores(reference_native, native_scores,
                                        graph_sha256=spec["inputs"]["graph"]["sha256"],
                                        tracks_sha256=spec["inputs"]["tracks"]["sha256"])
    scores, quality = recompute_final_quality(
        result["publication_masks"], result["output_expected"], result["output_sources"],
        source_labels, source_pixels, arrays["camera_centers"], evidence_bindings=bindings,
        native_reference_masks=reference_native, native_reference_scores=native_scores,
        publication_native_indices=result["publication_native_indices"], native_reference_binding=native_binding)
    output_graph, output_tracks, ids, objects, row_ids = compose_publication(
        graph, tracks, keys, xyz, result, scores, quality, original_frames, labels, pixels,
        arrays["camera_centers"], retired_native_indices=adjudication["retired_native_indices"])
    output_graph, part_proof = guard_part_ownership(
        output_graph, xyz, ids, scene, runtime_source_binding=spec["runtime_sources"]["part_ownership"])
    for record in part_proof["part_point_files"].values():
        verify_file(record)
    validate_quality_binding(quality, result["publication_masks"], scores, result["output_expected"])
    output = scene / "instance_cloud_bundle_measured.ply"
    write_labeled_ply(output, xyz, ids)
    shutil.copy2(output, scene / "instance_cloud_cleaned.ply")
    output_graph["geometry_provenance"] = dict(source=output.name, observed_ply=output.name,
                                               generated_points_used_for_association=False,
                                               publication_domain_kind=spec["domain_kind"])
    (scene / "topology_map.json").write_text(json.dumps(output_graph, indent=2, allow_nan=False) + "\n")
    (scene / "validated_object_tracks.json").write_text(json.dumps(output_tracks, indent=2, allow_nan=False) + "\n")
    proof_arrays = scene / "bundle_proved_publication.npz"
    np.savez_compressed(proof_arrays, xyz=xyz, ids=ids, publication_masks=result["publication_masks"],
                        initial_native_identity_support=original_native_identity_support,
                        publication_native_indices=result["publication_native_indices"],
                        output_expected=result["output_expected"], scores=scores, row_ids=np.asarray(row_ids, str))
    proof = dict(complete=True, algorithm=POLICY, context_spec=sign_file(spec_path),
                 publication_arrays=sign_file(proof_arrays), measured_cloud=sign_file(output),
                 cleaned_cloud=sign_file(scene / "instance_cloud_cleaned.ply"),
                 observed_camera_retention=retention,
                 native_shape_reference=native_shape_reference,
                 part_ownership=part_proof,
                 native_score_origins=native_origins, native_reference_binding=native_binding,
                 semantic_part_state=_semantic_part_state(output_graph), tracks=output_tracks,
                 objects=objects, adjudication=adjudication, quality=quality,
                 independent_source=independent_audit, provisional_arbitration=provisional,
                 post_segment_restoration=smoothing, source_closure=spec["runtime_sources"],
                 background_points=int(np.count_nonzero(ids == UNOWNED_ID)),
                 all_measured_domain_points_preserved=True, exclusive_point_ownership=True,
                 generated_points=0, full_peer_scores_published=False, GT_used=False,
                 new_API_calls=0, training=False, full_scene_AP_computed=False)
    (scene / "bundle_publication_proof.json").write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
    audit = dict(algorithm=POLICY, objects=objects, proposal_audit=adjudication, GT_in_construction=False,
                 score_origin="exact_final_quality_policy_or_proven_unchanged_native", full_peer_scores_published=False,
                 ownership_exclusive=True, generated_hidden_points=0, retained_mesh_unrepresented=[])
    (scene / "source_agreement_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    context.graph_geometry, context.canonical_geometry_input = output, scene / "topology_map.json"
    context.event("Coherent original entity identity and measured publication", objects=len(objects),
                  measured_points=len(xyz), background_points=proof["background_points"], GT_used=False)


def _independent_evidence(spec, capture, scene):
    receipts = spec["independent_entity_receipts"]
    frame_ids = [frame["frame_id"] for frame in capture["frames"]]
    if receipts is None or set(receipts) != set(frame_ids):
        missing = frame_ids if receipts is None else sorted(set(frame_ids) - set(receipts))
        return {}, dict(status="unavailable_original_independent_cache", missing_frame_ids=missing,
                        missing_source_is_negative=False, inference_requested=False)
    runtime = spec["runtime_sources"]
    frontend = verify_file(runtime["independent_entity_cache"]).parent
    sys.path.insert(0, str(frontend))
    _module(runtime["independent_entity_cache_base"], "entity_cache")
    cache_module = _module(runtime["independent_entity_cache"], "entity_cache_v2")
    runner_module = _module(runtime["independent_frozen_runner"], "cache_fullshape_v2")
    module = _module(runtime["independent_source_entity_evidence"], "bundle_bound_independent_source_evidence")
    for actual, key in [(module.read_cache, "independent_entity_cache"),
                        (module.verify_descriptor, "independent_frozen_runner")]:
        if Path(inspect.getsourcefile(actual)).resolve() != verify_file(runtime[key]).resolve():
            raise ValueError("Loaded independent adapter/cache/runner escaped signed source closure")
    # The frontend source adapter validates its actual executed frozen model,
    # input RGB-D, original frame IDs and per-point labels. It must not rerun it.
    independent_capture = dict(schema=module.SCHEMA, coordinate_frame="world_meters", pose_convention="camera_to_world",
                               rgb_depth_registered=True, depth_scale=capture["depth_scale"],
                               intrinsics_depth=capture["intrinsics_depth"], intrinsics_color=capture["intrinsics_color"],
                               final_package=capture["final_package"], construction_contract=module.CONTRACT,
                               v2_cache_index=spec["independent_cache_index"],
                               frames=[dict(frame_id=frame["frame_id"], original_rgb=frame["rgb"],
                                            pose=frame["pose"], depth=frame["depth"], entity_receipt=receipts[frame["frame_id"]])
                                       for frame in capture["frames"]])
    capture_path = scene / "bundle_independent_capture.json"
    capture_path.write_text(json.dumps(independent_capture, indent=2, allow_nan=False) + "\n")
    packet = module.prepare(capture_path, scene / "bundle_independent_evidence")
    labels = np.load(verify_file(packet["visible_labels"]), mmap_mode="r", allow_pickle=False)
    pixels = np.load(verify_file(packet["pixel_ids"]), mmap_mode="r", allow_pickle=False)
    with np.load(verify_file(packet["statistics"]), allow_pickle=False) as saved:
        centers = saved["camera_centers"].copy()
    binding = packet["point_evidence_binding"]
    return dict(independent_labels=labels, independent_pixel_ids=pixels, independent_binding=binding), packet


def _validate_independent_cache_closure(spec):
    """Recheck actual cached masks/model closure, not only their JSON envelope."""
    runtime = spec["runtime_sources"]
    sys.path.insert(0, str(verify_file(runtime["independent_entity_cache"]).parent))
    _module(runtime["independent_entity_cache_base"], "entity_cache")
    cache = _module(runtime["independent_entity_cache"], "entity_cache_v2")
    runner = _module(runtime["independent_frozen_runner"], "cache_fullshape_v2")
    index_path = verify_file(spec["independent_cache_index"])
    runner.validate_index(index_path)
    index = _json(index_path)
    if ({row["frame_id"]: row["receipt"] for row in index["frames"]}
            != spec["independent_entity_receipts"]):
        raise ValueError("Uniform v2 index does not bind the exact consumed originals")
    known_models = set()
    for fid, record in spec["independent_entity_receipts"].items():
        path = verify_file(record)
        saved = _json(path)
        if saved.get("frame_id") != fid:
            raise ValueError("Independent cache receipt changed original frame identity")
        cache.read_cache(path, expected_rgb=saved["original_rgb"])
        model = saved["model_record"]
        signature = model["model_signature"]
        if signature not in known_models:
            runner.verify_descriptor(model)
            known_models.add(signature)


def validate_completed_publication(target, spec_path):
    """Allow canonical box/provenance edits; reject entity/score/point mutation."""
    target = Path(target)
    spec = validate_context_spec(spec_path, require_evidence=True)
    if target.resolve() != Path(spec["target"]).resolve():
        raise ValueError("Completed-publication guard received another target")
    proof = _json(target / "bundle_publication_proof.json")
    if proof.get("complete") is not True or proof.get("context_spec") != sign_file(spec_path):
        raise ValueError("Publication proof no longer binds the frozen context")
    verify_file(proof["part_ownership"]["code"])
    for record in proof["part_ownership"]["part_point_files"].values():
        verify_file(record)
    arrays_path = verify_file(proof["publication_arrays"])
    cloud_path = verify_file(proof["measured_cloud"])
    cleaned_path = verify_file(proof["cleaned_cloud"])
    with np.load(arrays_path, allow_pickle=False) as saved:
        masks, scores, expected = saved["publication_masks"], saved["scores"], saved["output_expected"]
        row_ids, xyz, ids = saved["row_ids"].tolist(), saved["xyz"], saved["ids"]
        native_indices = saved["publication_native_indices"]
        initial_native = saved["initial_native_identity_support"]
        validate_quality_binding(proof["quality"], masks, scores, expected)
        if (any(not np.array_equal(ids == int(key), mask) for key, mask in zip(row_ids, masks))
                or not np.array_equal(ids == UNOWNED_ID, ~masks.any(0))):
            raise ValueError("Written cloud IDs differ from exact final entity rows")
        for path in [cloud_path, cleaned_path]:
            actual_xyz, actual_ids = read_labeled_ply(path)
            if not np.array_equal(actual_xyz, xyz) or not np.array_equal(actual_ids, ids):
                raise ValueError("Decoded measured XYZ/labels differ from exact final publication proof")
    graph, tracks = _json(target / "topology_map.json"), _json(target / "validated_object_tracks.json")
    validate_reference(graph, proof["native_shape_reference"], publication=masks, initial_native=initial_native,
                       native_indices=native_indices, row_ids=row_ids)
    if (_semantic_part_state(graph) != proof["semantic_part_state"] or tracks != proof["tracks"]
            or list(graph["object_nodes"]["nodes"]) != row_ids):
        raise ValueError("Canonical/post-publication stage mutated proved identity, parts or scores")
    source_name = graph.get("geometry_provenance", {}).get("source")
    if not isinstance(source_name, str) or Path(source_name).name != source_name:
        raise ValueError("Canonical geometry source escaped the local publication")
    current_cloud = target / source_name
    if sha_file(current_cloud) != sha_file(cloud_path):
        raise ValueError("Canonical publication changed measured points or encoded final labels")
    observed_graph_path = target / "topology_map_observed.json"
    observed_graph = _json(observed_graph_path)
    if (_semantic_part_state(observed_graph) != proof["semantic_part_state"]
            or observed_graph.get("geometry_provenance", {}).get("source") != cleaned_path.name):
        raise ValueError("Observed protocol publication differs in proved entity/score/part state")
    receipt = dict(complete=True, algorithm=POLICY, measured_cloud=sign_file(current_cloud),
                   cleaned_cloud=sign_file(cleaned_path), observed_graph=sign_file(observed_graph_path),
                   context_spec_sha256=sha_file(spec_path), publication_proof_sha256=sha_file(target / "bundle_publication_proof.json"),
                   publication_masks_sha256=mask_sha256(masks), all_measured_points_preserved=len(xyz),
                   unowned_points=int(np.count_nonzero(ids == UNOWNED_ID)),
                   original_native_ids_and_part_ancestry_preserved=True,
                   full_peer_scores_published=False, GT_used=False, new_API_calls=0, training=False,
                   final_mask_mutation_after_proof=False)
    (target / "bundle_final_publication_audit.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def _guard_construct(context):
    _check_active_canonical(validate_context_spec(context.research_bundle_spec_path), context)
    proof = _json(Path(context.scene) / "bundle_publication_proof.json")
    apply_reference(context.scene, proof["native_shape_reference"], float(context.edge_threshold))
    return validate_completed_publication(context.scene, context.research_bundle_spec_path)


final_publication_guard = SimpleNamespace(construct=_guard_construct, __name__="frozen_final_entity_publication")


def _capture_construct(context):
    """Capture the actual v19 stage BEFORE canonical publication; no AP result."""
    source = Path(context.research_core_capture_source).resolve()
    scene = Path(context.scene).resolve()
    if (source == scene or source.name != scene.name or source.parent.name != scene.parent.name
            or not getattr(context, "research_core_capture_fingerprint", None)):
        raise ValueError("Core stage capture needs a distinct same-scene source and frozen core fingerprint")
    directory = scene / "core_pre_stage_snapshot"
    if directory.exists():
        raise FileExistsError("Actual core stage snapshot must not be overwritten")
    manifest, jobs, _, _, _, registration = load_capture_files(
        context.manifest, registration_proof_record=getattr(context, "research_core_registration_proof", None))
    provenance_path = source / "recognition_provenance.json"
    provenance = _json(provenance_path)
    if (provenance.get("complete") is not True
            or provenance.get("request_fingerprint") != _json(scene / "recognition_provenance.json").get("request_fingerprint")
            or list(map(str, provenance.get("expected_frame_ids", []))) != [job["frame_id"] for job in jobs]):
        raise ValueError("Live core snapshot did not reuse the same frozen original observations")
    source_frames = []
    for job in jobs:
        fid = job["frame_id"]
        for suffix in [".png", "_instance.json", ".json"]:
            if sha_file(source / "refined_instance" / (fid + suffix)) != sha_file(scene / "refined_instance" / (fid + suffix)):
                raise ValueError("Actual core snapshot changed a source mask/feature/instance cache")
        source_frames.append(dict(frame_id=fid, rgb=sign_file(job["rgb"]), pose=sign_file(job["pose"]),
                                  depth=sign_file(job["depth"]), original_mask=sign_file(source / "refined_instance" / (fid + ".png")),
                                  raw_mask_cache=sign_file(source / "sam3_cache" / (fid + ".npz")),
                                  instance_json=sign_file(source / "refined_instance" / (fid + "_instance.json"))))
    graph = _json(scene / "topology_map.json")
    observed_name = graph.get("geometry_provenance", {}).get("observed_ply")
    if not isinstance(observed_name, str) or Path(observed_name).name != observed_name:
        raise ValueError("Core snapshot has no explicit scene-local measured camera cloud")
    directory.mkdir()
    files = dict(graph=directory / "pre_stage_topology_map.json", tracks=directory / "pre_stage_validated_object_tracks.json",
                 cloud=directory / "pre_stage_native_cloud.ply", observed_cloud=directory / "pre_stage_observed_cloud.ply")
    for input_path, output_path in [(scene / "topology_map.json", files["graph"]),
                                    (scene / "validated_object_tracks.json", files["tracks"]),
                                    (context.graph_geometry, files["cloud"]), (scene / observed_name, files["observed_cloud"])]:
        shutil.copy2(input_path, output_path)
    import pipeline_components as components
    executed = {}
    for value in vars(components).values():
        if inspect.ismodule(value) and getattr(value, "__file__", None):
            path = inspect.getsourcefile(value)
            if path and Path(path).is_file():
                executed[value.__name__] = sign_file(path)
        elif isinstance(value, list):
            for component in value:
                if inspect.ismodule(component) and getattr(component, "__file__", None):
                    path = inspect.getsourcefile(component)
                    if path and Path(path).is_file():
                        executed[component.__name__] = sign_file(path)
    record = dict(complete=True, schema="eviscene.cached_core_pre_stage.v1", dataset=manifest["dataset"],
                  scene=manifest["scene_id"], source=str(source), target=str(scene),
                  manifest=sign_file(context.manifest), recognition_provenance=sign_file(provenance_path),
                  files={key: sign_file(path) for key, path in files.items()}, frames=source_frames,
                  source_request_fingerprint=provenance["request_fingerprint"],
                  frozen_core_fingerprint=context.research_core_capture_fingerprint,
                  stage="after_v19_final_geometry_before_canonical_publication",
                  capture_component=sign_file(__file__), executed_sources=executed,
                  rgbd_registration=registration, GT_used=False, new_API_calls=0, training=False,
                  actual_cached_fusion_and_graph_stage=True, full_geometry_replay=False,
                  full_scene_AP_computed=False, new_method_family_count_claimed=False)
    (directory / "core_pre_stage_receipt.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    context.event("Signed actual cached core pre-publication stage", objects=len(graph["object_nodes"]["nodes"]),
                  snapshot=str(directory), GT_used=False)


core_pre_stage_capture = SimpleNamespace(construct=_capture_construct, __name__="cached_core_pre_stage_capture")
