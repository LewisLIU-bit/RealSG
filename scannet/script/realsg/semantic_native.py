"""Checked semantic-only exports over an immutable native object cut.

Semantic predictions and vectors may change; measured geometry, ownership,
object IDs, geometry boxes and source identities may not.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from .frontend_contract import (OwnershipPolicy, canonical_bytes, json_sha,
                                load_frontend_result, verify_assets)
from .frontend_export import (export_native_frontend, validate_frontend_export,
                              _read_records, _write_json)
from .graph_contract import ContractError, load_json, sha256_file, source_uid

_REFERENCE_FILES = ("topology_map.json", "id_map.json", "ownership.npz",
                    "source_geometry.npz", "supports.npz", "instance_cloud.ply",
                    "source_rgb.ply", "frontend_provenance.json")
_OBSERVATION_ASSETS = ("rgb", "crop", "mask", "depth", "tight", "masked",
                       "context", "background", "tight_crop", "masked_crop",
                       "context_crop", "background_crop")


def _captured(path, role):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ContractError("Expected input asset file: " + str(path))
    return {"path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size, "role": role}


def _manifest(value):
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve(strict=True)
        record = load_json(path)
        base = path.parent
        original = _captured(path, "semantic_manifest")
    else:
        record = copy.deepcopy(value)
        base = Path.cwd()
        original = None
    if not isinstance(record, dict) or not isinstance(record.get("assets"), list):
        raise ContractError("semantic_manifest needs an assets list")
    frames = record.get("build_frame_ids")
    if (not isinstance(frames, list) or not frames or
            any(not isinstance(frame, str) or not frame for frame in frames) or
            len(set(frames)) != len(frames)):
        raise ContractError("semantic_manifest needs unique build_frame_ids strings")
    spaces = record.get("feature_spaces", {})
    if not isinstance(spaces, dict):
        raise ContractError("feature_spaces must be an object")
    assets, seen = [], {}
    for supplied in record["assets"]:
        if (not isinstance(supplied, dict) or not isinstance(supplied.get("path"), str)
                or not isinstance(supplied.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", supplied["sha256"])):
            raise ContractError("Semantic assets need path and SHA256")
        path = Path(supplied["path"]).expanduser()
        path = (base / path).resolve() if not path.is_absolute() else path.resolve()
        digest = supplied["sha256"]
        if str(path) in seen and seen[str(path)] != digest:
            raise ContractError("Conflicting semantic asset hashes")
        seen[str(path)] = digest
        assets.append({"path": str(path), "sha256": digest,
                       "role": supplied.get("role", "semantic_external_input")})
    verify_assets(assets)
    if original:
        assets.append(original)
    canonical_bytes(record)
    return record, assets, base, seen


def _observation_rows(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and isinstance(value.get("observations"), list):
        return value["observations"]
    if isinstance(value, dict) and value.get("status") == "unavailable":
        return []
    raise ContractError("Each proposal observation entry needs a list")


def _validate_references(semantics, features, observations, manifest, base, asset_hashes,
                         expected_uids):
    refs_by_proposal, all_refs = {}, {}
    build_frames = set(manifest["build_frame_ids"])
    for pid, value in observations.items():
        rows = _observation_rows(value)
        refs_by_proposal[pid] = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ContractError("Observation must be an object")
            ref = row.get("observation_id")
            if not isinstance(ref, str) or not ref or ref in all_refs:
                raise ContractError("Observation IDs must be unique nonempty strings")
            if row.get("proposal_id") != pid:
                raise ContractError("Observation proposal_id mismatch")
            if row.get("frame_id") not in build_frames:
                raise ContractError("Observation is outside frozen build frames")
            if row.get("source_uid") is not None and row["source_uid"] != expected_uids.get(pid):
                raise ContractError("Observation source_uid mismatch")
            if not isinstance(row.get("rgb"), str) or not row.get("rgb_sha256"):
                raise ContractError("Observation needs original RGB and SHA256")
            for key in _OBSERVATION_ASSETS:
                value = row.get(key)
                if value is None:
                    continue
                if isinstance(value, dict):
                    raw_path, digest = value.get("path"), value.get("sha256")
                elif isinstance(value, str):
                    raw_path, digest = value, row.get(key + "_sha256")
                else:
                    # In-memory numeric depth/diagnostic fields are not file assets.
                    if key == "depth":
                        continue
                    raise ContractError("Invalid observation asset: " + key)
                if not isinstance(raw_path, str) or not isinstance(digest, str):
                    raise ContractError("Observation asset needs path and SHA256: " + key)
                path = Path(raw_path).expanduser()
                path = (base / path).resolve() if not path.is_absolute() else path.resolve()
                if asset_hashes.get(str(path)) != digest:
                    raise ContractError("Observation asset not bound by semantic manifest: " + key)
            refs_by_proposal[pid].add(ref)
            all_refs[ref] = pid
    spaces = manifest.get("feature_spaces", {})
    for pid, semantic in semantics.items():
        if not isinstance(semantic, dict):
            raise ContractError("Semantic record must be an object")
        refs = semantic.get("evidence_refs", [])
        if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
            raise ContractError("Semantic evidence_refs must be strings")
        if not set(refs) <= refs_by_proposal.get(pid, set()):
            raise ContractError("Semantic evidence references another proposal or missing observation")
        if semantic.get("name_status") == "predicted" and not refs:
            raise ContractError("Predicted name needs actual observations")
        for key in ("conflict_evidence_refs", "positive_evidence_refs"):
            if not set(semantic.get(key, [])) <= refs_by_proposal.get(pid, set()):
                raise ContractError("Semantic conflict/positive reference is not this proposal")
    for pid, modalities in features.items():
        if not isinstance(modalities, dict):
            raise ContractError("Feature entry must be an object")
        for modality, feature in modalities.items():
            if modality not in ("visual", "text"):
                raise ContractError("Native feature modalities are visual and text only")
            if not isinstance(feature, dict) or not feature.get("valid", False):
                continue
            refs = feature.get("source_observations", [])
            if (not isinstance(refs, list) or not refs or
                    not all(isinstance(ref, str) for ref in refs) or
                    not set(refs) <= refs_by_proposal.get(pid, set())):
                raise ContractError("Feature references another proposal or missing observation")
            space = spaces.get(feature.get("feature_space_id"))
            if not isinstance(space, dict):
                raise ContractError("Valid feature space is not registered")
            if (space.get("dimension", space.get("dimensions")) != len(feature.get("values", [])) or
                    space.get("modality") != modality):
                raise ContractError("Feature dimension/modality differs from registered space")
            provenance = feature.get("provenance", {})
            for field in ("model", "weights_sha256", "preprocessing", "pooling"):
                if space.get(field) != provenance.get(field) or not space.get(field):
                    raise ContractError("Feature specification differs from registered space: " + field)
    return {"observations": len(all_refs), "proposals_with_observations":
            sum(bool(refs) for refs in refs_by_proposal.values()), "status": "passed"}


def verify_semantic_invariance(reference_native, stage, *, obb_atol=1e-9):
    """Compare semantic-independent native arrays, support, UID and box fields."""
    reference, stage = Path(reference_native), Path(stage)
    for filename in ("id_map.json",):
        if load_json(reference/filename) != load_json(stage/filename):
            raise ContractError("Semantic export changed ID map or UID")
    for filename in ("source_geometry.npz", "ownership.npz", "supports.npz"):
        with np.load(reference/filename, allow_pickle=False) as before, np.load(stage/filename, allow_pickle=False) as after:
            if set(before.files) != set(after.files) or any(
                    before[key].dtype != after[key].dtype or
                    not np.array_equal(before[key], after[key],
                                       equal_nan=before[key].dtype.kind in "fc")
                    for key in before.files):
                raise ContractError("Semantic export changed frozen geometry/owner/support: " + filename)
    # PLY files are binary measured XYZ and source/instance RGB in identical row order.
    for filename in ("instance_cloud.ply", "source_rgb.ply"):
        if sha256_file(reference/filename) != sha256_file(stage/filename):
            raise ContractError("Semantic export changed measured PLY: " + filename)
    before_graph, after_graph = (load_json(folder/"topology_map.json") for folder in (reference, stage))
    before, after = (graph["object_nodes"]["nodes"] for graph in (before_graph, after_graph))
    if set(before) != set(after):
        raise ContractError("Semantic export changed object IDs")
    for nid, old in before.items():
        new = after[nid]
        for field in ("id", "source_uid", "point_count", "box_method"):
            if old.get(field) != new.get(field):
                raise ContractError("Semantic export changed node " + field)
        if not np.allclose(old["position"], new["position"], rtol=0., atol=obb_atol):
            raise ContractError("Semantic export changed OBB center")
        old_shape, new_shape = old["shape"], new["shape"]
        if not np.allclose([old_shape[k] for k in ("length", "width", "height")],
                           [new_shape[k] for k in ("length", "width", "height")],
                           rtol=0., atol=obb_atol):
            raise ContractError("Semantic export changed OBB extents")
        rotations = [Rotation.from_quat([shape["orientation"][k] for k in ("x", "y", "z", "w")]).as_matrix()
                     for shape in (old_shape, new_shape)]
        if not np.allclose(rotations[0], rotations[1], rtol=0., atol=obb_atol):
            raise ContractError("Semantic export changed OBB orientation")
    for field in ("geometry_provenance", "free_space_nodes", "edge_hypotheses", "part_nodes", "part_relations"):
        if before_graph.get(field) != after_graph.get(field):
            raise ContractError("Semantic export changed nonsemantic graph field: " + field)
    return {"status": "passed", "objects": len(before), "obb_atol": obb_atol,
            "checks": ["source_arrays", "owner", "supports", "measured_ply", "id_map", "source_uid", "OBB"]}


def export_semantic_native_checked(proposal_manifest, output, reference_native,
                                    semantics, features, observations, semantic_manifest,
                                    policy=OwnershipPolicy(), native_readers=True):
    """Publish a fresh semantic native export after source and reference checks.

    Inputs are proposal-keyed legacy-compatible dictionaries or JSON paths.
    semantic_manifest binds all external assets, build-frame IDs and feature
    specifications. The main native receipt includes semantic_receipt.json.
    """
    policy.validate()
    reference = Path(reference_native).expanduser().resolve(strict=True)
    result = load_frontend_result(proposal_manifest)
    semantic_records, semantic_asset = _read_records(semantics)
    feature_records, feature_asset = _read_records(features)
    observation_records, observation_asset = _read_records(observations)
    semantic_records, feature_records, observation_records = (
        copy.deepcopy(value) for value in (semantic_records, feature_records, observation_records))
    record, external_assets, base, asset_hashes = _manifest(semantic_manifest)
    reference_assets = [_captured(reference/name, "frozen_reference_native") for name in _REFERENCE_FILES]
    validate_frontend_export(reference, native_readers=False)
    provenance = load_json(reference/"frontend_provenance.json")
    expected_policy = provenance.get("ownership", {}).get("policy", {})
    if any(expected_policy.get(key) != value for key, value in policy.__dict__.items()):
        raise ContractError("Semantic export ownership policy differs from frozen reference")
    mapping = load_json(reference/"id_map.json")
    proposal_to_native = mapping["proposal_to_native_id"]
    expected_uids = {pid: mapping["native_id_to_uid"][nid] for pid, nid in proposal_to_native.items()}
    known = {proposal.proposal_id for proposal in result.proposals}
    if any(not isinstance(value, dict) or set(value)-known
           for value in (semantic_records, feature_records, observation_records)):
        raise ContractError("Semantic inputs must be keyed by known proposal IDs")
    if provenance["input_manifest_sha256"] != json_sha(result.manifest):
        raise ContractError("Semantic export proposal manifest differs from frozen reference")
    reference_assets.extend(_captured(path, "semantic_input") for path in
                            [a["path"] for a in (semantic_asset, feature_asset, observation_asset) if a])
    checks = _validate_references(semantic_records, feature_records, observation_records,
                                 record, base, asset_hashes, expected_uids)
    manifest_digest = json_sha(record)
    bound_assets = list(result.assets) + reference_assets + external_assets
    verify_assets(bound_assets)

    def prepublish(stage):
        verify_assets(bound_assets)
        invariance = verify_semantic_invariance(reference, stage)
        _validate_references(semantic_records, feature_records, observation_records,
                             record, base, asset_hashes, expected_uids)
        _write_json(stage/"semantic_manifest.json", record)
        _write_json(stage/"semantic_receipt.json", {
            "schema": "realsg_semantic_native_receipt_v1", "status": "complete",
            "semantic_quality_verified": False, "semantic_manifest_sha256": manifest_digest,
            "semantic_input_sha256": {"semantics": json_sha(semantic_records),
                                      "features": json_sha(feature_records),
                                      "observations": json_sha(observation_records)},
            "reference_native": str(reference), "inputs": bound_assets,
            "checks": {"invariance": invariance, "references": checks},
            "uid_map": [{"proposal_id": pid, "native_id": nid,
                "source_uid": expected_uids[pid],
                "bundle_node_uid": source_uid(result.metadata["dataset"], result.metadata["scan_id"],
                                               result.metadata["run_id"]+"/native_objects", nid)}
                for pid, nid in proposal_to_native.items()]})
        # Include all external source assets in the existing final verify_assets
        # call and its frozen provenance; hook executes before receipt hashing.
        stage_provenance = load_json(stage/"frontend_provenance.json")
        stage_provenance["inputs"] = list({a["path"]: a for a in stage_provenance["inputs"] + bound_assets}.values())
        stage_provenance["semantic_manifest_sha256"] = manifest_digest
        _write_json(stage/"frontend_provenance.json", stage_provenance)
        verify_assets(bound_assets)
        return bound_assets

    return export_native_frontend(result, output, semantics=semantic_records,
        features=feature_records, observations=observation_records,
        policy=policy, native_readers=native_readers, prepublish_check=prepublish)
