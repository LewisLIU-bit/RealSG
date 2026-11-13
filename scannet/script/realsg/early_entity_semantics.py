"""Evidence-preserving early entity semantics and checked native publication.

No model is called here. Names are developmental evidence hypotheses; neither
normalization nor source UID lineage proves physical instance correctness.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np

from .frontend_contract import (OwnershipPolicy, canonical_bytes, json_sha,
                                load_frontend_result, resolve_ownership, verify_assets)
from .frontend_export import export_native_frontend
from .graph_contract import ContractError, sha256_file
from .semantic_native import export_semantic_native_checked


def _read(value):
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve(strict=True)
        return json.loads(path.read_text()), path
    if not isinstance(value, dict):
        raise ContractError("Expected dictionary or JSON path")
    return copy.deepcopy(value), None


def _asset(path, expected=None, role="early_entity_input"):
    path = Path(path).expanduser().resolve(strict=True)
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ContractError("Early entity asset SHA mismatch: " + str(path))
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size, "role": role}


def _assets_nested(value):
    result = []
    def visit(item):
        if isinstance(item, dict):
            if isinstance(item.get("path"), str) and isinstance(item.get("sha256"), str):
                result.append(_asset(item["path"], item["sha256"]))
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)
    visit(value)
    return result


def _unique_assets(assets):
    result = {}
    for row in assets:
        previous = result.get(row["path"])
        if previous and previous["sha256"] != row["sha256"]:
            raise ContractError("Conflicting evidence asset SHA")
        result[row["path"]] = row
    return [result[key] for key in sorted(result)]


def _owner(value, n):
    if isinstance(value, (str, Path)):
        path = Path(value).resolve(strict=True)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                value = data["owner"].copy()
        else:
            value = np.load(path, allow_pickle=False)
    value = np.asarray(value)
    if value.shape != (n,) or value.dtype.kind not in "iu" or (value < 0).any():
        raise ContractError("Frozen owner must contain N nonnegative integer IDs")
    if not (value > 0).any():
        raise ContractError("Frozen owner has no nonempty objects")
    return value.astype(np.int64, copy=True)


def _matrix(value, shape, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ContractError("Invalid finite matrix: " + name)
    if shape == (3, 3) and abs(np.linalg.det(value)) < 1e-12:
        raise ContractError("Singular intrinsics: " + name)
    if shape == (4, 4):
        if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
            raise ContractError("Pose is not homogeneous rigid transform")
        if (not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-3, rtol=0)
                or not np.isclose(np.linalg.det(value[:3, :3]), 1., atol=1e-3, rtol=0)):
            raise ContractError("Pose rotation is not rigid")
    return value


def _project_visibility(points, owner, row_ids, frame, source, near_equal_m):
    """One first-surface representative per RGB pixel; all conflict owners lose.

    Only positive finite in-bounds projections read captured depth. This adapter
    deliberately accepts only explicitly checked identity color/depth extrinsics.
    """
    kd = _matrix(source["intrinsics_depth"], (3, 3), "depth K")
    kc = _matrix(source["intrinsics_rgb"], (3, 3), "RGB K")
    pose = _matrix(np.loadtxt(frame["pose"]), (4, 4), "camera-to-world pose")
    cam = (points - pose[:3, 3]) @ pose[:3, :3]
    z = cam[:, 2]
    valid = np.isfinite(cam).all(axis=1) & (z > 0)
    rgb_h, rgb_w = map(int, frame["rgb_shape"][:2])
    depth_h, depth_w = map(int, frame["depth_shape"][:2])
    idx = np.flatnonzero(valid)
    if len(idx):
        pc = cam[idx] @ kc.T; pd = cam[idx] @ kd.T
        color = np.rint(pc[:, :2] / pc[:, 2, None])
        depth_px = np.rint(pd[:, :2] / pd[:, 2, None])
        safe = (np.isfinite(color).all(axis=1) & np.isfinite(depth_px).all(axis=1)
                & (color[:, 0] >= 0) & (color[:, 0] < rgb_w)
                & (color[:, 1] >= 0) & (color[:, 1] < rgb_h)
                & (depth_px[:, 0] >= 0) & (depth_px[:, 0] < depth_w)
                & (depth_px[:, 1] >= 0) & (depth_px[:, 1] < depth_h))
        idx = idx[safe]; color = color[safe].astype(np.int64); depth_px = depth_px[safe].astype(np.int64)
    else:
        color = depth_px = np.empty((0, 2), np.int64)
    captured_image = cv2.imread(str(frame["depth"]), cv2.IMREAD_UNCHANGED)
    if captured_image is None or captured_image.shape != (depth_h, depth_w):
        raise ContractError("Depth dimensions differ from source frame")
    scale = float(source["depth_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ContractError("Depth scale must be finite positive")
    measured = captured_image[depth_px[:, 1], depth_px[:, 0]].astype(float) / scale
    tolerance = np.maximum(.05 * np.maximum(np.abs(z[idx]), np.abs(measured)), 1e-6)
    delta = np.abs(z[idx] - measured)
    weight = np.maximum(0., 1. - delta / tolerance)
    accepted = (np.isfinite(measured) & (measured > 0) & np.isfinite(weight)
                & (delta <= tolerance) & (weight > 0))
    idx, color, weight = idx[accepted], color[accepted], weight[accepted]
    pixels = color[:, 1] * rgb_w + color[:, 0]
    # RGB camera equals depth camera only under the validated explicit identity contract.
    order = np.lexsort((row_ids[idx], z[idx], pixels))
    idx, color, weight, pixels = idx[order], color[order], weight[order], pixels[order]
    if not len(idx):
        return {"indices": idx, "color_pixels": color, "weights": weight,
                "pre_indices": idx, "pre_weights": weight, "conflict_indices": idx,
                "conflict_pixels": np.empty(0, np.int64), "pre_pixels": pixels}
    starts = np.r_[0, np.flatnonzero(np.diff(pixels)) + 1]
    lengths = np.diff(np.r_[starts, len(idx)])
    group = np.repeat(np.arange(len(starts)), lengths)
    near = z[idx] <= z[idx[starts]][group] + near_equal_m
    near_owner = owner[idx]
    lower = np.minimum.reduceat(np.where(near, near_owner, np.iinfo(np.int64).max), starts)
    upper = np.maximum.reduceat(np.where(near, near_owner, -1), starts)
    conflict = lower != upper
    retained = starts[~conflict]
    return {"indices": idx[retained], "color_pixels": color[retained], "weights": weight[retained],
            "pre_indices": idx, "pre_weights": weight,
            "conflict_indices": idx[near & conflict[group]],
            "conflict_pixels": pixels[near & conflict[group]], "pre_pixels": pixels}


def _normalize_name(value):
    return " ".join(str(value).strip().lower().split())


def aggregate_entity_semantics(owner, trace_dir, mask_manifest, source_manifest, policy):
    """Transfer exact refined mask UID evidence to frozen source-row objects.

    Returns proposal-keyed sidecars. The production accept gate is an explicitly
    uncalibrated development policy, not a semantic correctness certificate.
    """
    source, source_path = _read(source_manifest)
    masks, mask_path = _read(mask_manifest)
    spec, policy_path = _read(policy)
    if spec.get("schema") != "realsg_early_entity_execution_policy_v1":
        raise ContractError("Unknown early entity execution policy")
    projection_policy = spec.get("projection", {})
    if (projection_policy.get("rounding") != "numpy_rint_matches_official"
            or projection_policy.get("depth_tolerance") != "0.05*max(abs(z),abs(D)) clamped >=1e-6; explicit positive gates; weights clipped >=0"):
        raise ContractError("Unsupported projection policy; requires explicit implementation revision")
    if source.get("GT_used") is not False or source.get("v19_used") is not False:
        raise ContractError("Source must explicitly declare no GT and no v19")
    if (source.get("depth_type") != "axial_z" or source.get("length_unit") != "m"
            or not isinstance(source.get("camera_extrinsics"), str)
            or "identity" not in source["camera_extrinsics"].lower()
            or "checked" not in source["camera_extrinsics"].lower()):
        raise ContractError("Explicit checked identity axial-z camera contract required")
    if source.get("policy", {}).get("voxel_m") != spec.get("source_voxel_m"):
        raise ContractError("Source voxel size differs from frozen policy")
    from .mask_entities import validate_mask_manifest, ensure_mask_uids
    masks = validate_mask_manifest(mask_path or masks, source, allow_named=True)
    assets = []
    # source.builder is historical provenance, not the currently executable builder.
    # It changed under the authorized 1cm default revision; immutable input assets remain bound.
    assets.extend(source.get("source_assets", []))
    assets.extend([_asset(source["source_geometry"]["path"], source["source_geometry"]["sha256"]),
                   _asset(source["raw_measurements"]["path"], source["raw_measurements"]["sha256"])])
    assets.extend(_assets_nested(masks))
    assets.extend(_asset(row["mask_path"], row["mask_sha256"], role="entity_mask_array") for row in masks["frames"])
    declared_assets = {str(Path(a["path"]).resolve()): a["sha256"] for a in source.get("source_assets", [])}
    for frame in source["frames"]:
        for field in ("rgb", "depth", "pose"):
            path = str(Path(frame[field]).resolve())
            if path not in declared_assets:
                raise ContractError("Source frame asset unbound: " + field)
            assets.append(_asset(path, declared_assets[path]))
    for path in (source_path, mask_path, policy_path):
        if path is not None:
            assets.append(_asset(path))
    with np.load(source["source_geometry"]["path"], allow_pickle=False) as geom:
        points = geom["points"].astype(float)
        row_ids = geom["source_row_id"] if "source_row_id" in geom.files else np.arange(len(points))
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ContractError("Source XYZ invalid")
    if row_ids.shape != (len(points),) or len(np.unique(row_ids)) != len(points):
        raise ContractError("Source row IDs not unique")
    own = _owner(owner, len(points))
    objects = np.unique(own[own > 0]).tolist()
    if isinstance(owner, (str, Path)):
        assets.append(_asset(owner))
    trace_path = Path(trace_dir).resolve(strict=True) / "trace_manifest.json"
    trace = json.loads(trace_path.read_text()); assets.append(_asset(trace_path))
    assets.extend(_assets_nested(trace))
    if trace.get("schema") != "realsg_mv3dis_lineage_v1" or trace.get("numeric_core_unchanged") is not True or trace.get("status") != "complete":
        raise ContractError("Expected numeric-preserving MV3DIS lineage")
    stages = [stage for stage in trace.get("stages", []) if stage.get("stage") == "refined"]
    if len(stages) != 1:
        raise ContractError("Exactly one refined stage required")
    stage = stages[0]
    with np.load(stage["labels"]["path"], allow_pickle=False) as data:
        labels = data["labels"].copy()
    frames = source["frames"]
    if (spec.get("grouping", {}).get("method") != "source_frame_index // 5"
            or spec["grouping"].get("b") != 1. or spec["grouping"].get("r") != 1.):
        raise ContractError("Unsupported group budget policy; requires explicit revision")
    if [str(f["frame_id"]) for f in frames] != [str(f["frame_id"]) for f in stage["frames"]]:
        raise ContractError("Trace/source frame order differs")
    if labels.shape != (len(frames), *frames[0]["rgb_shape"][:2]) or labels.dtype.kind not in "iu":
        raise ContractError("Trace label image dimensions/type differ")
    mask_rows = {str(row["frame_id"]): row for row in masks["frames"]}
    observations = {str(i): [] for i in objects}
    visible_frames = {i: [] for i in objects}
    covered = np.zeros(len(points), bool); named = covered.copy(); unknown = covered.copy()
    near_equal = float(spec["projection"]["rgb_zbuffer_near_equal_m"])
    if not np.isfinite(near_equal) or near_equal < 0:
        raise ContractError("near-equal tolerance must be finite nonnegative")
    owner_values, owner_dense = np.unique(own, return_inverse=True)
    owner_slots = {int(value): slot for slot, value in enumerate(owner_values)}
    slot_count = len(owner_values)
    pre_weight_total = np.zeros(slot_count); post_weight_total = pre_weight_total.copy()
    pre_rows_total = pre_weight_total.copy(); post_rows_total = pre_weight_total.copy()
    pre_pixels_total = pre_weight_total.copy(); conflict_pixels_total = pre_weight_total.copy()
    frame_diagnostics = []
    for t, (frame, traced) in enumerate(zip(frames, stage["frames"])):
        fid = str(frame["frame_id"]); row = mask_rows[fid]
        entity_rows = row.get("entities")
        if entity_rows is None:
            entity_rows = [{"mask_uid": uid, "name": "unknown", "status": "unknown", "scope": "unknown"}
                for uid in ensure_mask_uids(row, masks)]
        entities = {entity["mask_uid"]: entity for entity in entity_rows}
        expected_uids = ensure_mask_uids(row, masks)
        if traced.get("mask_uids") != expected_uids:
            raise ContractError("Trace UID order differs from bound entity mask rows")
        for label, original in traced.get("label_to_original_index", {}).items():
            if label != "0" and (not isinstance(original, int) or original < 0 or original >= len(expected_uids) or traced["label_to_uid"].get(label) != expected_uids[original]):
                raise ContractError("Trace label/index/UID binding invalid")
        lookup = traced.get("label_to_uid")
        if not isinstance(lookup, dict) or lookup.get("0") != "0":
            raise ContractError("Trace background UID mapping invalid")
        if set(map(str, np.unique(labels[t]))) - set(lookup):
            raise ContractError("Unmapped nonzero label in refined trace")
        if any(uid != "0" and uid not in entities for uid in lookup.values()):
            raise ContractError("Trace references mask UID absent from entity frame")
        projection = _project_visibility(points, own, row_ids, frame, source, near_equal)
        idx, xy, weights = (projection[key] for key in ("indices", "color_pixels", "weights"))
        pre_idx = projection["pre_indices"]; pre_weights = projection["pre_weights"]
        pre_weight_total += np.bincount(owner_dense[pre_idx], weights=pre_weights, minlength=slot_count)
        post_weight_total += np.bincount(owner_dense[idx], weights=weights, minlength=slot_count)
        pre_rows_total += np.bincount(owner_dense[pre_idx], minlength=slot_count)
        post_rows_total += np.bincount(owner_dense[idx], minlength=slot_count)
        # Count unique (owner, RGB pixel), not repeated source-row projections.
        pairs = np.unique(np.column_stack((owner_dense[pre_idx], projection["pre_pixels"])), axis=0)
        pre_pixels_total += np.bincount(pairs[:, 0] if len(pairs) else np.empty(0, np.int64), minlength=slot_count)
        ci = projection["conflict_indices"]
        cpairs = np.unique(np.column_stack((owner_dense[ci], projection["conflict_pixels"])), axis=0)
        conflict_pixels_total += np.bincount(cpairs[:, 0] if len(cpairs) else np.empty(0, np.int64), minlength=slot_count)
        sampled = labels[t, xy[:, 1], xy[:, 0]]
        frame_diagnostics.append({"frame_id": fid, "pre_visible_rows": len(pre_idx),
            "retained_rows": len(idx), "pre_visible_unique_rgb_pixels": int(len(np.unique(projection["pre_pixels"]))),
            "conflict_unique_rgb_pixels": int(len(np.unique(projection["conflict_pixels"]))),
            "pre_weight": float(pre_weights.sum()), "post_weight": float(weights.sum())})
        for i in np.unique(own[idx]):
            if i == 0:
                continue
            select = own[idx] == i; rows_i = idx[select]; w = weights[select]
            labs = sampled[select]; W = float(w.sum())
            if not np.isfinite(W) or W <= 0:
                raise ContractError("Nonfinite or nonpositive effective evidence denominator")
            masses = {}; contributions = []
            for label in np.unique(labs):
                is_label = labs == label; weight = float(w[is_label].sum()); uid = lookup[str(int(label))]
                entity = entities.get(uid)
                name = "unknown"
                if (entity is not None and entity.get("status") == "target_verified"
                        and entity.get("scope") in ("whole", "surface")):
                    name = _normalize_name(entity.get("name", "unknown"))
                    if not name or name in ("unknown", "none", "uncertain"):
                        name = "unknown"
                masses[name] = masses.get(name, 0.) + weight / W
                if uid != "0":
                    covered[rows_i[is_label]] = True
                if name != "unknown":
                    named[rows_i[is_label]] = True
                else:
                    unknown[rows_i[is_label]] = True
                contributions.append({"label": int(label), "mask_uid": uid, "name": name,
                    "weight": weight, "mass": weight/W, "source_rows": int(is_label.sum()),
                    "status": entity.get("status") if entity else "background"})
            if not np.isclose(sum(masses.values()), 1., atol=1e-12, rtol=0):
                raise ContractError("Frame semantic mass not conserved")
            oid = "early:" + str(i) + ":" + fid
            obs = {"observation_id": oid, "proposal_id": str(i), "frame_id": fid,
                "view_group": t // 5, "group": t // 5, "rgb": str(Path(frame["rgb"]).resolve()),
                "rgb_sha256": sha256_file(frame["rgb"]), "mask": str(Path(row["mask_path"]).resolve()),
                "mask_sha256": row["mask_sha256"], "depth": str(Path(frame["depth"]).resolve()),
                "depth_sha256": sha256_file(frame["depth"]), "trace_label_asset": stage["labels"],
                "effective_weight": W, "weight": W, "visible_source_rows": int(select.sum()),
                "support_count": int(select.sum()),
                "box_xyxy": [int(xy[select, 0].min()), int(xy[select, 1].min()),
                    int(xy[select, 0].max()) + 1, int(xy[select, 1].max()) + 1],
                "class_mass": masses, "mask_contributions": contributions}
            observations[str(i)].append(obs)
            visible_frames[int(i)].append({"index": t, "group": t//5, "W": W,
                "mass": masses, "observation_id": oid})
    semantics = {}; diagnostics = {"frames": frame_diagnostics, "objects": {}}
    gate = spec["naming"]["development_acceptance"]
    thresholds = {key: float(value) for key, value in gate.items()}
    if any(not np.isfinite(value) or value < 0 for value in thresholds.values()):
        raise ContractError("Invalid naming acceptance threshold")
    for i in objects:
        pid = str(i); slot = owner_slots[i]; count = int(np.count_nonzero(own == i)); reps = {}
        for rec in visible_frames[i]:
            old = reps.get(rec["group"])
            if old is None or (-rec["W"], rec["index"]) < (-old["W"], old["index"]):
                reps[rec["group"]] = rec
        P = {}
        for rec in reps.values():
            for name, mass in rec["mass"].items():
                P[name] = P.get(name, 0.) + mass / len(reps)
        if P and not np.isclose(sum(P.values()), 1., atol=1e-12, rtol=0):
            raise ContractError("Group semantic mass not conserved")
        candidates = sorted(((mass, name) for name, mass in P.items() if name != "unknown"), reverse=True)
        best_mass, best_name = candidates[0] if candidates else (0., "unknown")
        runner = max([mass for name, mass in P.items() if name != best_name] or [0.])
        support_groups = sum(rec["mass"].get(best_name, 0.) > 0 for rec in reps.values()) if candidates else 0
        named_coverage = float(np.count_nonzero(named & (own == i)) / count)
        conflict_fraction = float(conflict_pixels_total[slot] / pre_pixels_total[slot]) if pre_pixels_total[slot] else 0.
        accepted = (bool(candidates) and support_groups >= thresholds["min_named_support_groups"]
            and best_mass >= thresholds["min_winner_mass"]
            and best_mass - runner >= thresholds["min_runner_up_margin"]
            and named_coverage >= thresholds["min_named_source_row_coverage"]
            and conflict_fraction <= thresholds["max_conflict_pixel_fraction"])
        refs = [rec["observation_id"] for rec in reps.values() if rec["mass"].get(best_name, 0.) > 0] if candidates else []
        semantics[pid] = {"name": best_name if accepted else "unknown",
            "name_status": "predicted" if accepted else ("ambiguous" if candidates else "unknown"),
            "provider": "early_entity_uid_depth_groupbudget_v1", "evidence_refs": refs,
            "candidate_name": best_name, "candidate_mass": best_mass,
            "class_mass": P, "policy_is_calibrated": False,
            "semantic_quality_verified": False,
            "reason": "fixed development support gates passed" if accepted else "insufficient or conflicting developmental evidence"}
        # Different entity UIDs with the same name in one region/frame are a diagnostic,
        # never an automatic merge or an independent proof of physical separation.
        same_name = []
        for obs in observations[pid]:
            by_name = {}
            for con in obs["mask_contributions"]:
                if con["name"] != "unknown":
                    by_name.setdefault(con["name"], []).append(con["mask_uid"])
            for name, uids in by_name.items():
                if len(set(uids)) > 1:
                    same_name.append({"frame_id": obs["frame_id"], "name": name, "mask_uids": sorted(set(uids))})
        diagnostics["objects"][pid] = {"source_rows": count,
            "mask_coverage": float(np.count_nonzero(covered & (own == i))/count),
            "named_evidence_coverage": named_coverage,
            "unknown_evidence_coverage": float(np.count_nonzero(unknown & (own == i))/count),
            "effective_view_groups": len(reps), "winner_support_groups": support_groups,
            "class_mass": P, "pre_dedup_weight": float(pre_weight_total[slot]),
            "post_dedup_weight": float(post_weight_total[slot]),
            "pre_dedup_rows": int(pre_rows_total[slot]), "post_dedup_rows": int(post_rows_total[slot]),
            "pre_visible_owner_rgb_pixels": int(pre_pixels_total[slot]),
            "conflict_owner_rgb_pixels": int(conflict_pixels_total[slot]),
            "conflict_pixel_fraction": conflict_fraction, "same_name_multiple_uid": same_name,
            "representative_observation_ids": [rec["observation_id"] for rec in reps.values()]}
    for frame in frames:
        for key in ("rgb", "depth", "pose"):
            assets.append(_asset(frame[key]))
    assets = _unique_assets(assets)
    manifest = {"schema": "realsg_early_entity_semantic_manifest_v1",
        "assets": assets, "build_frame_ids": [str(f["frame_id"]) for f in frames],
        "feature_spaces": {}, "execution_policy": spec, "execution_policy_sha256": json_sha(spec),
        "constraints": {"GT_used": False, "holdout_opened": False,
            "owner_modified": False, "source_modified": False},
        "lineage_manifest_sha256": sha256_file(trace_path),
        "owner_partition_sha256": json_sha(own.tolist()), "semantic_quality_verified": False}
    verify_assets(assets)
    return {"semantics": semantics, "features": {}, "observations": observations,
            "semantic_manifest": manifest, "diagnostics": diagnostics}


def _same_partition(frozen, actual, idmap):
    if set(idmap) != {str(i) for i in np.unique(frozen) if i > 0}:
        raise ContractError("Frozen partition proposal mapping differs")
    if not np.array_equal(frozen == 0, actual == 0):
        raise ContractError("Frozen residual partition changed")
    for pid, nid in idmap.items():
        if not np.array_equal(frozen == int(pid), actual == int(nid)):
            raise ContractError("Frozen object source-row partition changed")


def export_checked_scannet_sg(proposal_manifest, frozen_owner, sidecars, output_dir,
                              policy, native_readers=True):
    """Create a new geometry reference and semantic native export of one cut.

    The input proposals supply immutable geometry/provenance only. Mutually
    exclusive supports are reconstructed from frozen_owner and keyed by its
    region IDs. No old reference can accidentally constrain a different cut.
    """
    result = load_frontend_result(proposal_manifest)
    frozen = _owner(frozen_owner, len(result.points))
    spec, policy_path = _read(policy)
    if spec.get("schema") != "realsg_early_entity_execution_policy_v1":
        raise ContractError("Unknown early entity export policy")
    ownership = OwnershipPolicy(**spec["export"]["ownership_policy"])
    ownership.validate()
    out = Path(output_dir).expanduser().resolve()
    reference = out.with_name(out.name + ".geometry_reference")
    inputs_dir = out.with_name(out.name + ".inputs")
    if any(p.exists() for p in (out, reference, inputs_dir)):
        raise FileExistsError("Fresh output/reference/input directories required")
    supplied = copy.deepcopy(sidecars)
    if not all(isinstance(supplied.get(k), dict) for k in ("semantics", "features", "observations", "semantic_manifest")):
        raise ContractError("Missing early entity sidecar dictionaries")
    keys = {str(i) for i in np.unique(frozen) if i > 0}
    if any(set(supplied[field]) - keys for field in ("semantics", "features", "observations")):
        raise ContractError("Sidecar is not keyed by frozen proposal IDs")
    expected_partition = supplied["semantic_manifest"].get("owner_partition_sha256")
    if expected_partition is not None and expected_partition != json_sha(frozen.tolist()):
        raise ContractError("Sidecars belong to another frozen partition")
    external = supplied["semantic_manifest"].get("assets", [])
    verify_assets(external)
    metadata = copy.deepcopy(result.metadata)
    metadata["run_id"] += "/early_entity_uid_v1"
    source_assets = list(result.assets) + external
    if policy_path is not None:
        source_assets.append(_asset(policy_path, role="early_entity_execution_policy"))
    if isinstance(frozen_owner, (str, Path)):
        source_assets.append(_asset(frozen_owner, role="frozen_partition"))
    metadata["source_assets"] = _unique_assets(source_assets)
    manifest = {"schema_version": 1, "metadata": metadata,
        "source_geometry": next(a for a in result.assets if a["role"] == "source_geometry"),
        "proposals": [{"proposal_id": str(i), "point_indices": np.flatnonzero(frozen == i).tolist(),
            "score": 1., "provider": {"method": "frozen_early_entity_owner_partition",
                "score_semantics": "uniform nonoverlapping support; not confidence"}}
            for i in np.unique(frozen) if i > 0]}
    checked = load_frontend_result(manifest)
    actual, idmap, audit = resolve_ownership(checked, ownership)
    _same_partition(frozen, actual, idmap)
    inputs_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(inputs_dir/"frozen_owner.npz", owner=frozen)
    (inputs_dir/"proposal_manifest.json").write_bytes(canonical_bytes(manifest))
    frozen_assets = [_asset(inputs_dir/"frozen_owner.npz"), _asset(inputs_dir/"proposal_manifest.json")]
    for key in ("semantics", "features", "observations", "diagnostics"):
        if key in supplied:
            path = inputs_dir/(key + ".json"); path.write_bytes(canonical_bytes(supplied[key]))
            frozen_assets.append(_asset(path))
    supplied["semantic_manifest"]["assets"] = _unique_assets(external + frozen_assets)
    supplied["semantic_manifest"]["bridge"] = {"region_to_proposal": {pid: pid for pid in idmap},
        "proposal_to_native_id": idmap, "source_rows_preserved": True,
        "new_geometry_reference": str(reference), "ownership_audit": audit}
    sem_path = inputs_dir/"semantic_manifest.json"
    sem_path.write_bytes(canonical_bytes(supplied["semantic_manifest"]))

    def frozen_guard(stage):
        verify_assets(metadata["source_assets"] + frozen_assets)
        with np.load(stage/"source_geometry.npz", allow_pickle=False) as data:
            for key, expected in checked.source_arrays.items():
                if key not in data.files or not np.array_equal(data[key], expected):
                    raise ContractError("Bridge changed frozen source array: " + key)
        with np.load(stage/"ownership.npz", allow_pickle=False) as data:
            mapping = json.loads((stage/"id_map.json").read_text())["proposal_to_native_id"]
            _same_partition(frozen, data["owner"], mapping)
        return metadata["source_assets"] + frozen_assets

    export_native_frontend(checked, reference, policy=ownership, native_readers=native_readers,
                           prepublish_check=frozen_guard)
    return export_semantic_native_checked(checked.manifest, out, reference,
        inputs_dir/"semantics.json", inputs_dir/"features.json", inputs_dir/"observations.json",
        sem_path, policy=ownership, native_readers=native_readers)
