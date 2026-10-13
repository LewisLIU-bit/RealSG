"""Explicit offline evidence adapter for the final-residual admission prototype.

Reads a signed final measured-mask package, native original track observations,
and signed original PNG/depth/pose/raw SAM caches. No API, model, GT, scene
special case, pipeline replay, evaluator, full-peer score/core/expected input,
or old native_anchor_candidate import is used. This is not a replay callback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from final_residual_identity import admit_final_residuals, mask_sha256, publication_identity_plan


SCHEMA = "eviscene.final_residual_original_capture.v1"


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_file(record):
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise ValueError("Each cached input needs a path and SHA256")
    path = Path(record["path"])
    if not path.is_absolute() or not path.is_file() or sha_file(path) != record["sha256"]:
        raise ValueError("Signed cached input changed, is relative, or disappeared")
    return path


def native_frame_ids(tracks, native_keys, frame_ids):
    """Read only opaque local identity fields from cached native observations."""
    expected = np.full((len(native_keys), len(frame_ids)), -1, np.int32)
    index = {fid: i for i, fid in enumerate(frame_ids)}
    for row, key in enumerate(native_keys):
        if key not in tracks:
            raise ValueError("Final native row lacks its same-stage cached track")
        grouped = {}
        for observation in tracks[key].get("observations", []):
            fid = str(observation.get("frame_id", ""))
            local = int(observation.get("local_id", observation.get("frame_instance_id", -1)))
            if fid in index and local > 0:
                grouped.setdefault(fid, set()).add(local)
        for fid, values in grouped.items():
            if len(values) == 1:
                expected[row, index[fid]] = next(iter(values))
    return expected


def _intrinsic(value):
    matrix = np.asarray(value, float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1])
            or not np.allclose([matrix[0, 1], matrix[1, 0]], 0)):
        raise ValueError("Finite pinhole intrinsics with positive focal lengths required")
    return matrix


def project_original(points, pose, kd, kc, depth, depth_scale, height, width):
    """Measured depth visibility; same registered-camera convention as v19.

    The tolerance (.3 * (.025 + .01 * measured_z)) matches the existing cached
    research projection. Occluded/unknown points are not negative evidence.
    No mesh label propagation or self-generated geometry is used.
    """
    xyz, pose = np.asarray(points, float), np.asarray(pose, float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)
            or depth.ndim != 2 or not np.isfinite(depth_scale) or depth_scale <= 0):
        raise ValueError("Finite metric points, camera-to-world pose and scaled depth required")
    kd, kc = _intrinsic(kd), _intrinsic(kc)
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    indices = np.flatnonzero(camera[:, 2] > 0)
    local = camera[indices]
    uv = np.rint(local[:, :2] / local[:, 2, None] * [kc[0, 0], kc[1, 1]]
                 + [kc[0, 2], kc[1, 2]]).astype(np.int64)
    duv = np.rint(local[:, :2] / local[:, 2, None] * [kd[0, 0], kd[1, 1]]
                  + [kd[0, 2], kd[1, 2]]).astype(np.int64)
    valid = ((uv[:, 0] >= 0) & (uv[:, 1] >= 0)
             & (uv[:, 0] < width) & (uv[:, 1] < height)
             & (duv[:, 0] >= 0) & (duv[:, 1] >= 0)
             & (duv[:, 0] < depth.shape[1]) & (duv[:, 1] < depth.shape[0]))
    indices, uv, duv = indices[valid], uv[valid], duv[valid]
    measured = depth[duv[:, 1], duv[:, 0]].astype(float) / depth_scale
    accepted = ((measured > 0) & np.isfinite(measured)
                & (np.abs(camera[indices, 2] - measured) <= .3 * (.025 + .01 * measured)))
    return indices[accepted], uv[accepted]


def raw_whole_on_final_masks(packed, shape, uv, visible_indices, final_masks,
                             *, minimum_visible_points=32, containment=.8):
    """Explicit raw audit status distinguishes skipped rows from no shared whole."""
    packed, shape = np.asarray(packed), np.asarray(shape)
    masks = np.asarray(final_masks)
    if (shape.shape != (3,) or not np.issubdtype(shape.dtype, np.integer)
            or packed.dtype != np.uint8 or packed.ndim != 3
            or tuple(packed.shape[:2]) != tuple(shape[:2])
            or packed.shape[2] != (int(shape[2]) + 7) // 8
            or masks.ndim != 2 or masks.dtype != np.bool_
            or minimum_visible_points < 1 or not 0 < containment <= 1):
        raise ValueError("Original packed raw SAM geometry and final bool masks required")
    if (uv.shape != (len(visible_indices), 2) or np.any(uv < 0)
            or np.any(uv[:, 0] >= shape[2]) or np.any(uv[:, 1] >= shape[1])):
        raise ValueError("Raw original masks must share the PNG pixel coordinate system")
    contains = np.zeros((len(packed), len(masks)), bool)
    audited = np.zeros(len(masks), bool)
    for row, mask in enumerate(masks):
        local = np.flatnonzero(mask[visible_indices])
        if len(local) < minimum_visible_points:
            continue
        audited[row] = True
        pixels = uv[local]
        shifts = (7 - pixels[:, 0] % 8).astype(np.uint8)
        hits = (packed[:, pixels[:, 1], pixels[:, 0] // 8] >> shifts) & 1
        contains[:, row] = hits.sum(1) >= containment * len(local)
    relation = (contains.astype(np.int64).T @ contains.astype(np.int64)) > 0
    # Diagonals retain the fact that an actual raw mask supports that row.
    return relation, audited


def prepare(capture_path, destination):
    from PIL import Image

    capture_path, destination = Path(capture_path), Path(destination)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    required = {"schema", "coordinate_frame", "pose_convention", "rgb_depth_registered",
                "depth_scale", "intrinsics_depth", "intrinsics_color", "native_keys",
                "final_package", "native_tracks", "frames", "construction_contract"}
    if (set(capture) != required or capture["schema"] != SCHEMA
            or capture["coordinate_frame"] != "world_meters"
            or capture["pose_convention"] != "camera_to_world"
            or capture["rgb_depth_registered"] is not True
            or capture["construction_contract"] != dict(GT_used=False, new_API_calls=0,
                                                          training=False, original_cached_views=True)):
        raise ValueError("Explicit signed original-only metric capture contract required")
    kd, kc = _intrinsic(capture["intrinsics_depth"]), _intrinsic(capture["intrinsics_color"])
    scale = float(capture["depth_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Positive original depth scale required")
    package_path = verified_file(capture["final_package"])
    tracks_path = verified_file(capture["native_tracks"])
    with np.load(package_path, allow_pickle=False) as saved:
        if set(saved.files) != {"xyz", "native_masks", "final_residuals", "native_keys", "source_peer_indices"}:
            raise ValueError("Only exact final measured masks and row identity refs are allowed")
        xyz, native, residual = saved["xyz"].copy(), saved["native_masks"].copy(), saved["final_residuals"].copy()
        keys, peer_indices = saved["native_keys"].tolist(), saved["source_peer_indices"].copy()
    if (keys != capture["native_keys"] or len(set(keys)) != len(keys)
            or any(not isinstance(key, str) for key in keys)
            or native.dtype != np.bool_ or residual.dtype != np.bool_
            or native.shape != (len(keys), len(xyz)) or residual.ndim != 2
            or residual.shape[1] != len(xyz) or xyz.shape != (len(xyz), 3)
            or not len(xyz) or not np.isfinite(xyz).all()
            or peer_indices.shape != (len(residual),)
            or not np.issubdtype(peer_indices.dtype, np.integer)
            or np.any(peer_indices < 0) or len(np.unique(peer_indices)) != len(peer_indices)):
        raise ValueError("Final measured-domain package or identity row references differ")
    frames = capture["frames"]
    if not isinstance(frames, list) or not frames:
        raise ValueError("At least one signed original frame is required")
    frame_ids = [row.get("frame_id") for row in frames]
    if (not isinstance(frames, list) or len(set(frame_ids)) != len(frame_ids)
            or any(not isinstance(fid, str) or not fid for fid in frame_ids)
            or any(set(row) != {"frame_id", "pose", "depth", "original_mask", "raw_mask_cache"}
                   for row in frames)):
        raise ValueError("Unique original frame IDs and signed original image inputs required")
    verified = [{field: verified_file(row[field]) for field in ["pose", "depth", "original_mask", "raw_mask_cache"]}
                for row in frames]
    expected_native = native_frame_ids(json.loads(tracks_path.read_text(encoding="utf-8")), keys, frame_ids)
    all_masks = np.concatenate([native, residual])
    centers = np.zeros((len(frames), 3), float)
    raw = np.zeros((len(frames), len(all_masks), len(all_masks)), bool)
    audited = np.zeros((len(frames), len(all_masks)), bool)
    # Refuse replacing a prior candidate/evidence result. The temporary dense
    # labels use disk instead of forcing F*N int32 into RAM (010 ~965 MB).
    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="original_final_labels_", dir=destination) as temporary:
        labels_path = Path(temporary) / "visible_labels.npy"
        labels = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.int32,
                                          shape=(len(frames), len(xyz)))
        labels[:] = -1
        for frame, paths in enumerate(verified):
            pose = np.loadtxt(paths["pose"])
            with Image.open(paths["depth"]) as image:
                depth = np.asarray(image).copy()
            with Image.open(paths["original_mask"]) as image:
                image_labels = np.asarray(image).copy()
            if (image_labels.ndim != 2 or not np.issubdtype(image_labels.dtype, np.integer)
                    or np.any(image_labels < 0) or np.any(image_labels > np.iinfo(np.int32).max)):
                raise ValueError("Original PNG needs nonnegative opaque integer frame-local IDs")
            visible, uv = project_original(xyz, pose, kd, kc, depth, scale, *image_labels.shape)
            labels[frame, visible] = image_labels[uv[:, 1], uv[:, 0]]
            centers[frame] = pose[:3, 3]
            with np.load(paths["raw_mask_cache"], allow_pickle=False) as saved:
                if not {"packed_masks", "shape"}.issubset(saved.files):
                    raise ValueError("Original cached raw SAM packed masks are missing")
                if tuple(saved["shape"][1:]) != image_labels.shape:
                    raise ValueError("Original raw SAM and PNG pixel grids differ")
                raw[frame], audited[frame] = raw_whole_on_final_masks(
                    saved["packed_masks"], saved["shape"], uv, visible, all_masks)
        labels.flush()
        result, audit = admit_final_residuals(native, residual, labels, expected_native,
                                             centers, raw, audited)
        del labels  # Close Windows mmap before its temporary directory is removed.
    for row in frames:
        for field in ["pose", "depth", "original_mask", "raw_mask_cache"]:
            verified_file(row[field])
    verified_file(capture["native_tracks"])
    verified_file(capture["final_package"])
    output_path = destination / "final_residual_identity.npz"
    np.savez_compressed(output_path, **result, native_keys=np.asarray(keys, str),
                        source_peer_indices=peer_indices,
                        native_expected=expected_native, camera_centers=centers,
                        raw_whole_relation=raw, raw_audited=audited)
    plan = publication_identity_plan(result, audit, keys, peer_indices)
    plan_path = destination / "publication_identity_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    receipt = dict(complete=True, schema=SCHEMA, capture_sha256=sha_file(capture_path),
                   capture_path=str(capture_path.resolve()),
                   final_package=capture["final_package"], native_tracks=capture["native_tracks"],
                   frames=frames, native_keys=keys, frame_ids=frame_ids,
                   final_native_masks_sha256=mask_sha256(native),
                   final_residual_masks_sha256=mask_sha256(residual),
                   output_sha256=sha_file(output_path),
                   publication_identity_plan_sha256=sha_file(plan_path),
                   helper_sha256=sha_file(Path(__file__).with_name("final_residual_identity.py")),
                   adapter_sha256=sha_file(__file__), audit=audit,
                   GT_used=False, new_API_calls=0, training=False, generated_points=0,
                   source_scores_consumed=False, full_peer_evidence_consumed=False,
                   full_geometry_replay=False, new_graph_nodes_published=False,
                   production_registered=False)
    (destination / "final_residual_identity_receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, help="Signed exact-final-package/original-view JSON")
    parser.add_argument("--output", required=True, help="New isolated directory; existing directories refused")
    args = parser.parse_args()
    receipt = prepare(args.capture, args.output)
    print(json.dumps(dict(complete=receipt["complete"], full_geometry_replay=False,
                          fresh_residual_indices=receipt["audit"]["fresh_residual_indices"])))


if __name__ == "__main__":
    main()
