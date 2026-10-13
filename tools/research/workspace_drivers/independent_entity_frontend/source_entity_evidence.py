"""Bind independent frozen 2D entities to exact FINAL measured mask rows.

This is evidence preparation only. It creates no object, graph, AP or 3D point.
Exclusive CropFormer output is separate from pre-exclusion raw SAM evidence.
Co-visible model entities alone do not veto a shared original SAM whole.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from entity_cache import (CONTRACT, file_record, pixel_labels, read_cache,
                          sha_json, verified_file)
from cache_frozen_cropformer import verify_model


SCHEMA = "eviscene.independent_entity_final_capture.v1"


def mask_sha256(masks):
    masks = np.asarray(masks)
    if masks.ndim != 2 or masks.dtype != np.bool_:
        raise ValueError("Final measured masks must be two-dimensional bool rows")
    return hashlib.sha256(np.ascontiguousarray(masks).tobytes()).hexdigest()


def array_sha256(value):
    """Same canonical dtype/shape/bytes digest as the pure bundle, streamed."""
    value = np.ascontiguousarray(value)
    prefix = json.dumps([value.dtype.str, list(value.shape)], separators=(",", ":")).encode()
    digest = hashlib.sha256(prefix)
    raw = memoryview(value).cast("B")
    for start in range(0, len(raw), 8 * 1024 * 1024):
        digest.update(raw[start:start + 8 * 1024 * 1024])
    return digest.hexdigest()


def point_observation_row(point_count, visible_indices, uv, source_masks):
    """-1 unknown; otherwise exact original pixel and frozen image-local ID."""
    visible_indices, uv = np.asarray(visible_indices), np.asarray(uv)
    if (point_count < 1 or visible_indices.ndim != 1
            or not np.issubdtype(visible_indices.dtype, np.integer)
            or np.any(visible_indices < 0) or np.any(visible_indices >= point_count)
            or len(np.unique(visible_indices)) != len(visible_indices)):
        raise ValueError("Unique visible measured-domain indices required")
    ids = pixel_labels(source_masks, uv)
    if len(ids) != len(visible_indices):
        raise ValueError("Aligned actual RGB pixels and visible measured points required")
    labels = np.full(point_count, -1, np.int32)
    pixels = np.full(point_count, -1, np.int64)
    labels[visible_indices] = ids
    pixels[visible_indices] = uv[:, 1] * source_masks.shape[2] + uv[:, 0]
    return labels, pixels


def intrinsic(value):
    matrix = np.asarray(value, float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1])
            or not np.allclose([matrix[0, 1], matrix[1, 0]], 0)):
        raise ValueError("Explicit finite pinhole intrinsics required")
    return matrix


def project_measured_pixels(xyz, pose, kd, kc, depth, depth_scale, image_shape):
    """Positive original-depth visibility only; unknown and occluded abstain."""
    xyz, pose, depth = np.asarray(xyz, float), np.asarray(pose, float), np.asarray(depth)
    kd, kc = intrinsic(kd), intrinsic(kc)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)
            or depth.ndim != 2 or not np.isfinite(depth_scale) or depth_scale <= 0
            or len(image_shape) != 2 or any(value < 1 for value in image_shape)):
        raise ValueError("Finite metric points, camera-to-world pose and original scaled depth required")
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    indices = np.flatnonzero(camera[:, 2] > 0)
    local = camera[indices]
    uv = np.rint(local[:, :2] / local[:, 2, None] * [kc[0, 0], kc[1, 1]]
                 + [kc[0, 2], kc[1, 2]]).astype(np.int64)
    duv = np.rint(local[:, :2] / local[:, 2, None] * [kd[0, 0], kd[1, 1]]
                  + [kd[0, 2], kd[1, 2]]).astype(np.int64)
    valid = ((uv[:, 0] >= 0) & (uv[:, 1] >= 0)
             & (uv[:, 0] < image_shape[1]) & (uv[:, 1] < image_shape[0])
             & (duv[:, 0] >= 0) & (duv[:, 1] >= 0)
             & (duv[:, 0] < depth.shape[1]) & (duv[:, 1] < depth.shape[0]))
    indices, uv, duv = indices[valid], uv[valid], duv[valid]
    measured = depth[duv[:, 1], duv[:, 0]].astype(float) / depth_scale
    accepted = ((measured > 0) & np.isfinite(measured)
                & (np.abs(camera[indices, 2] - measured) <= .3 * (.025 + .01 * measured)))
    return indices[accepted], uv[accepted]


def frame_entity_support(final_masks, visible_indices, uv, source_masks,
                         *, minimum_unique_pixels=16, identity_fraction=.7):
    """Actual original pixels, not duplicated projected vertices, count as support."""
    final_masks, visible_indices, uv = (np.asarray(final_masks),
                                       np.asarray(visible_indices), np.asarray(uv))
    if (final_masks.ndim != 2 or final_masks.dtype != np.bool_
            or visible_indices.ndim != 1 or uv.shape != (len(visible_indices), 2)
            or not np.issubdtype(visible_indices.dtype, np.integer)
            or np.any(visible_indices < 0) or np.any(visible_indices >= final_masks.shape[1])
            or minimum_unique_pixels < 1 or not 0 < identity_fraction <= 1):
        raise ValueError("Exact-final measured masks and aligned original-pixel projections required")
    labels = pixel_labels(source_masks, uv)
    dominant = np.full(len(final_masks), -1, np.int32)
    visible_counts = np.zeros(len(final_masks), np.int64)
    assigned_counts = np.zeros(len(final_masks), np.int64)
    for row, mask in enumerate(final_masks):
        local = np.flatnonzero(mask[visible_indices])
        # Repeated mesh vertices that hit one RGB pixel provide only one image observation.
        _, unique_positions = np.unique(uv[local], axis=0, return_index=True)
        values = labels[local[unique_positions]]
        visible_counts[row] = len(values)
        assigned_counts[row] = np.count_nonzero(values > 0)
        ids, counts = np.unique(values[values > 0], return_counts=True)
        if len(ids):
            maximum = counts.max()
            if (maximum >= minimum_unique_pixels and maximum >= identity_fraction * len(values)
                    and np.count_nonzero(counts >= minimum_unique_pixels) == 1
                    and np.count_nonzero(counts == maximum) == 1):
                dominant[row] = ids[np.argmax(counts)]
    positive = dominant > 0
    common = positive[:, None] & positive[None, :] & (dominant[:, None] == dominant[None, :])
    distinct = positive[:, None] & positive[None, :] & (dominant[:, None] != dominant[None, :])
    return dict(dominant_local_entity=dominant, visible_unique_pixels=visible_counts,
                assigned_unique_pixels=assigned_counts,
                same_independent_source_entity=common,
                distinct_independent_source_entities=distinct)


def prepare(capture_path, destination, persist_visible_labels=False):
    from PIL import Image

    capture_path, destination = Path(capture_path), Path(destination)
    capture_record = file_record(capture_path)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    required = {"schema", "coordinate_frame", "pose_convention", "rgb_depth_registered",
                "depth_scale", "intrinsics_depth", "intrinsics_color", "final_package",
                "frames", "construction_contract"}
    if (set(capture) != required or capture["schema"] != SCHEMA
            or capture["coordinate_frame"] != "world_meters"
            or capture["pose_convention"] != "camera_to_world"
            or capture["rgb_depth_registered"] is not True
            or capture["construction_contract"] != CONTRACT):
        raise ValueError("Signed original registered RGBD and exact-final measured package required")
    kd, kc = intrinsic(capture["intrinsics_depth"]), intrinsic(capture["intrinsics_color"])
    package = verified_file(capture["final_package"])
    with np.load(package, allow_pickle=False) as saved:
        if set(saved.files) != {"xyz", "native_masks", "final_residuals", "native_keys", "source_peer_indices"}:
            raise ValueError("Exact final native/residual package contract required")
        xyz, native, residual = saved["xyz"].copy(), saved["native_masks"].copy(), saved["final_residuals"].copy()
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all()
            or native.ndim != 2 or residual.ndim != 2
            or native.dtype != np.bool_ or residual.dtype != np.bool_
            or native.shape[1] != len(xyz) or residual.shape[1] != len(xyz)
            or np.any(native.sum(0) + residual.sum(0) > 1)):
        raise ValueError("Final native/residual masks must be exclusive measured-domain rows")
    all_masks = np.concatenate([native, residual])
    frames = capture["frames"]
    if (not isinstance(frames, list) or not frames
            or any(set(frame) != {"frame_id", "original_rgb", "pose", "depth", "entity_receipt"}
                   for frame in frames)
            or any(not isinstance(frame["frame_id"], str) or not frame["frame_id"] for frame in frames)
            or len({frame["frame_id"] for frame in frames}) != len(frames)):
        raise ValueError("Unique original frame IDs and explicitly signed cache/RGBD required")
    destination.mkdir(parents=True, exist_ok=False)
    labels_disk = pixels_disk = None
    if persist_visible_labels:
        labels_disk = np.lib.format.open_memmap(destination / "visible_labels.incomplete.npy",
                                               mode="w+", dtype=np.int32, shape=(len(frames), len(xyz)))
        pixels_disk = np.lib.format.open_memmap(destination / "pixel_ids.incomplete.npy",
                                               mode="w+", dtype=np.int64, shape=(len(frames), len(xyz)))
        labels_disk[:] = -1; pixels_disk[:] = -1
    centers, rows, model_signature = [], [], None
    for frame_number, frame in enumerate(frames):
        original_rgb = verified_file(frame["original_rgb"])
        pose_path, depth_path = verified_file(frame["pose"]), verified_file(frame["depth"])
        cached, receipt = read_cache(verified_file(frame["entity_receipt"]),
                                     expected_rgb=frame["original_rgb"],
                                     expected_model_signature=model_signature)
        if receipt["frame_id"] != frame["frame_id"]:
            raise ValueError("Entity cache and original frame identity differ")
        if model_signature is None:
            verify_model(receipt["model_record"])
        model_signature = receipt["model_record"]["model_signature"]
        pose = np.loadtxt(pose_path)
        with Image.open(depth_path) as image:
            depth = np.asarray(image).copy()
        with Image.open(original_rgb) as image:
            if list(image.size[::-1]) != receipt["image_shape"]:
                raise ValueError("Signed original RGB and output pixel grids differ")
        visible, uv = project_measured_pixels(xyz, pose, kd, kc, depth,
                                              capture["depth_scale"], receipt["image_shape"])
        rows.append(frame_entity_support(all_masks, visible, uv, cached["masks"]))
        if persist_visible_labels:
            labels_disk[frame_number], pixels_disk[frame_number] = point_observation_row(
                len(xyz), visible, uv, cached["masks"])
        centers.append(pose[:3, 3])
    centers = np.asarray(centers)
    independent = np.linalg.norm(centers[:, None] - centers[None, :], axis=2) >= .15
    np.fill_diagonal(independent, False)
    output = destination / "independent_entity_final_evidence.npz"
    np.savez_compressed(output, **{key: np.stack([row[key] for row in rows]) for key in rows[0]},
                        camera_centers=centers, independent_camera_views=independent,
                        frame_ids=np.asarray([frame["frame_id"] for frame in frames], str))
    verified_file(capture["final_package"])
    verified_file(capture_record)
    verify_model(receipt["model_record"])
    for frame in frames:
        for key in ["original_rgb", "pose", "depth", "entity_receipt"]:
            verified_file(frame[key])
    source_binding = None
    labels_record = pixels_record = None
    if persist_visible_labels:
        labels_disk.flush(); pixels_disk.flush()
        source_binding = dict(schema="eviscene.original_entity_point_evidence.v1", source="independent",
                              measured_domain_sha256=array_sha256(xyz),
                              labels_sha256=array_sha256(labels_disk),
                              pixel_ids_sha256=array_sha256(pixels_disk),
                              camera_centers_sha256=array_sha256(np.asarray(centers, np.float64)),
                              model_signature=model_signature,
                              frames=[dict(frame_id=frame["frame_id"], rgb_sha256=frame["original_rgb"]["sha256"],
                                           pose_sha256=frame["pose"]["sha256"], depth_sha256=frame["depth"]["sha256"],
                                           source_cache_sha256=frame["entity_receipt"]["sha256"]) for frame in frames],
                              original_views=True, full_model_image_forward=True, frozen_source=True,
                              GT_used=False, new_API_calls=0, training=False)
        source_binding["signature"] = hashlib.sha256(json.dumps(
            source_binding, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        del labels_disk, pixels_disk
        (destination / "visible_labels.incomplete.npy").rename(destination / "visible_labels.npy")
        (destination / "pixel_ids.incomplete.npy").rename(destination / "pixel_ids.npy")
        labels_record, pixels_record = file_record(destination / "visible_labels.npy"), file_record(destination / "pixel_ids.npy")
    receipt = dict(schema="eviscene.independent_entity_final_evidence.v1", complete=True,
                   capture=capture_record, final_package=capture["final_package"],
                   final_native_masks_sha256=mask_sha256(native),
                   final_residual_masks_sha256=mask_sha256(residual),
                   independent_model_signature=model_signature, frames=frames,
                   native_rows=len(native), residual_rows=len(residual),
                   minimum_unique_pixels_per_view=16, minimum_identity_fraction=.7,
                   minimum_camera_baseline_m=.15,
                   score_consumed=False, semantic_labels_consumed=False,
                   features_consumed=False, local_ids_are_temporal_identities=False,
                   crops_are_independent_views=False,
                   source_relation_kind="postprocessed_exclusive_frozen_model_entities",
                   can_prove_no_common_original_raw_whole=False,
                   original_SAM_common_whole_is_not_overridden=True,
                   requires_revalidation_after_any_final_mask_mutation=True,
                   missing_entity_is_negative_evidence=False,
                   new_graph_nodes_published=False, generated_points=0,
                   model_inference=False, scene_AP_computed=False,
                   point_evidence_binding=source_binding, visible_labels=labels_record, pixel_ids=pixels_record,
                   construction_contract=CONTRACT, output=file_record(output),
                   evidence_adapter=file_record(__file__), cache_adapter=file_record(Path(__file__).with_name("entity_cache.py")))
    receipt["evidence_signature"] = sha_json(receipt)
    (destination / "independent_entity_final_evidence.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--persist-visible-labels", action="store_true",
                        help="Signed int32 labels/int64 original pixel IDs on disk for coherent bundle")
    args = parser.parse_args()
    print(json.dumps(prepare(args.capture, args.output, args.persist_visible_labels), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
