"""New v2-only source evidence adapter; existing frozen bundle readers unchanged.

Consumes complete uniform v2 indexes and exact final measured masks. Original
RGB/depth/pose determine all labels/pixels; no score/feature/GT/graph creation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cache_fullshape_v2 import validate_index, verify_descriptor
from entity_cache import CONTRACT, file_record, sha_json, verified_file
from entity_cache_v2 import read_cache
from source_entity_evidence import (array_sha256, frame_entity_support, intrinsic,
                                    mask_sha256, point_observation_row, project_measured_pixels)


SCHEMA = "eviscene.independent_entity_final_capture.v2"


def prepare(capture_path, destination):
    from PIL import Image

    capture_record = file_record(capture_path)
    capture = json.loads(Path(capture_path).read_text())
    required = {"schema", "coordinate_frame", "pose_convention", "rgb_depth_registered",
                "depth_scale", "intrinsics_depth", "intrinsics_color", "final_package",
                "frames", "construction_contract", "v2_cache_index"}
    if (set(capture) != required or capture["schema"] != SCHEMA
            or capture["coordinate_frame"] != "world_meters"
            or capture["pose_convention"] != "camera_to_world"
            or capture["rgb_depth_registered"] is not True
            or capture["construction_contract"] != CONTRACT):
        raise ValueError("Signed exact-final registered original RGBD v2 capture required")
    index_path = verified_file(capture["v2_cache_index"])
    validate_index(index_path)
    index = json.loads(index_path.read_text())
    if index["capture_scope"] != "all_original_frames":
        raise ValueError("A pilot/subset cache cannot be used as complete v2 scene evidence")
    model = index["model_record"]
    package = verified_file(capture["final_package"])
    with np.load(package, allow_pickle=False) as saved:
        if set(saved.files) != {"xyz", "native_masks", "final_residuals", "native_keys", "source_peer_indices"}:
            raise ValueError("Exact final native/residual measured package required")
        xyz, native, residual = saved["xyz"].copy(), saved["native_masks"].copy(), saved["final_residuals"].copy()
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all()
            or native.ndim != 2 or residual.ndim != 2
            or native.dtype != np.bool_ or residual.dtype != np.bool_
            or native.shape[1] != len(xyz) or residual.shape[1] != len(xyz)
            or np.any(native.sum(0) + residual.sum(0) > 1)):
        raise ValueError("Final exact measured masks must be exclusive")
    frames = capture["frames"]
    if (not isinstance(frames, list) or not frames
            or any(set(frame) != {"frame_id", "original_rgb", "pose", "depth", "entity_receipt"} for frame in frames)
            or [frame["frame_id"] for frame in frames] != [row["frame_id"] for row in index["frames"]]
            or any(frame["entity_receipt"] != row["receipt"] for frame, row in zip(frames, index["frames"]))):
        raise ValueError("All and only declared v2 originals must appear once in frozen order")
    kd, kc = intrinsic(capture["intrinsics_depth"]), intrinsic(capture["intrinsics_color"])
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    labels_path, pixels_path = destination / "visible_labels.incomplete.npy", destination / "pixel_ids.incomplete.npy"
    labels = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.int32, shape=(len(frames), len(xyz)))
    pixels = np.lib.format.open_memmap(pixels_path, mode="w+", dtype=np.int64, shape=(len(frames), len(xyz)))
    labels[:] = -1; pixels[:] = -1
    all_masks = np.concatenate([native, residual])
    centers, statistics = [], []
    for number, frame in enumerate(frames):
        cached, receipt = read_cache(verified_file(frame["entity_receipt"]), expected_rgb=frame["original_rgb"],
                                     expected_model_signature=model["model_signature"])
        pose = np.loadtxt(verified_file(frame["pose"]))
        with Image.open(verified_file(frame["depth"])) as image:
            depth = np.asarray(image).copy()
        with Image.open(verified_file(frame["original_rgb"])) as image:
            if list(image.size[::-1]) != receipt["image_shape"]:
                raise ValueError("Actual v2 output and original RGB pixel coordinates differ")
        visible, uv = project_measured_pixels(xyz, pose, kd, kc, depth,
                                              capture["depth_scale"], receipt["image_shape"])
        labels[number], pixels[number] = point_observation_row(len(xyz), visible, uv, cached["masks"])
        statistics.append(frame_entity_support(all_masks, visible, uv, cached["masks"]))
        centers.append(pose[:3, 3])
    centers = np.asarray(centers, np.float64)
    labels.flush(); pixels.flush()
    binding = dict(schema="eviscene.original_entity_point_evidence.v1", source="independent",
                   measured_domain_sha256=array_sha256(xyz), labels_sha256=array_sha256(labels),
                   pixel_ids_sha256=array_sha256(pixels), camera_centers_sha256=array_sha256(centers),
                   model_signature=model["model_signature"],
                   frames=[dict(frame_id=frame["frame_id"], rgb_sha256=frame["original_rgb"]["sha256"],
                                pose_sha256=frame["pose"]["sha256"], depth_sha256=frame["depth"]["sha256"],
                                source_cache_sha256=frame["entity_receipt"]["sha256"]) for frame in frames],
                   original_views=True, full_model_image_forward=True, frozen_source=True,
                   GT_used=False, new_API_calls=0, training=False)
    binding["signature"] = hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    del labels, pixels
    labels_path.rename(destination / "visible_labels.npy"); pixels_path.rename(destination / "pixel_ids.npy")
    stats_path = destination / "original_entity_statistics.npz"
    np.savez_compressed(stats_path, **{key: np.stack([row[key] for row in statistics]) for key in statistics[0]},
                        camera_centers=centers)
    verified_file(capture_record); verified_file(capture["final_package"]); verified_file(capture["v2_cache_index"])
    verify_descriptor(model)
    for frame in frames:
        for key in ["original_rgb", "pose", "depth", "entity_receipt"]:
            verified_file(frame[key])
    receipt = dict(schema="eviscene.independent_entity_final_evidence.v2", complete=True,
                   capture=capture_record, final_package=capture["final_package"],
                   v2_cache_index=capture["v2_cache_index"], point_evidence_binding=binding,
                   final_native_masks_sha256=mask_sha256(native), final_residual_masks_sha256=mask_sha256(residual),
                   visible_labels=file_record(destination / "visible_labels.npy"),
                   pixel_ids=file_record(destination / "pixel_ids.npy"), statistics=file_record(stats_path),
                   v1_cache_relabelled=False, mixed_v1_v2_frames=False,
                   scores_consumed=False, features_consumed=False, class_labels_consumed=False,
                   original_SAM_common_whole_is_not_overridden=True,
                   can_prove_no_common_original_raw_whole=False,
                   missing_source_entity_is_negative=False,
                   revalidation_required_after_any_final_mask_mutation=True,
                   new_graph_nodes_published=False, model_inference=False, scene_AP_computed=False,
                   construction_contract=CONTRACT, adapter=file_record(__file__),
                   projection_helpers=file_record(Path(__file__).with_name("source_entity_evidence.py")))
    receipt["signature"] = sha_json(receipt)
    (destination / "source_entity_evidence_v2.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True); parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.capture, args.output), indent=2))
