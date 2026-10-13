"""Verify existing registered RGB-D against same-camera raw rendered inputs.

Independent input audit only: no semantic/instance labels, GT boxes, model,
network, construction, evaluation or alteration of frozen inputs. This mirrors
the signed existing export's RGB/depth/pose conversion on original render files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def signed(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def verify(path, digest):
    if sha(path) != digest:
        raise ValueError("Frozen input/source changed: " + str(path))


def hdf(path):
    import h5py
    with h5py.File(path, "r") as handle:
        return np.asarray(handle["dataset"])


def reproduce_rgb_depth(color, distance, z_ratio):
    brightness = color @ np.array([.3, .59, .11])
    percentile = np.percentile(brightness[np.isfinite(brightness) & (brightness > 0)], 90)
    rgb = np.clip(np.maximum(color * (.8**2.2 / max(percentile, 1e-8)), 0)**(1 / 2.2), 0, 1)
    rgb = np.round(rgb * 255).astype(np.uint8)
    z = distance * z_ratio
    valid = np.isfinite(z) & (z > 0) & (z < 65.535)
    depth = np.where(valid, np.round(np.nan_to_num(z) * 1000), 0).astype(np.uint16)
    return rgb, depth


def prepare(manifest_path, expected_manifest_sha, native, exporter, expected_exporter_sha, output):
    import cv2

    verify(manifest_path, expected_manifest_sha)
    verify(exporter, expected_exporter_sha)
    manifest_record = dict(path=str(manifest_path), sha256=expected_manifest_sha)
    exporter_record = dict(path=str(exporter), sha256=expected_exporter_sha)
    verifier_record = signed(__file__)
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("format") != "scannet_sg_input" or manifest.get("pose_convention") != "T_world_from_camera"
            or manifest.get("length_unit") != "meter" or manifest.get("depth_type") != "optical_axis_z"
            or manifest.get("depth_scale") != 1000 or not manifest.get("frames")):
        raise ValueError("Existing meter/optical-axis rendered capture required")
    frame_ids = [row["frame_id"] for row in manifest["frames"]]
    if len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Duplicate originals")
    info_path = (manifest_path.parent / manifest["camera_info"]).resolve()
    camera_metadata = native / "metadata_camera_parameters.csv"
    source_scene_metadata = native / "_detail/metadata_scene.csv"
    camera_metadata_record = signed(camera_metadata)
    source_scene_metadata_record = signed(source_scene_metadata)
    camera_info_record = signed(info_path)
    matched = [row for row in csv.DictReader(camera_metadata.open()) if row["scene_name"] == manifest["scene_id"]]
    if len(matched) != 1:
        raise ValueError("Unique rendered camera metadata row required")
    camera_row = matched[0]
    width, height = (int(float(camera_row[k])) for k in ["settings_output_img_width", "settings_output_img_height"])
    projection = np.array([float(camera_row[f"M_proj_{i}{j}"]) for i in range(4) for j in range(4)]).reshape(4, 4)
    if abs(projection[0, 1]) + abs(projection[1, 0]) > 1e-8:
        raise ValueError("Skewed source camera needs a different calibrated adapter")
    fx, fy = projection[0, 0] * width / 2, projection[1, 1] * height / 2
    cx, cy = (width * (1 - projection[0, 2]) - 1) / 2, (height * (1 + projection[1, 2]) - 1) / 2
    intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    info = {}
    for line in info_path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()
    for key in ["m_calibrationColorIntrinsic", "m_calibrationDepthIntrinsic"]:
        values = np.fromstring(info[key], sep=" ")
        matrix = values.reshape(4, 4)[:3, :3] if values.size == 16 else values.reshape(3, 3)
        if not np.array_equal(matrix, intrinsic):
            raise ValueError("Frozen color/depth intrinsics differ from the reproduced shared camera")
    if float(info["m_depthShift"]) != 1000:
        raise ValueError("Frozen depth units differ from reproduced export")
    rays = np.array([float(camera_row[f"M_cam_from_uv_{i}{j}"]) for i in range(3) for j in range(3)]).reshape(3, 3)
    uu, vv = np.meshgrid(np.linspace(-1 + 1 / width, 1 - 1 / width, width),
                         np.linspace(1 - 1 / height, -1 + 1 / height, height))
    directions = np.stack([uu, vv, np.ones_like(uu)], axis=-1) @ rays.T
    z_ratio = np.abs(directions[..., 2]) / np.linalg.norm(directions, axis=-1)
    scene_rows = list(csv.DictReader(source_scene_metadata.read_text().splitlines()))
    scale = (float(scene_rows[0]["meters_per_asset_unit"]) if "meters_per_asset_unit" in scene_rows[0]
             else float(next(row["parameter_value"] for row in scene_rows if row["parameter_name"] == "meters_per_asset_unit")))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Positive original render asset scale required")
    inputs = dict(manifest=manifest_record, camera_info=camera_info_record, exporter=exporter_record,
                  camera_metadata=camera_metadata_record, source_scene_metadata=source_scene_metadata_record)
    poses = {}
    for camera in sorted({row["source_camera"] for row in manifest["frames"]}):
        if not isinstance(camera, str) or not camera or Path(camera).name != camera:
            raise ValueError("Unsafe source camera")
        files = {k: native / f"_detail/{camera}/camera_keyframe_{k}.hdf5"
                 for k in ["positions", "orientations", "frame_indices"]}
        records = {key: signed(path) for key, path in files.items() if path.exists()}
        positions, rotations = hdf(files["positions"]), hdf(files["orientations"])
        indices = (hdf(files["frame_indices"]).reshape(-1).astype(int) if files["frame_indices"].exists()
                   else np.arange(len(positions)))
        if len(positions) != len(rotations) or len(indices) != len(positions) or len(np.unique(indices)) != len(indices):
            raise ValueError("Source pose frames are not uniquely aligned")
        poses[camera] = {int(i): (p, r) for i, p, r in zip(indices, positions, rotations)}
        for key, path in files.items():
            if path.exists():
                inputs[f"source_camera_{camera}_{key}"] = records[key]
    rows = []
    for offset, frame in enumerate(manifest["frames"]):
        camera, index = frame["source_camera"], int(frame["source_camera_frame"])
        color_path = native / f"images/scene_{camera}_final_hdf5/frame.{index:04d}.color.hdf5"
        distance_path = native / f"images/scene_{camera}_geometry_hdf5/frame.{index:04d}.depth_meters.hdf5"
        color_record, distance_record = signed(color_path), signed(distance_path)
        color, distance = hdf(color_path), hdf(distance_path)
        if color.shape != (height, width, 3) or distance.shape != (height, width):
            raise ValueError("Same-camera original render grids differ")
        rgb, depth = reproduce_rgb_depth(color, distance, z_ratio)
        paths = {key: (manifest_path.parent / frame[key]).resolve() for key in ["rgb", "depth", "pose"]}
        frame_records = {key: signed(path) for key, path in paths.items()}
        cached_rgb, cached_depth = cv2.imread(str(paths["rgb"])), cv2.imread(str(paths["depth"]), cv2.IMREAD_UNCHANGED)
        position, rotation = poses[camera][index]
        pose = np.eye(4)
        pose[:3, :3] = rotation @ np.diag([1, -1, -1])
        pose[:3, 3] = position * scale
        serial = io.StringIO()
        np.savetxt(serial, pose, fmt="%.10f")
        rounded_pose = np.loadtxt(io.StringIO(serial.getvalue()))
        exact = dict(rgb_exact=cached_rgb is not None and np.array_equal(cached_rgb[..., ::-1], rgb),
                     depth_exact=cached_depth is not None and np.array_equal(cached_depth, depth),
                     pose_exact=np.array_equal(np.loadtxt(paths["pose"]), rounded_pose))
        if not all(exact.values()):
            raise ValueError("Frozen same-camera export did not reproduce exactly: " + frame["frame_id"] + " " + str(exact))
        rows.append(dict(frame_id=frame["frame_id"], **frame_records, **exact,
                         source_camera=camera, source_camera_frame=index,
                         raw_render_rgb=color_record, raw_render_distance=distance_record))
        print("RENDER_REGISTRATION_VERIFIED", offset + 1, "/", len(frame_ids), frame["frame_id"], flush=True)
    for record in list(inputs.values()) + [record for row in rows for record in row.values()
                                          if isinstance(record, dict) and set(record) == {"path", "sha256"}]:
        verify(record["path"], record["sha256"])
    verify(manifest_path, expected_manifest_sha)
    verify(exporter, expected_exporter_sha)
    verify(verifier_record["path"], verifier_record["sha256"])
    proof = dict(complete=True, schema="eviscene.same_camera_render_registration.v1",
                 rgb_depth_registered=True, method="same_camera_render_reproduction", GT_used=False,
                 new_API_calls=0, training=False, **inputs, frames=rows,
                 decoded_RGB_depth_exact=True, decimal_pose_exact=True, frozen_inputs_altered=False,
                 same_camera_intrinsics=intrinsic.tolist(), source_asset_scale_m=scale,
                 verifier=verifier_record, all_effective_inputs_signed_before_read_and_rechecked=True,
                 input_only_audit=True, full_geometry_replay=False, AP_computed=False)
    with output.open("x") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--render-root", type=Path, required=True)
    parser.add_argument("--exporter", type=Path, required=True)
    parser.add_argument("--exporter-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proof = prepare(args.manifest.resolve(), args.manifest_sha256, args.render_root.resolve(),
                    args.exporter.resolve(), args.exporter_sha256, args.output.resolve())
    print(json.dumps(dict(complete=True, verified_frames=len(proof["frames"]), AP_computed=False)))


if __name__ == "__main__":
    main()
