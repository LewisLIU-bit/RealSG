"""Signed exact-final measured packages and original-pixel SAM evidence.

No API/model/GT/evaluator call or dataset/instance-specific condition. This
exporter retains original per-point label/pixel arrays for actual adjudication;
vertex density cannot manufacture original image support.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

HELPER_DIR = Path(__file__).resolve().parent.parent / "final_residual_identity_candidate"
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))
from cached_original_adapter import native_frame_ids, project_original
from final_residual_identity import mask_sha256


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sign_file(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha_file(path))


def verify_file(record):
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise ValueError("Signed absolute file record required")
    path = Path(record["path"])
    if not path.is_absolute() or not path.is_file() or sha_file(path) != record["sha256"]:
        raise ValueError("Signed bundle input changed, disappeared, or is relative")
    return path


def assert_final_masks(xyz, native, residual, keys, peers):
    xyz, native, residual, peers = map(np.asarray, [xyz, native, residual, peers])
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all()
            or native.dtype != np.bool_ or residual.dtype != np.bool_
            or native.shape != (len(keys), len(xyz)) or residual.ndim != 2
            or residual.shape[1] != len(xyz)
            or np.any(native.sum(0) + residual.sum(0) > 1)
            or len(set(keys)) != len(keys) or any(not isinstance(key, str) for key in keys)
            or peers.shape != (len(residual),) or not np.issubdtype(peers.dtype, np.integer)
            or np.any(peers < 0) or len(np.unique(peers)) != len(peers)):
        raise ValueError("Exact exclusive final native/residual measured-domain package required")


def calibration_proof(manifest, camera_info_path):
    """Registration needs actual exporter declaration or matching extrinsics."""
    metadata = {}
    for line in Path(camera_info_path).read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            metadata[key.strip()] = value.strip()
    depth_key, color_key = "m_calibrationDepthExtrinsic", "m_calibrationColorExtrinsic"
    if depth_key in metadata and color_key in metadata:
        values = [np.fromstring(metadata[key], sep=" ") for key in [depth_key, color_key]]
        if (all(value.size == 16 and np.isfinite(value).all() for value in values)
                and np.allclose(values[0].reshape(4, 4), values[1].reshape(4, 4), atol=1e-6)
                and np.allclose(values[0].reshape(4, 4)[3], [0, 0, 0, 1], atol=1e-6)):
            return dict(rgb_depth_registered=True, method="matching_original_camera_extrinsics",
                        camera_info=sign_file(camera_info_path))
        raise ValueError("RGB/depth extrinsics differ; calibrated cross-camera projection is required")
    if manifest.get("rgb_depth_registered") is True:
        return dict(rgb_depth_registered=True, method="explicit_signed_manifest_export_convention",
                    camera_info=sign_file(camera_info_path))
    raise ValueError("RGB-D registration unknown: matching extrinsics or explicit export declaration required")


def _verify_records_recursive(value):
    if isinstance(value, dict):
        if set(value) == {"path", "sha256"}:
            verify_file(value)
        else:
            for child in value.values():
                _verify_records_recursive(child)
    elif isinstance(value, list):
        for child in value:
            _verify_records_recursive(child)


def validated_external_registration(record, manifest_path, camera_info, jobs):
    path = verify_file(record)
    proof = json.loads(path.read_text(encoding="utf-8"))
    if (proof.get("schema") != "eviscene.same_camera_render_registration.v1"
            or proof.get("complete") is not True or proof.get("rgb_depth_registered") is not True
            or proof.get("method") != "same_camera_render_reproduction"
            or proof.get("GT_used") is not False or proof.get("training") is not False
            or proof.get("new_API_calls") != 0
            or proof.get("manifest") != sign_file(manifest_path)
            or proof.get("camera_info") != sign_file(camera_info)
            or not isinstance(proof.get("exporter"), dict)):
        raise ValueError("External registration lacks exact signed same-camera reproduction proof")
    _verify_records_recursive(proof)
    frames = proof.get("frames")
    if not isinstance(frames, list) or [row.get("frame_id") for row in frames] != [job["frame_id"] for job in jobs]:
        raise ValueError("External registration proof has different original frames")
    for frame, job in zip(frames, jobs):
        if any(frame.get(key + "_exact") is not True or frame.get(key) != sign_file(job[key])
               for key in ["rgb", "depth", "pose"]):
            raise ValueError("External registration failed exact original RGB/depth/pose reproduction")
    return dict(rgb_depth_registered=True, method=proof["method"], evidence=record,
                manifest=proof["manifest"], camera_info=proof["camera_info"],
                exporter=proof["exporter"], original_frames=len(frames))


def load_capture_files(manifest_path, registration_proof_record=None):
    """Parse the production loader's serialized contract without importing a model."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("format") != "scannet_sg_input"
            or manifest.get("pose_convention") != "T_world_from_camera"
            or manifest.get("length_unit") != "meter"
            or manifest.get("depth_type") != "optical_axis_z"):
        raise ValueError("Production metric optical-axis RGB-D capture contract required")
    camera_info = (manifest_path.parent / manifest["camera_info"]).resolve()
    metadata = {}
    for line in camera_info.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            metadata[key.strip()] = value.strip()
    intrinsics = []
    for key in ["m_calibrationDepthIntrinsic", "m_calibrationColorIntrinsic"]:
        values = np.fromstring(metadata[key], sep=" ")
        if values.size not in [9, 16] or not np.isfinite(values).all():
            raise ValueError("Original camera intrinsic contract missing")
        matrix = values.reshape(3, 3) if values.size == 9 else values.reshape(4, 4)[:3, :3]
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            raise ValueError("Positive original camera focal lengths required")
        intrinsics.append(matrix)
    scale = float(metadata["m_depthShift"])
    if not np.isfinite(scale) or scale <= 0 or not np.isclose(manifest["depth_scale"], scale):
        raise ValueError("Original manifest/camera depth scales differ")
    jobs, seen = [], set()
    for frame in manifest["frames"]:
        fid = frame["frame_id"]
        if (not isinstance(fid, str) or not fid or fid in seen
                or fid in [".", ".."] or any(character in fid for character in "/\\\0")):
            raise ValueError("Unique safe original frame IDs required")
        seen.add(fid)
        job = dict(frame_id=fid)
        for key in ["rgb", "depth", "pose"]:
            path = (manifest_path.parent / frame[key]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            job[key] = path
        jobs.append(job)
    if not jobs:
        raise ValueError("Original capture contains no frames")
    if registration_proof_record is not None:
        registration = validated_external_registration(registration_proof_record, manifest_path, camera_info, jobs)
    else:
        registration = calibration_proof(manifest, camera_info)
    return manifest, jobs, *intrinsics, scale, registration


def export_exact_final_package(destination, *, xyz, native_masks, final_residuals,
                               native_keys, source_peer_indices, pre_binding,
                               original_frames, intrinsics_depth, intrinsics_color,
                               depth_scale, registration_proof):
    """Export after last provisional ownership/smoothing, before entity proof."""
    assert_final_masks(xyz, native_masks, final_residuals, native_keys, source_peer_indices)
    if registration_proof.get("rgb_depth_registered") is not True:
        raise ValueError("Original RGB-D calibration is not proved")
    for record in pre_binding.values():
        verify_file(record)
    for frame in original_frames:
        if set(frame) != {"frame_id", "rgb", "depth", "pose", "original_mask", "raw_mask_cache", "instance_json"}:
            raise ValueError("Complete signed original cached frame required")
        for key, record in frame.items():
            if key != "frame_id":
                verify_file(record)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    package_path = destination / "exact_final_masks.npz"
    np.savez_compressed(package_path, xyz=np.asarray(xyz, np.float64), native_masks=native_masks,
                        final_residuals=final_residuals, native_keys=np.asarray(native_keys, str),
                        source_peer_indices=np.asarray(source_peer_indices, np.int64))
    capture = dict(schema="eviscene.coherent_original_capture.v1", final_package=sign_file(package_path),
                   native_keys=list(native_keys), pre_binding=pre_binding, frames=original_frames,
                   coordinate_frame="world_meters", pose_convention="camera_to_world",
                   registration_proof=registration_proof,
                   intrinsics_depth=np.asarray(intrinsics_depth).tolist(),
                   intrinsics_color=np.asarray(intrinsics_color).tolist(), depth_scale=float(depth_scale),
                   final_native_masks_sha256=mask_sha256(native_masks),
                   final_residual_masks_sha256=mask_sha256(final_residuals),
                   source_peer_scores_consumed=False, GT_used=False, new_API_calls=0, training=False,
                   requires_revalidation_after_mask_mutation=True, full_scene_AP_computed=False)
    path = destination / "original_capture.json"
    path.write_text(json.dumps(capture, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path, capture


def raw_relation_from_unique_pixels(packed, shape, uv, visible, all_masks,
                                   *, minimum_unique_pixels=32, containment=.8):
    packed, shape = np.asarray(packed), np.asarray(shape)
    if (packed.dtype != np.uint8 or packed.ndim != 3 or shape.shape != (3,)
            or tuple(packed.shape[:2]) != tuple(shape[:2])
            or packed.shape[2] != (int(shape[2]) + 7) // 8):
        raise ValueError("Original packed raw SAM cache geometry differs")
    contains = np.zeros((len(packed), len(all_masks)), bool)
    audited = np.zeros(len(all_masks), bool)
    for row, mask in enumerate(all_masks):
        local = np.flatnonzero(mask[visible])
        pixels = np.unique(uv[local], axis=0)
        if len(pixels) < minimum_unique_pixels:
            continue
        audited[row] = True
        shifts = (7 - pixels[:, 0] % 8).astype(np.uint8)
        hits = (packed[:, pixels[:, 1], pixels[:, 0] // 8] >> shifts) & 1
        contains[:, row] = hits.sum(1) >= containment * len(pixels)
    return (contains.astype(np.int64).T @ contains.astype(np.int64)) > 0, audited


def prepare_sam_point_evidence(capture_path, destination):
    """Persist actual original labels/pixels; no rerender/model/GT is involved."""
    from PIL import Image
    from independent_adjudication import bind_source_evidence, array_sha256

    capture_path, destination = Path(capture_path), Path(destination)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    package = verify_file(capture["final_package"])
    with np.load(package, allow_pickle=False) as saved:
        xyz, native, residual = saved["xyz"].copy(), saved["native_masks"].copy(), saved["final_residuals"].copy()
    if (mask_sha256(native) != capture["final_native_masks_sha256"]
            or mask_sha256(residual) != capture["final_residual_masks_sha256"]):
        raise ValueError("Exact final masks changed before original evidence projection")
    tracks_path = verify_file(capture["pre_binding"]["tracks"])
    frames, masks = capture["frames"], np.concatenate([native, residual])
    destination.mkdir(parents=True, exist_ok=False)
    labels_path, pixels_path = destination / "original_sam_labels.npy", destination / "original_pixel_ids.npy"
    labels = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.int32, shape=(len(frames), len(xyz)))
    pixels = np.lib.format.open_memmap(pixels_path, mode="w+", dtype=np.int64, shape=labels.shape)
    labels[:], pixels[:] = -1, -1
    centers = np.zeros((len(frames), 3), float)
    raw = np.zeros((len(frames), len(masks), len(masks)), bool)
    audited = np.zeros((len(frames), len(masks)), bool)
    binding_frames, cache_signatures = [], []
    for frame_index, frame in enumerate(frames):
        paths = {key: verify_file(record) for key, record in frame.items() if key != "frame_id"}
        pose = np.loadtxt(paths["pose"])
        with Image.open(paths["depth"]) as image:
            depth = np.asarray(image).copy()
        with Image.open(paths["original_mask"]) as image:
            original = np.asarray(image).copy()
        if original.ndim != 2 or not np.issubdtype(original.dtype, np.integer) or np.any(original < 0):
            raise ValueError("Original integer PNG identity mask required")
        visible, uv = project_original(xyz, pose, capture["intrinsics_depth"], capture["intrinsics_color"],
                                       depth, capture["depth_scale"], *original.shape)
        labels[frame_index, visible] = original[uv[:, 1], uv[:, 0]]
        pixels[frame_index, visible] = uv[:, 1] * original.shape[1] + uv[:, 0]
        centers[frame_index] = pose[:3, 3]
        with np.load(paths["raw_mask_cache"], allow_pickle=False) as saved:
            if not {"packed_masks", "shape", "signature", "audit"}.issubset(saved.files):
                raise ValueError("Original executed SAM cache signature/audit missing")
            signature = str(saved["signature"])
            original_audit = json.loads(str(saved["audit"]))
            if (not re.fullmatch("[0-9a-f]{64}", signature)
                    or original_audit.get("signature") != signature
                    or original_audit.get("frame_id") != frame["frame_id"]
                    or original_audit.get("rgb_sha256") != frame["rgb"]["sha256"]
                    or tuple(saved["shape"][1:]) != original.shape):
                raise ValueError("Original SAM execution cache differs from signed original RGB/frame")
            raw[frame_index], audited[frame_index] = raw_relation_from_unique_pixels(
                saved["packed_masks"], saved["shape"], uv, visible, masks)
            cache_signatures.append(signature)
        binding_frames.append(dict(frame_id=frame["frame_id"], rgb_sha256=frame["rgb"]["sha256"],
                                   pose_sha256=frame["pose"]["sha256"], depth_sha256=frame["depth"]["sha256"],
                                   source_cache_sha256=frame["raw_mask_cache"]["sha256"]))
    labels.flush(); pixels.flush()
    expected = native_frame_ids(json.loads(tracks_path.read_text(encoding="utf-8")),
                                capture["native_keys"], [frame["frame_id"] for frame in frames])
    model_signature = sha_json(dict(kind="aggregate_original_SAM_execution_cache_signatures",
                                     cache_signatures=cache_signatures))
    binding = bind_source_evidence(labels, pixels, centers, source="sam",
                                   measured_domain_sha256=array_sha256(np.asarray(xyz, np.float64)),
                                   model_signature=model_signature, frames=binding_frames)
    arrays_path = destination / "sam_point_evidence.npz"
    np.savez_compressed(arrays_path, native_expected=expected, camera_centers=centers,
                        raw_whole_relation=raw, raw_audited=audited)
    for frame in frames:
        for key, record in frame.items():
            if key != "frame_id":
                verify_file(record)
    verify_file(capture["final_package"])
    for record in capture["pre_binding"].values():
        verify_file(record)
    receipt = dict(complete=True, schema="eviscene.coherent_sam_point_evidence.v1",
                   capture=sign_file(capture_path), final_package=capture["final_package"],
                   final_native_masks_sha256=mask_sha256(native), final_residual_masks_sha256=mask_sha256(residual),
                   labels=sign_file(labels_path), pixel_ids=sign_file(pixels_path), arrays=sign_file(arrays_path),
                   source_binding=binding, raw_minimum_unique_original_pixels=32,
                   positive_minimum_unique_original_pixels=16,
                   model_signature_kind="aggregate original cache signatures, not a weight SHA",
                   source_scores_consumed=False, new_API_calls=0, model_inference=False,
                   full_scene_AP_computed=False, exporter=sign_file(__file__))
    receipt_path = destination / "sam_point_evidence.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    del labels, pixels
    return receipt


def _signed_module(record, module_name):
    import importlib.util
    import inspect
    path = verify_file(record).resolve()
    if module_name in sys.modules:
        module = sys.modules[module_name]
        if Path(inspect.getsourcefile(module)).resolve() != path:
            raise ValueError("Loaded anchor preparation helper differs from signed source")
        return module
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _original_positive_cores(masks, labels, pixels, expected, centers, minimum_pixels=16):
    """Actual shared-point cores need original pixel support in the same pair."""
    cores = np.zeros_like(masks)
    independent = np.linalg.norm(centers[:, None] - centers[None, :], axis=2) >= .15 - 1e-12
    np.fill_diagonal(independent, False)
    for row, mask in enumerate(masks):
        vertices = np.flatnonzero(mask)
        valid = []
        for frame in range(len(labels)):
            if expected[row, frame] > 0:
                positive = labels[frame, vertices] == expected[row, frame]
                if len(np.unique(pixels[frame, vertices[positive]])) >= minimum_pixels:
                    valid.append(frame)
        for offset, left in enumerate(valid):
            for right in valid[offset + 1:]:
                if not independent[left, right]:
                    continue
                selected = vertices[(labels[left, vertices] == expected[row, left])
                                    & (labels[right, vertices] == expected[row, right])]
                if (len(np.unique(pixels[left, selected])) >= minimum_pixels
                        and len(np.unique(pixels[right, selected])) >= minimum_pixels):
                    cores[row, selected] = True
    return cores, independent


def prepare_original_anchor_from_snapshot(item, snapshot_receipt_path, output,
                                         runtime_sources, registration_proof_record=None):
    """Sole generic producer of original anchors for a signed ACTUAL core stage.

    Supports ordinary unlabeled mesh and measured RGB-D voxel domains. It does
    not substitute a final frozen graph for a missing pre-publication stage.
    No stage cycle/algorithm equality, scene list, GT, API, or model is used.
    """
    from PIL import Image
    from independent_adjudication import array_sha256

    required_runtime = {"final_package_export", "source_agreement", "legacy_adapter_contract", "legacy_native_anchor_residual"}
    if not required_runtime <= set(runtime_sources):
        raise ValueError("Generic anchor preparation signed helper closure is incomplete")
    for record in runtime_sources.values():
        verify_file(record)
    if verify_file(runtime_sources["final_package_export"]).resolve() != Path(__file__).resolve():
        raise ValueError("Executed generic anchor producer differs from signed source")
    snapshot_receipt_path, output = Path(snapshot_receipt_path), Path(output)
    snapshot = json.loads(snapshot_receipt_path.read_text(encoding="utf-8"))
    if (snapshot.get("schema") != "eviscene.cached_core_pre_stage.v1"
            or snapshot.get("complete") is not True or snapshot.get("actual_cached_fusion_and_graph_stage") is not True
            or snapshot.get("stage") != "after_v19_final_geometry_before_canonical_publication"
            or snapshot.get("GT_used") is not False or snapshot.get("new_API_calls") != 0
            or snapshot.get("training") is not False or snapshot.get("dataset") != item["dataset"]
            or snapshot.get("scene") != item["scene"]
            or Path(snapshot.get("source", "")).resolve() != Path(item["source"]).resolve()
            or snapshot.get("manifest") != sign_file(item["manifest"])):
        raise ValueError("Signed actual same-input core pre-stage snapshot required")
    _verify_records_recursive(snapshot)
    source = Path(item["source"])
    if source.name != item["scene"] or source.parent.name != item["dataset"]:
        raise ValueError("Registered original source dataset/scene differs")
    for key, digest in item["input_hashes"].items():
        if sha_file(item[key]) != digest:
            raise ValueError("Registered generic anchor input changed")
    source_agreement_path = verify_file(runtime_sources["source_agreement"])
    sys.path.insert(0, str(source_agreement_path.parent))
    if "capture_loader" in runtime_sources:
        sys.path.insert(0, str(verify_file(runtime_sources["capture_loader"]).parent.parent))
    module = _signed_module(runtime_sources["source_agreement"], "source_agreement")
    adapter = _signed_module(runtime_sources["legacy_adapter_contract"], "bundle_prepare_adapter_contract")
    proposer = _signed_module(runtime_sources["legacy_native_anchor_residual"], "bundle_prepare_native_anchor_residual")
    graph = json.loads(verify_file(snapshot["files"]["graph"]).read_text(encoding="utf-8"))
    tracks = json.loads(verify_file(snapshot["files"]["tracks"]).read_text(encoding="utf-8"))
    keys = list(graph["object_nodes"]["nodes"])
    if item["domain_kind"] == "unlabeled_mesh":
        xyz = np.asarray(module.o3d.io.read_triangle_mesh(item["domain"]).vertices).copy()
        segments = np.asarray(json.loads(Path(item["segments"]).read_text())["segIndices"])
        if len(segments) != len(xyz):
            raise ValueError("Observed mesh/geometric segments differ")
    elif item["domain_kind"] == "observed_rgbd_voxels":
        with np.load(item["domain"], allow_pickle=False) as saved:
            xyz = saved["xyz"].copy()
        segments = None
    else:
        raise ValueError("Unknown measured domain kind")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Finite registered observed geometry required")
    cloud = module.o3d.io.read_point_cloud(str(verify_file(snapshot["files"]["cloud"])))
    source_xyz = np.asarray(cloud.points)
    colors = np.rint(np.asarray(cloud.colors) * 255).astype(np.int64)
    if colors.shape != source_xyz.shape or not len(source_xyz):
        raise ValueError("Actual core native cloud encoding is missing")
    ids = colors[:, 0] + 255 * colors[:, 1] + 255**2 * colors[:, 2]
    distance, nearest = proposer.cKDTree(source_xyz).query(xyz, workers=2)
    transferred = ids[nearest].copy(); transferred[distance > .05] = -1
    if segments is not None:
        transferred = module.smooth(transferred, segments)
    native = np.asarray([transferred == int(key) for key in keys], bool).reshape(len(keys), len(xyz))
    with np.load(item["peer"], allow_pickle=False) as saved:
        peer, scores = saved["masks"].copy(), saved["scores"].copy()
    if peer.dtype != np.bool_ or peer.shape != (len(scores), len(xyz)):
        raise ValueError("Frozen peer predictions differ from measured point domain")
    manifest, jobs, kd, kc, scale, registration = load_capture_files(item["manifest"], registration_proof_record)
    frame_ids = [job["frame_id"] for job in jobs]
    if (manifest["dataset"] != item["dataset"] or manifest["scene_id"] != item["scene"]
            or [frame["frame_id"] for frame in snapshot["frames"]] != frame_ids):
        raise ValueError("Actual core snapshot and source original frames differ")
    output.mkdir(parents=True, exist_ok=False)
    labels_path, pixels_path = output / "original_labels.incomplete.npy", output / "original_pixels.incomplete.npy"
    labels = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.int32, shape=(len(jobs), len(xyz)))
    pixels = np.lib.format.open_memmap(pixels_path, mode="w+", dtype=np.int64, shape=labels.shape)
    labels[:], pixels[:] = -1, -1
    expected_native = native_frame_ids(tracks, keys, frame_ids)
    expected_peer = np.full((len(peer), len(jobs)), -1, np.int32)
    all_masks = np.concatenate([native, peer])
    centers = np.zeros((len(jobs), 3), float)
    raw = np.zeros((len(jobs), len(all_masks), len(all_masks)), bool)
    raw_audited = np.zeros((len(jobs), len(all_masks)), bool)
    frame_inputs = []
    for frame, (job, registered) in enumerate(zip(jobs, snapshot["frames"])):
        for field in ["rgb", "depth", "pose"]:
            if registered[field] != sign_file(job[field]):
                raise ValueError("Actual core source RGB-D/pose changed")
        for field in ["original_mask", "raw_mask_cache", "instance_json"]:
            verify_file(registered[field])
        pose = np.loadtxt(job["pose"])
        with Image.open(job["depth"]) as image:
            depth = np.asarray(image).copy()
        with Image.open(verify_file(registered["original_mask"])) as image:
            image_labels = np.asarray(image).copy()
        visible, uv = project_original(xyz, pose, kd, kc, depth, scale, *image_labels.shape)
        labels[frame, visible] = image_labels[uv[:, 1], uv[:, 0]]
        pixels[frame, visible] = uv[:, 1] * image_labels.shape[1] + uv[:, 0]
        centers[frame] = pose[:3, 3]
        for row, mask in enumerate(peer):
            local = np.flatnonzero(mask & (pixels[frame] >= 0))
            _, positions = np.unique(pixels[frame, local], return_index=True)
            values = labels[frame, local[positions]]
            positive_ids, counts = np.unique(values[values > 0], return_counts=True)
            if len(counts):
                best = counts.max()
                if best >= 32 and best >= .7 * len(values) and np.count_nonzero(counts >= 32) == 1:
                    expected_peer[row, frame] = positive_ids[counts.argmax()]
        with np.load(verify_file(registered["raw_mask_cache"]), allow_pickle=False) as saved:
            if tuple(saved["shape"][1:]) != image_labels.shape:
                raise ValueError("Original raw SAM/PNG pixel grids differ")
            raw[frame], raw_audited[frame] = raw_relation_from_unique_pixels(
                saved["packed_masks"], saved["shape"], uv, visible, all_masks)
        frame_inputs.append(dict(frame_id=job["frame_id"], **{field: registered[field] for field in
                                 ["pose", "depth", "original_mask", "raw_mask_cache", "instance_json"]}))
    labels.flush(); pixels.flush()
    expected = np.concatenate([expected_native, expected_peer])
    cores, independent = _original_positive_cores(all_masks, labels, pixels, expected, centers)
    cannot_link = np.zeros((len(peer), len(peer)), bool)
    for left in range(len(peer)):
        for right in range(left + 1, len(peer)):
            l, r = len(native) + left, len(native) + right
            # A common original raw whole in any audited view withholds the
            # cannot-link. Skipped raw audits never prove absence/separation.
            if raw[:, l, r].any():
                continue
            separated = ((expected_peer[left] > 0) & (expected_peer[right] > 0)
                         & (expected_peer[left] != expected_peer[right])
                         & raw_audited[:, l] & raw_audited[:, r] & raw[:, l, l] & raw[:, r, r])
            eligible = np.flatnonzero(separated)
            if len(eligible) >= 2 and independent[np.ix_(eligible, eligible)].any():
                cannot_link[left, right] = cannot_link[right, left] = True
    evidence_path = output / "positive_anchor_evidence.npz"
    np.savez_compressed(evidence_path, native_anchor=cores[:len(native)], peer_core=cores[len(native):],
                        peer_cannot_link=cannot_link, native_expected=expected_native,
                        peer_expected=expected_peer, camera_centers=centers)
    del labels, pixels
    labels_path.unlink(); pixels_path.unlink()
    files = dict(manifest=sign_file(item["manifest"]), domain=sign_file(item["domain"]), peer=sign_file(item["peer"]),
                 graph=snapshot["files"]["graph"], tracks=snapshot["files"]["tracks"], cloud=snapshot["files"]["cloud"],
                 observed_cloud=snapshot["files"]["observed_cloud"], recognition_provenance=snapshot["recognition_provenance"],
                 core_snapshot_receipt=sign_file(snapshot_receipt_path))
    if segments is not None:
        files["segments"] = sign_file(item["segments"])
    frozen_graph_path, frozen_tracks_path = source / "topology_map.json", source / "validated_object_tracks.json"
    frozen_graph = json.loads(frozen_graph_path.read_text())
    cloud_name = frozen_graph["geometry_provenance"]["source"]
    if Path(cloud_name).name != cloud_name:
        raise ValueError("Frozen native geometry source escaped its scene")
    files.update(frozen_graph=sign_file(frozen_graph_path), frozen_tracks=sign_file(frozen_tracks_path),
                 frozen_cloud=sign_file(source / cloud_name))
    _verify_records_recursive(snapshot)
    receipt = dict(complete=True, GT_in_construction=False, new_API_calls=0,
                   independent_original_views=True, dataset=item["dataset"], scene=item["scene"],
                   domain_kind=item["domain_kind"], frame_ids=frame_ids, native_keys=keys,
                   files=files, frame_inputs=frame_inputs, evidence_sha256=sha_file(evidence_path),
                   native_masks_sha256=mask_sha256(native), pre_graph_identity_sha256=adapter.semantic_sha(adapter.graph_identity(graph)),
                   pre_tracks_identity_sha256=adapter.semantic_sha(tracks),
                   native_anchor_sha256=mask_sha256(cores[:len(native)]), peer_core_sha256=mask_sha256(cores[len(native):]),
                   native_shape=list(native.shape), peer_shape=list(peer.shape),
                   proof=dict(original_views=len(jobs), minimum_positive_unique_original_pixels=16,
                              minimum_raw_unique_original_pixels=32, raw_unknown_is_separation=False,
                              native_positive_anchor_points=int(cores[:len(native)].any(0).sum()),
                              peer_positive_core_points=int(cores[len(native):].any(0).sum()),
                              cannot_link_pairs=int(np.triu(cannot_link, 1).sum()),
                              RGBD_registration=registration, actual_same_stage_snapshot=True),
                   builder_sha256=sha_file(__file__), runtime_sources=runtime_sources,
                   full_geometry_replay=False, training=False, generated_points=0,
                   full_scene_AP_computed=False, new_method_family_count_claimed=False)
    (output / "positive_anchor_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return receipt
