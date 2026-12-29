"""Measured raw-support association for the v5 entity/MV3DIS interface.

CPU-only: this module never invokes a model, projects source centroids, mutates
ownership, or interprets semantic scope as a mask-admission decision.  Counts
refer to deduplicated original RGB pixels, not physical-object correctness.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .frontend_contract import canonical_bytes, json_sha
from .graph_contract import ContractError, sha256_file
from .mask_entities import ensure_mask_uids, read_masks

SUPPORT_SCHEMA = "realsg_measurement_support_v5"
INCIDENCE_SCHEMA = "realsg_region_entity_incidence_v5"
DEFAULT_SUPPORT_POLICY = {
    "id": "raw_first_surface_v5_initial", "near_equal_m": 0.005,
    "sampling": "historical_rgb_uv_floor", "weight": "one_per_rgb_pixel",
    "conflict_owner": -1,
}
DEFAULT_ASSOCIATION_POLICY = {
    "id": "raw_incidence_v5_initial", "min_intersection_pixels": 32,
    "min_region_coverage": 0.60, "min_mask_purity": 0.80,
    "max_conflict_fraction": 0.10, "max_competitor_fraction": 0.15,
    "multi_region_fraction": 0.20,
}
DEFAULT_GROUP_POLICY = {
    "id": "camera_anchor_groups_v5_initial", "max_center_distance_m": 0.10,
    "max_optical_axis_degrees": 10.0,
}
_ARRAY_KEYS = ("pixel_index", "owner", "source_index", "source_row_id",
               "raw_row_id", "axial_z")


def _error(code, message):
    raise ContractError(code + ": " + message)


def _read(value):
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve(strict=True)
        return json.loads(path.read_text(encoding="utf-8")), path
    if not isinstance(value, dict):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Expected dictionary or JSON path")
    return copy.deepcopy(value), None


def _asset(path, expected=None, role="incidence_input"):
    path = Path(path).expanduser().resolve(strict=True)
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        _error("ASSET_HASH_MISMATCH", str(path))
    return {"path": str(path), "sha256": digest,
            "bytes": path.stat().st_size, "role": role}


def _unique_assets(rows):
    found = {}
    for row in rows:
        key = str(Path(row["path"]).resolve())
        if key in found and found[key]["sha256"] != row["sha256"]:
            _error("ASSET_HASH_MISMATCH", "Conflicting bindings for " + key)
        found[key] = row
    return [found[k] for k in sorted(found)]


def _policy(value, defaults):
    result = dict(defaults)
    if value is not None:
        if not isinstance(value, dict) or set(value) - set(defaults):
            _error("COORDINATE_CONTRACT_UNSUPPORTED", "Unknown policy keys")
        result.update(value)
    canonical_bytes(result)
    return result


def _matrix(pose):
    pose = np.asarray(pose, np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3, rtol=0)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-3, rtol=0)):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Finite rigid c2w pose required")
    # RGB-D frontends may serialize an otherwise rigid pose through float32.
    pose = pose.copy()
    pose[3] = [0, 0, 0, 1]
    return pose


def _frame_table(source):
    frames = source.get("frames")
    if not isinstance(frames, list) or not frames:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Nonempty frame table required")
    ids = [str(f.get("frame_id", "")) for f in frames]
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Duplicate or empty frame IDs")
    return frames


def _declared_frames(source, fields=("rgb", "depth", "pose")):
    declared = {str(Path(x["path"]).resolve()): x["sha256"]
                for x in source.get("source_assets", [])}
    assets = []
    for frame in _frame_table(source):
        for field in fields:
            path = str(Path(frame[field]).resolve(strict=True))
            if path not in declared:
                _error("ASSET_HASH_MISMATCH", "Unbound source frame " + field)
            assets.append(_asset(path, declared[path], "source_" + field))
    return assets


def _array_sha(array):
    array = np.ascontiguousarray(array)
    return json_sha({"dtype": array.dtype.str, "shape": list(array.shape),
                     "bytes_sha256": hashlib.sha256(array.tobytes()).hexdigest()})


def _owner(value, n):
    if isinstance(value, (str, Path)):
        p = Path(value).expanduser().resolve(strict=True)
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                value = z["owner"].copy()
        else:
            value = np.load(p, allow_pickle=False)
    value = np.asarray(value)
    if value.shape != (n,) or value.dtype.kind not in "iu" or np.any(value < 0):
        _error("PARTITION_INVARIANCE_FAILED", "owner must be N nonnegative integer IDs")
    if value.size and int(value.max()) > np.iinfo(np.int64).max:
        _error("PARTITION_INVARIANCE_FAILED", "owner exceeds int64")
    return value.astype(np.int64, copy=True)


def build_view_groups(source_manifest, policy=None):
    """Freeze anchor groups over the full source frame table, independent of queries."""
    source, path = _read(source_manifest)
    spec = _policy(policy, DEFAULT_GROUP_POLICY)
    distance, angle = float(spec["max_center_distance_m"]), float(spec["max_optical_axis_degrees"])
    if not math.isfinite(distance) or distance < 0 or not math.isfinite(angle) or not 0 <= angle <= 180:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Invalid camera group thresholds")
    if source.get("policy", {}).get("pose") != "camera_to_world":
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Declared camera_to_world poses required")
    assets = _declared_frames(source, ("pose",))
    frames = _frame_table(source)
    anchors, groups, mapping = [], [], {}
    for frame in frames:
        fid = str(frame["frame_id"])
        pose = _matrix(np.loadtxt(frame["pose"]))
        center, axis = pose[:3, 3], pose[:3, 2]
        found = None
        for k, (ac, aa) in enumerate(anchors):
            degrees = float(np.degrees(np.arccos(np.clip(np.dot(axis, aa), -1., 1.))))
            if np.linalg.norm(center - ac) <= distance and degrees <= angle:
                found = k
                break
        if found is None:
            found = len(anchors)
            anchors.append((center.copy(), axis.copy()))
            groups.append({"group_id": "view_%06d" % found, "anchor_frame_id": fid,
                           "frame_ids": [], "anchor_center": center.tolist(),
                           "anchor_optical_axis": axis.tolist()})
        groups[found]["frame_ids"].append(fid)
        mapping[fid] = groups[found]["group_id"]
    content = {"schema": "realsg_view_groups_v5", "policy": spec,
               "policy_sha256": json_sha(spec), "groups": groups,
               "frame_to_group": mapping,
               "frame_table_sha256": json_sha(frames),
               "source_manifest_sha256": sha256_file(path) if path else json_sha(source),
               "assets": assets, "statistical_independence_claimed": False}
    content["groups_sha256"] = json_sha(content)
    return content


def owner_rows(owner, labels):
    """Yield original row indices per requested ID, retaining source order."""
    from .execution_tuning import GIB, automatic, hardware
    if (len(labels) >= 64 and automatic()
            and hardware()['available_bytes'] >= 4*GIB + 32*len(owner)):
        order = np.argsort(owner, kind='stable')
        sorted_ids = owner[order]
        ids = np.asarray([int(label) for label in labels], dtype=np.int64)
        starts = np.searchsorted(sorted_ids, ids)
        stops = np.searchsorted(sorted_ids, ids, side='right')
        del sorted_ids
        for start, stop in zip(starts, stops):
            yield order[start:stop]
    else:
        for label in labels:
            yield np.flatnonzero(owner == int(label))


def _frame_members(frame_index, frame_count, auto):
    """Use contiguous frame runs when present. Never reorder raw row IDs."""
    step = 2**20
    runs = (frame_index[i:i+step+1] for i in range(0, len(frame_index), step))
    if auto and all(np.all(part[1:] >= part[:-1]) for part in runs):
        # Matching the native frame dtype avoids a full int64 copy of large
        # int16 measurement tables. Trailing empty frames need no search.
        edges = np.full(frame_count+1, len(frame_index), dtype=np.intp)
        if len(frame_index):
            stop = int(frame_index[-1]) + 1
            edges[:stop] = np.searchsorted(frame_index, np.arange(stop, dtype=frame_index.dtype))
        for start, end in zip(edges, edges[1:]):
            yield np.arange(start, end, dtype=np.intp)
    else:
        for fi in range(frame_count):
            yield np.flatnonzero(frame_index == fi)


def _support_frame(raw_rows, raw, own, source_rows, frame, depth_scale, near_equal_m, *, auto=False):
    h, w = map(int, frame["rgb_shape"][:2])
    dh, dw = map(int, frame["depth_shape"][:2])
    rgb = raw["rgb_uv"][raw_rows].astype(np.int64)
    uv = raw["depth_uv"][raw_rows].astype(np.int64)
    safe = ((rgb[:, 0] >= 0) & (rgb[:, 0] < w) & (rgb[:, 1] >= 0) & (rgb[:, 1] < h)
            & (uv[:, 0] >= 0) & (uv[:, 0] < dw) & (uv[:, 1] >= 0) & (uv[:, 1] < dh))
    rows, rgb, uv = raw_rows[safe], rgb[safe], uv[safe]
    captured = cv2.imread(str(frame["depth"]), cv2.IMREAD_UNCHANGED)
    if captured is None or captured.shape != (dh, dw):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Depth dimensions mismatch")
    z = captured[uv[:, 1], uv[:, 0]].astype(np.float64) / depth_scale
    positive = np.isfinite(z) & (z > 0)
    rows, rgb, z = rows[positive], rgb[positive], z[positive]
    pixels = rgb[:, 1] * w + rgb[:, 0]
    # A strictly increasing projection has exactly one measurement per pixel.
    # Even a single tie must still take the depth/conflict path below.
    direct = auto and len(rows) > 0 and np.all(pixels[1:] > pixels[:-1])
    if not direct:
        order = np.lexsort((rows, z, pixels))
        rows, pixels, z = rows[order], pixels[order], z[order]
    idx = raw["raw_to_source"][rows].astype(np.int64)
    if direct:
        result = {"pixel_index": pixels, "owner": own[idx], "source_index": idx,
                  "source_row_id": source_rows[idx], "raw_row_id": rows, "axial_z": z}
    elif len(rows):
        starts = np.r_[0, np.flatnonzero(np.diff(pixels)) + 1]
        group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(rows)]))
        near = z <= z[starts][group] + near_equal_m
        owners = own[idx]
        lower = np.minimum.reduceat(np.where(near, owners, np.iinfo(np.int64).max), starts)
        upper = np.maximum.reduceat(np.where(near, owners, -1), starts)
        conflict = lower != upper
        selected_rows, selected_idx = rows[starts], idx[starts]
        selected_owner = own[selected_idx].copy()
        selected_owner[conflict] = -1
        result = {"pixel_index": pixels[starts].astype(np.int64), "owner": selected_owner,
                  "source_index": selected_idx, "source_row_id": source_rows[selected_idx],
                  "raw_row_id": selected_rows, "axial_z": z[starts]}
    else:
        result = {k: np.empty(0, dtype=np.float64 if k == "axial_z" else np.int64)
                  for k in _ARRAY_KEYS}
    values, counts = np.unique(result["owner"], return_counts=True)
    result.update({"frame_id": str(frame["frame_id"]), "rgb_shape": [h, w],
                   "raw_rows": int(len(raw_rows)), "valid_raw_rows": int(len(rows)),
                   "invalid_raw_rows": int(len(raw_rows) - len(rows)),
                   "valid_pixel_count": int(len(result["pixel_index"])),
                   "conflict_pixel_count": int(np.count_nonzero(result["owner"] == -1)),
                   "residual_pixel_count": int(np.count_nonzero(result["owner"] == 0)),
                   "region_pixel_counts": {str(int(k)): int(v) for k, v in zip(values, counts)}})
    return result


def build_measurement_support(source_manifest, owner, policy=None, output_dir=None,
                              *, group_policy=None):
    """Build exact historical raw membership support; never reproject centroids.

    Result frames are dictionaries containing sorted flat original RGB pixels.
    owner=-1 marks near-depth competing owners; 0 is residual.  These pixels
    remain in V and therefore in every mask denominator that covers them.
    """
    source, path = _read(source_manifest)
    spec = _policy(policy, DEFAULT_SUPPORT_POLICY)
    if (spec["sampling"] != DEFAULT_SUPPORT_POLICY["sampling"]
            or spec["weight"] != DEFAULT_SUPPORT_POLICY["weight"] or spec["conflict_owner"] != -1):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Unsupported raw sampling policy")
    near = float(spec["near_equal_m"])
    if not np.isfinite(near) or near < 0:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Invalid first-surface depth band")
    if (source.get("depth_type") != "axial_z" or source.get("length_unit") != "m"
            or source.get("GT_used") is not False or source.get("v19_used") is not False
            or "floor" not in source.get("policy", {}).get("rgb_sampling", "")):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Bound axial-z/floor/no-GT/no-v19 source required")
    scale = float(source.get("depth_scale", 0))
    if not np.isfinite(scale) or scale <= 0:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Positive finite depth_scale required")
    assets = _declared_frames(source)
    for key in ("source_geometry", "raw_measurements"):
        if key not in source:
            _error("RAW_SUPPORT_UNAVAILABLE", key)
        assets.append(_asset(source[key]["path"], source[key]["sha256"], key))
    if path:
        assets.append(_asset(path, role="source_manifest"))
    if isinstance(owner, (str, Path)):
        assets.append(_asset(owner, role="frozen_owner"))
    with np.load(source["source_geometry"]["path"], allow_pickle=False) as geom:
        points = geom["points"]
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            _error("COORDINATE_CONTRACT_UNSUPPORTED", "Invalid source XYZ")
        n = len(points)
        source_rows = (geom["source_row_id"].copy() if "source_row_id" in geom.files
                       else np.arange(n, dtype=np.int64))
    if (source_rows.shape != (n,) or source_rows.dtype.kind not in "iu"
            or len(np.unique(source_rows)) != n
            or (source_rows.size and int(source_rows.max()) > np.iinfo(np.int64).max)):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "source_row_id must be unique integer N vector")
    source_rows = source_rows.astype(np.int64)
    own = _owner(owner, n)
    frames = _frame_table(source)
    with np.load(source["raw_measurements"]["path"], allow_pickle=False) as z:
        required = ("frame_index", "depth_uv", "rgb_uv", "raw_to_source")
        if any(k not in z.files for k in required):
            _error("RAW_SUPPORT_UNAVAILABLE", "Exact raw/frame/pixel mapping absent")
        raw = {k: z[k] for k in required}
    r = len(raw["raw_to_source"])
    for k in required:
        expected = (r, 2) if k.endswith("uv") else (r,)
        if raw[k].shape != expected or raw[k].dtype.kind not in "iu":
            _error("RAW_SUPPORT_UNAVAILABLE", "Invalid raw array " + k)
    if (np.any(raw["raw_to_source"] < 0) or np.any(raw["raw_to_source"] >= n)
            or np.any(raw["frame_index"] < 0) or np.any(raw["frame_index"] >= len(frames))):
        _error("RAW_SUPPORT_UNAVAILABLE", "Raw membership/frame index out of bounds")
    by_frame = {}
    from .progress import report
    from .execution_tuning import automatic
    auto = automatic()
    members = _frame_members(raw["frame_index"], len(frames), auto)
    for fi, (frame, indices) in enumerate(zip(frames, members, strict=True)):
        report(fi,len(frames),'frames','measurement_projection')
        fid = str(frame["frame_id"])
        by_frame[fid] = _support_frame(indices, raw, own, source_rows, frame, scale, near, auto=auto)
    del raw, points
    source_sha = source["source_geometry"]["sha256"]
    regions = {}
    labels = np.unique(own)
    for i, indices in zip(labels, owner_rows(own, labels), strict=True):
        indices = indices.astype(np.int64, copy=False)
        region_rows = np.sort(source_rows[indices])
        regions[str(int(i))] = {"region_id": int(i), "source_count": int(len(indices)),
                               "source_indices": indices, "source_row_ids": region_rows,
                               "region_uid": "region_" + json_sha({"source_sha256": source_sha,
                                                                     "source_row_ids": region_rows.tolist()})}
    groups = build_view_groups(source_manifest, group_policy)
    result = {"schema": SUPPORT_SCHEMA, "source_manifest_sha256": sha256_file(path) if path else json_sha(source),
              "source_geometry_sha256": source_sha, "source_geometry": copy.deepcopy(source["source_geometry"]),
              "raw_measurements_sha256": source["raw_measurements"]["sha256"],
              "frame_table_sha256": json_sha(frames), "source_frame_table": copy.deepcopy(frames),
              "owner_partition_sha256": json_sha(own.tolist()), "owner_array_sha256": _array_sha(own),
              "source_row_count": n, "raw_row_count": r, "policy": spec,
              "policy_sha256": json_sha(spec), "frames": by_frame, "regions": regions,
              "view_groups": groups, "assets": _unique_assets(assets),
              "constraints": {"owner_modified": False, "source_modified": False,
                              "GT_used": False, "projection_fallback": False}}
    result["support_sha256"] = json_sha({"source": result["source_manifest_sha256"],
        "partition": result["owner_partition_sha256"], "policy": spec,
        "frames": {fid: {k: _array_sha(f[k]) for k in _ARRAY_KEYS} for fid, f in by_frame.items()}})
    if output_dir is not None:
        result["support_manifest"] = save_measurement_support(result, output_dir)
    return result


def _fresh_publish(output_dir, writer):
    out = Path(output_dir).expanduser().absolute()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + out.name + ".", dir=out.parent))
    # Keep failed attempts for diagnosis; only rename a successfully written stage.
    writer(temporary, out)
    if out.exists():
        raise FileExistsError(out)
    os.rename(temporary, out)
    return out


def _support_writers(info, count):
    # Compressed frames are independent. Limit compressor buffers alongside
    # the resident support table and overlapping scene workers.
    gib = 1024**3
    return max(1, min(count, 8, info['cpu_slots']//2,
                      (info['available_bytes'] - 4*gib)//(128*1024**2)))


def save_measurement_support(support, output_dir):
    """Atomically publish new support assets; never overwrite an existing stage."""
    if support.get("schema") != SUPPORT_SCHEMA:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Expected v5 measurement support")
    def write(stage, final):
        meta = {k: copy.deepcopy(v) for k, v in support.items()
                if k not in ("frames", "regions", "support_manifest")}
        meta["frames"], meta["regions"] = {}, {}
        stage_assets = []
        from .progress import report
        from .execution_tuning import automatic, hardware
        from concurrent.futures import ThreadPoolExecutor
        from itertools import islice
        def save_frame(item):
            ix, (fid, f) = item
            name = "frame_%06d.npz" % ix
            np.savez_compressed(stage/name, **{k: f[k] for k in _ARRAY_KEYS})
            rec = _asset(stage/name, role="raw_support_frame"); rec["path"] = str(final/name)
            return ix, fid, rec, {k: v for k, v in f.items() if k not in _ARRAY_KEYS}

        items = enumerate(support["frames"].items())
        count = len(support['frames'])
        width = _support_writers(hardware(), count) if automatic() else 1
        with ThreadPoolExecutor(max_workers=width, thread_name_prefix='support-save') as pool:
            while len(stage_assets) < count:
                slots = min(width, _support_writers(hardware(), count)) if width > 1 else 1
                batch = list(islice(items, slots))
                if not batch:
                    raise ValueError('Measurement frame table changed during export')
                saved = pool.map(save_frame, batch) if slots > 1 else map(save_frame, batch)
                for ix, fid, rec, fields in saved:
                    report(ix, count, 'frames', 'measurement_save')
                    stage_assets.append(rec)
                    meta["frames"][fid] = {**fields, "arrays": rec}
        region_arrays = {}
        for rid, region in support["regions"].items():
            index_key, row_key = "indices_" + rid, "rows_" + rid
            region_arrays[index_key] = region["source_indices"]
            region_arrays[row_key] = region["source_row_ids"]
            meta["regions"][rid] = {k: v for k, v in region.items()
                                    if k not in ("source_indices", "source_row_ids")}
            meta["regions"][rid].update({"indices_key": index_key, "row_ids_key": row_key})
        np.savez_compressed(stage/"regions.npz", **region_arrays)
        rec = _asset(stage/"regions.npz", role="support_region_members"); rec["path"] = str(final/"regions.npz")
        stage_assets.append(rec); meta["region_arrays"] = rec
        meta["stage_assets"] = stage_assets
        (stage/"support_manifest.json").write_bytes(canonical_bytes(meta))
    out = _fresh_publish(output_dir, write)
    return _asset(out/"support_manifest.json", role="support_manifest")


def load_measurement_support(manifest, *, lazy=False):
    """Verify all bound input/output assets before loading a persisted support stage."""
    meta, path = _read(manifest)
    if meta.get("schema") != SUPPORT_SCHEMA:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Expected v5 measurement support")
    for asset in meta.get("assets", []) + meta.get("stage_assets", []):
        _asset(asset["path"], asset["sha256"], asset.get("role", "support_dependency"))
    result = copy.deepcopy(meta)
    if lazy:
        from .review_index import FrameSupportCache
        for f in result["frames"].values():_asset(f["arrays"]["path"],f["arrays"]["sha256"])
        result["frames"]=FrameSupportCache(result["frames"])
    for fid, f in ([] if lazy else result["frames"].items()):
        rec = f.pop("arrays")
        _asset(rec["path"], rec["sha256"])
        with np.load(rec["path"], allow_pickle=False) as z:
            for k in _ARRAY_KEYS:
                f[k] = z[k].copy()
    rec = result["region_arrays"]
    _asset(rec["path"], rec["sha256"])
    with np.load(rec["path"], allow_pickle=False) as z:
        for rid, region in result["regions"].items():
            region["source_indices"] = z[region.pop("indices_key")].copy()
            region["source_row_ids"] = z[region.pop("row_ids_key")].copy()
    if path:
        result["support_manifest"] = _asset(path, role="support_manifest")
    return result


def _association_policy(value):
    spec = _policy(value, DEFAULT_ASSOCIATION_POLICY)
    minimum = spec["min_intersection_pixels"]
    if isinstance(minimum, bool) or int(minimum) != minimum or minimum < 1:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Positive integer intersection threshold required")
    for key, value in spec.items():
        if key not in ("id", "min_intersection_pixels") and (not np.isfinite(value) or not 0 <= value <= 1):
            _error("COORDINATE_CONTRACT_UNSUPPORTED", "Association fractions must lie in [0,1]")
    return spec


def classify_incidence(I, A, B, conflict_fraction, competitor_fraction, multi_region, policy=None):
    """Deterministic v5 branch order; geometry/semantic confidence is not an input."""
    p = _association_policy(policy)
    if A is None or B is None or A == 0 or B == 0:
        return "unavailable"
    if I == 0:
        return "unmatched"
    if I < p["min_intersection_pixels"]:
        return "insufficient_support"
    if multi_region:
        return "multi_region"
    a, b = I / A, I / B
    clean = (b >= p["min_mask_purity"] and conflict_fraction <= p["max_conflict_fraction"]
             and competitor_fraction <= p["max_competitor_fraction"])
    if clean and a >= p["min_region_coverage"]:
        return "region_view_aligned"
    if clean and a < p["min_region_coverage"]:
        return "local"
    return "ambiguous"


def relate_entities(mask_manifest, support, policy=None, *, geometry_selection=None,
                    output_dir=None):
    """Relate every complete original mask to final measured region supports.

    No winner label map is consumed.  All positive edges survive, including
    insufficient/multi-region edges; semantic scope and names cannot filter masks.
    geometry_selection optionally maps mask_uid to stage membership for trace.
    """
    masks, path = _read(mask_manifest)
    if masks.get("GT_used") is not False or masks.get("v19_used") is not False:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Masks must explicitly exclude GT and v19")
    if isinstance(support, (str, Path)):
        support = load_measurement_support(support)
    if not isinstance(support, dict) or support.get("schema") != SUPPORT_SCHEMA:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Expected raw v5 support")
    spec = _association_policy(policy)
    assets = list(support.get("assets", []))
    if path:
        assets.append(_asset(path, role="mask_manifest"))
    if support.get("support_manifest"):
        rec = support["support_manifest"]; assets.append(_asset(rec["path"], rec["sha256"]))
    for rec in support.get("assets", []):
        _asset(rec["path"], rec["sha256"])
    expected_source = masks.get("source_manifest_sha256", masks.get("policy", {}).get("source_manifest_sha256"))
    if isinstance(masks.get("source_manifest"), dict):
        expected_source = masks["source_manifest"].get("sha256")
        rec = masks["source_manifest"]
        _asset(rec["path"], rec["sha256"])
    # Legacy AMG can bind a coarser geometry while sharing exact RGB frames.
    if masks.get("schema") != "realsg_2d_mask_observations_v1" and expected_source is not None:
        if expected_source != support["source_manifest_sha256"]:
            _error("ASSET_HASH_MISMATCH", "Named masks belong to another source manifest")
    frame_table = {str(f["frame_id"]): f for f in support["source_frame_table"]}
    rows = masks.get("frames")
    if not isinstance(rows, list) or len(rows) != len(frame_table):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Mask/source frame count differs")
    mask_frames = {str(f["frame_id"]): f for f in rows}
    if len(mask_frames) != len(rows) or set(mask_frames) != set(frame_table):
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Mask/source frame IDs differ")
    selection = geometry_selection or {}
    seen_uids, edges, entities = set(), [], []
    for fid, frame in frame_table.items():
        row, f = mask_frames[fid], support["frames"][fid]
        rgb_path = str(Path(frame["rgb"]).resolve(strict=True))
        if str(Path(row["rgb"]).resolve(strict=True)) != rgb_path:
            _error("COORDINATE_CONTRACT_UNSUPPORTED", "Mask RGB differs from raw frame")
        assets.append(_asset(rgb_path, row["rgb_sha256"], "mask_source_rgb"))
        assets.append(_asset(row["mask_path"], row["mask_sha256"], "original_mask_array"))
        with np.load(row["mask_path"], allow_pickle=False) as z:
            mm, scores = read_masks(z), z["scores"]
        if (mm.ndim != 3 or tuple(mm.shape[1:]) != tuple(f["rgb_shape"])
                or mm.dtype.kind not in "biuf" or not np.isfinite(mm).all()
                or not np.all((mm == 0) | (mm == 1))
                or scores.shape != (len(mm),) or not np.isfinite(scores).all()):
            _error("COORDINATE_CONTRACT_UNSUPPORTED", "Invalid original mask/scores")
        if row.get("entities") is not None and len(row["entities"]) != len(mm):
            _error("COORDINATE_CONTRACT_UNSUPPORTED", "Entity/mask count differs")
        uids = ensure_mask_uids(row, masks)
        if len(uids) != len(mm) or seen_uids.intersection(uids):
            _error("COORDINATE_CONTRACT_UNSUPPORTED", "Duplicate/missing mask UID")
        seen_uids.update(uids)
        pixel = f["pixel_index"]
        for mi, (mask, uid) in enumerate(zip(mm, uids)):
            original_entity = row.get("entities", [{}] * len(mm))[mi]
            if not isinstance(original_entity, dict):
                _error("COORDINATE_CONTRACT_UNSUPPORTED", "Entity row must be an object")
            mask_area = int(np.count_nonzero(mask))
            included = mask.reshape(-1)[pixel].astype(bool)
            B = int(np.count_nonzero(included))
            chosen = f["owner"][included]
            values, counts = np.unique(chosen[chosen > 0], return_counts=True)
            overlaps = {int(i): int(c) for i, c in zip(values, counts)}
            fractions = {i: count/B for i, count in overlaps.items()} if B else {}
            multi = sum(b >= spec["multi_region_fraction"] for b in fractions.values()) >= 2
            conflict_count = int(np.count_nonzero(chosen == -1))
            residual_count = int(np.count_nonzero(chosen == 0))
            conflict = conflict_count/B if B else None
            residual = residual_count/B if B else None
            competition = [{"region_id": i, "I": overlaps[i], "b": fractions[i]}
                           for i in sorted(overlaps, key=lambda i: (-overlaps[i], i))]
            state = ("unavailable" if B == 0 or mask_area == 0 else
                     "unmatched" if not overlaps else "multi_region" if multi else "has_region_support")
            entity_uid = original_entity.get("entity_uid", uid)
            summary = {"entity_uid": entity_uid, "mask_uid": uid, "frame_id": fid,
                       "mask_index": mi, "mask_area": mask_area, "B": B,
                       "rho": B/mask_area if mask_area else None,
                       "conflict_count": conflict_count, "conflict_fraction": conflict,
                       "residual_count": residual_count, "residual_fraction": residual,
                       "multi_region": bool(multi), "entity_relation_state": state,
                       "competition": competition, "geometry_selected": selection.get(uid),
                       "physical_level": "unresolved"}
            entities.append(summary)
            for i, I in sorted(overlaps.items()):
                region_pixels = f["owner"] == i
                A = int(np.count_nonzero(region_pixels))
                edge_mask = included & region_pixels
                indices = np.unique(f["source_index"][edge_mask]).astype(np.int64)
                row_ids = np.unique(f["source_row_id"][edge_mask]).astype(np.int64)
                competitor = max((b for k, b in fractions.items() if k != i), default=0.)
                relation = classify_incidence(I, A, B, conflict, competitor, multi, spec)
                region = support["regions"][str(i)]
                edges.append({**summary, "region_id": i, "region_uid": region["region_uid"],
                              "proposal_id": str(i), "I": I, "A": A, "a": I/A,
                              "b": I/B, "competitor_fraction": competitor,
                              "association_state": relation,
                              "reason": "raw_incidence_v5_deterministic_branch:" + relation,
                              "name_incidence_eligible": relation == "region_view_aligned",
                              "name_eligible": relation == "region_view_aligned",
                              "source_indices": indices, "source_row_ids": row_ids,
                              "source_geometry_sha256": support["source_geometry_sha256"],
                              "owner_partition_sha256": support["owner_partition_sha256"],
                              "association_policy_sha256": json_sha(spec)})
    # Each positive measurement edge conserves mask mass; residual/conflict remain
    # in B even though no region owns them.  Empty/unmatched masks have summaries.
    result = {"schema": INCIDENCE_SCHEMA, "source_manifest_sha256": support["source_manifest_sha256"],
              "source_geometry_sha256": support["source_geometry_sha256"],
              "owner_partition_sha256": support["owner_partition_sha256"],
              "support_sha256": support["support_sha256"],
              "mask_manifest_sha256": sha256_file(path) if path else json_sha(masks),
              "policy": spec, "policy_sha256": json_sha(spec), "edges": edges,
              "entities": entities, "regions": {rid: {k: v for k, v in r.items()
                           if k not in ("source_indices", "source_row_ids")}
                           for rid, r in support["regions"].items() if int(rid) > 0},
              "view_groups": support["view_groups"], "assets": _unique_assets(assets),
              "constraints": {"owner_modified": False, "original_masks_modified": False,
                              "semantic_scope_used_for_admission": False, "GT_used": False}}
    if output_dir is not None:
        result["incidence_manifest"] = save_incidence(result, output_dir)
    return result


def save_incidence(incidence, output_dir):
    """Publish a fresh incidence ledger and compact actual-source support arrays."""
    if incidence.get("schema") != INCIDENCE_SCHEMA:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Expected v5 incidence")
    def write(stage, final):
        meta = {k: copy.deepcopy(v) for k, v in incidence.items()
                if k not in ("edges", "incidence_manifest")}
        arrays, edges = {}, []
        for ix, edge in enumerate(incidence["edges"]):
            rec = {k: v for k, v in edge.items() if k not in ("source_indices", "source_row_ids")}
            for key in ("source_indices", "source_row_ids"):
                array_key = "%s_%08d" % (key, ix)
                arrays[array_key] = edge[key]
                rec[key + "_key"] = array_key
            edges.append(rec)
        np.savez_compressed(stage/"edge_support.npz", **arrays)
        support_asset = _asset(stage/"edge_support.npz", role="incidence_source_support")
        support_asset["path"] = str(final/"edge_support.npz")
        with (stage/"incidence.jsonl").open("wb") as stream:
            for edge in edges:
                stream.write(canonical_bytes(edge))
        edge_asset = _asset(stage/"incidence.jsonl", role="incidence_edges")
        edge_asset["path"] = str(final/"incidence.jsonl")
        meta.update({"edges": edge_asset, "edge_support": support_asset,
                     "edge_count": len(edges), "stage_assets": [edge_asset, support_asset]})
        (stage/"incidence_manifest.json").write_bytes(canonical_bytes(meta))
    out = _fresh_publish(output_dir, write)
    return _asset(out/"incidence_manifest.json", role="incidence_manifest")


def load_incidence(manifest):
    meta, path = _read(manifest)
    if meta.get("schema") != INCIDENCE_SCHEMA:
        _error("COORDINATE_CONTRACT_UNSUPPORTED", "Expected v5 incidence")
    for rec in meta.get("assets", []) + meta.get("stage_assets", []):
        _asset(rec["path"], rec["sha256"])
    with np.load(meta["edge_support"]["path"], allow_pickle=False) as arrays:
        edges = []
        for line in Path(meta["edges"]["path"]).read_text().splitlines():
            if not line.strip():
                continue
            edge = json.loads(line)
            for key in ("source_indices", "source_row_ids"):
                edge[key] = arrays[edge.pop(key + "_key")].copy()
            edges.append(edge)
    result = {**meta, "edges": edges}
    if path:
        result["incidence_manifest"] = _asset(path, role="incidence_manifest")
    return result
