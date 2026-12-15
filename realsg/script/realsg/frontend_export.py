"""Validated fresh-directory native ScanNet-SG export for new frontends."""
from __future__ import annotations

from pathlib import Path
import ctypes
import errno
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from .frontend_contract import (FrontendResult, OwnershipPolicy, canonical_bytes,
                                json_sha, load_frontend_result, resolve_ownership,
                                verify_assets)
from .graph_contract import ContractError, load_json, sha256_file, source_uid
from .scan_bundle import index_native_ply, load_scan_bundle
from .visualization_bundle import write_native_visualization


def _write_json(path, value):
    Path(path).write_bytes(canonical_bytes(value))


def _write_topology_map(path, value):
    """Write the public ScanNet-SG graph as readable, indented JSON.

    Other manifests use canonical compact bytes for deterministic hashes; the
    topology map is a user-facing dataset artifact and follows the upstream
    TopologyMap.write_to_json() formatting contract (indent=4).
    """
    try:
        text = json.dumps(value, ensure_ascii=False, indent=4, allow_nan=False) + "\n"
    except (TypeError, ValueError) as error:
        raise ContractError(f"Invalid ScanNet-SG topology map: {error}") from error
    Path(path).write_text(text, encoding="utf-8")


def _drvfs_windows_path(path):
    """Return a native path only for an actual WSL drive mount."""
    import re
    path = Path(path).absolute()
    for line in Path("/proc/mounts").read_text().splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[2] not in {"9p", "drvfs"}:
            continue
        match = re.search(r"(?:^|[;,])path=([A-Za-z]:)(?:[;,]|$)", fields[3])
        if match is None:
            continue
        mount = Path(fields[1].replace("\\040", " "))
        try:
            relative = path.relative_to(mount)
        except ValueError:
            continue
        return match.group(1) + "\\" + str(relative).replace("/", "\\")
    return None


def _native_windows_directory_operation(operation, source, destination=None):
    """Use Windows directory primitives when DrvFS lacks Linux semantics."""
    import base64
    source = _drvfs_windows_path(source)
    destination = _drvfs_windows_path(destination) if destination is not None else None
    if source is None or (operation == "move" and destination is None):
        raise ContractError("Windows directory fallback requires an actual drive mount")
    payload = base64.b64encode(json.dumps([source, destination]).encode()).decode("ascii")
    statement = ("[IO.Directory]::Move($paths[0], $paths[1])" if operation == "move"
                 else "[IO.Directory]::Delete($paths[0], $false)")
    script = ("$ErrorActionPreference='Stop'; $paths=ConvertFrom-Json "
              "([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('" + payload + "'))); "
              "try { " + statement + "; exit 0 } catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }")
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    result = subprocess.run(["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
        "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True, text=True, errors="replace", timeout=60)
    if result.returncode:
        raise OSError("Native directory " + operation + " failed: " + result.stderr.strip())


def _publish_no_replace(stage, output):
    """Publish atomically without replacing even an empty raced destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    number = errno.ENOSYS
    if rename is not None:
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
                           ctypes.c_uint]
        rename.restype = ctypes.c_int
        if not rename(-100, os.fsencode(stage), -100, os.fsencode(output), 1):
            return
        number = ctypes.get_errno()
    if number == errno.EEXIST:
        raise FileExistsError(output)
    if number in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP} and _drvfs_windows_path(stage):
        try:
            _native_windows_directory_operation("move", stage, output)
        except OSError:
            if os.path.lexists(output):
                raise FileExistsError(output) from None
            raise
        return
    raise OSError(number, os.strerror(number), str(output))


def _write_ply(path, points, colors):
    dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data = np.empty(len(points), dtype=dtype)
    for k, axis in zip(("x", "y", "z"), range(3)):
        data[k] = points[:, axis]
    for k, axis in zip(("red", "green", "blue"), range(3)):
        data[k] = colors[:, axis]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property double x\nproperty double y\nproperty double z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(data.tobytes())


def _fit_box(points):
    """Deterministic PCA OBB, with explicit axis-aligned degeneracy fallback."""
    mean = points.mean(axis=0)
    cov = (points - mean).T @ (points - mean) / max(1, len(points))
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values, matrix = values[order], vectors[:, order]
    # Degenerate and repeated eigenspaces do not define stable principal axes.
    tolerance = max(float(values[0]), 1.0) * 1e-10
    if len(points) < 4 or values[-1] <= tolerance or np.any(np.abs(np.diff(values)) <= tolerance):
        matrix = np.eye(3)
        method = "axis_aligned_degenerate_or_repeated_eigenspace"
    else:
        for axis in range(3):
            dominant = np.argmax(np.abs(matrix[:, axis]))
            if matrix[dominant, axis] < 0:
                matrix[:, axis] *= -1
        if np.linalg.det(matrix) < 0:
            matrix[:, -1] *= -1
        method = "deterministic_pca_support_extrema"
    local = points @ matrix
    lower, upper = local.min(axis=0), local.max(axis=0)
    extent = np.maximum(upper - lower, 1e-4)
    center = ((lower + upper) / 2) @ matrix.T
    quat = Rotation.from_matrix(matrix).as_quat()
    shape = {"length": float(extent[0]), "width": float(extent[1]), "height": float(extent[2]),
             "orientation": dict(zip(("x", "y", "z", "w"), quat.tolist()))}
    return center.tolist(), shape, method



def _fit_node_geometry(points):
    """Equal-weight observed-point centroid; keep the fitted box in place.

    center_offset uses world axes and is added to node.position for box geometry.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Node geometry requires finite nonempty Nx3 points")
    box_center, shape, method = _fit_box(points)
    centroid = np.mean(points, axis=0, dtype=np.float64)
    shape['center_offset'] = (np.asarray(box_center) - centroid).tolist()
    return centroid.tolist(), shape, method

def _read_records(value):
    if value is None:
        return {}, None
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser().resolve(strict=True)
        return load_json(path), {"path": str(path), "sha256": sha256_file(path),
                                 "bytes": path.stat().st_size, "role": "semantic_feature_observation_input"}
    canonical_bytes(value)
    return value, None


def _semantic(record):
    if record is None:
        return {"name": "unknown", "name_status": "unknown", "evidence_refs": [],
                "reason": "No independently supplied naming evidence"}
    if not isinstance(record, dict):
        raise ContractError("Semantic record must be an object")
    result = dict(record)
    status = result.get("name_status")
    if status not in ("predicted", "ambiguous", "unknown"):
        raise ContractError("name_status must be predicted/ambiguous/unknown")
    if status == "predicted":
        if (not isinstance(result.get("name"), str) or not result["name"].strip()
                or result["name"].lower() == "unknown" or not result.get("evidence_refs")
                or not result.get("provider")):
            raise ContractError("A predicted name needs provider and evidence_refs")
    else:
        result["name"] = "unknown"
    canonical_bytes(result)
    return result


def _feature(record, modality, semantic):
    missing = {"valid": False, "values": [], "reason": "No feature supplied",
               "feature_space_id": None, "source_observations": []}
    if record is None:
        return missing
    if not isinstance(record, dict) or not isinstance(record.get("valid"), bool):
        raise ContractError("Feature record needs explicit boolean valid")
    result = dict(record)
    if not result["valid"]:
        if result.get("values", []) != []:
            raise ContractError("Invalid features must not carry native vector values")
        result["values"] = []
        if not result.get("reason"):
            raise ContractError("Invalid feature needs missing reason")
        return result
    # Text features may encode an object description even when its category is
    # unknown; their provenance and source observations still must be real.
    vector = np.asarray(result.get("values"), dtype=float)
    if vector.ndim != 1 or not len(vector) or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
        raise ContractError("Valid features must be finite, nonempty, nonzero vectors")
    if not isinstance(result.get("feature_space_id"), str) or not result["feature_space_id"]:
        raise ContractError("Valid feature needs feature_space_id")
    provenance = result.get("provenance")
    if not isinstance(provenance, dict) or not all(
            provenance.get(key) for key in ("model", "weights_sha256", "preprocessing", "pooling")):
        raise ContractError("Valid feature needs model/weights/preprocessing/pooling provenance")
    if not result.get("source_observations"):
        raise ContractError("Valid feature needs actual source_observations")
    result["values"] = vector.tolist()
    result["dimensions"] = len(vector)
    canonical_bytes(result)
    return result


def _native_python_readback(stage):
    root = Path(__file__).resolve().parents[3]
    module_path = root / "script/include/topology_map.py"
    sys.path.insert(0, str(module_path.parent))
    try:
        spec = importlib.util.spec_from_file_location("realsg_native_topology_readback", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.TopologyMap()
        model.read_from_json((stage / "topology_map.json").read_text())
        return {"status": "passed", "reader": str(module_path),
                "objects": len(model.object_nodes.nodes)}
    finally:
        sys.path.pop(0)


def _build_native_reader(work):
    root = Path(__file__).resolve().parents[3]
    code = '''#include "topology_map.h"
int main(int argc,char**argv) {
 if(argc!=2)return 2; TopologyMap map; map.load(argv[1]);
 if(map.object_nodes.empty())return 3;
 for(const auto& [key,n]:map.object_nodes) {
  if(key!=n.id || !n.position.allFinite() ||
     !n.visual_embedding.allFinite() || !n.text_embedding.allFinite())return 4;
  auto box=std::dynamic_pointer_cast<OrientedBox>(n.shape);
  if(!box || !(box->length>0 && box->width>0 && box->height>0))return 5;
 }
 return 0;
}
'''
    src = Path(work) / "read.cpp"
    binary = Path(work) / "read"
    src.write_text(code)
    includes = [root / "include", Path("/usr/include/eigen3"),
                Path(sys.prefix) / "include/eigen3", root / "realsg/.runtime/eigen3"]
    build = subprocess.run(["g++", "-std=c++17", "-O0",
                            *("-I" + str(path) for path in includes), str(src), "-o", str(binary)],
                           text=True, capture_output=True)
    if build.returncode:
        raise ContractError("Native C++ checker build failed: " + build.stderr[-2000:])
    return binary, hashlib.sha256(code.encode()).hexdigest()


def _native_cpp_readback(stage):
    root = Path(__file__).resolve().parents[3]
    with tempfile.TemporaryDirectory(prefix="realsg-native-reader-") as work:
        binary, source_hash = _build_native_reader(work)
        run = subprocess.run([str(binary), str(stage / "topology_map.json")],
                             text=True, capture_output=True)
        if run.returncode:
            raise ContractError("Native C++ readback failed: " + run.stderr[-2000:])
    return {"status": "passed", "reader": str(root / "include/topology_map.h"),
            "source_sha256": source_hash,
            "vector_dimensions": "native_reader_accepts_empty_or_actual_dimensions"}


def validate_frontend_export(directory, *, native_readers=False, verify_inputs=True):
    """Independent ID, support, box, feature and source-immutability checks."""
    stage = Path(directory).resolve(strict=True)
    graph = load_json(stage / "topology_map.json")
    records = load_json(stage / "frontend_provenance.json")
    nodes = graph["object_nodes"]["nodes"]
    if not nodes:
        raise ContractError("No exported nonempty instances")
    info, supports = index_native_ply(stage / "instance_cloud.ply", set(nodes))
    with np.load(stage / "source_geometry.npz", allow_pickle=False) as source:
        points, colors = source["points"], source["colors"]
    with np.load(stage / "ownership.npz", allow_pickle=False) as ownership:
        owner = ownership["owner"]
        source_rows = ownership["export_to_source_row"]
    if source_rows.shape != (len(points),) or not np.array_equal(source_rows, np.arange(len(points))):
        raise ContractError("Invalid export/source row map")
    if owner.shape != (len(points),) or len(owner) != info["vertex_count"]:
        raise ContractError("Source/ownership/PLY counts differ")
    # Read the exact PLY rows independently of node support counts.
    with (stage / "instance_cloud.ply").open("rb") as stream:
        while stream.readline().strip() != b"end_header":
            if stream.tell() > 65536:
                raise ContractError("Invalid PLY header")
        data = np.fromfile(stream, dtype=[("xyz", "<f8", (3,)), ("rgb", "u1", (3,))])
    decoded = data["rgb"].astype(np.int64) @ np.array([1, 255, 255**2])
    if not np.array_equal(decoded, owner) or not np.array_equal(data["xyz"], points):
        raise ContractError("PLY rows differ from source/owner")
    if not np.all(owner >= 0) or not np.all(owner < 255**3):
        raise ContractError("Ownership has noncanonical IDs")
    semantic_sidecar = load_json(stage / "semantics.json")
    feature_sidecar = load_json(stage / "features.json")
    idmap = load_json(stage / "id_map.json")
    mapping = idmap["proposal_to_native_id"]
    if set(mapping.values()) != set(nodes) or len(mapping.values()) != len(set(mapping.values())):
        raise ContractError("Proposal/native ID map is not one-to-one onto nodes")
    with np.load(stage / "supports.npz", allow_pickle=False) as support_file:
        for proposal in records["proposals"]:
            raw = support_file[proposal["indices_key"]]
            if (raw.ndim != 1 or raw.dtype.kind not in "iu" or len(raw) != proposal["raw_point_count"]
                    or np.any(raw < 0) or np.any(raw >= len(points))
                    or len(np.unique(raw)) != len(raw)):
                raise ContractError("Invalid preserved raw proposal support")
        by_id = {p["proposal_id"]: p for p in records["proposals"]}
        for pid, native_id in mapping.items():
            if pid not in by_id or by_id[pid]["native_id"] != native_id:
                raise ContractError("Proposal provenance/native map mismatch")
            selected = np.flatnonzero(owner == int(native_id))
            if not np.array_equal(selected, support_file["native_" + native_id]):
                raise ContractError("Support/source map mismatch")
            if not np.isin(selected, support_file[by_id[pid]["indices_key"]]).all():
                raise ContractError("Retained support was invented outside its raw proposal")
    box_excess = 0.
    for key, node in nodes.items():
        if node["id"] != key:
            raise ContractError("Native key/id mismatch")
        if not int(key) or supports[key]["row_count"] == 0:
            raise ContractError("Empty native support")
        local = points[owner == int(key)]
        shape = node["shape"]
        quat = np.array([shape["orientation"][k] for k in ("x", "y", "z", "w")])
        center = np.array(node["position"])
        offset = np.asarray(shape.get("center_offset", [0., 0., 0.]), dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ContractError("Invalid box center offset")
        if "center_offset" in shape and not np.allclose(center, np.mean(local, axis=0, dtype=np.float64), atol=1e-7, rtol=0):
            raise ContractError("Node position is not its observed-point centroid")
        center = center + offset
        if "box_center" in node and not np.allclose(np.asarray(node["box_center"]), center, atol=1e-7, rtol=0):
            raise ContractError("Explicit box center differs from shape offset")
        extent = np.array([shape[k] for k in ("length", "width", "height")])
        if (not np.isfinite(center).all() or not np.isfinite(quat).all()
                or not np.isclose(np.linalg.norm(quat), 1., atol=1e-8)
                or not np.isfinite(extent).all() or np.any(extent <= 0)):
            raise ContractError("Invalid native box")
        transformed = (local - center) @ Rotation.from_quat(quat).as_matrix()
        excess = float(np.max(np.abs(transformed) - extent / 2))
        box_excess = max(box_excess, excess)
        if excess > records["numeric_tolerances"]["box_containment_m"]:
            raise ContractError("Native box does not contain its declared support")
        semantic = _semantic(semantic_sidecar[key])
        for modality, field in (("visual", "visual_embedding"), ("text", "text_embedding")):
            feature = _feature(feature_sidecar[key][modality], modality, semantic)
            if node[field] != feature["values"]:
                raise ContractError("Native embedding differs from feature record")
        if node["name"] != semantic["name"]:
            raise ContractError("Native name differs from semantic evidence")
    count = int(np.count_nonzero(owner))
    residual = int(np.count_nonzero(owner == 0))
    if count + residual != len(points) or residual != info["background_row_count"]:
        raise ContractError("Source partition is not conserved")
    if verify_inputs:
        verify_assets(records["inputs"])
    receipt_file = stage / "completion_receipt.json"
    if receipt_file.exists():
        receipt = load_json(receipt_file)
        if receipt.get("status") != "complete":
            raise ContractError("Invalid completion status")
        for record in receipt["assets"]:
            asset = (stage / record["path"]).resolve()
            if not asset.is_relative_to(stage) or not asset.is_file() or sha256_file(asset) != record["sha256"]:
                raise ContractError("Export receipt asset mismatch: " + record["path"])
    checks = {"status": "passed", "source_rows": len(points), "assigned_rows": count,
              "residual_rows": residual, "objects": len(nodes), "box_max_excess_m": box_excess,
              "ids_and_source_rows": "passed", "features_and_missing": "passed",
              "source_immutability": "passed" if verify_inputs else "not_checked"}
    if native_readers:
        checks["native_python"] = _native_python_readback(stage)
        checks["native_cpp"] = _native_cpp_readback(stage)
    return checks


def export_native_frontend(manifest, output_dir, *, semantics=None, features=None,
                           observations=None, policy=OwnershipPolicy(), native_readers=True,
                           prepublish_check=None):
    """Export one object cut to a fresh directory only after stage validation."""
    result = manifest if isinstance(manifest, FrontendResult) else load_frontend_result(manifest)
    policy.validate()
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if any(output == Path(a["path"]) or output in Path(a["path"]).parents for a in result.assets):
        raise ContractError("Output would contain an input asset")
    semantic_records, semantic_asset = _read_records(semantics)
    feature_records, feature_asset = _read_records(features)
    observation_records, observation_asset = _read_records(observations)
    if not all(isinstance(x, dict) for x in (semantic_records, feature_records, observation_records)):
        raise ContractError("Semantic/feature/observation inputs must be keyed dictionaries")
    known = {p.proposal_id for p in result.proposals}
    if any(set(x) - known for x in (semantic_records, feature_records, observation_records)):
        raise ContractError("Sidecar references unknown proposal IDs")
    inputs = list(result.assets) + [a for a in (semantic_asset, feature_asset, observation_asset) if a]
    verify_assets(inputs)
    owner, idmap, audit = resolve_ownership(result, policy)
    if not idmap:
        raise ContractError("Ownership produced no nonempty objects; no success export")
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".stage-", dir=output.parent))
    try:
        # Always preserve all source measurements and residual rows.
        np.savez_compressed(stage / "source_geometry.npz", **result.source_arrays)
        np.savez_compressed(stage / "ownership.npz", owner=owner,
                            export_to_source_row=np.arange(len(owner), dtype=np.int64))
        colors = np.column_stack((owner % 255, owner // 255 % 255,
                                  owner // 255**2 % 255)).astype(np.uint8)
        _write_ply(stage / "instance_cloud.ply", result.points, colors)
        _write_ply(stage / "source_rgb.ply", result.points, result.colors)
        supports = {}
        nodes, semantic_output, feature_output, observation_output = {}, {}, {}, {}
        proposal_records = []
        uidmap = {}
        for j, proposal in enumerate(result.proposals):
            raw_key = f"proposal_{j}"
            supports[raw_key] = proposal.point_indices
            native_id = idmap.get(proposal.proposal_id)
            proposal_records.append({"proposal_id": proposal.proposal_id, "indices_key": raw_key,
                                     "score": proposal.score, "provider": proposal.provider,
                                     "metadata": proposal.metadata,
                                     "raw_point_count": len(proposal.point_indices),
                                     "native_id": native_id})
            if native_id is None:
                continue
            retained = np.flatnonzero(owner == int(native_id))
            supports["native_" + native_id] = retained
            semantic = _semantic(semantic_records.get(proposal.proposal_id))
            supplied = feature_records.get(proposal.proposal_id, {})
            visual = _feature(supplied.get("visual"), "visual", semantic)
            text = _feature(supplied.get("text"), "text", semantic)
            center, shape, method = _fit_node_geometry(result.points[retained])
            uid = source_uid(result.metadata["dataset"], result.metadata["scan_id"],
                             result.metadata["run_id"] + "/frontend_objects", proposal.proposal_id)
            uidmap[native_id] = uid
            nodes[native_id] = {"id": native_id, "name": semantic["name"], "position": center,
                                "box_center": (np.asarray(center) + shape["center_offset"]).tolist(),
                                "shape": shape, "visual_embedding": visual["values"],
                                "text_embedding": text["values"], "name_status": semantic["name_status"],
                                "source_uid": uid, "point_count": len(retained), "box_method": method}
            semantic_output[native_id] = semantic
            feature_output[native_id] = {"visual": visual, "text": text}
            observation_output[native_id] = observation_records.get(proposal.proposal_id, {
                "status": "unavailable", "reason": "No graph-free observation table supplied"})
        np.savez_compressed(stage / "supports.npz", **supports)
        provenance = {"schema_version": 1, "metadata": result.metadata, "inputs": inputs,
                      "input_manifest_sha256": json_sha(result.manifest),
                      "ownership": audit, "proposals": proposal_records,
                      "numeric_tolerances": {"box_containment_m": 1e-7, "quaternion_norm": 1e-8},
                      "source_point_mapping": result.metadata.get("source_point_mapping", {
                          "domain": "source_geometry_row", "raw_measurement_mapping": "unavailable"}),
                      "code": {Path(__file__).name: sha256_file(Path(__file__)),
                               "frontend_contract.py": sha256_file(Path(__file__).with_name("frontend_contract.py"))},
                      "sidecar_input_sha256": {"semantics": json_sha(semantic_records),
                                                "features": json_sha(feature_records),
                                                "observations": json_sha(observation_records)}}
        graph = {"object_nodes": {"nodes": nodes},
                 "edge_hypotheses": {},
                 "geometry_provenance": {"source": "instance_cloud.ply",
                     "coordinate_frame": result.metadata["coordinate_frame"], "length_unit": "m",
                     "geometry_origin": "input_source_geometry", "completed_geometry": False,
                     "row_mapping": "ownership.npz:export_to_source_row"},
                 "pipeline_provenance": {"frontend": result.metadata["frontend"],
                     "run_id": result.metadata["run_id"], "GT_used_for_generation": False,
                     "length_unit": "m", "exporter": "realsg.frontend_export.v1"}}
        _write_topology_map(stage / "topology_map.json", graph)
        _write_json(stage / "frontend_provenance.json", provenance)
        _write_json(stage / "id_map.json", {"proposal_to_native_id": idmap, "native_id_to_uid": uidmap,
                                           "encoding": "R+255*G+255^2*B;0=residual",
                                           "source_rows_preserved": True})
        _write_json(stage / "semantics.json", semantic_output)
        _write_json(stage / "features.json", feature_output)
        _write_json(stage / "observations.json", observation_output)
        checks = validate_frontend_export(stage, native_readers=native_readers)
        # A read-only import must also accept this as a genuine native graph.
        imported = load_scan_bundle(stage, dataset=result.metadata["dataset"],
                                    scan_id=result.metadata["scan_id"],
                                    source_namespace=result.metadata["run_id"])
        checks["scan_bundle_import"] = {"status": "passed", "nodes": len(imported.nodes)}
        _write_json(stage / "validation.json", checks)
        # Semantic-only wrappers may validate a frozen native reference and
        # bind external assets before this directory receives a success receipt.
        if prepublish_check is not None:
            extra_inputs = prepublish_check(stage)
            if extra_inputs:
                verify_assets(extra_inputs)
                inputs.extend(extra_inputs)
        # Bind the final graph bytes after semantic wrappers have finished.
        # Commands name the publication directory, never the temporary stage.
        visualization = write_native_visualization(stage, publish_dir=output)
        checks["visualization_bundle"] = {"status": "passed",
            "point_count": visualization["point_count"], "enable_picking": False,
            "config": "visualization_config.json"}
        _write_json(stage / "validation.json", checks)
        assets = [{"path": str(p.relative_to(stage)), "sha256": sha256_file(p),
                   "bytes": p.stat().st_size} for p in sorted(stage.iterdir()) if p.is_file()]
        receipt = {"schema_version": 1, "status": "complete",
                   "scope": "native_frontend_export_profile",
                   "A2_quality_or_frontend_selection_completed": False,
                   "frontend": result.metadata["frontend"], "run_id": result.metadata["run_id"],
                   "input_manifest_sha256": provenance["input_manifest_sha256"],
                   "checks": checks, "assets": assets,
                   "limitations": ["Export validity does not establish segmentation or naming accuracy.",
                       "No persistent identity or cross-scan transform assigned.",
                       "Empty edges/parts are explicit unavailable capabilities."]}
        _write_json(stage / "completion_receipt.json", receipt)
        verify_assets(inputs)
        if output.exists():
            raise FileExistsError(output)
        # Refuse replacing nonempty or concurrently published destinations.
        _publish_no_replace(stage, output)
        return output / "completion_receipt.json"
    except Exception as error:
        _write_json(stage / "failure_receipt.json", {"status": "failed",
                    "exception": type(error).__name__, "reason": str(error)})
        raise
