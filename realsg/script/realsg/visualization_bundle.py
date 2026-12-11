"""Bound natural-RGB and native graph visualization deliverables.

This module writes data/configuration only. It never starts a viewer, changes
geometry, predicts semantics, or modifies the viewer's independent RGB/picking
switches. Config argv are reviewable commands, not a new viewer format.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .graph_contract import ContractError, sha256_file

_SCHEMA = "realsg_visualization_bundle_v1"
_X11 = ["env", "-u", "WAYLAND_DISPLAY", "-u", "WAYLAND_SOCKET",
        "XDG_SESSION_TYPE=x11", "LIBGL_ALWAYS_SOFTWARE=true"]
_PLY_DTYPE = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                       ("red", "u1"), ("green", "u1"), ("blue", "u1")])


def _new_text(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(value)


def _new_json(path, value):
    _new_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def _arrays(source):
    with np.load(source, allow_pickle=False) as data:
        points = np.array(data["points"], copy=True)
        colors = np.array(data["colors"], copy=True)
    if (points.ndim != 2 or points.shape[1:] != (3,) or not len(points)
            or points.dtype.kind != "f" or not np.all(np.isfinite(points))):
        raise ContractError("Visualization source requires nonempty finite float Nx3 points")
    if colors.shape != points.shape or colors.dtype != np.dtype("uint8"):
        raise ContractError("Visualization RGB requires unchanged uint8 Nx3 source colors")
    return points, colors


def _array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _write_rgb(path, points, colors):
    data = np.empty(len(points), dtype=_PLY_DTYPE)
    for column, name in enumerate(("x", "y", "z")):
        data[name] = points[:, column]
    for column, name in enumerate(("red", "green", "blue")):
        data[name] = colors[:, column]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property double x\nproperty double y\nproperty double z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with Path(path).open("xb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(data.tobytes())


def _read_ply(path, *, allow_empty=False):
    # Native exporters use scalar binary vertices. Read properties independently
    # so a shuffled/extra property cannot silently pass an XYZ/RGB binding.
    types = {"double":"<f8", "float":"<f4", "uchar":"u1", "uint8":"u1"}
    props = []
    count, fmt, element = None, None, None
    with Path(path).open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ContractError("Visualization asset is not PLY")
        for _ in range(4096):
            line = stream.readline()
            if not line or len(line) > 65536:
                raise ContractError("Invalid visualization PLY header")
            tokens = line.decode("ascii").split()
            if not tokens:
                continue
            if tokens[0] == "format":
                fmt = tokens[1]
            elif tokens[0] == "element":
                element = tokens[1]
                if element == "vertex":
                    if count is not None:
                        raise ContractError("Repeated visualization PLY vertices")
                    count = int(tokens[2])
                elif int(tokens[2]):
                    raise ContractError("Point-only visualization PLY required")
            elif tokens[0] == "property" and element == "vertex":
                if len(tokens) != 3 or tokens[1] not in types:
                    raise ContractError("Unsupported visualization PLY property")
                props.append((tokens[2], types[tokens[1]]))
            elif tokens[0] == "end_header":
                break
        else:
            raise ContractError("Oversized visualization PLY header")
        if fmt != "binary_little_endian" or count is None or count < (0 if allow_empty else 1):
            raise ContractError("Binary nonempty point-only PLY required")
        names = [k for k,_ in props]
        if len(set(names)) != len(names) or not set(_PLY_DTYPE.names) <= set(names):
            raise ContractError("Visualization PLY lacks unique XYZ/RGB")
        data = np.fromfile(stream, dtype=np.dtype(props), count=count)
        if len(data) != count or stream.read(1):
            raise ContractError("Truncated or trailing visualization PLY rows")
    xyz = np.column_stack([data[k] for k in ("x","y","z")])
    rgb = np.column_stack([data[k] for k in ("red","green","blue")])
    if rgb.dtype != np.dtype("uint8") or not np.all(np.isfinite(xyz)):
        raise ContractError("Invalid visualization XYZ/RGB representation")
    return xyz, rgb


def _ensure_rgb(path, points, colors):
    if Path(path).exists():
        xyz, rgb = _read_ply(path)
        if not np.array_equal(xyz, points) or not np.array_equal(rgb, colors):
            raise ContractError("Existing source_rgb.ply differs from source XYZ/RGB row order")
    else:
        _write_rgb(path, points, colors)
    xyz, rgb = _read_ply(path)
    if not np.array_equal(xyz, points) or not np.array_equal(rgb, colors):
        raise ContractError("RGB visualization failed source row binding")


def _manifest_binding(manifest, points, colors):
    if manifest is None:
        return None
    if isinstance(manifest, (str, Path)):
        path = Path(manifest).expanduser().resolve(strict=True)
        value = json.loads(path.read_text())
        reference = {"path":str(path), "sha256":sha256_file(path)}
        base = path.parent
    elif isinstance(manifest, dict):
        value = manifest
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        reference = {"path":None, "canonical_sha256":hashlib.sha256(raw).hexdigest()}
        base = Path.cwd()
    else:
        raise ContractError("Invalid source visualization manifest")
    asset = value.get("source_geometry", {})
    if not isinstance(asset, dict) or not asset.get("path") or not asset.get("sha256"):
        raise ContractError("Visualization manifest lacks source geometry binding")
    source = Path(asset["path"]).expanduser()
    if not source.is_absolute():
        source = base / source
    source = source.resolve(strict=True)
    if sha256_file(source) != asset["sha256"]:
        raise ContractError("Changed source manifest geometry")
    other_points, other_colors = _arrays(source)
    if not np.array_equal(points, other_points) or not np.array_equal(colors, other_colors):
        raise ContractError("Manifest source rows differ from visualization source")
    return {**reference, "source_geometry": {"path":str(source),"sha256":asset["sha256"]}}


def _asset(directory, name):
    path = Path(directory) / name
    if not path.is_file():
        raise ContractError("Missing required visualization asset: " + name)
    return {"path":name, "sha256":sha256_file(path), "bytes":path.stat().st_size}


def _source_metadata(metadata):
    data = dict(metadata or {})
    if data.get("length_unit") != "m" or not isinstance(data.get("coordinate_frame"),str) or not data["coordinate_frame"]:
        raise ContractError("Visualization needs explicit metre unit and coordinate frame")
    return {k:data[k] for k in ("dataset","scan_id","run_id","length_unit","coordinate_frame") if k in data}


def _preflight(directory, filenames):
    path = Path(directory).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        if (path/name).exists():
            raise FileExistsError(path/name)
    return path


def _command(argv):
    return shlex.join([str(item) for item in argv])


def write_source_visualization(source_npz, output_dir, *, source_manifest=None,
                               metadata=None, publish_dir=None):
    """Write same-row natural RGB while source construction is still underway.

    Existing RGB is verified without rewriting. Config/README are fresh-only.
    source_manifest may be a saved file or an in-memory source-manifest dict.
    """
    source = Path(source_npz).expanduser().resolve(strict=True)
    out = _preflight(output_dir, ("source_visualization_config.json","SOURCE_VISUALIZE.md"))
    final = Path(publish_dir).expanduser().resolve() if publish_dir is not None else out
    points, colors = _arrays(source)
    if metadata is None and source_manifest is not None:
        metadata = (json.loads(Path(source_manifest).read_text())
                    if isinstance(source_manifest,(str,Path)) else source_manifest)
    meta = _source_metadata(metadata)
    binding = _manifest_binding(source_manifest, points, colors)
    _ensure_rgb(out/"source_rgb.ply", points, colors)
    code = ("import sys, open3d as o3d; "
            "p=o3d.io.read_point_cloud(sys.argv[1]); "
            "o3d.visualization.draw_geometries([p],window_name='RealSG natural RGB')")
    argv = _X11 + [sys.executable, "-c", code, str(final/"source_rgb.ply")]
    config = {"schema":_SCHEMA,"stage":"source","metadata":meta,"point_count":len(points),
              "row_order":"source_geometry.npz row order, unchanged", "rgb_semantics":"natural measured source RGB",
              "array_binding":{"points_dtype":str(points.dtype),"points_sha256":_array_sha(points),
                               "colors_dtype":str(colors.dtype),"colors_sha256":_array_sha(colors)},
              "source_geometry_input":{"path":str(source),"sha256":sha256_file(source)},
              "source_manifest":binding,"assets":{"rgb":_asset(out,"source_rgb.ply")},
              "graph":None,"graph_available":False,"enable_picking":False,
              "viewer":{"argv":argv,"command":_command(argv)},"publish_directory":str(final)}
    _new_json(out/"source_visualization_config.json",config)
    _new_text(out/"SOURCE_VISUALIZE.md", "# RealSG natural RGB 3D reference\n\n"
              "This view preserves the measured source XYZ/RGB row order. No scene graph is available at this stage.\n\n"
              "Run in an Ubuntu-D terminal:\n\n```bash\n" + _command(argv) + "\n```\n")
    return config


def write_native_visualization(native_dir, *, source_manifest=None, publish_dir=None,
                               repo_root=None, python_executable=None):
    """Validate and describe final RGB/instance/graph views; no GUI is launched."""
    out = _preflight(native_dir,("visualization_config.json","VISUALIZE.md"))
    final = Path(publish_dir).expanduser().resolve() if publish_dir is not None else out
    root = Path(repo_root).expanduser().resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
    python = str(python_executable or sys.executable)
    points, colors = _arrays(out/"source_geometry.npz")
    graph = json.loads((out/"topology_map.json").read_text())
    nodes = graph.get("object_nodes",{}).get("nodes")
    if not isinstance(nodes,dict) or not nodes:
        raise ContractError("Native visualization requires actual nonempty graph nodes")
    meta = _source_metadata(graph.get("geometry_provenance",{}))
    binding = _manifest_binding(source_manifest, points, colors)
    _ensure_rgb(out/"source_rgb.ply",points,colors)
    xyz, encoded = _read_ply(out/"instance_cloud.ply")
    if not np.array_equal(xyz,points):
        raise ContractError("Instance PLY XYZ row order differs from source")
    with np.load(out/"ownership.npz",allow_pickle=False) as ownership:
        owner = ownership["owner"]
        row_map = ownership["export_to_source_row"]
    if (owner.shape != (len(points),) or owner.dtype.kind not in "iu" or
            not np.array_equal(row_map,np.arange(len(points))) or np.any(encoded == 255)):
        raise ContractError("Native visualization ownership/source row contract failed")
    decoded = encoded.astype(np.int64) @ np.array([1,255,255**2])
    if not np.array_equal(decoded,owner):
        raise ContractError("Instance PLY and ownership IDs differ")
    if {str(int(i)) for i in np.unique(owner) if i} != set(nodes):
        raise ContractError("Native visualization graph/owner IDs differ")
    idmap = json.loads((out/"id_map.json").read_text())
    if set(idmap.get("native_id_to_uid",{})) != set(nodes):
        raise ContractError("Native visualization UID map differs from graph")
    viewer = root/"script/visualize_map.py"
    if not viewer.is_file():
        raise ContractError("RealSG visualization script unavailable")
    common = _X11 + [python,str(viewer),"--map_ply_path",str(final/"instance_cloud.ply"),
                     "--topology_map_path",str(final/"topology_map.json"),
                     "--show_bboxes","--show_edges","--node_radius","0.02"]
    linked = common + ["--show_rgb"]
    raw_edges = graph.get("edge_hypotheses",{})
    edge_count = len(raw_edges) if isinstance(raw_edges,(dict,list)) else None
    names = ("source_geometry.npz","source_rgb.ply","instance_cloud.ply","topology_map.json",
             "ownership.npz","id_map.json")
    config = {"schema":_SCHEMA,"stage":"native","metadata":meta,"point_count":len(points),
              "row_order":"all source rows, identical XYZ across RGB and instance views",
              "rgb_semantics":"natural measured source RGB","instance_color_semantics":"base255 instance ID, not appearance",
              "source_manifest":binding,"assets":{name:_asset(out,name) for name in names},
              "array_binding":{"points_sha256":_array_sha(points),"colors_sha256":_array_sha(colors)},
              "graph":{"path":"topology_map.json","object_node_count":len(nodes),"edge_hypothesis_count":edge_count,
                       "empty_edges_mean":"unavailable/no exported edges; not inferred relations"},
              "enable_picking":False,"publish_directory":str(final),
              "views":{"linked_rgb_and_graph":{"argv":linked,"command":_command(linked),"show_rgb":True},
                       "graph":{"argv":common,"command":_command(common),"show_rgb":False}},
              "picking_opt_in":"Append --enable_picking explicitly; independent of --show_rgb",
              "limitations":["Configuration is command delivery; viewer routing is unchanged.",
                             "Same points and more names do not certify geometry or semantic accuracy."]}
    _new_json(out/"visualization_config.json",config)
    text = ("# RealSG product visualization\n\n"
            "Natural RGB, instance point clouds, and the scene graph share the same source coordinates and row order. Picking is disabled by default.\n\n"
            "Ubuntu-D: natural RGB on the left; instances, graph nodes, boxes, and existing edges on the right, with synchronized camera controls:\n\n```bash\n"
            + _command(linked) + "\n```\n\n"
            "Scene graph in a single window:\n\n```bash\n" + _command(common) + "\n```\n\n"
            "To enable node selection, append `--enable_picking`; otherwise, the basic lighting renderer is used.\n"
            "Empty edge_hypotheses means no relations were exported. The configuration does not generate new edges.\n")
    _new_text(out/"VISUALIZE.md",text)
    return config
