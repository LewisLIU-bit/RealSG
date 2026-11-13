"""Package a completed RealSG scan as data, never as a source-code bundle.

The builder follows the successful stage receipts and the supported data roots.
It deliberately drops executable code, secrets, viewer galleries, and validation
snapshots while keeping the scan inputs, model evidence, masks, ownership, and
stage products needed to understand the published graph.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Iterable
import numpy as np

from .graph_contract import ContractError, load_json, sha256_file
from .visualization_bundle import _read_ply


ROOT = Path(__file__).resolve().parents[3]
_BUILD_DIRS = {
    "source", "source_oriented", "amg", "segmentation", "prepared",
    "targets", "finished", "semantic_refinement", "visual_features", "v8",
}
_CODE_SUFFIXES = {
    ".py", ".pyi", ".pyc", ".pyo", ".c", ".cc", ".cpp", ".cxx", ".h",
    ".hh", ".hpp", ".cu", ".cuh", ".sh", ".bash", ".bat", ".cmd", ".ps1",
    ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".so", ".dylib", ".dll",
    ".a", ".o",
}
_MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}
_SKIP_DIRS = {
    "gallery", "galleries", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "checkpoint", "checkpoints", "logs", "log",
}
_CHECK_FILES = {
    "preflight.json", "postflight.json", "final_verification.json", "run.seal.json",
    "recording_failure.json",
}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_check_file(path: Path) -> bool:
    name = path.name.lower()
    return (name in _CHECK_FILES or name.endswith("_preflight.json")
            or name.endswith(".stdout.log") or name.endswith(".stderr.log")
            or name in {"stdout.log", "stderr.log"})


def _is_prompt_asset(path: Path) -> bool:
    """Prompt text is runtime configuration, not a scene-product artifact."""
    return "prompt" in Path(path).stem.lower()


def _excluded_reason(path: Path) -> str | None:
    lower_parts = {part.lower() for part in path.parts}
    if (".gpt-vision.local.json" in path.name.lower()
            or any(part in {".local-secrets", ".ssh", ".aws", ".azure"} for part in lower_parts)):
        return "private credential/configuration; never copied to a scene product"
    if path.suffix.lower() in _CODE_SUFFIXES:
        return "executable source/runtime code; worker path and SHA are recorded only"
    if path.suffix.lower() in _MODEL_SUFFIXES:
        return "shared model/checkpoint dependency; recorded externally, not duplicated per scan"
    if path.suffix.lower() == ".bin" and any(token in path.name.lower() for token in ("weight", "model", "checkpoint")):
        return "shared model/checkpoint dependency; recorded externally, not duplicated per scan"
    if any(part.lower() in _SKIP_DIRS for part in path.parts):
        return "display-only gallery, transient checkpoint, or runtime log directory"
    if _is_check_file(path):
        return "validation/diagnostic snapshot, not a scene-construction data artifact"
    if path.name.endswith(".lock"):
        return "transient runtime lock"
    if path.name in {"completion.json", "input_binding.json"}:
        return "stage-control receipt; the compact product stage index records provenance"
    if path.suffix.lower() in {".html", ".htm"}:
        return "display-only report/gallery, not a scene data artifact"
    if path.suffix.lower() == ".md":
        return "run note or display instruction, not a measured scene data artifact"
    return None


class _Product:
    def __init__(self, output: Path):
        self.output = output
        self.files: dict[str, dict] = {}
        self.excluded: list[dict] = []
        self.aliases: dict[str, str] = {}

    def add_file(self, source: Path, relative: str, role: str,
                 *, original_path: str | None = None, aliases: Iterable[str] = ()) -> dict:
        src = Path(source).expanduser().resolve(strict=True)
        rel = Path(relative).as_posix()
        target = self.output / rel
        if target.resolve(strict=False) == self.output or not target.resolve(strict=False).is_relative_to(self.output):
            raise ContractError("Product asset path escapes the fresh output directory")
        digest = sha256_file(src)
        if target.exists():
            if not target.is_file() or sha256_file(target) != digest:
                raise ContractError("Conflicting scene data mapped to " + rel)
        elif src != target.resolve(strict=False):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
        row = self.files.get(rel)
        resolved_original = str(src)
        if row is None:
            row = {"original_path": original_path or resolved_original,
                   "resolved_original_path": resolved_original,
                   "path": rel, "sha256": digest,
                   "bytes": src.stat().st_size, "role": role}
            self.files[rel] = row
        elif row["sha256"] != digest:
            raise ContractError("Product index collision at " + rel)
        for alias in {resolved_original, str(Path(original_path).expanduser()) if original_path else resolved_original,
                      *(str(Path(x).expanduser()) for x in aliases)}:
            self.aliases[alias] = rel
        return row

    def exclude(self, source: Path, relative: str, reason: str) -> None:
        path = Path(source)
        try:
            digest = sha256_file(path) if path.is_file() else None
            size = path.stat().st_size if path.is_file() else None
        except OSError:
            digest, size = None, None
        row = {"path": str(path), "product_path": Path(relative).as_posix(), "reason": reason}
        if digest:
            row["sha256"] = digest
        if size is not None:
            row["bytes"] = size
        self.excluded.append(row)

    def copy_tree(self, source: Path, relative_root: str, role: str = "consumed_intermediate") -> None:
        logical = Path(source)
        try:
            physical = logical.resolve(strict=True)
        except FileNotFoundError:
            self.exclude(logical, relative_root, "missing optional stage directory")
            return
        if not physical.is_dir():
            self.exclude(logical, relative_root, "not a data directory")
            return
        target_root = self.output / relative_root
        if physical == target_root.resolve(strict=False):
            # The current build itself is already the construction/build tree.
            # Index/filter in place without walking a destination nested inside
            # the source and accidentally recursing into the product.
            source_is_output = True
        else:
            source_is_output = False
        target_root.mkdir(parents=True, exist_ok=True)
        # Stage receipts are rewritten below without append-only process logs.
        if Path(relative_root).name == "execution":
            return
        # Walk the resolved data directory, so reused-stage directory symlinks
        # materialize their data into the product rather than escaping as links.
        for directory, dirs, names in os.walk(physical, topdown=True, followlinks=False):
            current = Path(directory)
            kept_dirs = []
            for dirname in dirs:
                child = current / dirname
                if dirname.lower() in _SKIP_DIRS:
                    self.exclude(child, str(Path(relative_root) / child.relative_to(physical)),
                                 "transient checkpoint/log/gallery directory")
                elif child.is_symlink():
                    # Do not follow arbitrary nested links: only the explicitly
                    # selected stage root may be a reused parent-run link.
                    self.exclude(child, str(Path(relative_root) / child.relative_to(physical)),
                                 "nested symlink is not a declared stage input")
                else:
                    kept_dirs.append(dirname)
            dirs[:] = kept_dirs
            for name in names:
                item = current / name
                rel_inside = item.relative_to(physical)
                product_rel = (Path(relative_root) / rel_inside).as_posix()
                if _is_prompt_asset(item):
                    continue
                reason = _excluded_reason(item)
                if reason:
                    self.exclude(item, product_rel, reason)
                    continue
                if item.is_symlink():
                    try:
                        resolved = item.resolve(strict=True)
                    except FileNotFoundError:
                        self.exclude(item, product_rel, "broken symlink")
                        continue
                    if not resolved.is_file():
                        self.exclude(item, product_rel, "non-file symlink")
                        continue
                    if not source_is_output:
                        self.add_file(resolved, product_rel, role, original_path=str(item))
                    else:
                        self.add_file(item, product_rel, role, original_path=str(item))
                elif item.is_file():
                    self.add_file(item, product_rel, role, original_path=str(item))


def _decode_instance_ids(path: Path):
    xyz, rgb = _read_ply(path)
    ids = rgb.astype("int64") @ np.array([1, 255, 255**2], dtype="int64")
    return xyz, ids


def _validate_native(native: Path) -> tuple[dict, int, int]:
    graph_path = native / "topology_map.json"
    graph = load_json(graph_path)
    nodes = graph.get("object_nodes", {}).get("nodes") if isinstance(graph, dict) else None
    if not isinstance(nodes, dict):
        raise ContractError("ScanNet-SG topology_map.json must contain object_nodes.nodes")
    source_xyz, _ = _read_ply(native / "source_rgb.ply")
    instance_xyz, instance_ids = _decode_instance_ids(native / "instance_cloud.ply")
    if source_xyz.shape != instance_xyz.shape or not np.array_equal(source_xyz, instance_xyz):
        raise ContractError("Natural RGB and instance point clouds must have identical XYZ rows")
    graph_ids = {str(key) for key in nodes}
    point_ids = {str(int(value)) for value in np.unique(instance_ids) if int(value) > 0}
    if graph_ids != point_ids:
        raise ContractError("Graph nodes do not match decoded instance PLY IDs")
    if any(not isinstance(value, dict) for value in nodes.values()):
        raise ContractError("Every topology map node must be a JSON object")
    return graph, len(source_xyz), len(nodes)


def _write_json_new(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _raw_capture(product: _Product, capture: dict) -> None:
    camera = Path(capture.get("camera_info", ""))
    if camera.is_file():
        product.add_file(camera, "construction/raw/_info.txt", "camera_calibration")
    frames = capture.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ContractError("Capture manifest must contain build frames")
    for row in frames:
        fid = str(row["frame_id"])
        for field, subdir, suffix, role in (
            ("rgb", "rgb", ".jpg", "build_rgb"),
            ("depth", "depth", ".pgm", "build_depth"),
            ("pose", "pose", ".txt", "build_pose"),
        ):
            path = Path(row[field]).expanduser().resolve(strict=True)
            target_rel = f"construction/raw/{subdir}/{fid}{suffix}"
            product.add_file(path, target_rel, role)


def _raw_stage_assets(receipt: dict) -> list[dict]:
    binding = receipt.get("binding", {})
    rows = []
    for key in ("inputs", "outputs"):
        value = receipt.get(key, binding.get(key, []))
        if isinstance(value, list):
            rows.extend(x for x in value if isinstance(x, dict) and isinstance(x.get("path"), str))
    for value in (binding.get("policy"), binding.get("manifest"), binding.get("runner")):
        if isinstance(value, dict) and isinstance(value.get("path"), str):
            rows.append(value)
    return rows


def _stage_records(product: _Product, build: Path) -> tuple[list[dict], list[dict]]:
    """Summarize runtime receipts in product.json, without copying receipt files."""
    execution = build / "execution"
    order = ["source", "normals", "superpoints", "amg", "segmentation", "plan",
             "dino_visual", "targets", "attributes", "consensus",
             "joint_prepare", "joint", "export"]
    by_name = {}
    if execution.is_dir():
        for path in execution.glob("*.json"):
            if path.name.endswith("_preflight.json") or _is_check_file(path):
                continue
            if path.stem.endswith("_failure") or "recovery" in path.stem:
                continue
            try:
                value = load_json(path)
            except Exception:
                continue
            if isinstance(value, dict) and isinstance(value.get("binding"), dict):
                by_name[path.stem] = value

    stages, unresolved = [], []
    for name in order + sorted(set(by_name) - set(order)):
        if name not in by_name:
            continue
        receipt = by_name[name]
        binding = receipt["binding"]
        worker = binding.get("worker", {})
        refs = []
        for direction, assets in (("input", binding.get("inputs", [])),
                                  ("output", receipt.get("outputs", []))):
            for item in assets if isinstance(assets, list) else []:
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    continue
                original = item["path"]
                mapped = product.aliases.get(original)
                if mapped is None:
                    try:
                        resolved = str(Path(original).expanduser().resolve(strict=True))
                    except (FileNotFoundError, OSError):
                        resolved = original
                    mapped = product.aliases.get(resolved)
                status = "retained" if mapped else "external_or_excluded"
                if direction == "input" and _is_prompt_asset(Path(original)):
                    status = "prompt_asset_omitted"
                elif (direction == "input" and not mapped
                      and Path(original).name in {"completion.json", "input_binding.json"}):
                    status = "stage_control_receipt_excluded"
                elif not mapped and direction == "input":
                    suffix = Path(original).suffix.lower()
                    if suffix not in _CODE_SUFFIXES | _MODEL_SUFFIXES:
                        if any(token in Path(original).name.lower()
                               for token in ("preflight", "postflight", "seal", "verification")):
                            status = "diagnostic_excluded"
                        else:
                            status = "unresolved"
                            unresolved.append({"stage": name, "direction": direction,
                                               "path": original, "sha256": item.get("sha256"),
                                               "reason": "consumed input not found in the data product"})
                refs.append({"direction": direction, "original_path": original,
                             "sha256": item.get("sha256"),
                             "bytes": item.get("size", item.get("bytes")),
                             "product": {"status": status, "path": mapped}})
        stages.append({"name": name, "worker_path": worker.get("path"),
                       "worker_sha256": worker.get("sha256"), "argv": binding.get("argv"),
                       "cwd": binding.get("cwd"),
                       "run": {"status": "complete" if receipt.get("exit_code") == 0 else "unknown",
                               "exit_code": receipt.get("exit_code"),
                               "elapsed_s": receipt.get("elapsed_s"),
                               "finished_utc": receipt.get("finished_utc")},
                       "inputs": [row for row in refs if row["direction"] == "input"],
                       "outputs": [row for row in refs if row["direction"] == "output"]})

    reuse = build / "preprocessing_reuse.json"
    if reuse.is_file():
        try:
            document = load_json(reuse)
            for name, row in document.get("stages", {}).items():
                ref = row.get("receipt", {})
                receipt_path = Path(ref.get("path", ""))
                if not receipt_path.is_file() or sha256_file(receipt_path) != ref.get("sha256"):
                    unresolved.append({"stage": name, "direction": "receipt",
                                       "path": str(receipt_path), "sha256": ref.get("sha256"),
                                       "reason": "reused stage receipt missing or changed"})
                    continue
                stages.append({"name": name, "reused_from": document.get("parent"),
                               "worker_path": None, "worker_sha256": None,
                               "run": {"status": "reused_verified"},
                               "inputs": [], "outputs": []})
        except Exception as error:
            unresolved.append({"stage": "preprocessing_reuse", "reason": str(error)})
    stages.sort(key=lambda row: (order.index(row["name"]) if row["name"] in order else len(order),
                                 row["name"]))
    return stages, unresolved

def _retarget_visualization(native: Path, output: Path, graph: dict,
                            assets: dict[str, dict], point_count: int, object_count: int) -> tuple[dict, str]:
    config_path = native / "visualization_config.json"
    old = load_json(config_path) if config_path.is_file() else {}
    python = sys.executable
    viewer = ROOT / "script/visualize_map.py"
    common = ["env", "-u", "WAYLAND_DISPLAY", "-u", "WAYLAND_SOCKET",
              "XDG_SESSION_TYPE=x11", "LIBGL_ALWAYS_SOFTWARE=true", python, str(viewer),
              "--map_ply_path", str(output / "instance_cloud.ply"),
              "--topology_map_path", str(output / "topology_map.json"), "--show_bboxes"]
    linked = common + ["--show_rgb"]
    def command(argv):
        import shlex
        return shlex.join(argv)
    config = dict(old)
    config.update({"schema": old.get("schema", "realsg_compact_visualization_v1"),
                   "point_count": point_count, "object_count": object_count,
                   "enable_picking": False,
                   "assets": {name: {"path": name, "sha256": row["sha256"], "bytes": row["bytes"]}
                              for name, row in assets.items()},
                   "construction_index": "product.json",
                   "instance_color_semantics": "base255 instance ID; not natural RGB",
                   "views": {"graph": {"argv": common, "command": command(common), "show_rgb": False},
                             "linked_rgb_and_graph": {"argv": linked, "command": command(linked), "show_rgb": True}}})
    text = ("# RealSG 成品可视化\n\n"
            "自然RGB、实例点云及scene graph使用同一source坐标与行顺序。默认无picking。\n\n"
            "Ubuntu-D：左自然RGB、右实例与图节点/框，鼠标相机联动：\n\n```bash\n"
            + command(linked) + "\n```\n\n仅需要拾取节点时才追加 `--enable_picking`。\n")
    return config, text


def build_product_bundle(build_root, native_dir, capture_manifest, output_dir,
                         extra_inputs: Iterable[Path] = ()) -> dict:
    """Package a completed scan without runtime bookkeeping files."""
    build = Path(build_root).expanduser().resolve(strict=True)
    native = Path(native_dir).expanduser().resolve(strict=True)
    manifest_path = Path(capture_manifest).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    in_place = build == (output / "construction/build").resolve(strict=False)
    if output.exists() and not in_place:
        raise FileExistsError("Fresh product directory required: " + str(output))
    if native != build and not native.is_relative_to(build):
        raise ContractError("Native export must belong to the completed build directory")
    capture = load_json(manifest_path)
    if capture.get("frame_role") != "build" or capture.get("GT_used") is not False:
        raise ContractError("Product packaging requires a frozen GT-free build capture")
    graph, point_count, object_count = _validate_native(native)
    if in_place:
        if not output.is_dir() or not (output / "construction").is_dir():
            raise ContractError("In-place product output must have a construction directory")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=False, exist_ok=False)
        (output / "construction").mkdir()

    product = _Product(output)
    try:
        primary = {}
        for name, role in (("source_rgb.ply", "user_product"),
                           ("instance_cloud.ply", "user_product"),
                           ("topology_map.json", "user_product")):
            row = product.add_file(native / name, name, role)
            primary[name] = row
            product.aliases[str((native / name).resolve())] = name

        _raw_capture(product, capture)
        product.add_file(manifest_path, "construction/input/capture_manifest.json",
                         "capture_manifest")
        input_root = manifest_path.parent
        input_files = {
            "sampling_policy.json": ("framing_policy.json", "sampling_input"),
            "execution_policy.json": ("execution_policy.json", "consumed_configuration"),
            "gpt_public_settings.json": ("gpt_public_settings.json", "consumed_configuration"),
            "single_command_plan.json": ("single_command_plan.json", "run_plan"),
            "input_assets_index.json": ("source_assets_index.json", "sampling_input"),
            "holdout_manifest.json": ("holdout_manifest.json", "holdout_metadata"),
        }
        for source_rel, (target_name, role) in input_files.items():
            item = input_root / source_rel
            if item.is_file():
                product.add_file(item, "construction/input/" + target_name, role)
        sampling_candidates = [build.parent / "sampling_policy.json",
                               input_root / "sampling_policy.json"]
        if not (output / "construction/input/framing_policy.json").exists():
            for item in sampling_candidates:
                if item.is_file():
                    product.add_file(item, "construction/input/framing_policy.json",
                                     "sampling_input")
                    break
        for item in extra_inputs or ():
            path = Path(item).expanduser().resolve(strict=True)
            if _is_prompt_asset(path):
                # The prompt hash remains in execution_policy.json and stage
                # provenance; its text is deliberately not delivered.
                continue
            reason = _excluded_reason(path)
            if reason:
                product.exclude(path, "construction/configuration/" + path.name, reason)
            else:
                product.add_file(path, "construction/configuration/" + path.name,
                                 "consumed_configuration")

        for name in sorted(_BUILD_DIRS):
            source = build / name
            if source.exists() or source.is_symlink():
                product.copy_tree(source, "construction/build/" + name)

        # Read runtime receipts for the compact stage summary only. Never add
        # their directory or names to files/excluded in the delivered product.
        root_data_files = {"superpoints.npy", "superpoints.json"}
        runtime_files = {"run_binding.json", "preprocessing_reuse.json",
                         "gpt_cache_reuse.json", "completion.json"}
        for item in build.iterdir():
            if (item.name == "execution" or item.name in runtime_files
                    or _is_prompt_asset(item)):
                continue
            if item.is_file() and item.name in root_data_files:
                product.add_file(item, "construction/build/" + item.name,
                                 "consumed_intermediate")
            elif item.is_file():
                reason = _excluded_reason(item)
                if reason:
                    product.exclude(item, "construction/build/" + item.name, reason)
                else:
                    product.add_file(item, "construction/build/" + item.name,
                                     "consumed_intermediate")
            elif item.is_dir() and item.name not in _BUILD_DIRS:
                product.exclude(item, "construction/build/" + item.name,
                                 "unselected run directory outside the successful data-stage allowlist")

        stages, unresolved = _stage_records(product, build)
        config, visualize_text = _retarget_visualization(
            native, output, graph, primary, point_count, object_count)
        _write_json_new(output / "visualization_config.json", config)
        with (output / "VISUALIZE.md").open("x", encoding="utf-8") as stream:
            stream.write(visualize_text)
        for name in ("visualization_config.json", "VISUALIZE.md"):
            path = output / name
            product.files[name] = {"original_path": str(path),
                                   "resolved_original_path": str(path),
                                   "path": name, "sha256": sha256_file(path),
                                   "bytes": path.stat().st_size, "role": "user_product"}

        primary_assets = {name: {"path": name, "sha256": row["sha256"],
                                 "bytes": row["bytes"]}
                          for name, row in primary.items()}
        settings = {"dataset": capture.get("dataset"), "scan_id": capture.get("scene_id"),
                    "point_count": point_count, "object_count": object_count,
                    "profiles": [{"name": "full/current", "geometry_levels": 1,
                                  "structure_inclusion": "full",
                                  "instance_cloud": "instance_cloud.ply",
                                  "topology_map": "topology_map.json"}],
                    "quality_independently_accepted": False, "models_rerun": True,
                    "GT_used": False, "holdout_opened": False,
                    "assets": primary_assets,
                    "files": sorted(product.files.values(), key=lambda row: row["path"]),
                    "excluded": product.excluded, "stages": stages,
                    "code_provenance": "no executable code copied; worker paths and SHAs are summarized",
                    "unresolved_scene_artifacts": unresolved,
                    "scene_file_closure_complete": not unresolved,
                    "offline_self_contained": False,
                    "status": "packaged" if not unresolved else "packaged_with_unresolved_inputs"}
        _write_json_new(output / "product.json", settings)

        if not settings["scene_file_closure_complete"]:
            raise ContractError("Product has unresolved consumed inputs; run records retained")

        # In-place scene products can be cleaned only after a complete product
        # index is written. Separate source directories remain resumable.
        if in_place:
            # The legacy native alias is only a convenience symlink. The
            # canonical native files already live under semantic_refinement.
            native_alias = build / "native"
            if native_alias.is_symlink() and native_alias.resolve(strict=True) == native:
                native_alias.unlink()
            execution = build / "execution"
            if execution.is_dir():
                shutil.rmtree(execution)
            (build / "run_binding.json").unlink(missing_ok=True)
        return settings
    except Exception:
        # Preserve run records on failure so the build can be diagnosed/resumed.
        raise
