"""Verified, read-only reuse of the five geometry stages (no model execution)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from . import mask_source

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "realsg/script"
STAGES = ("source", "normals", "superpoints", "amg", "segmentation")
COMPONENTS = ("source", "source_oriented", "superpoints.npy", "superpoints.json", "amg", "segmentation")
WORKERS = dict(zip(STAGES, ("mv3dis_prepare_source.py", "mv3dis_orient_normals.py",
                           "aq3d_source_superpoints.py", "mv3dis_generate_masks.py", "mv3dis_run.py")))
POLICY_DEFAULTS = {"source_voxel_m": None, "named_frames": None, "mask_source": None,
                   "source_sor_neighbors": 0, "source_sor_std_ratio": 2.0,
                   "depth_reliability": None, "spatial_boundary": None,
                   "mirror_detection": None, "mv3dis_region_growth_threshold": 0.2}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def measured(items, operation, *, progress, phase, unit="files"):
    """Report completed work in this phase; a failed item never advances it."""
    items = list(items)
    total = len(items)
    if not total:
        return []
    last = time.monotonic()
    def emit(done):
        if progress is not None:
            progress({"phase": phase, "completed": done, "total": total,
                      "unit": unit, "percent": round(100 * done / total, 1)})
    emit(0)
    result = []
    for done, item in enumerate(items, 1):
        result.append(operation(item))
        now = time.monotonic()
        if done == total or now - last >= .5:
            emit(done)
            last = now
    return result


def asset(path):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest(), "size": path.stat().st_size}


def atomic_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def build_path(path):
    path = Path(path).expanduser().resolve(strict=True)
    return path if (path / "run_binding.json").is_file() else path / "construction/build"


def capture_identity(capture):
    # Only the run-local copy of calibration is relocatable. Frame paths, order,
    # camera bytes, units and coordinate conventions must remain identical.
    result = dict(capture)
    result["camera_info"] = asset(capture["camera_info"])["sha256"]
    return result


class Verifier:
    def __init__(self, progress=None):
        self.assets = {}
        self.progress = progress

    def checks(self, rows, phase):
        return measured(rows, self.check, progress=self.progress, phase=phase, unit="references")

    def check(self, row):
        from .cache_contract import project_source
        if project_source(row):
            # Historical creator source is not executed when reusing completed
            # measured preprocessing. Raw data/config/model digests stay strict.
            return row
        path = str(Path(row["path"]).resolve(strict=True))
        if path not in self.assets:
            self.assets[path] = asset(path)
        current = self.assets[path]
        if current["sha256"] != row["sha256"] or (
                "size" in row and current["size"] != row["size"]):
            raise ValueError("Preprocessing asset changed: " + path)
        return current

    def references(self, value, phase="manifest_assets"):
        self.checks(self.reference_rows(value), phase)

    def reference_rows(self, value):
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                yield value
            for key, digest in value.items():
                if key.endswith("_sha256") and isinstance(digest, str):
                    stem = key[:-7]
                    for path_key in (stem, stem + "_path"):
                        path = value.get(path_key)
                        if isinstance(path, str) and Path(path).is_absolute():
                            yield {"path": path, "sha256": digest}
                if key in {"core_source_sha256", "algorithm_sha256"} and isinstance(digest, dict):
                    for path, sha in digest.items():
                        yield {"path": path, "sha256": sha}
            for key, item in value.items():
                if key == "spatial_boundary" and isinstance(item, dict) and "prediction" in item:
                    # Boundary prediction records hash deleted, temporary legacy
                    # fusion inputs as history. They are not runtime dependencies;
                    # the final crop/geometry and crop receipt remain SHA checked.
                    yield from self.reference_rows(item.get("policy", {}))
                else:
                    yield from self.reference_rows(item)
        elif isinstance(value, list):
            for item in value:
                yield from self.reference_rows(item)


def algorithm_assets(*, provider=mask_source.DEFAULT, progress=None):
    """Supplement recorded workers with imported geometric code, never prompts."""
    names = ("geometry.py", "mask_entities.py", "mv3dis_trace.py", "mv3dis_lineage.py",
             "spatial_boundary.py", "spatial_layout.py", "mirror_detection.py",
             "frontends/mv3dis_prepare_source.py", "frontends/mv3dis_orient_normals.py",
             "frontends/aq3d_source_superpoints.py", "frontends/mv3dis_generate_masks.py", "frontends/amg_parts.py",
             "frontends/amg_surface.py", "frontends/amg_tuning.py", "frontends/amg_stream.py", "execution_tuning.py",
             "frontends/mv3dis_run.py", "color_superpoints.py", "color_superpoints.cpp", "stages/spatial_layout_prediction.py")
    paths = [SCRIPT / "realsg" / name for name in names]
    model_dirs = [SCRIPT / "thirdparty/sam2/sam2"]
    if provider == mask_source.DEFAULT:
        paths.extend(SCRIPT / "realsg" / p for p in ("mask_source.py", "frontends/granular_masks.py",
                                                    "frontends/surface_consensus.py"))
        model_dirs = [mask_source.upstream()/"sam2"/name for name in ("sam2", "training")]
    for folder in (*model_dirs, SCRIPT / "thirdparty/MV3DIS",
                   SCRIPT / "thirdparty/aq3d_segmentator/csrc"):
        paths.extend(p for p in folder.rglob("*") if p.is_file()
                     and p.suffix in {".py", ".yaml", ".cpp", ".h", ".so"}
                     and "__pycache__" not in p.parts and ".git" not in p.parts)
    return measured(sorted(set(paths)), asset, progress=progress, phase="seal_algorithms")


def verify_build(parent, *, capture=None, policy=None, progress=None, mode='all'):
    """Validate frozen receipts, raw bytes, nested assets and optional sealed cache."""
    if mode not in {'all','inputs'}:raise ValueError('Invalid preprocessing reuse mode')
    selected_stages = STAGES if mode == 'all' else STAGES[:-1]
    parent = build_path(parent)
    verifier = Verifier(progress)
    binding = read(parent / "run_binding.json")
    verifier.checks([binding["manifest"], binding["policy"]], "frozen_inputs")
    old_capture = read(binding["manifest"]["path"])
    old_policy = read(binding["policy"]["path"])
    verifier.references({key: old_policy.get(key) for key in ("spatial_boundary", "mirror_detection")}, "model_assets")
    if old_capture.get("GT_used") is not False or old_capture.get("frame_role") != "build":
        raise ValueError("Cache must contain a frozen GT-free build capture")
    if capture is not None and capture_identity(capture) != capture_identity(old_capture):
        raise ValueError("Preprocessing capture/frame order/calibration differs")
    if policy is not None:
        for key, default in POLICY_DEFAULTS.items():
            # The segmentation threshold cannot affect the four reused inputs.
            if mode == "inputs" and key == "mv3dis_region_growth_threshold":
                continue
            if policy.get(key, default) != old_policy.get(key, default):
                raise ValueError("Preprocessing policy differs: " + key)
    receipts = {}
    for name in selected_stages:
        path = parent / "execution" / (name + ".json")
        row = read(path)
        if row.get("exit_code") != 0 or not row.get("outputs"):
            raise ValueError("Preprocessing stage incomplete: " + name)
        if row.get("cache_reused"):
            raise ValueError("This experiment links another cache; use its preprocessing_reuse.json parent")
        worker = row["binding"]["worker"]
        expected = mask_source.WORKERS[old_policy['mask_source']] if name == 'amg' else WORKERS[name]
        if Path(worker["path"]).resolve() != SCRIPT / "realsg/frontends" / expected:
            raise ValueError("Unexpected preprocessing worker: " + name)
        verifier.checks([worker, *row["binding"]["inputs"], *row["outputs"]], name + "_assets")
        receipts[name] = {"receipt": asset(path), "outputs": row["outputs"],
                          "original_elapsed_s": row.get("elapsed_s")}
    mask_source.verify_manifest(old_policy['mask_source'], read(parent/'amg/mask_manifest.json'))
    # Verify raw RGB-D/poses against their original, pre-compute fingerprints.
    raw_index = Path(binding["manifest"]["path"]).parent / "input_assets_index.json"
    if not raw_index.is_file():
        raise ValueError("Cache lacks original raw input fingerprints")
    selected = {str(frame["frame_id"]) for frame in old_capture["frames"]}
    indexed = set()
    rows = [row for row in read(raw_index)["assets"]
            if row.get("role") == "build" and str(row["frame_id"]) in selected]
    verifier.checks(rows, "raw_rgb_depth_pose")
    for row in rows:
        indexed.add((str(row["frame_id"]), row["kind"], str(Path(row["path"]).resolve())))
    for frame in old_capture["frames"]:
        if any((str(frame["frame_id"]), kind, str(Path(frame[kind]).resolve())) not in indexed
               for kind in ("rgb", "depth", "pose")):
            raise ValueError("Cache input fingerprint index does not cover every build frame")
    if old_policy.get("spatial_boundary", {}) and old_policy["spatial_boundary"].get("enabled"):
        from .spatial_boundary import load_policy, verify_model
        if progress is not None:
            progress({"phase": "spatial_boundary_model"})
        verify_model(load_policy(old_policy["spatial_boundary"]))
    # These manifests contain the entire geometry/mask/raw dependency closure.
    relatives = ["source/source_manifest.json", "source_oriented/source_manifest.json",
                     "source_oriented/normal_orientation_receipt.json", "superpoints.json",
                     "amg/mask_manifest.json"]
    if mode == 'all':
        relatives += ["segmentation/frozen_run_policy.json", "segmentation/geometry_input_manifest.json",
                      "segmentation/min200/proposal_manifest.json"]
    for relative in relatives:
        verifier.references(read(parent / relative), relative)
    geometric_binding = (read(parent / "segmentation/geometry_input_manifest.json").get("binding", {})
                         if mode == 'all' else {})
    if geometric_binding.get("trace_code_sha256"):
        verifier.check({"path": str(SCRIPT / "realsg/mv3dis_trace.py"),
                        "sha256": geometric_binding["trace_code_sha256"]})
    superpoint = read(parent / "superpoints.json")
    if superpoint.get("compiled_library_sha256"):
        from .deployment import installed_path
        library = installed_path('aq3d_build', SCRIPT / 'thirdparty/aq3d_segmentator/csrc/build') / 'libsegmentator.so'
        verifier.check({"path": str(library), "sha256": superpoint["compiled_library_sha256"]})
    seal = parent.parent.parent / "preprocessing_cache.json"
    if seal.is_file():
        record = read(seal)
        if record.get("schema") != "realsg_preprocessing_cache_v1" or record["build"] != str(parent):
            raise ValueError("Preprocessing cache location/format changed")
        algorithms = record['algorithms']
        if mode == 'inputs':
            # The old segmentation is deliberately recomputed. All original
            # donor bytes stay checked; only its no-longer-executed code is omitted.
            algorithms = [row for row in algorithms
                if Path(row['path']) != SCRIPT/'realsg/frontends/mv3dis_run.py'
                and SCRIPT/'thirdparty/MV3DIS' not in Path(row['path']).parents
                and Path(row['path']) not in {SCRIPT/'realsg/color_superpoints.py',SCRIPT/'realsg/color_superpoints.cpp'}]
        verifier.checks(record["files"] + algorithms, "sealed_assets")
        if {name:record['receipts'][name] for name in selected_stages} != receipts:
            raise ValueError("Sealed preprocessing receipts changed")
    result = {"parent": str(parent), "read_only_preprocessing": True,
            "stages": receipts, "seal": asset(seal) if seal.is_file() else None,
            "verified_files": len(verifier.assets)}
    if mode != 'all':result['reuse_mode']=mode
    return result


def seal_cache(cache, *, progress=None):
    cache = Path(cache).expanduser().resolve(strict=True)
    seal = cache / "preprocessing_cache.json"
    verified = verify_build(cache, progress=progress)
    if seal.exists():
        return read(seal)
    parent = build_path(cache)
    paths_to_seal = []
    for name in COMPONENTS:
        component = parent / name
        paths = sorted(component.rglob("*")) if component.is_dir() else [component]
        if component.is_symlink() or any(p.is_symlink() for p in paths):
            raise ValueError("Dedicated cache must own its files; cannot seal linked donor stages")
        paths_to_seal.extend(p for p in paths if p.is_file())
    paths_to_seal.extend(parent / "execution" / (name + ".json") for name in STAGES)
    binding = read(parent / "run_binding.json")
    paths_to_seal.extend((parent / "run_binding.json", Path(binding["manifest"]["path"]),
                 Path(binding["policy"]["path"]),
                 Path(binding["manifest"]["path"]).parent / "input_assets_index.json"))
    files = measured(paths_to_seal, asset, progress=progress, phase="seal_geometry")
    record = {"schema": "realsg_preprocessing_cache_v1", "build": str(parent),
              "receipts": verified["stages"], "files": files, "algorithms": algorithm_assets(
                  provider=read(binding['policy']['path'])['mask_source'], progress=progress),
              "scope": list(STAGES), "geometry_unchanged": True,
              "storage": "persistent geometry run; exclude from product cleanup",
              "GT_used": False}
    atomic_json(seal, record)
    return record


def import_stages(parent, out, *, capture, policy, progress=None, mode='all'):
    parent, out = build_path(parent), Path(out).resolve()
    # Product publication replaces the whole run root, not just its build.
    experiment_root = out.parent.parent if out.name == "build" and out.parent.name == "construction" else out
    if parent == experiment_root or parent.is_relative_to(experiment_root) or experiment_root.is_relative_to(parent):
        raise ValueError("Preprocessing cache must be outside experiment build")
    result = verify_build(parent, capture=capture, policy=policy, progress=progress,mode=mode)
    components = COMPONENTS if mode == 'all' else tuple(n for n in COMPONENTS if n != 'segmentation')
    receipt = out / "preprocessing_reuse.json"
    if receipt.exists():
        previous=read(receipt)
        # Number of verified references is diagnostic, not cache identity.
        if {k:v for k,v in previous.items() if k!='verified_files'}!={k:v for k,v in result.items() if k!='verified_files'}:
            raise ValueError("Frozen preprocessing import changed")
        result=previous
    # Validate all destination paths before creating any links.
    for name in components:
        target = out / name
        if target.exists() or target.is_symlink():
            if not target.is_symlink() or target.resolve() != (parent / name).resolve():
                raise ValueError("Preprocessing destination is already occupied: " + str(target))
    def link(name):
        target = out / name
        if not target.is_symlink():
            target.symlink_to(parent / name, target_is_directory=(parent / name).is_dir())
    measured(components, link, progress=progress, phase="link_geometry", unit="components")
    atomic_json(receipt, result)
    return result["stages"]
