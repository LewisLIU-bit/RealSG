"""Authenticate late imports through the original complete frozen fingerprint.

This audit reproduces the authoritative file enumeration and checks both the
aggregate and per-file bytes. It does not execute any model or change a source.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

from final_package_export import sign_file, verify_file

FINGERPRINT = "250368fb6d5d99eb5a9129ef3d51ed44be10176789d8d7ea4c8d9bd882b2f894"


def create_manifest(method_record):
    path = verify_file(method_record).resolve()
    repository = path.parents[2]
    script = repository / "scannet/script"
    files = [path, script / "run_pipeline.py", script / "vision_api.py",
        script / "grounded_sam/scannet_process/get_seg_openset.py",
        *sorted((script / "grounded_sam/grounded_sam").glob("*.py")),
        *sorted((script / "qwen_tools").glob("*.py")),
        *sorted((script / "pipeline_components").glob("*.py")),
        *sorted((script / "partaware").glob("*.py")),
        repository / "scannet/build-partaware/openset_ply_map",
        repository / "scannet/build-partaware/generate_json"]
    digest = hashlib.sha256()
    for file in files:
        digest.update(str(file.relative_to(repository)).encode())
        digest.update(file.read_bytes())
    module_spec = importlib.util.spec_from_file_location("verified_original_construction_method", path)
    module = importlib.util.module_from_spec(module_spec)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    module_spec.loader.exec_module(module)
    if digest.hexdigest() != FINGERPRINT or module.construction_fingerprint() != FINGERPRINT:
        raise ValueError("Original complete construction source fingerprint changed")
    return dict(schema="eviscene.frozen_construction_source_manifest.v1", complete=True,
        original_method=method_record, source_fingerprint=FINGERPRINT,
        enumerated_aggregate_equals_authoritative_method=True,
        files=[sign_file(file) for file in files], manifest_auditor=sign_file(__file__),
        source_bytes_modified=False, GT_used=False, model_forward=False, API_calls=0)


def validate_manifest(record):
    import json
    value = json.loads(verify_file(record).read_text())
    if (value.get("schema") != "eviscene.frozen_construction_source_manifest.v1"
            or value.get("complete") is not True or value.get("source_fingerprint") != FINGERPRINT
            or value.get("enumerated_aggregate_equals_authoritative_method") is not True):
        raise ValueError("Explicit authenticated original source closure required")
    current = create_manifest(value["original_method"])
    if current["files"] != value["files"]:
        raise ValueError("Per-file original source membership or bytes changed")
    return value
