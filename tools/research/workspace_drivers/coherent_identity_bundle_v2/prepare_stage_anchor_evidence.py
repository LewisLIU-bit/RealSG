"""Explicit signed CLI for generic same-stage original anchor preparation.

This wrapper runs ONE producer: final_package_export's validated snapshot
helper. It has no scene/cycle selection, GT, evaluator, model, API, pipeline or
training entry point. Its spec declares the observed input and actual snapshot
files. The producer verifies capture semantics, executed source closure and
positive original-view evidence; this wrapper verifies those inputs again
after preparation and refuses replacing any existing output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import re


SCHEMA = "eviscene.stage_anchor_preparation.v1"
CONTRACT = dict(GT_used=False, new_API_calls=0, training=False,
                original_cached_views=True, full_geometry_replay=False)
ITEM_FIELDS = {"dataset", "scene", "domain_kind", "source", "manifest", "domain",
               "peer", "segments", "input_hashes"}


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sign_file(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=sha_file(path))


def _record(record):
    if (not isinstance(record, dict) or set(record) != {"path", "sha256"}
            or not isinstance(record["sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None):
        raise ValueError("Absolute path and complete SHA256 file record required")
    path = Path(record["path"])
    if not path.is_absolute() or not path.is_file() or sha_file(path) != record["sha256"]:
        raise ValueError("Signed preparation input changed or is absent/relative")
    return path


def _all_records(value):
    if isinstance(value, dict):
        if set(value) == {"path", "sha256"}:
            _record(value)
        else:
            for child in value.values():
                _all_records(child)
    elif isinstance(value, list):
        for child in value:
            _all_records(child)


def validate_spec(spec_path):
    spec_path = Path(spec_path).resolve(strict=True)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    required = {"schema", "item", "snapshot_receipt", "runtime_sources", "construction_contract"}
    if (not isinstance(spec, dict) or not required <= set(spec)
            or set(spec) - required - {"rgbd_registration_proof"}
            or spec["schema"] != SCHEMA or spec["construction_contract"] != CONTRACT):
        raise ValueError("Explicit original-cache-only stage preparation specification required")
    item = spec["item"]
    if (not isinstance(item, dict) or set(item) != ITEM_FIELDS
            or item["domain_kind"] not in {"unlabeled_mesh", "observed_rgbd_voxels"}
            or not isinstance(item["dataset"], str) or not item["dataset"]
            or not isinstance(item["scene"], str) or not item["scene"]):
        raise ValueError("Generic source/capture/observed-domain item required")
    source = Path(item["source"])
    if (not source.is_absolute() or not source.is_dir()
            or source.name != item["scene"] or source.parent.name != item["dataset"]):
        raise ValueError("Source dataset/scene path differs from its explicit identity")
    names = {"manifest", "domain", "peer"}
    if item["domain_kind"] == "unlabeled_mesh":
        names.add("segments")
        if item["segments"] is None:
            raise ValueError("Observed mesh preparation needs its ordinary segment file")
    elif item["segments"] is not None:
        raise ValueError("Observed voxel domain must not fabricate mesh segments")
    if not isinstance(item["input_hashes"], dict) or set(item["input_hashes"]) != names:
        raise ValueError("Every observed item input needs exactly one signed hash")
    for name in names:
        _record(dict(path=item[name], sha256=item["input_hashes"][name]))
    _record(spec["snapshot_receipt"])
    runtime = spec["runtime_sources"]
    if (not isinstance(runtime, dict) or "final_package_export" not in runtime
            or any(not isinstance(name, str) or not name for name in runtime)):
        raise ValueError("Declared preparation producer and executed runtime source closure required")
    for record in runtime.values():
        _record(record)
    if "rgbd_registration_proof" in spec:
        _record(spec["rgbd_registration_proof"])
    return spec


def _resolve_producer(runtime):
    declared = _record(runtime["final_package_export"]).resolve()
    expected = Path(__file__).resolve().with_name("final_package_export.py")
    if declared != expected:
        raise ValueError("Generic producer must be the signed adjacent bundle exporter")
    module = importlib.import_module("final_package_export")
    if Path(inspect.getsourcefile(module)).resolve() != declared:
        raise ValueError("Preparation producer imported a different runtime path")
    producer = getattr(module, "prepare_original_anchor_from_snapshot", None)
    expected_args = ["item", "snapshot_receipt_path", "output", "runtime_sources", "registration_proof_record"]
    if not callable(producer) or list(inspect.signature(producer).parameters)[:5] != expected_args:
        raise ValueError("Validated generic snapshot preparation helper is unavailable or changed")
    return producer


def _validate_output(output, receipt, item):
    evidence = output / "positive_anchor_evidence.npz"
    receipt_path = output / "positive_anchor_receipt.json"
    if (not isinstance(receipt, dict) or receipt.get("complete") is not True
            or receipt.get("GT_in_construction") is not False or receipt.get("new_API_calls") != 0
            or receipt.get("training") is not False or receipt.get("generated_points") != 0
            or receipt.get("full_geometry_replay") is not False
            or receipt.get("independent_original_views") is not True
            or receipt.get("dataset") != item["dataset"] or receipt.get("scene") != item["scene"]
            or receipt.get("domain_kind") != item["domain_kind"]
            or not evidence.is_file() or not receipt_path.is_file()
            or receipt.get("evidence_sha256") != sha_file(evidence)
            or json.loads(receipt_path.read_text(encoding="utf-8")) != receipt):
        raise ValueError("Preparation output is incomplete or inconsistent with signed observed inputs")
    files = receipt.get("files")
    if (not isinstance(files, dict)
            or not {"manifest", "domain", "peer", "graph", "tracks", "cloud",
                    "recognition_provenance", "frozen_graph", "frozen_tracks", "frozen_cloud"} <= set(files)
            or not isinstance(receipt.get("frame_inputs"), list)
            or not isinstance(receipt.get("frame_ids"), list)
            or [frame.get("frame_id") for frame in receipt["frame_inputs"]] != receipt["frame_ids"]
            or not receipt["frame_ids"] or len(set(receipt["frame_ids"])) != len(receipt["frame_ids"])):
        raise ValueError("Preparation receipt lacks the complete source/native/original-frame closure")
    for name in item["input_hashes"]:
        if files.get(name) != dict(path=str(Path(item[name]).resolve()), sha256=item["input_hashes"][name]):
            raise ValueError("Prepared receipt changed declared observed domain/capture/peer inputs")
    _all_records(files)
    _all_records(receipt["frame_inputs"])
    return sign_file(evidence), sign_file(receipt_path)


def prepare_from_spec(spec_path, output):
    spec_path, output = Path(spec_path).resolve(strict=True), Path(output)
    if not output.is_absolute():
        raise ValueError("An explicit absolute isolated output path required")
    output = output.resolve()
    spec_record = sign_file(spec_path)
    spec = validate_spec(spec_path)
    source = Path(spec["item"]["source"]).resolve()
    if output.exists() or output == source or source in output.parents:
        raise ValueError("Existing/frozen-source output refused; choose a new isolated preparation directory")
    producer = _resolve_producer(spec["runtime_sources"])
    receipt = producer(spec["item"], _record(spec["snapshot_receipt"]), output,
                       spec["runtime_sources"], spec.get("rgbd_registration_proof"))
    # The CLI checks source bytes again rather than trusting a returned boolean.
    if sign_file(spec_path) != spec_record or validate_spec(spec_path) != spec:
        raise ValueError("Preparation declaration or its signed sources changed during execution")
    evidence, anchor_receipt = _validate_output(output, receipt, spec["item"])
    cli_receipt = dict(schema="eviscene.stage_anchor_preparation_cli_receipt.v1", complete=True,
                       preparation_spec=spec_record, builder=sign_file(__file__),
                       producer=spec["runtime_sources"]["final_package_export"],
                       snapshot_receipt=spec["snapshot_receipt"],
                       dataset=spec["item"]["dataset"], scene=spec["item"]["scene"],
                       domain_kind=spec["item"]["domain_kind"], evidence=evidence,
                       anchor_receipt=anchor_receipt, construction_contract=CONTRACT,
                       scene_whitelist=False, cycle_name_filter=False,
                       model_inference=False, scene_AP_computed=False)
    (output / "stage_anchor_preparation_cli_receipt.json").write_text(
        json.dumps(cli_receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return cli_receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="Explicit signed generic stage preparation JSON")
    parser.add_argument("--output", help="New absolute isolated output directory")
    parser.add_argument("--validate-only", action="store_true", help="Only validate declared existing input bytes")
    args = parser.parse_args(argv)
    if args.validate_only:
        spec = validate_spec(args.spec)
        print(json.dumps(dict(complete=True, preparation_executed=False,
                              dataset=spec["item"]["dataset"], scene=spec["item"]["scene"])))
        return 0
    if not args.output:
        parser.error("--output is required unless --validate-only is used")
    receipt = prepare_from_spec(args.spec, args.output)
    print(json.dumps(dict(complete=True, dataset=receipt["dataset"], scene=receipt["scene"],
                          evidence_sha256=receipt["evidence"]["sha256"], model_inference=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
