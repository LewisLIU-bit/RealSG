"""Uniform seven-domain v2 source cache service; v1 data is only preserved.

The immutable v2 worker loads one model per missing-original group. Completed
v2 receipts can be referenced by exact bytes across attempts, including the
single-original pilot. No v1 output is imported into a v2 index. An actual
v2 failure requires separate causal review; other declared domains may continue.
"""

from datetime import datetime, timezone
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from bulk_cache_service import verified_spec as verified_v1_source_spec
from cache_fullshape_v2 import (CAPTURE_SCHEMA, INDEX_SCHEMA, descriptor, prepare_capture,
                               read_capture, validate_index, verify_descriptor)
from entity_cache import CONTRACT, file_record, sha_json, verified_file
from entity_cache_v2 import read_cache


HERE = Path(__file__).resolve().parent


def prepare(source_spec, pilot_index, output):
    source = verified_v1_source_spec(source_spec)
    model = descriptor()
    pilot = json.loads(Path(pilot_index).read_text())
    validate_index(pilot_index)
    if pilot["model_record"]["model_signature"] != model["model_signature"]:
        raise ValueError("Pilot source descriptor differs from the frozen v2 service")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "captures").mkdir()
    entries = []
    for original in source["entries"]:
        path = output / "captures" / (original["dataset"] + "_" + original["scene"] + ".json")
        capture = prepare_capture(original["capture"]["path"], path)
        original_by_id = {frame["frame_id"]: frame for frame in capture["frames"]}
        reused = []
        for row in pilot["frames"]:
            if row["frame_id"] not in original_by_id:
                continue
            _, receipt = read_cache(verified_file(row["receipt"]))
            if receipt["original_rgb"] == original_by_id[row["frame_id"]]["rgb"]:
                reused.append(row)
        entries.append(dict(dataset=original["dataset"], scene=original["scene"],
                            source_manifest=capture["manifest"], full_original_capture=file_record(path),
                            original_frames=len(capture["frames"]), reusable_v2_rows=reused,
                            new_model_frames=len(capture["frames"]) - len(reused),
                            cache_directory=str(output / "cache" / original["dataset"] / original["scene"]),
                            retained_v1_directory=original["cache_directory"], v1_rows_reused=0))
    spec = dict(schema="eviscene.uniform_fullshape_v2_service.v1", state="prepared_not_started",
                source_spec=file_record(source_spec), pilot_index=file_record(pilot_index),
                entries=entries, model_record=model,
                frozen_sources={name: file_record(HERE / name) for name in
                                ["fullshape_v2_service.py", "cache_fullshape_v2.py", "entity_cache_v2.py",
                                 "fullshape_bool_postprocessing.py", "fullshape_bool_cpu_equivalence.json",
                                 "fullshape_bool_cuda_equivalence.json"]},
                uniform_v2_frames_only=True, mixed_v1_v2_not_allowed=True,
                actual_real_subset_guard="bitwise masks/scores/classes/dtype, zero error",
                preserve_all_v1_success_partial_failure_bytes=True,
                original_resolution_crops_checkpoint_float32_unchanged=True,
                new_API_calls=0, training=False, scene_AP_computed=False,
                prepared_at_utc=datetime.now(timezone.utc).isoformat())
    spec["signature"] = sha_json(spec)
    (output / "service_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(dict(state=spec["state"], sources=len(entries),
                          declared_original_frames=sum(entry["original_frames"] for entry in entries),
                          reusable_v2_originals=sum(len(entry["reusable_v2_rows"]) for entry in entries),
                          new_model_originals=sum(entry["new_model_frames"] for entry in entries),
                          spec=file_record(output / "service_spec.json")), indent=2))


def verified_spec(path):
    spec = json.loads(Path(path).read_text())
    if spec["signature"] != sha_json({key: value for key, value in spec.items() if key != "signature"}):
        raise ValueError("Uniform v2 service specification changed")
    for value in spec["frozen_sources"].values():
        verified_file(value)
    verify_descriptor(spec["model_record"])
    verified_v1_source_spec(verified_file(spec["source_spec"]))
    for entry in spec["entries"]:
        capture = read_capture(verified_file(entry["full_original_capture"]))
        if capture["capture_scope"] != "all_original_frames" or len(capture["frames"]) != entry["original_frames"]:
            raise ValueError("Full original v2 input scope changed")
    return spec


def collect_rows(entry, model):
    """Retain exact completed v2 bytes; reject duplicates/conflicting proofs."""
    root = Path(entry["cache_directory"])
    capture = read_capture(entry["full_original_capture"]["path"])
    expected = {frame["frame_id"]: frame for frame in capture["frames"]}
    rows = {}
    receipts = [row["receipt"] for row in entry["reusable_v2_rows"]]
    receipts.extend(file_record(path) for path in sorted(root.glob("attempt_*/frame_*/entities.json")))
    for record in receipts:
        _, receipt = read_cache(verified_file(record), expected_model_signature=model["model_signature"])
        frame = expected.get(receipt["frame_id"])
        if frame is None or frame["rgb"] != receipt["original_rgb"]:
            raise ValueError("V2 success row differs from this exact original capture")
        row = dict(frame_id=receipt["frame_id"], receipt=record, cache_signature=receipt["cache_signature"])
        if receipt["frame_id"] in rows and rows[receipt["frame_id"]] != row:
            raise ValueError("Duplicate v2 original with competing signed success bytes")
        rows[receipt["frame_id"]] = row
    return capture, rows


def aggregate(entry, model, rows):
    capture = read_capture(entry["full_original_capture"]["path"])
    if set(rows) != {frame["frame_id"] for frame in capture["frames"]}:
        raise ValueError("All declared original frames are required for a complete v2 scene")
    index = dict(schema=INDEX_SCHEMA, complete=True, capture=entry["full_original_capture"],
                 capture_scope="all_original_frames", frames=[rows[frame["frame_id"]] for frame in capture["frames"]],
                 model_record=model, runtime_record=dict(aggregation_only=True,
                 all_frame_forward_receipts_validated=True, new_model_inference_in_aggregation=False),
                 construction_contract=CONTRACT, v1_cache_relabelled=False,
                 mixed_v1_v2_frame_index_allowed=False, scene_AP_computed=False,
                 production_registered=False, ended_at_utc=datetime.now(timezone.utc).isoformat())
    index["index_signature"] = sha_json(index)
    path = Path(entry["cache_directory"]) / "cache_index.json"
    with path.open("x") as stream:
        json.dump(index, stream, indent=2); stream.write("\n")
    return validate_index(path)


def run(spec_path):
    spec_path = Path(spec_path)
    spec = verified_spec(spec_path)
    root = spec_path.parent
    with (root / "service.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(state="running", PID=os.getpid(), spec=file_record(spec_path),
                      scene_results=[], started_at_utc=datetime.now(timezone.utc).isoformat(),
                      new_API_calls=0, training=False, scene_AP_computed=False)
        status_path = root / "service_status.json"
        (root / "service.pid").write_text(str(os.getpid()) + "\n")
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        for entry in spec["entries"]:
            directory = Path(entry["cache_directory"])
            directory.mkdir(parents=True, exist_ok=True)
            if (directory / "cache_index.json").exists():
                result = dict(dataset=entry["dataset"], scene=entry["scene"], exit_status=0,
                              state="validated_complete_success_bytes_retained",
                              validation=validate_index(directory / "cache_index.json"))
            elif list(directory.glob("attempt_*/failure.json")):
                result = dict(dataset=entry["dataset"], scene=entry["scene"], exit_status=1,
                              state="prior_v2_failure_retained_no_automatic_retry")
            else:
                capture, completed = collect_rows(entry, spec["model_record"])
                missing = [frame for frame in capture["frames"] if frame["frame_id"] not in completed]
                if missing:
                    number = len(list(directory.glob("attempt_*")))
                    missing_capture = dict(capture)
                    missing_capture["frames"] = missing
                    missing_capture["capture_scope"] = "declared_original_frame_pilot"
                    missing_capture["capture_signature"] = sha_json({key: value for key, value in missing_capture.items() if key != "capture_signature"})
                    capture_path = directory / f"attempt_{number:03d}_missing_capture.json"
                    with capture_path.open("x") as stream:
                        json.dump(missing_capture, stream, indent=2); stream.write("\n")
                    log = directory / f"attempt_{number:03d}.log"
                    status.update(active_dataset=entry["dataset"], active_scene=entry["scene"],
                                  active_log=str(log), missing_original_frames=len(missing),
                                  signed_v2_success_originals_reused=len(completed))
                    status_path.write_text(json.dumps(status, indent=2) + "\n")
                    command = [sys.executable, str(HERE / "cache_fullshape_v2.py"), "infer",
                               "--capture", str(capture_path), "--output", str(directory / f"attempt_{number:03d}")]
                    with log.open("x") as stream:
                        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                    log.with_suffix(".exit").write_text(str(process.returncode) + "\n")
                    exit_status = process.returncode
                else:
                    exit_status = 0
                _, completed = collect_rows(entry, spec["model_record"])
                result = dict(dataset=entry["dataset"], scene=entry["scene"], exit_status=exit_status,
                              complete_signed_v2_original_frames=len(completed),
                              state="complete" if exit_status == 0 else "failed_retained_continue_other_domains")
                if exit_status == 0:
                    result["validation"] = aggregate(entry, spec["model_record"], completed)
            status["scene_results"].append(result)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
        failed = any(result["exit_status"] for result in status["scene_results"])
        status.update(state="completed_with_retained_failures" if failed else "complete",
                      ended_at_utc=datetime.now(timezone.utc).isoformat())
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        (root / "service.exit").write_text("1\n" if failed else "0\n")
        return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("prepare")
    for name in ["source-spec", "pilot-index", "output"]:
        preparation.add_argument("--" + name, required=True)
    execution = sub.add_parser("run"); execution.add_argument("--spec", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source_spec, args.pilot_index, args.output)
    else:
        try:
            raise SystemExit(run(args.spec))
        except BlockingIOError:
            print("Duplicate v2 service refused: service.lock held", flush=True)
            raise SystemExit(2)
        except Exception as error:
            root = Path(args.spec).parent
            (root / "service_unexpected_failure.json").write_text(json.dumps(
                dict(state="failed", error_type=type(error).__name__, error_message=str(error),
                     new_API_calls=0, training=False, scene_AP_computed=False), indent=2) + "\n")
            (root / "service.exit").write_text("1\n")
            print(type(error).__name__ + ": " + str(error), flush=True)
            raise SystemExit(1)
