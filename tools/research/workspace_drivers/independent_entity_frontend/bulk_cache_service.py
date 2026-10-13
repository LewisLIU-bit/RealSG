"""Durable declared-source RGB caching; never a geometry/AP/API pipeline.

One frozen model is loaded per declared scene and reused for all its images.
Scenes run serially under the nonblocking shared GPU lock in the worker. Failed
frames are never automatically retried; interrupted success bytes may resume.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from cache_frozen_cropformer import (describe_model, prepare_capture, validate_index)
from entity_cache import (file_record, read_capture, sha_json, verified_file)


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]


def declared_model():
    model = describe_model()
    model["output_memory_adapter"] = file_record(HERE / "chunked_postprocessing.py")
    model["output_memory_adapter_equivalence"] = file_record(HERE / "chunked_postprocessing_equivalence.json")
    model["original_preprocessing_and_postprocessing"] = False
    model["original_preprocessing"] = True
    model["official_postprocessing_algebra_preserved"] = True
    model["model_signature"] = sha_json({key: value for key, value in model.items() if key != "model_signature"})
    return model


def prepare(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "captures").mkdir()
    # This list declares the authorized development scope; every worker uses
    # identical algorithms. 0063 lacks a complete GPT map; 0050 is excluded.
    entries = []
    for identifier in ["0011", "0015", "0019", "0025", "0030", "0046"]:
        scene = "scene" + identifier + "_00"
        folder = "scan200_work" if identifier in {"0011", "0015", "0019"} else "scan200_partial_work"
        frozen_receipt_path = WORKSPACE / folder / (scene + "_input.json")
        record = json.loads(frozen_receipt_path.read_text())
        entries.append(dict(dataset="scannet", scene=scene, manifest=record["manifest"],
                            manifest_sha256=record["manifest_sha256"],
                            frozen_input_receipt=file_record(frozen_receipt_path)))
    registration_path = WORKSPACE / "v20_work/four_domain_confirmation_registration.json"
    registered = json.loads(registration_path.read_text())
    hypersim = next(row for row in registered["items"]
                    if row["dataset"] == "hypersim" and row["scene"] == "ai_001_010")
    entries.append(dict(dataset="hypersim", scene="ai_001_010", manifest=hypersim["manifest"],
                        manifest_sha256=hypersim["input_hashes"]["manifest"],
                        frozen_input_receipt=file_record(registration_path)))
    for entry in entries:
        capture_path = output / "captures" / (entry["dataset"] + "_" + entry["scene"] + ".json")
        prepare_capture(entry["manifest"], entry["manifest_sha256"], capture_path,
                        "/home/lewisliu/PartAware-SG")
        entry["capture"] = file_record(capture_path)
        entry["original_frames"] = len(read_capture(capture_path)["frames"])
        entry["cache_directory"] = str(output / "cache" / entry["dataset"] / entry["scene"])
        entry["cache_index_path"] = str(Path(entry["cache_directory"]) / "cache_index.json")
    spec = dict(schema="eviscene.frozen_entity_bulk_cache_service.v1", complete=True,
                state="prepared_not_started", entries=entries,
                frozen_source_files={name: file_record(HERE / name) for name in
                                     ["bulk_cache_service.py", "cache_frozen_cropformer.py", "entity_cache.py",
                                      "chunked_postprocessing.py", "chunked_postprocessing_equivalence.json"]},
                model_record=declared_model(), postprocessing_mode="chunked_numeric",
                original_short_side=800, original_long_side=1333, original_crop_count=4,
                original_crop_ratio=.7, precision="float32, no AMP", score_maximum_ULP=2,
                score_absolute_cap=1.1920928955078125e-7, bitwise_score_equivalence=False,
                GPU_lock_nonblocking=True, completed_signed_frames_only_resume=True,
                automatic_failed_frame_retry=False, new_API_calls=0, training=False,
                GT_used=False, scene_AP_computed=False, new_graph_nodes_published=False,
                excluded_pending_scene0063=True, excluded_scene0050=True,
                prepared_at_utc=datetime.now(timezone.utc).isoformat())
    spec["spec_signature"] = sha_json(spec)
    path = output / "bulk_service_spec.json"
    path.write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(dict(complete=True, state=spec["state"], spec=file_record(path),
                          scenes=len(entries), frames=sum(entry["original_frames"] for entry in entries)), indent=2))
    return 0


def verified_spec(path):
    spec = json.loads(Path(path).read_text())
    if (spec["schema"] != "eviscene.frozen_entity_bulk_cache_service.v1"
            or spec["spec_signature"] != sha_json({key: value for key, value in spec.items() if key != "spec_signature"})):
        raise ValueError("Frozen service specification changed")
    for record in spec["frozen_source_files"].values():
        verified_file(record)
    if declared_model()["model_signature"] != spec["model_record"]["model_signature"]:
        raise ValueError("Frozen bulk service model/source/config/weight changed")
    for entry in spec["entries"]:
        verified_file(entry["capture"]); verified_file(entry["frozen_input_receipt"])
        capture = read_capture(entry["capture"]["path"])
        if capture["capture_scope"] != "all_original_frames" or len(capture["frames"]) != entry["original_frames"]:
            raise ValueError("Declared complete original-frame capture changed")
    return spec


def run(spec_path):
    spec_path = Path(spec_path)
    spec = verified_spec(spec_path)
    root = spec_path.parent
    status_path = root / "service_status.json"
    prior = json.loads(status_path.read_text()) if status_path.exists() else None
    if prior and prior.get("state") == "failed":
        raise ValueError("Failed service requires causal review; automatic retry refused")
    lock_path = root / "service.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(state="running", PID=os.getpid(), spec=file_record(spec_path),
                      started_at_utc=datetime.now(timezone.utc).isoformat(), scene_results=[],
                      new_API_calls=0, training=False, scene_AP_computed=False)
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        (root / "service.pid").write_text(str(os.getpid()) + "\n")
        for position, entry in enumerate(spec["entries"]):
            # Complete scenes are validated without rerunning any images.
            cache = Path(entry["cache_directory"])
            index = cache / "cache_index.json"
            if index.is_file():
                validation = validate_index(index)
                result = dict(dataset=entry["dataset"], scene=entry["scene"],
                              state="validated_complete_bytes_reused", exit_status=0,
                              cache_index=file_record(index), validation=validation)
            else:
                directory = root / "stage_logs" / entry["dataset"]
                directory.mkdir(parents=True, exist_ok=True)
                # A new resume attempt gets a new log; earlier logs/exits stay intact.
                number = len(list(directory.glob(entry["scene"] + ".attempt_*.log")))
                log = directory / (entry["scene"] + f".attempt_{number:03d}.log")
                exit_path = log.with_suffix(".exit")
                command = [sys.executable, str(HERE / "cache_frozen_cropformer.py"), "infer",
                           "--capture", entry["capture"]["path"], "--output", str(cache),
                           "--device", "cuda", "--postprocess-mode", "chunked_numeric"]
                if cache.exists():
                    command.append("--resume")
                status.update(active_scene=entry["scene"], active_dataset=entry["dataset"],
                              active_stage_log=str(log), active_original_frames=entry["original_frames"])
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                with log.open("x") as stream:
                    process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                exit_path.write_text(str(process.returncode) + "\n")
                result = dict(dataset=entry["dataset"], scene=entry["scene"],
                              exit_status=process.returncode, stage_log=file_record(log),
                              state="complete" if process.returncode == 0 else "failed")
                if process.returncode == 0:
                    result["validation"] = validate_index(index)
                    result["cache_index"] = file_record(index)
                else:
                    result["completed_signed_frame_count"] = len(list(cache.glob("frame_*/entities.json")))
                    failure = cache / "failure.json"
                    result["failure"] = file_record(failure) if failure.exists() else None
            status["scene_results"].append(result)
            if result["exit_status"] != 0:
                status.update(state="failed", ended_at_utc=datetime.now(timezone.utc).isoformat())
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                (root / "service.exit").write_text(str(result["exit_status"]) + "\n")
                return result["exit_status"]
            status_path.write_text(json.dumps(status, indent=2) + "\n")
        verified_spec(spec_path)
        status.update(state="complete", ended_at_utc=datetime.now(timezone.utc).isoformat())
        status.pop("active_scene", None); status.pop("active_dataset", None)
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        (root / "service.exit").write_text("0\n")
        (root / "completed_cache_map.json").write_text(json.dumps(
            dict(complete=True, model_signature=spec["model_record"]["model_signature"],
                 entries=spec["entries"], scene_AP_computed=False, new_API_calls=0, training=False), indent=2) + "\n")
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("prepare"); preparation.add_argument("--output", required=True)
    execution = sub.add_parser("run"); execution.add_argument("--spec", required=True)
    args = parser.parse_args()
    return prepare(args.output) if args.command == "prepare" else run(args.spec)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BlockingIOError:
        print("Another cache service owns service.lock; duplicate execution refused", flush=True)
        raise SystemExit(2)
    except Exception as error:
        print(type(error).__name__ + ": " + str(error), flush=True)
        if "--spec" in sys.argv:
            spec_path = Path(sys.argv[sys.argv.index("--spec") + 1])
            failure = dict(state="failed", error_type=type(error).__name__, error_message=str(error),
                           ended_at_utc=datetime.now(timezone.utc).isoformat(),
                           new_API_calls=0, training=False, scene_AP_computed=False)
            (spec_path.parent / "service_unexpected_failure.json").write_text(json.dumps(failure, indent=2) + "\n")
            (spec_path.parent / "service.exit").write_text("1\n")
        raise SystemExit(1)
