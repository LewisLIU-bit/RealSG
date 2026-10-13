"""Continue unaffected declared sources with the unchanged frozen worker.

This dispatcher never edits a cache, source or failed-service receipt. Each
scene's error is retained and the next declared source can progress. GPU use is
nonblocking; the dispatcher does not automatically repeat any failed scene.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from bulk_cache_service import verified_spec
from cache_frozen_cropformer import GPU_LOCK, validate_index
from entity_cache import file_record, sha_json, verified_file


HERE = Path(__file__).resolve().parent


def probe_gpu():
    with GPU_LOCK.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            return True
        except BlockingIOError:
            return False


def prepare(source_spec, output):
    original = verified_spec(source_spec)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pending, retained = [], []
    for entry in original["entries"]:
        directory = Path(entry["cache_directory"])
        index = directory / "cache_index.json"
        if index.is_file():
            retained.append(dict(dataset=entry["dataset"], scene=entry["scene"],
                                 state="validated_complete_retained", cache_index=file_record(index),
                                 validation=validate_index(index)))
        elif (directory / "failure.json").is_file():
            retained.append(dict(dataset=entry["dataset"], scene=entry["scene"],
                                 state="failed_scene_retained_no_retry",
                                 failure=file_record(directory / "failure.json"),
                                 signed_success_frames=len(list(directory.glob("frame_*/entities.json")))))
        else:
            pending.append(entry)
    spec = dict(schema="eviscene.unaffected_frozen_entity_dispatch.v1",
                source_spec=file_record(source_spec), dispatcher=file_record(__file__),
                pending_entries=pending, retained_entries=retained,
                unchanged_worker=True, unchanged_score_bound=True,
                unchanged_resolution_crop_weights=True, automatic_failed_scene_retry=False,
                new_API_calls=0, training=False, scene_AP_computed=False,
                prepared_at_utc=datetime.now(timezone.utc).isoformat())
    spec["signature"] = sha_json(spec)
    (output / "unaffected_dispatch_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(dict(complete=True, state="prepared_not_started", pending_sources=len(pending),
                          retained_sources=len(retained), spec=file_record(output / "unaffected_dispatch_spec.json")), indent=2))


def run(path):
    path = Path(path)
    spec = json.loads(path.read_text())
    if spec["signature"] != sha_json({key: value for key, value in spec.items() if key != "signature"}):
        raise ValueError("Frozen dispatch specification changed")
    verified_file(spec["dispatcher"])
    source_spec = verified_file(spec["source_spec"])
    verified_spec(source_spec)
    root = path.parent
    with (root / "dispatch.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(state="running", PID=os.getpid(), spec=file_record(path),
                      started_at_utc=datetime.now(timezone.utc).isoformat(),
                      scene_results=[], retained_entries=spec["retained_entries"],
                      new_API_calls=0, training=False, scene_AP_computed=False)
        status_path = root / "dispatch_status.json"
        (root / "dispatch.pid").write_text(str(os.getpid()) + "\n")
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        for entry in spec["pending_entries"]:
            cache = Path(entry["cache_directory"])
            if (cache / "failure.json").exists():
                result = dict(dataset=entry["dataset"], scene=entry["scene"],
                              state="new_failure_seen_no_retry", exit_status=1,
                              failure=file_record(cache / "failure.json"))
                status["scene_results"].append(result)
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                continue
            if (cache / "cache_index.json").is_file():
                result = dict(dataset=entry["dataset"], scene=entry["scene"],
                              state="validated_complete_retained", exit_status=0,
                              cache_index=file_record(cache / "cache_index.json"),
                              validation=validate_index(cache / "cache_index.json"))
                status["scene_results"].append(result)
                continue
            if not probe_gpu():
                status.update(state="deferred_GPU_busy", active_scene=entry["scene"],
                              ended_at_utc=datetime.now(timezone.utc).isoformat())
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                (root / "dispatch.exit").write_text("2\n")
                return 2
            log = root / (entry["dataset"] + "_" + entry["scene"] + ".log")
            if log.exists():
                raise ValueError("Prior dispatch attempt exists; inspect its exit before a new dispatch")
            command = [sys.executable, str(HERE / "cache_frozen_cropformer.py"), "infer",
                       "--capture", entry["capture"]["path"], "--output", str(cache),
                       "--device", "cuda", "--postprocess-mode", "chunked_numeric"]
            if cache.exists():
                command.append("--resume")
            status.update(active_scene=entry["scene"], active_dataset=entry["dataset"],
                          active_log=str(log), active_original_frames=entry["original_frames"])
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            with log.open("x") as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            log.with_suffix(".exit").write_text(str(process.returncode) + "\n")
            result = dict(dataset=entry["dataset"], scene=entry["scene"],
                          state="complete" if process.returncode == 0 else "failed_retained_continue_other_sources",
                          exit_status=process.returncode, log=file_record(log),
                          signed_success_frames=len(list(cache.glob("frame_*/entities.json"))))
            if process.returncode == 0:
                result["validation"] = validate_index(cache / "cache_index.json")
                result["cache_index"] = file_record(cache / "cache_index.json")
            elif (cache / "failure.json").exists():
                result["failure"] = file_record(cache / "failure.json")
            status["scene_results"].append(result)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
        failed = any(result["exit_status"] for result in status["scene_results"])
        status.update(state="completed_with_retained_failures" if failed else "complete",
                      ended_at_utc=datetime.now(timezone.utc).isoformat())
        status.pop("active_scene", None); status.pop("active_dataset", None)
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        (root / "dispatch.exit").write_text("1\n" if failed else "0\n")
        return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("prepare")
    preparation.add_argument("--source-spec", required=True); preparation.add_argument("--output", required=True)
    execution = sub.add_parser("run"); execution.add_argument("--spec", required=True)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare(arguments.source_spec, arguments.output)
    else:
        try:
            raise SystemExit(run(arguments.spec))
        except BlockingIOError:
            print("Duplicate unaffected dispatcher refused: dispatch.lock is held", flush=True)
            raise SystemExit(2)
        except Exception as error:
            root = Path(arguments.spec).parent
            failure = dict(state="failed", error_type=type(error).__name__, error_message=str(error),
                           new_API_calls=0, training=False, scene_AP_computed=False)
            (root / "dispatch_unexpected_failure.json").write_text(json.dumps(failure, indent=2) + "\n")
            (root / "dispatch.exit").write_text("1\n")
            print(type(error).__name__ + ": " + str(error), flush=True)
            raise SystemExit(1)
