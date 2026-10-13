"""Durable single-original v2 runtime pilot, with strict independent validation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from cache_fullshape_v2 import prepare_capture, validate_index
from entity_cache import file_record


HERE = Path(__file__).resolve().parent


def run(source_capture, frame_id, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    capture_path = output / "original_rgb_capture_v2.json"
    prepare_capture(source_capture, capture_path, frame_id)
    command = [sys.executable, str(HERE / "cache_fullshape_v2.py"), "infer",
               "--capture", str(capture_path), "--output", str(output / "cache")]
    log = output / "pilot_model.log"
    started = time.monotonic()
    with log.open("x") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    (output / "pilot_model.exit").write_text(str(result.returncode) + "\n")
    receipt = dict(complete=True, pilot_only=True, frame_id=frame_id, command=command,
                   elapsed_seconds=time.monotonic() - started, model_process_exit_status=result.returncode,
                   capture=file_record(capture_path), log=file_record(log),
                   v1_cache_relabelled=False, new_API_calls=0, training=False, scene_AP_computed=False)
    if result.returncode == 0:
        receipt["cache_validation"] = validate_index(output / "cache/cache_index.json")
        receipt["cache_index"] = file_record(output / "cache/cache_index.json")
        index = json.loads((output / "cache/cache_index.json").read_text())
        receipt["actual_runtime"] = index["runtime_record"]
    else:
        failure = output / "cache/failure.json"
        receipt["failure"] = json.loads(failure.read_text()) if failure.is_file() else None
    (output / "pilot_runtime_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)
    return result.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-capture", required=True); parser.add_argument("--frame-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.source_capture, args.frame_id, args.output))
