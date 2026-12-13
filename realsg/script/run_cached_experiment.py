#!/usr/bin/env python3
"""Prepare reusable geometry once, then run experiments through run_realsg.sh."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
sys.dont_write_bytecode = True
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "realsg/script"))
from realsg.preprocessing_cache import seal_cache, verify_build
from realsg.cache_progress import CacheProgress, SceneCacheDisplay
from realsg.pair_progress import PairProgress


def invoke(command, *, display=None, scan=None):
    """Keep canonical lifecycle output and poll its existing worker channels."""
    if display is None:
        child = subprocess.Popen(command, cwd=ROOT)
    else:
        child = subprocess.Popen(command, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = queue.Queue()
    def read_output():
        try:
            for line in child.stdout:
                lines.put(line)
        finally:
            child.stdout.close()
            lines.put(None)
    reader = None
    if display is not None:
        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
    def forward(signum, _frame):
        try:
            child.send_signal(signum)
        except ProcessLookupError:
            pass
    previous = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        if display is None:
            return child.wait()
        ended = False
        while not ended:
            try:
                line = lines.get(timeout=.2)
            except queue.Empty:
                line = ""
            if line is None:
                ended = True
            elif line:
                # pipeline.py completes before run_scene.py publishes the product.
                try:
                    row = json.loads(line)
                except ValueError:
                    row = None
                if isinstance(row, dict) and row.get("status") == "complete" and not row.get("stage"):
                    line = json.dumps({**row, "status": "pipeline_complete"})
                display.consume(scan, line)
            display.poll_progress()
        return child.wait()
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if reader is not None:
            reader.join(timeout=2)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    parser.add_argument("--cache", required=True, help="Persistent geometry run directory")
    parser.add_argument("--input", help="Original RGB-D scan (prepare/run)")
    parser.add_argument("--output", help="Independent experiment output (run)")
    parser.add_argument("--resume", action="store_true", help="Resume experiment; prepare resumes automatically")
    parser.add_argument("--stop-after", help="Optional experiment stop stage")
    parser.add_argument('--preprocessing-reuse-mode',choices=['all','inputs'],default='all')
    parser.add_argument("--dry-run", action="store_true", help="Print canonical command; do not start workers")
    parser.add_argument("--json", action="store_true", help="verify: print the full verified inventory")
    args, extra = parser.parse_known_args(argv)
    if args.mode=='run' and args.resume and args.output:
        receipt=Path(args.output).expanduser().resolve()/'construction/build/preprocessing_reuse.json'
        if receipt.is_file():
            args.preprocessing_reuse_mode=json.loads(receipt.read_text()).get('reuse_mode','all')
    forbidden = ("--input", "--output", "--reuse-preprocessing-from", "--reuse-amg-from", "--check-inputs")
    if any(token.split("=", 1)[0] in forbidden for token in extra):
        parser.error("Input/output/reuse are controlled by this wrapper")
    if args.mode == "verify":
        if extra:
            parser.error("verify does not accept pipeline arguments")
        scan = Path(args.cache).name
        display = PairProgress(ROOT, [scan])
        try:
            with CacheProgress("cache_verify", display=SceneCacheDisplay(display, scan)) as progress:
                result = verify_build(args.cache, progress=progress,mode=args.preprocessing_reuse_mode)
            display.consume(scan, json.dumps({"status": "cache_verified", "cache": result["parent"],
                                             "verified_files": result["verified_files"], "stages": len(result['stages'])}))
        finally:
            display.close()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.json:
        parser.error("--json is only available for verify")
    if not args.input:
        parser.error("--input is required for prepare/run")
    cache = Path(args.cache).expanduser().resolve()
    if args.mode == "prepare":
        if args.output or args.stop_after:
            parser.error("prepare stops at segmentation in --cache; omit output/stop-after")
        if (cache / "product.json").exists():
            parser.error("A packaged product lacks full working geometry; use a dedicated cache directory")
        output = cache
    else:
        if not args.output:
            parser.error("run requires --output")
        output = Path(args.output).expanduser().resolve()
        if output == cache or output.is_relative_to(cache) or cache.is_relative_to(output):
            parser.error("Experiment output and persistent cache must be separate directories")
    command = ["bash", str(ROOT / "run_realsg.sh"), "--input", str(Path(args.input).expanduser().resolve()),
               "--output", str(output), *extra]
    if args.mode == "prepare":
        command += ["--stop-after", "segmentation"]
        if (cache / "construction/input/execution_policy.json").is_file():
            command.append("--resume")
    else:
        command += ["--reuse-preprocessing-from", str(cache)]
        command += ['--preprocessing-reuse-mode',args.preprocessing_reuse_mode]
        if args.resume:
            command.append("--resume")
        if args.stop_after:
            command += ["--stop-after", args.stop_after]
    if args.dry_run:
        print(json.dumps({"command": command, "starts_models": False}, ensure_ascii=False, indent=2))
        return 0
    scan = Path(args.input).name
    display = PairProgress(ROOT, [scan], outputs={scan: output})
    cache_display = SceneCacheDisplay(display, scan)
    try:
        if args.mode == "run" or (cache / "preprocessing_cache.json").exists():
            with CacheProgress("cache_verify", display=cache_display) as progress:
                verify_build(cache, progress=progress,mode=args.preprocessing_reuse_mode)
        code = invoke(command, display=display, scan=scan)
        if code:
            display.consume(scan, json.dumps({"status": "failed", "exit_code": code}))
        elif args.mode == "prepare":
            with CacheProgress("cache_seal", display=cache_display) as progress:
                seal_cache(cache, progress=progress)
            display.consume(scan, json.dumps({"status": "cache_ready", "cache": str(cache), "stages": 5}))
        else:
            display.consume(scan, json.dumps({"status": "paused_after_stage" if args.stop_after else "complete",
                                             "output": str(output)}))
        return code
    finally:
        display.close()


if __name__ == "__main__":
    raise SystemExit(main())
