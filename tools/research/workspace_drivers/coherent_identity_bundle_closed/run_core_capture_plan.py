"""Durable sequential source-stage capture; yield while another model owns GPU."""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PY = "/home/lewisliu/miniconda3/envs/scannet-sg/bin/python"


def main():
    import fcntl
    from cached_bundle_launcher import sha, recheck_files
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if sha(args.plan) != args.plan_sha256:
        raise ValueError("Declared core source-capture plan changed")
    plan = json.loads(args.plan.read_text())
    if (plan.get("schema") != "eviscene.full_core_capture_plan.v1" or plan.get("complete") is not True
            or plan.get("API_calls") != 0 or plan.get("GT_used") is not False or plan.get("training") is not False):
        raise ValueError("Signed actual-core preparation plan required")
    records = {row["path"]: row["sha256"] for row in plan["runtime_sources"].values()}
    recheck_files(records)
    logs = args.plan.parent / "execution"
    logs.mkdir(exist_ok=True)
    with (HERE / "core_capture_plan.lock").open("a+") as service_lock:
        fcntl.flock(service_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        success, failures = [], []
        for job in plan["jobs"]:
            spec = job["spec"]
            target = Path(job["target"])
            complete_path = target / "core_capture_completion.json"
            if complete_path.exists():
                existing = json.loads(complete_path.read_text())
                if existing.get("complete") is not True or existing.get("context_spec_sha256") != spec["sha256"]:
                    raise ValueError("Existing source capture differs from declaration")
                success.append(dict(dataset=job["dataset"], scene=job["scene"], completion_sha256=sha(complete_path)))
                continue
            if target.exists():
                failures.append(dict(dataset=job["dataset"], scene=job["scene"], reason="partial_target_requires_audit"))
                continue
            gpu_path = Path.home() / ".cache/partaware-sg/gpu.lock"
            while True:
                recheck_files(records)
                if sha(args.plan) != args.plan_sha256 or sha(spec["path"]) != spec["sha256"]:
                    raise ValueError("Frozen source-capture declaration changed while queued")
                # Do not hold the outer lock while the pipeline itself acquires
                # its per-worker GPU lock, or that would deadlock the child.
                with gpu_path.open("a+") as gpu:
                    try:
                        fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        state = dict(state="waiting_existing_GPU_job", dataset=job["dataset"], scene=job["scene"],
                                     candidate_replay=False, AP_computed=False,
                                     updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                        (logs / "status.json").write_text(json.dumps(state, indent=2) + "\n")
                time.sleep(30)
            stem = job["dataset"] + "__" + job["scene"]
            log_path, exit_path = logs / (stem + ".log"), logs / (stem + ".exit")
            if log_path.exists() or exit_path.exists():
                raise FileExistsError("Prior source-capture attempt receipts must not be overwritten")
            (logs / "status.json").write_text(json.dumps(dict(state="running_core_source_capture", dataset=job["dataset"],
                scene=job["scene"], log=str(log_path), candidate_replay=False, AP_computed=False), indent=2) + "\n")
            with log_path.open("x") as output:
                result = subprocess.run([PY, str(HERE / "capture_core_stage.py"), "--spec", spec["path"],
                    "--spec-sha256", spec["sha256"]], cwd=HERE, stdout=output, stderr=subprocess.STDOUT)
            exit_path.write_text(str(result.returncode) + "\n")
            if result.returncode or not complete_path.exists():
                failures.append(dict(dataset=job["dataset"], scene=job["scene"], exit_code=result.returncode,
                                     reason="source_capture_failure", log=str(log_path)))
                continue
            success.append(dict(dataset=job["dataset"], scene=job["scene"], completion_sha256=sha(complete_path)))
        recheck_files(records)
        receipt = dict(complete=not failures, successes=success, failures=failures,
                       AP_computed=False, candidate_replay=False, method_family_count_increased=False,
                       plan_sha256=args.plan_sha256, all_source_capture_complete=not failures)
        with (logs / "completion.json").open("x") as output:
            json.dump(receipt, output, indent=2)
            output.write("\n")
        (logs / "status.json").write_text(json.dumps(dict(state="complete" if not failures else "failed_or_partial", **receipt), indent=2) + "\n")
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
