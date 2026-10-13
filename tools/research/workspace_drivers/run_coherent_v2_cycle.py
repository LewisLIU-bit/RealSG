"""Durable local queue: source completion -> missing cores -> full maps -> AP.

Frozen frontend failures are retained, never retried. A failed domain does
not prevent other verified contexts from using the same construction policy.
"""
import argparse
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def load_continuation(path):
    module_path = Path(path)
    sys.path.insert(0, str(module_path.parent))
    import continue_coherent_cycle
    if Path(continue_coherent_cycle.__file__).resolve() != module_path.resolve():
        raise ValueError("Loaded continuation supervisor differs from the signed queued source")
    return continue_coherent_cycle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    preparation = sub.add_parser("prepare")
    preparation.add_argument("--declarations", type=Path, required=True)
    preparation.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run"); run.add_argument("--spec", type=Path, required=True)
    child = sub.add_parser("continuation-worker")
    child.add_argument("--seed", type=Path, required=True)
    child.add_argument("--seed-sha256", required=True)
    child.add_argument("--phase", choices=("prepare", "replay"), required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        directory = args.declarations.resolve()
        seed = json.loads((directory / "continuation_seed.json").read_text())
        helper = load_continuation(seed["supervisor"]["path"])
        scope = helper.read(seed["independent_scope"]["path"])
        bundle = Path(seed["supervisor"]["path"]).parent
        value = dict(schema="eviscene.queued_coherent_v2_cycle.v1", supervisor=helper.record(__file__),
            continuation_seed=helper.record(directory / "continuation_seed.json"),
            missing_core_plan=helper.record(directory / "missing_core_plan.json"),
            evaluation_seed=helper.record(directory / "evaluation_seed.json"),
            source_service_spec=scope["service_spec"], python=seed["python"],
            core_runner=helper.record(bundle / "run_core_capture_plan.py"),
            continuation_supervisor=helper.record(bundle / "continue_coherent_cycle.py"),
            evaluator_supervisor=helper.record(bundle / "evaluate_coherent_suite.py"),
            execution_root=str(args.output.resolve().parent),
            no_source_retry=True, no_new_API=True, no_training=True, formal_default="v19")
        helper.save_new(args.output, value)
        print(json.dumps(helper.record(args.output), indent=2))
        return 0
    if args.action == "continuation-worker":
        seed = json.loads(args.seed.read_text())
        helper = load_continuation(seed["supervisor"]["path"])
        # Normal named import preserves one shared PendingIndependentInterface
        # class between the supervisor and its adjacent pure v2 reader.
        return helper.main(["--seed", str(args.seed), "--seed-sha256", args.seed_sha256,
                            "--phase", args.phase])
    value = json.loads(args.spec.read_text())
    helper = load_continuation(value["continuation_supervisor"]["path"])
    if (value["schema"] != "eviscene.queued_coherent_v2_cycle.v1"
            or value["supervisor"] != helper.record(__file__)
            or any(value[key] is not True for key in ["no_source_retry", "no_new_API", "no_training"])):
        raise ValueError("Exact signed local queue contract required")
    bindings = [value[key] for key in ("supervisor", "continuation_seed", "missing_core_plan", "evaluation_seed",
        "source_service_spec", "core_runner", "continuation_supervisor", "evaluator_supervisor")]
    for binding in bindings:
        helper.verified(binding)
    root = Path(value["execution_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "service.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "service.exit").exists() or (root / "service.pid").exists():
            raise FileExistsError("Existing queue attempt must be inspected, never duplicated")
        (root / "service.pid").write_text(str(os.getpid()) + "\n")
        source_root = Path(value["source_service_spec"]["path"]).parent
        while not (source_root / "service.exit").exists():
            for binding in bindings:
                helper.verified(binding)
            source_pid = int((source_root / "service.pid").read_text())
            try:
                os.kill(source_pid, 0)
            except ProcessLookupError:
                helper.status_write(root / "source_interruption.json", dict(
                    source_pid=source_pid, missing_exit=True, no_source_retry=True, available_contexts_continue=True))
                break
            helper.status_write(root / "service_status.json", dict(state="waiting_existing_source_GPU_job",
                pid=os.getpid(), source_pid=source_pid, no_duplicate_started=True,
                AP_computed=False, updated_at_utc=helper.now()))
            time.sleep(30)
        stages = [
            ("missing_actual_cores", [value["python"], value["core_runner"]["path"],
                "--plan", value["missing_core_plan"]["path"], "--plan-sha256", value["missing_core_plan"]["sha256"]]),
            ("uniform_full_replay", [value["python"], str(Path(__file__).resolve()), "continuation-worker",
                "--seed", value["continuation_seed"]["path"], "--seed-sha256", value["continuation_seed"]["sha256"],
                "--phase", "replay"]),
            ("independent_fixed_evaluation", [value["python"], value["evaluator_supervisor"]["path"],
                "--seed", value["evaluation_seed"]["path"], "--seed-sha256", value["evaluation_seed"]["sha256"], "--execute"])]
        results = []
        for name, command in stages:
            for binding in bindings:
                helper.verified(binding)
            log, exit_path = root / (name + ".log"), root / (name + ".exit")
            if log.exists() or exit_path.exists():
                raise FileExistsError("Prior queued stage preserved; automatic retry refused")
            helper.status_write(root / "service_status.json", dict(state=name, pid=os.getpid(),
                completed_stages=results, AP_computed=False, updated_at_utc=helper.now()))
            with log.open("x") as stream:
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                helper.save_new(root / (name + ".started.json"), dict(pid=process.pid,
                    parent_pid=os.getpid(), command=command, started_at_utc=helper.now()))
                code = process.wait()
            exit_path.write_text(str(code) + "\n")
            results.append(dict(stage=name, exit_code=code, log=helper.record(log)))
            # The per-domain supervisors retain failures and consume only
            # actually complete publications. Keep unaffected work moving.
        code = int(any(row["exit_code"] for row in results))
        helper.status_write(root / "service_status.json", dict(state="completed" if code == 0 else "completed_with_pending_or_failure",
            pid=os.getpid(), stages=results, formal_default="v19", candidate_promoted=False,
            all_required_scope_goal_achieved=False, updated_at_utc=helper.now()))
        (root / "service.exit").write_text(str(code) + "\n")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
