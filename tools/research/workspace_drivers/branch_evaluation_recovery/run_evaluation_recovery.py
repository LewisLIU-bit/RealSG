"""Durable evaluation-only process; frozen maps and old failures are preserved."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(binding):
    if sha(binding["path"]) != binding["sha256"]:
        raise ValueError("Recovery source or completed construction bytes changed")


def verify_maps(preflight):
    for row in preflight["actual_complete_construction"]:
        verify(row["completion"])
        for binding in row["files"].values():
            verify(binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    for key in ("seed", "preflight", "supervisor"):
        verify(spec[key])
    if Path(spec["supervisor"]["path"]).resolve() != Path(__file__).resolve():
        raise ValueError("Signed durable runner required")
    preflight = json.loads(Path(spec["preflight"]["path"]).read_text())
    for binding in preflight["recovery_sources"].values():
        verify(binding)
    verify_maps(preflight)
    root = Path(spec["root"]); root.mkdir(parents=True, exist_ok=True)
    with (root / "service.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "service.pid").exists() or (root / "service.exit").exists():
            raise FileExistsError("Existing recovery attempt must be inspected, not duplicated")
        (root / "service.pid").write_text(str(os.getpid()) + "\n")
        status_path = root / "service_status.json"
        def status(state, **other):
            status_path.write_text(json.dumps(dict(state=state, pid=os.getpid(),
                construction_rerun=False, fixed_protocols_unchanged=True,
                updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **other), indent=2) + "\n")
        seed = json.loads(Path(spec["seed"]["path"]).read_text())
        command = [spec["python"], seed["supervisor"]["path"], "--seed", spec["seed"]["path"],
            "--seed-sha256", spec["seed"]["sha256"], "--execute"]
        status("evaluating_completed_seven_maps", AP_computed=False)
        with (root / "evaluation.log").open("x") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            (root / "evaluation.started.json").write_text(json.dumps(dict(pid=process.pid, command=command), indent=2) + "\n")
            code = process.wait()
        verify_maps(preflight)
        for binding in preflight["failed_old_declarations_retained"]:
            verify(binding)
        (root / "evaluation.exit").write_text(str(code) + "\n")
        status("completed" if code == 0 else "evaluation_failed", exit_code=code,
            original_construction_files_unchanged=True, original_failure_files_unchanged=True)
        (root / "service.exit").write_text(str(code) + "\n")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
