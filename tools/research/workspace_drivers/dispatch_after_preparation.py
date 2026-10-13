"""Wait on the actual preparation lock, then dispatch one signed local queue."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-spec", type=Path, required=True)
    parser.add_argument("--queue-sha256", required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.queue_spec.read_bytes()).hexdigest() != args.queue_sha256:
        raise ValueError("Reviewed queue declaration changed")
    queue = json.loads(args.queue_spec.read_text())
    seed = json.loads(Path(queue["continuation_seed"]["path"]).read_text())
    output = args.queue_spec.parent
    with (output / "dispatcher.lock").open("a+") as dispatcher:
        fcntl.flock(dispatcher, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "dispatcher.pid").exists():
            raise FileExistsError("Previous dispatcher must be inspected, not duplicated")
        (output / "dispatcher.pid").write_text(str(os.getpid()) + "\n")
        lock_path = Path(seed["execution_root"]) / "continuation.lock"
        while True:
            with lock_path.open("a+") as preparation:
                try:
                    fcntl.flock(preparation, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    (output / "dispatcher_status.json").write_text(json.dumps(dict(
                        state="waiting_existing_actual_anchor_preparation", pid=os.getpid(),
                        queue_source_unchanged=True, no_duplicate_started=True,
                        updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), indent=2) + "\n")
            time.sleep(30)
        command = [queue["python"], queue["supervisor"]["path"], "run", "--spec", str(args.queue_spec)]
        with (output / "dispatcher_queue.log").open("x") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            (output / "dispatcher_status.json").write_text(json.dumps(dict(state="actual_queue_dispatched",
                pid=os.getpid(), child_pid=child.pid, no_duplicate_started=True), indent=2) + "\n")
            code = child.wait()
        (output / "dispatcher.exit").write_text(str(code) + "\n")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
