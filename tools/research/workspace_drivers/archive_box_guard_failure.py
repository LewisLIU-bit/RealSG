"""Preserve old immutable declarations/code/logs before a corrected stage bind."""
import hashlib
import json
from pathlib import Path
import shutil

WORK = Path(__file__).resolve().parent
OLD = WORK / "coherent_identity_bundle_v2"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    destination = OLD / "box_guard_failure_archive"
    destination.mkdir(exist_ok=False)
    paths = list(OLD.glob("*.py"))
    paths += list((OLD / "cycle_declarations").glob("*.json"))
    paths += [p for p in (OLD / "queued_cycle").iterdir() if p.is_file() and p.suffix in {".json", ".log", ".exit"}]
    paths += [p for p in (OLD / "cycle_declarations/continuation").rglob("*")
              if p.is_file() and p.suffix in {".json", ".log", ".exit"}]
    paths += [OLD / "box_configuration_failure_processes.json", OLD / "queue_configuration_interruption.json"]
    records = []
    for path in sorted(set(paths)):
        if path.stat().st_size > 2_000_000:
            raise ValueError("Only compact code/declaration/log records may enter failure archive")
        relative = path.relative_to(OLD)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(path)
        shutil.copy2(path, target)
        if sha(target) != digest or sha(path) != digest:
            raise ValueError("Original failed run bytes changed during archive")
        records.append(dict(original_path=str(path), archive_path=str(target), sha256=digest))
    failures = []
    for path in (OLD / "cycle_declarations/continuation/stage_logs").glob("*_full_replay.log"):
        text = path.read_text()
        if "Active box fitting source/configuration differs from the frozen declaration" in text:
            failures.append(dict(log=str(path), sha256=sha(path), deterministic_global_guard=True))
    receipt = dict(complete=True, files=records, confirmed_repeated_failures=failures,
        reason="Initial plane-box declaration ignored the actual final_geometry face-box transition",
        old_sources_not_modified=True, complete_control_stages_preserved=True,
        source_cache399_preserved=True, no_candidate_AP=True, GT_used=False, API_calls=0, training=False)
    (destination / "archive_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(complete=True, compact_records=len(records), repeated_failures=len(failures))))


if __name__ == "__main__":
    main()
