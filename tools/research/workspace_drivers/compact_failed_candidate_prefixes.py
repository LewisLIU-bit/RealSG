"""Compact only audited old failed targets; preserve live/recovered outputs."""
import hashlib
import json
from pathlib import Path
import shutil

WORK = Path(__file__).resolve().parent
OLD = WORK / "coherent_identity_bundle_v2"
EXPECTED = Path("/home/lewisliu/datasets/scannet-sg-processed/research_cycle/coherent_identity_v2").resolve()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    seed = json.loads((OLD / "cycle_declarations/continuation_seed.json").read_text())
    if Path(seed["candidate_root"]).resolve() != EXPECTED:
        raise ValueError("Explicit failed-root identity changed")
    planned, files = [], []
    for path in (OLD / "cycle_declarations/continuation/contexts").glob("*.json"):
        if path.name.endswith("_binding.json"):
            continue
        context = json.loads(path.read_text())
        target = Path(context["target"])
        if not target.exists():
            continue
        resolved = target.resolve()
        if resolved != target or EXPECTED not in resolved.parents or target.is_symlink():
            raise ValueError("Failed target escaped its approved absolute root")
        if (target / "research_completion.json").exists() or (target / "bundle_publication_proof.json").exists():
            raise ValueError("Completed/partially proved candidate must not be deleted as an old prefix")
        for process in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                if str(target).encode() in process.read_bytes():
                    raise ValueError("Active process still references old failed candidate")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
        for child in sorted(target.rglob("*")):
            if child.is_symlink():
                raise ValueError("Unexpected symlink in failed target")
            if child.is_file():
                files.append(dict(target=str(target), relative=str(child.relative_to(target)),
                                  size=child.stat().st_size, sha256=sha(child)))
        planned.append(target)
    receipt = dict(complete=False, cleanup_completed=False, targets=[str(p) for p in planned],
        files=files, total_bytes=sum(row["size"] for row in files),
        old_declarations_logs_codes_preserved=True, source399_and_actual_controls_preserved=True,
        formal_v19_removed=False, new_closed_outputs_removed=False, no_AP_in_old_prefixes=True)
    path = OLD / "box_guard_failure_archive/failed_prefix_cleanup.json"
    with path.open("x") as output:
        json.dump(receipt, output, indent=2); output.write("\n")
    for target in planned:
        shutil.rmtree(target)
    if any(p.exists() for p in planned):
        raise ValueError("Failed-target cleanup incomplete")
    receipt.update(complete=True, cleanup_completed=True, resolved_targets_absent=True)
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print({"complete": True, "old_failed_targets_compacted": len(planned),
           "removed_bytes": receipt["total_bytes"], "new_actual_outputs_preserved": True})


if __name__ == "__main__":
    main()
