"""Compact one explicitly audited unfinished control; preserve frozen sources."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
FAILED_ROOT = Path("/home/lewisliu/datasets/scannet-sg-processed/research_cycle/coherent_core_capture").resolve()
TARGET = FAILED_ROOT / "scannet/scene0025_00"
RECEIPT = ROOT / "coherent_identity_bundle_v2/interrupted_control_cleanup.json"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    target = TARGET.resolve(strict=True)
    if target != TARGET or FAILED_ROOT not in target.parents or target.is_symlink():
        raise ValueError("Deletion target escaped the explicitly named failed-control root")
    if (target / "core_capture_completion.json").exists() or (target / "core_pre_stage_snapshot").exists():
        raise ValueError("Completed or recoverable actual-stage control must not be removed")
    for process in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if str(target).encode() in process.read_bytes():
                raise ValueError("A live process still references the unfinished target")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    log = ROOT / "coherent_identity_bundle/core_capture_declarations/execution/scannet__scene0025_00.log"
    text = log.read_text(encoding="utf-8")
    if not text.rstrip().endswith("{'stage': 'VLPart 部件识别与 OP3DSG 部件融合'}"):
        raise ValueError("Actual unfinished stage differs from the audited interruption")
    source = Path("/home/lewisliu/datasets/scannet-sg-processed/partaware_v19/scannet/scene0025_00")
    files = []
    for path in sorted(target.rglob("*")):
        if path.is_file():
            if path.is_symlink():
                raise ValueError("Unexpected symlink in failed work target")
            files.append(dict(path=str(path.relative_to(target)), size=path.stat().st_size, sha256=sha(path)))
    source_before = {str(path): sha(path) for path in (source / "refined_instance").glob("*") if path.is_file()}
    for path in (target / "refined_instance").glob("*"):
        if path.is_file() and source_before.get(str(source / "refined_instance" / path.name)) != sha(path):
            raise ValueError("Partial target no longer has unchanged shared cached originals")
    receipt = dict(complete=False, cleanup_completed=False, removed_target=str(target),
        intended_root=str(FAILED_ROOT), reason="Interrupted in VLPart before any signed actual core snapshot",
        no_complete_or_recoverable_stage=True, live_target_processes=0, files=files,
        total_bytes=sum(row["size"] for row in files), failure_log=dict(path=str(log), sha256=sha(log)),
        frozen_originals_sha256=source_before, new_control_target="research_cycle/coherent_core_capture_v2/scannet/scene0025_00",
        model_inference=False, GT_used=False, API_calls=0, historical_finals_removed=False)
    with RECEIPT.open("x") as stream:
        json.dump(receipt, stream, indent=2); stream.write("\n")
    shutil.rmtree(target)
    if target.exists() or any(sha(path) != digest for path, digest in source_before.items()):
        raise ValueError("Cleanup did not preserve the original frozen frontends")
    receipt.update(complete=True, cleanup_completed=True, target_absent_verified=True, frozen_originals_unchanged=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(complete=True, removed_failed_bytes=receipt["total_bytes"],
        frozen_originals_unchanged=True, actual_completed_controls_preserved=True)))


if __name__ == "__main__":
    main()
