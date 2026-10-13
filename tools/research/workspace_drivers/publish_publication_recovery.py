"""Sync reviewed recovery code/compact receipts and existing report in place."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v20_work"
NEW = WORK / "coherent_identity_bundle_closed"
OLD = WORK / "coherent_identity_bundle_v2"
REPO = Path("/home/lewisliu/PartAware-SG")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    qa = json.loads((ROOT / "outputs/publication_recovery_qa.json").read_text())
    latex = json.loads((WORK / "latex_compilation_latest.json").read_text())
    source = sha(ROOT / "outputs/RESEARCH_REPORT.md")
    assert qa["complete"] and qa["source_sha256"] == latex["source_report_sha256"] == source
    assert latex["kind"] == "success" and latex["tex_sha256"] == sha(ROOT / "outputs/RESEARCH_LOG.tex")
    drivers = REPO / "tools/research/workspace_drivers"
    results = REPO / "tools/research/results/publication_stage_recovery"
    pairs = [(ROOT / "AGENTS.md", REPO / "AGENTS.md"),
        (ROOT / "outputs/README_PartAware-SG.md", REPO / "README.md"),
        (ROOT / "outputs/RESEARCH_REPORT.md", REPO / "docs/RESEARCH_REPORT.md"),
        (ROOT / "outputs/RESEARCH_LOG.html", REPO / "RESEARCH_LOG.html"),
        (ROOT / "outputs/RESEARCH_LOG.tex", REPO / "RESEARCH_LOG.tex"),
        (WORK / "algorithm_attempt_ledger.json", results / "algorithm_attempt_ledger.json"),
        (WORK / "latex_compilation_latest.json", REPO / "tools/research/results/latex_compilation_latest.json"),
        (ROOT / "outputs/continuous_report_qa.json", REPO / "tools/research/results/continuous_report_qa.json"),
        (ROOT / "outputs/publication_recovery_qa.json", results / "publication_recovery_qa.json")]
    for directory in [WORK / "coherent_identity_bundle_stagefix", NEW]:
        pairs += [(p, drivers / directory.name / p.name) for p in directory.glob("*.py")]
    for name in ["archive_box_guard_failure.py", "adopt_signed_anchor_contexts.py", "dispatch_after_preparation.py",
                 "record_publication_recovery.py", "publication_recovery_qa.cjs", "publish_publication_recovery.py"]:
        pairs.append((WORK / name, drivers / name))
    for path in (NEW / "cycle_declarations").glob("*.json"):
        pairs.append((path, results / "closed_declarations" / path.name))
    for name in ["publication_recovery_record.json"]:
        pairs.append((NEW / name, results / name))
    for name in ["box_configuration_failure_processes.json", "queue_configuration_interruption.json",
                 "box_guard_failure_archive/archive_receipt.json"]:
        pairs.append((OLD / name, results / "old_failure" / name))
    for path in (OLD / "box_guard_failure_archive/cycle_declarations/continuation/stage_logs").glob("*_full_replay.*"):
        if path.suffix in {".log", ".exit", ".json"}:
            pairs.append((path, results / "old_failure/stage_logs" / path.name))
    pairs.append((NEW / "queued_cycle/service_spec.json", results / "closed_queue_spec.json"))
    copied = []
    for source_path, target in pairs:
        limit = 60_000_000 if source_path.name == "RESEARCH_LOG.html" else 2_000_000
        if not source_path.is_file() or source_path.stat().st_size > limit:
            raise ValueError("Only explicit code/report/compact metadata may be synchronized")
        digest = sha(source_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target); target.chmod(0o644)
        assert sha(target) == digest == sha(source_path)
        copied.append(dict(source=str(source_path), target=str(target), sha256=digest))
    status = json.loads((NEW / "queued_cycle/service_status.json").read_text())
    (results / "queue_status_snapshot.json").write_text(json.dumps(status, indent=2) + "\n")
    ledger_path = REPO / "docs/v19_final_results.json"
    ledger = json.loads(ledger_path.read_text())
    ledger.update(report_source_sha256=source, html_sha256=sha(ROOT / "outputs/RESEARCH_LOG.html"),
                  latex_sha256=sha(ROOT / "outputs/RESEARCH_LOG.tex"))
    cycle = ledger.setdefault("research_cycle", {})
    cycle["publication_stage_recovery"] = dict(formal_default="v19", old_global_configuration_failures=4,
        old_queue_stopped=True, source_original_frames_complete=399, actual_upstream_controls_complete=7,
        upstream_model_stages_reused=True, source_manifest_files=88, contracts_passed=70,
        six_sole_producer_preparations_reused=True, all_seven_contexts_prepared=True,
        first_new_cloud_graph_complete="scene0011_00", candidate_AP_available=False,
        active_queue_pid=status["pid"], active_queue_state=status["state"], candidate_promoted=False,
        new_API_calls=0, training=False, stopped0050_not_retried=True,
        late_dependency_authenticated_by_original_complete_fingerprint=True,
        continuation_seed_sha256=sha(NEW / "cycle_declarations/continuation_seed.json"),
        evaluation_seed_sha256=sha(NEW / "cycle_declarations/evaluation_seed.json"),
        report_section="27.17", publication_source_configuration="actual_final_face_boxes")
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    receipt = dict(complete=True, files=copied, source_report_sha256=source,
        no_raw_images_arrays_weights_secrets_copied=True, no_push=True,
        actual_first_publication_complete=True, candidate_AP_available=False)
    (results / "local_sync_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({"complete": True, "explicit_copied_files": len(copied), "source_report_sha256": source,
           "active_queue_pid": status["pid"], "new_AP_available": False})


if __name__ == "__main__":
    main()
