"""Sync an audited evaluation-entry repair without raw datasets or secrets."""
import hashlib
import json
from pathlib import Path
import shutil

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
REPO = Path("/home/lewisliu/PartAware-SG")
RECOVERY = WORK / "branch_evaluation_recovery"
BRANCH = WORK / "branch_preserving_bundle"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    source = sha(ROOT / "outputs/RESEARCH_REPORT.md")
    qa = read(ROOT / "outputs/branch_recovery_report_qa.json")
    latex = read(WORK / "latex_compilation_latest.json")
    if (not qa["complete"] or qa["source_sha256"] != source or latex["kind"] != "success"
            or latex["report_source_sha256"] != source
            or latex["latex_sha256"] != sha(ROOT / "outputs/RESEARCH_LOG.tex")):
        raise ValueError("Reviewed current report and successful builtin compilation required")
    results = REPO / "tools/research/results/branch_evaluation_recovery"
    drivers = REPO / "tools/research/workspace_drivers"
    pairs = [(ROOT / "AGENTS.md", REPO / "AGENTS.md"),
        (ROOT / "outputs/README_PartAware-SG.md", REPO / "README.md"),
        (ROOT / "outputs/RESEARCH_REPORT.md", REPO / "docs/RESEARCH_REPORT.md"),
        (ROOT / "outputs/RESEARCH_LOG.html", REPO / "RESEARCH_LOG.html"),
        (ROOT / "outputs/RESEARCH_LOG.tex", REPO / "RESEARCH_LOG.tex"),
        (WORK / "algorithm_attempt_ledger.json", results / "algorithm_attempt_ledger.json"),
        (WORK / "latex_compilation_latest.json", REPO / "tools/research/results/latex_compilation_latest.json"),
        (WORK / "branch_recovery_handoff.json", results / "branch_recovery_handoff.json"),
        (ROOT / "outputs/branch_recovery_report_qa.json", results / "report_qa.json")]
    pairs += [(p, drivers / "branch_evaluation_recovery" / p.name) for p in RECOVERY.glob("*.py")]
    pairs += [(p, results / p.name) for p in RECOVERY.glob("*.json")]
    for name in ("record_branch_evaluation_recovery.py", "publish_branch_evaluation_recovery.py", "branch_recovery_report_qa.cjs"):
        pairs.append((WORK / name, drivers / name))
    for p in (BRANCH / "cycle_declarations/fixed_evaluation").rglob("*"):
        if p.is_file() and p.suffix in (".json", ".log", ".exit"):
            pairs.append((p, results / "old_entry_failures" / p.relative_to(BRANCH / "cycle_declarations/fixed_evaluation")))
    copied = []
    for src, dst in pairs:
        maximum = 60_000_000 if src.name == "RESEARCH_LOG.html" else 2_000_000
        if not src.is_file() or src.stat().st_size > maximum:
            raise ValueError("Explicit source, report and compact metadata only")
        digest = sha(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst); dst.chmod(0o644)
        if sha(dst) != digest or sha(src) != digest:
            raise ValueError("Mirrored bytes differ")
        copied.append(dict(source=str(src), target=str(dst), sha256=digest))
    service = read(RECOVERY / "service/service_status.json")
    (results / "service_status_snapshot.json").write_text(json.dumps(service, indent=2) + "\n")
    path = REPO / "docs/v19_final_results.json"
    index = read(path)
    index.update(report_source_sha256=source, html_sha256=sha(ROOT / "outputs/RESEARCH_LOG.html"),
        latex_sha256=sha(ROOT / "outputs/RESEARCH_LOG.tex"))
    index.setdefault("research_cycle", {})["branch_evaluation_entry_recovery"] = dict(
        actual_seven_clouds_graphs_complete=True, original_construction_exit=0, original_evaluation_entry_exit=1,
        original_AP_available=False, old_failures_retained=True, repair_contracts=5,
        recovery_only_local_evaluation=True, recovery_pid=service["pid"], recovery_state=service["state"],
        construction_repeated=False, new_API_calls=0, training=False, candidate_promoted=False,
        formal_default="v19", method_families=16, report_section="27.20")
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
    (results / "local_sync_receipt.json").write_text(json.dumps(dict(complete=True,
        files=copied, report_source_sha256=source, no_raw_images_arrays_weights_secrets=True,
        no_push=True, old_failure_sources_unchanged=True), indent=2) + "\n")
    print(json.dumps(dict(complete=True, files=len(copied), source_report_sha256=source,
        recovery_pid=service["pid"], state=service["state"])))


if __name__ == "__main__":
    main()
