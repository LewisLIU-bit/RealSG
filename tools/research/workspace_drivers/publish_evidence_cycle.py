"""Mirror reviewed reports and compact evidence; no raw data or secret copying."""
import hashlib
import json
from pathlib import Path
import shutil

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
REPO = Path("/home/lewisliu/PartAware-SG")
NEW = WORK / "branch_preserving_bundle"
OLD = WORK / "evidence_preserving_bundle"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    source = sha(ROOT / "outputs/RESEARCH_REPORT.md")
    qa = read(ROOT / "outputs/evidence_result_qa.json")
    latex = read(WORK / "latex_compilation_latest.json")
    if (not qa["complete"] or qa["source_sha256"] != source or latex["kind"] != "success"
            or latex["report_source_sha256"] != source
            or latex["latex_sha256"] != sha(ROOT / "outputs/RESEARCH_LOG.tex")):
        raise ValueError("Current reviewed report and successful editor compilation required")
    drivers = REPO / "tools/research/workspace_drivers"
    results = REPO / "tools/research/results/evidence_preserving_complete_cycle"
    pairs = [(ROOT / "AGENTS.md", REPO / "AGENTS.md"),
        (ROOT / "outputs/README_PartAware-SG.md", REPO / "README.md"),
        (ROOT / "outputs/RESEARCH_REPORT.md", REPO / "docs/RESEARCH_REPORT.md"),
        (ROOT / "outputs/RESEARCH_LOG.html", REPO / "RESEARCH_LOG.html"),
        (ROOT / "outputs/RESEARCH_LOG.tex", REPO / "RESEARCH_LOG.tex"),
        (WORK / "algorithm_attempt_ledger.json", results / "algorithm_attempt_ledger.json"),
        (WORK / "latex_compilation_latest.json", REPO / "tools/research/results/latex_compilation_latest.json"),
        (ROOT / "outputs/evidence_result_qa.json", results / "report_qa.json"),
        (NEW / "README.md", drivers / "branch_preserving_bundle/README.md"),
        (NEW / "contract_validation.json", results / "next_contract_validation.json"),
        (NEW / "previous_result_and_next_declaration.json", results / "previous_result_and_next_declaration.json"),
        (NEW / "queued_cycle/service_spec.json", results / "next_queue_spec.json")]
    pairs += [(p, drivers / "branch_preserving_bundle" / p.name) for p in NEW.glob("*.py")]
    for name in ("diagnose_evidence_preserving.py", "record_evidence_cycle.py", "publish_evidence_cycle.py", "evidence_result_qa.cjs"):
        pairs.append((WORK / name, drivers / name))
    pairs += [(p, results / "fixed_evaluation" / p.name) for p in (OLD / "cycle_declarations/fixed_evaluation").glob("*.json")]
    pairs += [(p, results / "independent_diagnosis" / p.name) for p in (WORK / "evidence_preserving_diagnosis").glob("*.json")]
    pairs += [(p, results / "next_declarations" / p.name) for p in (NEW / "cycle_declarations").glob("*.json")]
    copied = []
    for src, dst in pairs:
        limit = 60_000_000 if src.name == "RESEARCH_LOG.html" else 2_000_000
        if not src.is_file() or src.stat().st_size > limit:
            raise ValueError("Only explicit source/report/compact metadata allowed")
        digest = sha(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        dst.chmod(0o644)
        if sha(dst) != digest or sha(src) != digest:
            raise ValueError("Mirror byte mismatch")
        copied.append(dict(source=str(src), target=str(dst), sha256=digest))
    queue = read(NEW / "queued_cycle/service_status.json")
    (results / "next_queue_status_snapshot.json").write_text(json.dumps(queue, indent=2) + "\n")
    path = REPO / "docs/v19_final_results.json"
    ledger = read(path)
    ledger.update(report_source_sha256=source, html_sha256=sha(ROOT / "outputs/RESEARCH_LOG.html"),
        latex_sha256=sha(ROOT / "outputs/RESEARCH_LOG.tex"))
    ledger.setdefault("research_cycle", {})["completed_evidence_preserving_cycle"] = dict(
        actual_seven_maps_and_fixed_evaluations_complete=True, candidate_promoted=False, formal_default="v19",
        no_scan_all_three_metrics_above_ESAM=True, kitchen_point_AP50_delta_pp=.9788751509923976,
        kitchen_historical_boxes_regressed=True, source_frames=399,
        completed_distinct_method_families=16, new_API_calls=0, training=False,
        next_policy="branch_preserving_native_geometry", next_contracts=82,
        next_actual_queue_pid=queue["pid"], next_queue_state=queue["state"], next_AP_available=False,
        next_source_sha256=sha(NEW / "bundle_replay.py"), report_section="27.19")
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    (results / "local_sync_receipt.json").write_text(json.dumps(dict(complete=True,
        files=copied, report_source_sha256=source, no_images_arrays_weights_secrets_copied=True,
        no_push=True, completed_regressions_retained=True), indent=2) + "\n")
    print(json.dumps(dict(complete=True, files=len(copied), report_source_sha256=source,
        next_queue_pid=queue["pid"], formal_default="v19")))


if __name__ == "__main__":
    main()
