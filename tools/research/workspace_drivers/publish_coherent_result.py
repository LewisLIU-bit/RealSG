"""Sync measured results, independent diagnosis, next code and original report."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v20_work"
NEXT = WORK / "evidence_preserving_bundle"
REPO = Path("/home/lewisliu/PartAware-SG")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source = sha(ROOT / "outputs/RESEARCH_REPORT.md")
    qa = json.loads((ROOT / "outputs/coherent_result_qa.json").read_text())
    latex = json.loads((WORK / "latex_compilation_latest.json").read_text())
    assert qa["complete"] and qa["source_sha256"] == latex["source_report_sha256"] == source
    assert latex["kind"] == "success" and latex["tex_sha256"] == sha(ROOT / "outputs/RESEARCH_LOG.tex")
    drivers = REPO / "tools/research/workspace_drivers"
    results = REPO / "tools/research/results/coherent_complete_cycle"
    pairs = [(ROOT / "AGENTS.md", REPO / "AGENTS.md"),
        (ROOT / "outputs/README_PartAware-SG.md", REPO / "README.md"),
        (ROOT / "outputs/RESEARCH_REPORT.md", REPO / "docs/RESEARCH_REPORT.md"),
        (ROOT / "outputs/RESEARCH_LOG.html", REPO / "RESEARCH_LOG.html"),
        (ROOT / "outputs/RESEARCH_LOG.tex", REPO / "RESEARCH_LOG.tex"),
        (WORK / "algorithm_attempt_ledger.json", results / "algorithm_attempt_ledger.json"),
        (WORK / "latex_compilation_latest.json", REPO / "tools/research/results/latex_compilation_latest.json"),
        (ROOT / "outputs/continuous_report_qa.json", REPO / "tools/research/results/continuous_report_qa.json"),
        (ROOT / "outputs/coherent_result_qa.json", results / "coherent_result_qa.json")]
    pairs += [(p, drivers / "evidence_preserving_bundle" / p.name) for p in NEXT.glob("*.py")]
    for name in ["diagnose_coherent_cycle.py", "record_coherent_result.py", "coherent_result_qa.cjs", "publish_coherent_result.py"]:
        pairs.append((WORK / name, drivers / name))
    for path in (WORK / "coherent_identity_bundle_closed/cycle_declarations/fixed_evaluation").glob("*.json"):
        pairs.append((path, results / "fixed_evaluation" / path.name))
    for path in (WORK / "coherent_cycle_diagnosis").glob("*.json"):
        pairs.append((path, results / "independent_diagnosis" / path.name))
    for path in (NEXT / "cycle_declarations").glob("*.json"):
        pairs.append((path, results / "next_declarations" / path.name))
    pairs += [(NEXT / "previous_result_and_next_declaration.json", results / "previous_result_and_next_declaration.json"),
              (NEXT / "queued_cycle/service_spec.json", results / "next_queue_spec.json")]
    copied = []
    for src, dst in pairs:
        limit = 60_000_000 if src.name == "RESEARCH_LOG.html" else 2_000_000
        if not src.is_file() or src.stat().st_size > limit:
            raise ValueError("Explicit code/report/compact metadata only")
        digest = sha(src); dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst); dst.chmod(0o644)
        assert sha(dst) == digest == sha(src)
        copied.append(dict(source=str(src), target=str(dst), sha256=digest))
    queue = json.loads((NEXT / "queued_cycle/service_status.json").read_text())
    (results / "next_queue_status_snapshot.json").write_text(json.dumps(queue, indent=2) + "\n")
    p = REPO / "docs/v19_final_results.json"
    ledger = json.loads(p.read_text())
    ledger.update(report_source_sha256=source, html_sha256=sha(ROOT / "outputs/RESEARCH_LOG.html"),
                  latex_sha256=sha(ROOT / "outputs/RESEARCH_LOG.tex"))
    ledger.setdefault("research_cycle", {})["completed_coherent_cycle"] = dict(
        full_seven_maps_and_fixed_evaluations_complete=True, candidate_rejected=True, formal_default="v19",
        original_three_scans_regressed=True, kitchen_two_protocols_regressed=True,
        no_scan_all_three_metrics_above_ESAM=True, source_frames=399, new_API_calls=0, training=False,
        completed_distinct_method_families=16, independent_GT_oracle_is_diagnostic_only=True,
        next_policy="evidence_preserving_local_identity", next_contracts=75,
        next_actual_queue_pid=queue["pid"], next_queue_state=queue["state"], next_AP_available=False,
        next_source_sha256=sha(NEXT / "bundle_replay.py"), report_section="27.18")
    p.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    (results / "local_sync_receipt.json").write_text(json.dumps(dict(complete=True, files=copied,
        source_report_sha256=source, no_raw_images_arrays_weights_secrets_copied=True,
        no_push=True, actual_negative_result_not_hidden=True), indent=2) + "\n")
    print({"complete":True,"copied_files":len(copied),"source_report_sha256":source,
           "next_queue_pid":queue["pid"],"formal_default":"v19"})


if __name__ == "__main__":
    main()
