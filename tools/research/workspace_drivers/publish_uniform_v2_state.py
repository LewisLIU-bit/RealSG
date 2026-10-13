"""Synchronize explicit v2 code and compact receipts; exclude actual source data."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v20_work"
BUNDLE = WORK / "coherent_identity_bundle_v2"
REPO = Path("/home/lewisliu/PartAware-SG")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    report_sha = sha(ROOT / "outputs/RESEARCH_REPORT.md")
    qa = json.loads((ROOT / "outputs/uniform_v2_report_qa.json").read_text())
    latex = json.loads((WORK / "latex_compilation_latest.json").read_text())
    if (not qa["complete"] or qa["source_sha256"] != report_sha or latex["kind"] != "success"
            or latex["source_report_sha256"] != report_sha
            or latex["tex_sha256"] != sha(ROOT / "outputs/RESEARCH_LOG.tex")):
        raise ValueError("Existing HTML/TEX source and genuine compile/QA must agree")
    integration = json.loads((BUNDLE / "integration_record.json").read_text())
    queue = json.loads((BUNDLE / "queued_cycle/service_status.json").read_text())
    if not integration["complete"] or integration["candidate_AP_available"]:
        raise ValueError("Source integration must not claim a new scene AP")
    driver_root = REPO / "tools/research/workspace_drivers"
    result_root = REPO / "tools/research/results/coherent_identity_bundle_v2"
    pairs = [(p, driver_root / "coherent_identity_bundle_v2" / p.name) for p in BUNDLE.glob("*.py")]
    pairs += [(BUNDLE / name, driver_root / "coherent_identity_bundle_v2" / name)
              for name in ["README.md", "orchestration_notes.md"]]
    for name in ["prepare_v2_fixed_evaluation.py", "run_coherent_v2_cycle.py", "probe_actual_v2_evidence.py",
                 "cleanup_interrupted_core.py", "record_uniform_v2_state.py", "publish_uniform_v2_state.py", "uniform_v2_report_qa.cjs"]:
        pairs.append((WORK / name, driver_root / name))
    for name in ["fullshape_v2_service.py", "source_entity_evidence_v2.py"]:
        pairs.append((WORK / "independent_entity_frontend" / name, driver_root / "independent_entity_frontend" / name))
    for name in ["integration_record.json", "interrupted_control_cleanup.json", "contract_validation_receipt.json"]:
        pairs.append((BUNDLE / name, result_root / name))
    declarations = BUNDLE / "cycle_declarations"
    for path in declarations.glob("*.json"):
        pairs.append((path, result_root / "cycle_declarations" / path.name))
    for path in (declarations / "core_specs").glob("*.json"):
        pairs.append((path, result_root / "cycle_declarations/core_specs" / path.name))
    for name in ["probe_receipt.json", "bundle_independent_evidence/source_entity_evidence_v2.json"]:
        pairs.append((BUNDLE / "actual_source_probe" / name, result_root / "actual_source_probe" / name))
    pairs.append((BUNDLE / "queued_cycle/service_spec.json", result_root / "queued_cycle/service_spec.json"))
    pairs.append((ROOT / "outputs/uniform_v2_report_qa.json", result_root / "uniform_v2_report_qa.json"))
    copied = []
    for source, target in pairs:
        if not source.is_file() or source.stat().st_size >= 2_000_000:
            raise ValueError("Only explicit code/compact metadata may be synchronized")
        digest = sha(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target); target.chmod(0o644)
        if sha(target) != digest or sha(source) != digest:
            raise ValueError("Code/receipt synchronization changed bytes")
        copied.append(dict(source=str(source), target=str(target), sha256=digest))
    (result_root / "queued_status_snapshot.json").write_text(json.dumps(queue, indent=2) + "\n")
    ledger_path = REPO / "docs/v19_final_results.json"
    ledger = json.loads(ledger_path.read_text())
    cycle = ledger.setdefault("research_cycle", {})
    cycle["coherent_bundle_v2"] = dict(formal_default="v19", candidate_promoted=False, candidate_AP_available=False,
        contract_tests_passed=60, actual_source_probe_original_frames=60, actual_source_probe_measured_points=4096,
        actual_source_probe_is_full_reconstruction=False, actual_recovered_controls_reused=3,
        missing_controls=4, persistent_queue_pid=queue["pid"], persistent_queue_state=queue["state"],
        continuation_seed_sha256=sha(declarations / "continuation_seed.json"),
        evaluation_seed_sha256=sha(declarations / "evaluation_seed.json"),
        queue_spec_sha256=sha(BUNDLE / "queued_cycle/service_spec.json"),
        new_API_calls=0, training=False, source_v1_v2_mixed=False, method_family_count_increased=False,
        failed_0025_intermediate_bytes_removed=141769655, stopped_0050_never_retried=True,
        report_section="27.16", report_source_sha256=report_sha)
    ledger.update(report_source_sha256=report_sha, html_sha256=sha(ROOT / "outputs/RESEARCH_LOG.html"),
                  latex_sha256=sha(ROOT / "outputs/RESEARCH_LOG.tex"))
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n")
    receipt = dict(complete=True, copied=copied, report_source_sha256=report_sha, canonical_ledger_sha256=sha(ledger_path),
        no_raw_images_or_weights_or_secrets_copied=True, actual_cloud_arrays_not_copied=True,
        candidate_AP_available=False, no_push=True)
    (result_root / "local_sync_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(complete=True, explicit_files_copied=len(copied), report_source_sha256=report_sha,
        queue_pid=queue["pid"], new_candidate_AP=False, no_raw_data_copied=True)))


if __name__ == "__main__":
    main()
