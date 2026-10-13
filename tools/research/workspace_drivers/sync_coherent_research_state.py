"""Explicit local report/receipt synchronization; no models, API or evaluation."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
WORK = ROOT / "v20_work"
OLD = WORK / "native_anchor_candidate"
REPO = Path("/home/lewisliu/PartAware-SG")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    evaluation = json.loads((OLD / "scene0011_00_independent_evaluation.json").read_text())
    score_audit = json.loads((OLD / "scene0011_00_evaluator_score_audit.json").read_text())
    latex = json.loads((WORK / "latex_compilation_latest.json").read_text())
    qa = json.loads((OUT / "continuous_report_qa.json").read_text())
    report_sha = sha(OUT / "RESEARCH_REPORT.md")
    assert evaluation["complete"] and evaluation["single_scan_only"]
    assert not evaluation["full_three_scan_suite_complete"]
    assert evaluation["full_geometry_replay"] and evaluation["official_evaluator_unchanged"]
    assert score_audit["complete"]
    assert latex["complete"] and latex["kind"] == "success"
    assert latex["source_report_sha256"] == qa["source_sha256"] == report_sha
    assert latex["tex_sha256"] == sha(OUT / "RESEARCH_LOG.tex")
    pairs = [
        (OUT / "RESEARCH_REPORT.md", REPO / "docs/RESEARCH_REPORT.md"),
        (OUT / "RESEARCH_LOG.html", REPO / "RESEARCH_LOG.html"),
        (OUT / "RESEARCH_LOG.tex", REPO / "RESEARCH_LOG.tex"),
        (OUT / "README_PartAware-SG.md", REPO / "README.md"),
        (ROOT / "AGENTS.md", REPO / "AGENTS.md"),
        (WORK / "latex_compilation_latest.json", REPO / "tools/research/results/latex_compilation_latest.json"),
        (OUT / "continuous_report_qa.json", REPO / "tools/research/results/continuous_report_qa.json"),
    ]
    receipts = [
        "scene0011_00_independent_evaluation.json", "scene0011_00_evaluator_score_audit.json",
        "legacy_score_origin_diagnosis.json", "prepare_remaining_scans_receipt.json",
        "diagnostics/scene0011_residual_lineage.json", "diagnostics/six_scene_geometry_ranking_audit.json",
    ]
    pairs += [(OLD / name, REPO / "tools/research/results/native_anchor_candidate" / name)
              for name in receipts]
    sources = [
        "evaluator_input_audit.py", "test_evaluator_input_audit.py", "evaluate_native_anchor.py",
        "inspect_legacy_score_origins.py", "diagnostics/audit_residual_lineage.py",
    ]
    pairs += [(OLD / name, REPO / "tools/research/workspace_drivers/native_anchor_candidate" / name)
              for name in sources]
    pairs += [(Path(__file__), REPO / "tools/research/workspace_drivers/sync_coherent_research_state.py")]
    bundle = WORK / "coherent_identity_bundle"
    bundle_sources = ["bundle_replay.py", "final_package_export.py", "independent_adjudication.py",
        "final_quality.py", "part_ownership.py", "cached_bundle_launcher.py", "run_coherent_suite.py",
        "capture_core_stage.py", "prepare_core_capture_plan.py", "run_core_capture_plan.py",
        "prepare_stage_anchor_evidence.py", "publish_construction_record.py", "continue_coherent_cycle.py",
        "evaluate_coherent_suite.py", "verify_rendered_registration.py", "run_core_capture_service.sh",
        "run_render_registration_010.sh", "README.md", "orchestration_notes.md",
        "test_bundle_replay.py", "test_independent_adjudication.py", "test_final_quality.py",
        "test_part_ownership.py", "test_prepare_stage_anchor_evidence.py"]
    for name in bundle_sources:
        pairs.append((bundle / name, REPO / "tools/research/workspace_drivers/coherent_identity_bundle" / name))
    for name in ["recover_core_capture.py", "test_recover_core_capture.py"]:
        path = bundle / name
        if path.is_file():
            pairs.append((path, REPO / "tools/research/workspace_drivers/coherent_identity_bundle" / name))
    for name in ["bundle_callback_validation_receipt.json", "rendered_registration_010_v2.json",
                 "coherent_construction_items.json", "recovered_core_capture_sources.json"]:
        if not (bundle / name).is_file():
            continue
        pairs.append((bundle / name, REPO / "tools/research/results/coherent_identity_bundle" / name))
    for name in ["final_residual_identity.py", "cached_original_adapter.py", "test_final_residual_identity.py",
                 "test_cached_original_adapter.py", "validate_offline.py", "README.md"]:
        path = WORK / "final_residual_identity_candidate" / name
        if path.is_file():
            pairs.append((path, REPO / "tools/research/workspace_drivers/final_residual_identity_candidate" / name))
    frontend = WORK / "independent_entity_frontend"
    for name in ["cache_frozen_cropformer.py", "entity_cache.py", "source_entity_evidence.py",
                 "chunked_postprocessing.py", "fullshape_bool_postprocessing.py", "diagnose_score_guard.py",
                 "unaffected_dispatch.py", "bulk_cache_service.py", "cache_fullshape_v2.py", "entity_cache_v2.py",
                 "fullshape_v2_pilot.py", "test_independent_entity_frontend.py",
                 "test_fullshape_bool_postprocessing.py", "README.md"]:
        path = frontend / name
        if path.is_file():
            pairs.append((path, REPO / "tools/research/workspace_drivers/independent_entity_frontend" / name))
    for name in ["adapter_validation.json", "readonly_failure_diagnosis.json", "chunked_postprocessing_equivalence.json",
                 "fullshape_bool_cpu_equivalence.json", "fullshape_bool_cuda_equivalence.json",
                 "official_one_frame_pilot/failure_analysis.json", "chunked_one_frame_pilot/pilot_runtime_receipt.json",
                 "bulk_cache_service_run/bulk_service_spec.json", "unaffected_dispatch_run/unaffected_dispatch_spec.json",
                 "score_guard_diagnosis_prepared/actual_score_diagnosis.json"]:
        path = frontend / name
        if path.is_file():
            pairs.append((path, REPO / "tools/research/results/independent_entity_frontend" / name))
    pairs += [(ROOT / "scan200_partial_work/report_qa.cjs", REPO / "tools/research/workspace_drivers/scan200_partial_work/report_qa.cjs"),
              (WORK / "prepare_coherent_construction_catalog.py", REPO / "tools/research/workspace_drivers/prepare_coherent_construction_catalog.py")]
    source_files = {str(src): sha(src) for src, _ in pairs}
    copied = []
    for source, target in pairs:
        limit = 100_000_000 if source == OUT / "RESEARCH_LOG.html" else 20_000_000
        assert source.is_file() and source.stat().st_size < limit
        assert source_files[str(source)] == sha(source), "Source changed during sync"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        target.chmod(0o644)
        assert sha(target) == source_files[str(source)]
        copied.append(dict(source=str(source), target=str(target), sha256=sha(target)))
    ledger_path = REPO / "docs/v19_final_results.json"
    ledger = json.loads(ledger_path.read_text())
    ledger.update(report_source_sha256=report_sha, html_sha256=sha(OUT / "RESEARCH_LOG.html"),
                  latex_sha256=sha(OUT / "RESEARCH_LOG.tex"))
    cycle = ledger.setdefault("research_cycle", {})
    cycle.update(formal_default="v19", candidate_promoted=False, training=False,
                 native_anchor_candidate=dict(single_scan_only=True, complete=True,
                     full_three_scan_suite_complete=False, rejected=True,
                     metrics=evaluation["result"]["metrics"],
                     receipt="tools/research/results/native_anchor_candidate/scene0011_00_independent_evaluation.json"),
                 next_experiment_workflow="integrate_coherent_bundle_before_full_scene_AP",
                 local_evaluation_and_sync_approved=True,
                 latex_compilation="success", AGENTS_sha256=sha(ROOT / "AGENTS.md"))
    cycle["coherent_bundle"] = dict(implemented=True, synthetic_WSL_contract_tests=52,
        independent_source_review_complete=True, actual_candidate_AP_available=False, promoted=False,
        actual_core_stage_metadata_recovery_pending=True, new_API_calls=0, training=False,
        completed_independent_entity_caches={"scene0011_00":60, "scene0019_00":15, "scene0025_00":49},
        partial_independent_consumer_pending=True,
        construction_catalog_sha256=sha(bundle / "coherent_construction_items.json"))
    recovered = bundle / "recovered_core_capture_sources.json"
    if recovered.is_file():
        cycle["coherent_bundle"].update(actual_core_stage_metadata_recovery_pending=False,
            current_WSL_contract_tests=57, recovered_core_sources_sha256=sha(recovered),
            completed_core_stage_recovery_scenes=["scene0011_00", "scene0015_00", "scene0019_00"])
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")
    local_pub_path = OLD / "local_publication_receipt.json"
    local_pub = json.loads(local_pub_path.read_text())
    local_pub["publication_scope"] = "Existing Windows files and hash-matched canonical WSL mirror"
    local_pub["WSL_sync_complete"] = True
    local_pub["WSL_sync_files"] = copied
    local_pub_path.write_text(json.dumps(local_pub, indent=2, ensure_ascii=False) + "\n")
    local_pub_target = REPO / "tools/research/results/native_anchor_candidate/local_publication_receipt.json"
    shutil.copyfile(local_pub_path, local_pub_target)
    assert sha(local_pub_path) == sha(local_pub_target)
    receipt = dict(complete=True, operation="approved_local_report_and_compact_receipt_sync",
                   source_report_sha256=report_sha, formal_default="v19", candidate_promoted=False,
                   scene0011_independent_evaluation="complete_rejected", single_scan_only=True,
                   full_suite_complete=False, API_calls=0, training=False, files=copied,
                   unrelated_git_changes_touched=False)
    local = WORK / "approved_local_sync_receipt.json"
    local.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    target = REPO / "tools/research/results/approved_local_sync_receipt.json"
    shutil.copyfile(local, target)
    assert sha(local) == sha(target)
    print(json.dumps(dict(complete=True, copied_files=len(copied), source_report_sha256=report_sha,
                         receipt_sha256=sha(local))))


if __name__ == "__main__":
    main()
