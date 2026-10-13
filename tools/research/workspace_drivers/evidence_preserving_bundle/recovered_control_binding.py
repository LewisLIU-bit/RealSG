"""Verify the actual archived failure -> metadata seal -> publication chain.

Completed controls keep their original context hashes. No model is rerun and
no declaration is rewritten to make a recovered source match a new job.
"""
import importlib.util
import json
from pathlib import Path

from continue_coherent_cycle import read, record, verified


def validate_recovered_control(job, snapshot_path, snapshot):
    sources = read(verified(job["recovery_sources"]))
    row = job["recovery"]
    if row not in sources["controls"] or row["original_spec"] != job["core_job"]["spec"]:
        raise ValueError("Recovery index is not bound to the original declared control")
    if record(snapshot_path) != row["stage_receipt"]:
        raise ValueError("Recovered stage bytes changed")
    verified(sources["original_plan"])
    verified(sources["failure_archive"])
    completion = read(verified(row["completion"]))
    publication = read(verified(row["recovery_audit"]))
    audit_record = snapshot.get("metadata_recovery", {}).get("audit")
    audit = read(verified(audit_record))
    if (completion.get("complete") is not True
            or completion.get("context_spec_sha256") != row["original_spec"]["sha256"]
            or completion.get("original_plan_sha256") != sources["original_plan"]["sha256"]
            or completion.get("stage_receipt") != row["stage_receipt"]
            or completion.get("recovery_audit") != audit_record
            or completion.get("model_stages_replayed_in_recovery") is not False
            or completion.get("independent_GT_post_publication_review_executed") is not False
            or completion.get("GT_used") is not False or completion.get("AP_computed") is not False
            or publication.get("complete") is not True
            or audit.get("old_spec") != row["original_spec"]
            or audit.get("old_plan") != sources["original_plan"]
            or audit.get("failure_archive") != sources["failure_archive"]
            or audit.get("snapshot_bytes_rewritten") is not False
            or audit.get("fusion_or_model_stages_repeated") is not False
            or audit.get("original_runtime_sources") != job["core"]["runtime_sources"]
            or snapshot["files"] != audit["four_snapshot_files"]
            or snapshot["capture_component"] != audit["metadata_patch"]["old_source"]
            or snapshot["executed_sources"] != audit["reconstructed_registry_sources"]):
        raise ValueError("Actual metadata recovery chain differs from its preserved execution")
    old = job["core"]["runtime_sources"]["bundle_replay"]
    if snapshot["capture_component"]["sha256"] != old["sha256"]:
        raise ValueError("Archived capture code differs from the actually declared old bytes")
    driver_path = verified(sources["recovery_driver"])
    spec = importlib.util.spec_from_file_location("coherent_verified_recovery_driver", driver_path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.recheck_audit(audit, include_live=False)
    _, archived = driver.archive_inputs(sources["failure_archive"])
    preserved = driver.archived_copy(archived, old["path"])
    if preserved != snapshot["capture_component"]:
        raise ValueError("Capture source path is not the signed exact failure-archive copy")
    patch = driver.validate_capture_only_patch(
        verified(preserved), verified(sources["metadata_fixed_bundle"]))
    if patch != audit["metadata_patch"]:
        raise ValueError("Metadata-only builtin guard repair no longer matches its actual audit")
    for key in ("final_graph", "final_tracks", "final_cloud"):
        verified(completion[key])
    return True
