"""Sync completed score-continuity results and the active measured-envelope declaration."""
import hashlib
import json
from pathlib import Path
import shutil

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
NEXT = WORK / "measured_entity_envelope_bundle"
OLD = WORK / "native_score_continuity_bundle"
BRANCH = WORK / "branch_preserving_bundle"
RECOVERY = WORK / "branch_evaluation_recovery"
REPO = Path("/home/lewisliu/PartAware-SG")


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())


def main():
    source=sha(ROOT/"outputs/RESEARCH_REPORT.md"); qa=read(ROOT/"outputs/measured_envelope_report_qa.json")
    latex=read(WORK/"latex_compilation_latest.json")
    if (not qa["complete"] or qa["source_sha256"]!=source or latex["kind"]!="success"
            or latex["report_source_sha256"]!=source or latex["latex_sha256"]!=sha(ROOT/"outputs/RESEARCH_LOG.tex")):
        raise ValueError("Current report QA and successful built-in compilation required")
    results=REPO/"tools/research/results/measured_entity_envelope_cycle"
    drivers=REPO/"tools/research/workspace_drivers"
    pairs=[(ROOT/"AGENTS.md",REPO/"AGENTS.md"),(ROOT/"outputs/README_PartAware-SG.md",REPO/"README.md"),
        (ROOT/"outputs/RESEARCH_REPORT.md",REPO/"docs/RESEARCH_REPORT.md"),(ROOT/"outputs/RESEARCH_LOG.html",REPO/"RESEARCH_LOG.html"),
        (ROOT/"outputs/RESEARCH_LOG.tex",REPO/"RESEARCH_LOG.tex"),(WORK/"algorithm_attempt_ledger.json",results/"algorithm_attempt_ledger.json"),
        (WORK/"latex_compilation_latest.json",REPO/"tools/research/results/latex_compilation_latest.json"),
        (ROOT/"outputs/measured_envelope_report_qa.json",results/"report_qa.json"),
        (NEXT/"README.md",drivers/"measured_entity_envelope_bundle/README.md"),
        (NEXT/"contract_validation.json",results/"contract_validation.json"),
        (NEXT/"previous_result_and_next_declaration.json",results/"previous_result_and_next_declaration.json"),
        (NEXT/"queued_cycle/service_spec.json",results/"queue_spec.json")]
    pairs += [(p,drivers/"measured_entity_envelope_bundle"/p.name) for p in NEXT.glob("*.py")]
    for name in ("record_native_score_cycle.py","publish_measured_envelope_cycle.py",
                 "audit_native_partition_evidence.py","audit_native_partition_evidence_v2.py",
                 "audit_measured_envelope_evidence.py","audit_measured_envelope_evidence_v2.py",
                 "measured_envelope_report_qa.cjs"):
        pairs.append((WORK/name,drivers/name))
    for p in (NEXT/"cycle_declarations").glob("*.json"):
        pairs.append((p,results/"next_declarations"/p.name))
    for p in (BRANCH/"cycle_declarations/fixed_evaluation").glob("*.json"):
        pairs.append((p,results/"previous_fixed_evaluation"/p.name))
    for p in (OLD/"cycle_declarations/fixed_evaluation").glob("*.json"):
        pairs.append((p,results/"earlier_fixed_evaluation"/p.name))
    for p in (RECOVERY/"fixed_evaluation").glob("*.json"):
        pairs.append((p,results/"recovered_branch_evaluation"/p.name))
    for audit_dir in (WORK/"measured_envelope_evidence_audit_v2",WORK/"native_partition_evidence_audit_v2"):
        for p in audit_dir.glob("*.json"):
            pairs.append((p,results/"source_audits"/p.name))
    copied=[]
    for src,dst in pairs:
        limit=60_000_000 if src.name=="RESEARCH_LOG.html" else 2_000_000
        if not src.is_file() or src.stat().st_size>limit: raise ValueError("Explicit code/report/compact receipt only")
        digest=sha(src);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);dst.chmod(0o644)
        if sha(dst)!=digest or sha(src)!=digest: raise ValueError("Mirrored byte mismatch")
        copied.append(dict(source=str(src),target=str(dst),sha256=digest))
    queue=read(NEXT/"queued_cycle/service_status.json");(results/"queue_status_snapshot.json").write_text(json.dumps(queue,indent=2)+"\n")
    index_path=REPO/"docs/v19_final_results.json";index=read(index_path)
    index.update(report_source_sha256=source,html_sha256=sha(ROOT/"outputs/RESEARCH_LOG.html"),latex_sha256=sha(ROOT/"outputs/RESEARCH_LOG.tex"))
    index.setdefault("research_cycle",{})["native_score_continuity_cycle"] = dict(
        seven_domain_maps_and_fixed_evaluation=True,all_six_scan_AP_triplets_equal_v19=True,
        kitchen_point_AP50_delta_pp=.9788751509923976,kitchen_box_AP_below_v19=True,
        candidate_promoted=False,formal_default="v19",method_families=16,new_API_calls=0,training=False,
        next_policy="core_proved_measured_entity_envelopes",next_contracts=92,next_pid=queue["pid"],
        next_state=queue["state"],next_AP_available=False,report_section="27.22")
    index_path.write_text(json.dumps(index,ensure_ascii=False,indent=2)+"\n")
    (results/"local_sync_receipt.json").write_text(json.dumps(dict(complete=True,files=copied,source_report_sha256=source,
        no_raw_images_arrays_weights_secrets=True,no_push=True,diagnostic_first_version_error_disclosed=True),indent=2)+"\n")
    print(json.dumps(dict(complete=True,files=len(copied),report_sha256=source,next_pid=queue["pid"],state=queue["state"])))


if __name__=="__main__": main()
