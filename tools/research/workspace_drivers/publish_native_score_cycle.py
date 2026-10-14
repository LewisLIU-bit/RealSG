"""Sync the completed branch result and pending native score candidate."""
import hashlib
import json
from pathlib import Path
import shutil

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
NEXT = WORK / "native_score_continuity_bundle"
BRANCH = WORK / "branch_preserving_bundle"
RECOVERY = WORK / "branch_evaluation_recovery"
REPO = Path("/home/lewisliu/PartAware-SG")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    report_hash = sha(ROOT / "outputs/RESEARCH_REPORT.md")
    qa = read(ROOT / "outputs/native_score_report_qa.json")
    latex = read(WORK / "latex_compilation_latest.json")
    if (not qa["complete"] or qa["source_sha256"] != report_hash
            or latex["kind"] != "success" or latex["report_source_sha256"] != report_hash
            or latex["latex_sha256"] != sha(ROOT / "outputs/RESEARCH_LOG.tex")):
        raise ValueError("Current report QA and successful built-in compilation required")
    outputs = REPO / "tools/research/results/native_score_continuity_cycle"
    drivers = REPO / "tools/research/workspace_drivers"
    pairs = [(ROOT / "AGENTS.md", REPO / "AGENTS.md"),
        (ROOT / "outputs/README_PartAware-SG.md", REPO / "README.md"),
        (ROOT / "outputs/RESEARCH_REPORT.md", REPO / "docs/RESEARCH_REPORT.md"),
        (ROOT / "outputs/RESEARCH_LOG.html", REPO / "RESEARCH_LOG.html"),
        (ROOT / "outputs/RESEARCH_LOG.tex", REPO / "RESEARCH_LOG.tex"),
        (WORK / "algorithm_attempt_ledger.json", outputs / "algorithm_attempt_ledger.json"),
        (WORK / "latex_compilation_latest.json", REPO / "tools/research/results/latex_compilation_latest.json"),
        (ROOT / "outputs/native_score_report_qa.json", outputs / "report_qa.json"),
        (NEXT / "README.md", drivers / "native_score_continuity_bundle/README.md"),
        (NEXT / "contract_validation.json", outputs / "contract_validation.json"),
        (NEXT / "previous_result_and_next_declaration.json", outputs / "previous_result_and_next_declaration.json"),
        (NEXT / "queued_cycle/service_spec.json", outputs / "queue_spec.json"),
        (WORK / "branch_preserving_source_diagnosis/posthoc_geometry_ranking_diagnosis.json", outputs / "branch_source_diagnosis.json")]
    pairs += [(p, drivers / "native_score_continuity_bundle" / p.name) for p in NEXT.glob("*.py")]
    for name in ("record_branch_result.py", "publish_native_score_cycle.py", "native_score_report_qa.cjs"):
        pairs.append((WORK / name, drivers / name))
    for p in (NEXT / "cycle_declarations").glob("*.json"):
        pairs.append((p, outputs / "next_declarations" / p.name))
    for p in (BRANCH / "cycle_declarations/fixed_evaluation").glob("*.json"):
        pairs.append((p, outputs / "fixed_evaluation" / p.name))
    for p in (RECOVERY / "fixed_evaluation").glob("*.json"):
        pairs.append((p, outputs / "recovered_fixed_evaluation" / p.name))
    copied=[]
    for src,dst in pairs:
        limit=60_000_000 if src.name=="RESEARCH_LOG.html" else 2_000_000
        if not src.is_file() or src.stat().st_size>limit:
            raise ValueError("Explicit source, report, and compact JSON only")
        digest=sha(src); dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst); dst.chmod(0o644)
        if sha(dst)!=digest or sha(src)!=digest: raise ValueError("Mirrored bytes differ")
        copied.append(dict(source=str(src),target=str(dst),sha256=digest))
    queue=read(NEXT/"queued_cycle/service_status.json")
    (outputs/"queue_status_snapshot.json").write_text(json.dumps(queue,indent=2)+"\n")
    index_path=REPO/"docs/v19_final_results.json"; index=read(index_path)
    index.update(report_source_sha256=report_hash,html_sha256=sha(ROOT/"outputs/RESEARCH_LOG.html"),
        latex_sha256=sha(ROOT/"outputs/RESEARCH_LOG.tex"))
    index.setdefault("research_cycle",{})["completed_branch_cycle"] = dict(
        seven_maps_and_fixed_evaluations_complete=True,all_three_metrics_above_ESAM=False,
        candidate_promoted=False,formal_default="v19",original_three_scans_equal_v19=True,
        kitchen_point_AP50_delta_pp=.9788751509923976,kitchen_point_mean_delta_pp=.10876390566582628,
        kitchen_historical_boxes_regressed=True,source_frames=399,new_API_calls=0,training=False,
        completed_method_families=16,next_policy="native_identity_score_continuity",next_contracts=88,
        next_pid=queue["pid"],next_state=queue["state"],next_AP_available=False,report_section="27.21")
    index_path.write_text(json.dumps(index,ensure_ascii=False,indent=2)+"\n")
    (outputs/"local_sync_receipt.json").write_text(json.dumps(dict(complete=True,files=copied,
        report_source_sha256=report_hash,no_images_arrays_weights_or_secrets=True,no_push=True,
        prior_branch_negative_result_preserved=True),indent=2)+"\n")
    print(json.dumps(dict(complete=True,files=len(copied),report_sha256=report_hash,
        next_queue_pid=queue["pid"],formal_default="v19")))


if __name__=="__main__":main()
