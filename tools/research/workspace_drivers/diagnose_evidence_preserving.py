"""Read completed evaluation and construction receipts; never rerun evaluators.

GT entries remain in this independent diagnosis. No builder consumes this file.
"""
import collections
import hashlib
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
RUN = WORK / "evidence_preserving_bundle"
OUT = WORK / "evidence_preserving_diagnosis"
DATA = Path("/home/lewisliu/datasets/scannet-sg-processed")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counters(rows):
    return dict(collections.Counter((row.get("action", "") + ":" + row.get("reason", "")) for row in rows))


def main():
    if OUT.exists():
        raise FileExistsError("Keep completed diagnosis immutable")
    state = read(RUN / "cycle_declarations/fixed_evaluation/evaluation_status.json")
    summary, receipts = [], []
    for entry in state["states"]:
        binding = entry["result"]
        if sha(binding["path"]) != binding["sha256"] or entry["exit_code"] != 0:
            raise ValueError("Complete authenticated evaluation required")
        result = read(binding["path"])
        ds, scene = entry["dataset"], entry["scene"]
        target = DATA / "research_cycle/evidence_preserving_identity" / ds / scene
        proof = read(target / "bundle_publication_proof.json")
        completion_path = target / "research_completion.json"
        completion = read(completion_path)
        if not completion["complete"]:
            raise ValueError("Genuine completion required")
        for value in completion["files"].values():
            if sha(value["path"]) != value["sha256"]:
                raise ValueError("Completed final file changed")
        adj = proof["adjudication"]
        props = adj["independent_proposals"] or {}
        current = read(target / "topology_map.json")["object_nodes"]["nodes"]
        baseline = read(DATA / "partaware_v19" / ds / scene / "topology_map.json")["object_nodes"]["nodes"]
        rows = proof["objects"]
        original_rows = adj["original_admission"]["decisions"]
        measures = result["result"]
        metric_summary = measures["result"]["metrics"] if ds == "scannet" else {
            key: measures[key]["metrics"] for key in ("box", "point")}
        changes = []
        for key in baseline.keys() & current.keys():
            old, new = baseline[key], current[key]
            extents = ["length", "width", "height"]
            changes.append(dict(node_id=key,
                extent_ratio=[new["shape"][k]/old["shape"][k] for k in extents],
                position_changed=new["position"] != old["position"],
                shape_changed=new["shape"] != old["shape"]))
        summary.append(dict(dataset=ds, scene=scene, actual_metrics=metric_summary,
            predicted_nodes=len(current), baseline_nodes=len(baseline),
            native_outputs=sum(row["source"] == "native" for row in rows),
            fresh_outputs=sum(row["source"] != "native" for row in rows),
            source_original_admission=counters(original_rows),
            independent_admission=counters(adj["independent_decisions"]),
            independent_rejected_components=dict(collections.Counter(row["reason"] for row in props.get("rejected_components", []))),
            independent_accepted_pair_count=len(props.get("accepted_original_pairs", [])),
            original_geometry_retained=proof["observed_camera_retention"],
            quality_origins=dict(collections.Counter(row["score_origin"] for row in proof["quality"]["rows"])),
            modified_native_geometry=sum(row["shape_changed"] for row in changes),
            per_node_geometry_changes=changes,
            independent_GT_only_in_evaluation=True, construction_uses_GT=False))
        receipts += [binding, dict(path=str(completion_path), sha256=sha(completion_path))]
    OUT.mkdir()
    result = dict(complete=True, rows=summary, receipts=receipts,
        diagnosis_reads_existing_evaluations_only=True, evaluator_runs=0,
        no_GT_export_to_construction=True, no_training=True,
        formal_default="v19", candidate_promoted=False,
        script_sha256=sha(__file__))
    (OUT / "completed_cycle_diagnosis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps([dict(scene=r["scene"], metrics=r["actual_metrics"],
        native=r["native_outputs"], fresh=r["fresh_outputs"],
        independent=r["independent_admission"], rejected=r["independent_rejected_components"],
        changed_shapes=r["modified_native_geometry"], scores=r["quality_origins"]) for r in summary]))


if __name__ == "__main__":
    main()
