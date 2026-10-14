"""Audit GT-free native split gates on authenticated completed source evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

WORK = Path(__file__).resolve().parent
SOURCE = WORK / "measured_entity_envelope_bundle"
sys.path[:0] = [str(SOURCE), str(WORK / "final_residual_identity_candidate")]
from independent_adjudication import build_independent_proposals, _pair, _independent, _unique_pixels
from final_package_export import verify_file


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--dataset", default="scannet")
    args = parser.parse_args()
    target = Path("/home/lewisliu/datasets/scannet-sg-processed/research_cycle/native_score_continuity_identity") / args.dataset / args.scene
    output = WORK / "measured_envelope_evidence_audit_v2" / (args.dataset + "__" + args.scene + ".json")
    if output.exists():
        raise FileExistsError("Do not repeat an already completed source audit")
    completion = read(target / "research_completion.json")
    if not completion["complete"] or completion["GT_in_construction"]:
        raise ValueError("Actual GT-free complete source required")
    for value in completion["files"].values(): verify_file(value)
    proof = read(target / "bundle_publication_proof.json")
    packet = proof["independent_source"]
    labels = np.load(verify_file(packet["visible_labels"]), mmap_mode="r", allow_pickle=False)
    pixels = np.load(verify_file(packet["pixel_ids"]), mmap_mode="r", allow_pickle=False)
    centers = np.load(verify_file(packet["statistics"]), allow_pickle=False)["camera_centers"]
    proposals, audit = build_independent_proposals(labels, pixels, centers, source_binding=packet["point_evidence_binding"])
    cores, surfaces, expected = proposals["positive_cores"], proposals["proposal_masks"], proposals["expected"]
    with np.load(verify_file(packet["final_package"]), allow_pickle=False) as arrays:
        native = arrays["native_masks"]
    sam_packet = read(target / "bundle_sam_evidence/sam_point_evidence.json")
    sam = np.load(verify_file(sam_packet["labels"]), mmap_mode="r", allow_pickle=False)
    sam_pixels = np.load(verify_file(sam_packet["pixel_ids"]), mmap_mode="r", allow_pickle=False)
    ne = np.load(verify_file(sam_packet["arrays"]), allow_pickle=False)["native_expected"]
    pair = _independent(centers, .15)
    intersection = (csr_matrix(native, dtype=np.int64) @ csr_matrix(cores, dtype=np.int64).T).toarray()
    surface_overlap = (csr_matrix(native, dtype=np.int64) @ csr_matrix(surfaces, dtype=np.int64).T).toarray()
    counts, surface_counts = cores.sum(1), surfaces.sum(1)
    rows = []
    for i, mask in enumerate(native):
        overlaps = [j for j in range(len(cores)) if intersection[i, j] >= 32]
        qualified = [j for j in overlaps if intersection[i,j] >= 32 and surface_overlap[i,j] >= 100
                     and surface_overlap[i,j] >= .8 * surface_counts[j]]
        positive = mask & (labels > 0).any(0)
        union = surfaces[qualified].any(0) & mask if qualified else np.zeros(len(mask), bool)
        conflict_views = np.ones(len(labels), bool)
        for j in qualified:
            fragment = cores[j] & mask
            for f in range(len(labels)):
                known = fragment & (sam[f] >= 0)
                count = _unique_pixels(known & (sam[f] == ne[i,f]), sam_pixels[f]) if ne[i,f] > 0 else 0
                conflict_views[f] &= expected[j,f] > 0 and count >= 16 and count >= .8 * _unique_pixels(known, sam_pixels[f])
        rows.append(dict(native_index=i, native_points=int(mask.sum()), positive_domain_points=int(positive.sum()),
            overlap_proposals=[dict(proposal=j, core_points=int(counts[j]), overlap_points=int(intersection[i,j]),
                measured_surface_points=int(surface_counts[j]), measured_parent_points=int(surface_overlap[i,j]),
                parent_fraction=float(intersection[i,j]/counts[j]), distinct_views=int((expected[j]>0).sum())) for j in overlaps],
            qualified=qualified, repeated_all_children_separated=bool(len(qualified)>1 and np.all(
                proposals["separated_entities"][np.ix_(qualified,qualified)] | np.eye(len(qualified),dtype=bool))),
            positive_domain_coverage=float(union.sum()/max(1,positive.sum())),
            same_original_parent_conflict_pair=bool(len(qualified)>1 and _pair(conflict_views,pair))))
    output.parent.mkdir(exist_ok=True)
    receipt = dict(complete=True, dataset=args.dataset, scene=args.scene, native_count=len(native),
        independent_core_count=len(cores), potential_split_rows=rows,
        envelope_policy=audit["envelope_policy"], repeated_core_points=audit["core_measured_points"],
        added_original_surface_points=audit["additional_original_surface_points"],
        original_final_decisions=proof["adjudication"]["independent_decisions"],
        source_binding=packet["point_evidence_binding"]["signature"], original_positive_model_evidence_only=True,
        GT_used=False, model_forward=False, AP_computed=False, training=False,
        source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(scene=args.scene,native_count=len(native),stable_identities=len(cores),
        repeated_core_points=audit["core_measured_points"],added_original_surface_points=audit["additional_original_surface_points"],
        multi_identity_parent_rows=sum(len(r["qualified"])>1 for r in rows),
        fully_qualified_split_rows=sum(len(r["qualified"])>1 and r["repeated_all_children_separated"]
            and r["positive_domain_coverage"]>=.8 and r["same_original_parent_conflict_pair"] for r in rows),
        GT_used=False,model_forward=False,AP_computed=False)))


if __name__ == "__main__": main()
