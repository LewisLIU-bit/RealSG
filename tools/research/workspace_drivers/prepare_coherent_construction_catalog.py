"""Prepare construction-only input catalog; no GT, models, API or evaluation."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v20_work"
BUNDLE = WORK / "coherent_identity_bundle"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def main():
    old = json.loads((WORK / "four_domain_confirmation_registration.json").read_text())
    plan = json.loads((BUNDLE / "core_capture_declarations/core_capture_plan.json").read_text())
    full = json.loads((ROOT / "scan200_work/esam_results.json").read_text())
    extra = json.loads((ROOT / "scan200_partial_work/esam_results.json").read_text())
    registered = {(item["dataset"], item["scene"]): item for item in old["items"]}
    items, peers = [], []
    for job in plan["jobs"]:
        identity = job["dataset"], job["scene"]
        spec = json.loads(Path(job["spec"]["path"]).read_text())
        if sha(job["spec"]["path"]) != job["spec"]["sha256"]:
            raise ValueError("Frozen core source declaration changed")
        if identity in registered:
            item = copy.deepcopy(registered[identity])
        else:
            info = json.loads((ROOT / "scan200_partial_work" / (job["scene"] + "_input.json")).read_text())
            # Select only ordinary geometry hashes. Aggregation/semantic labels
            # are not read or copied into construction records.
            mesh = next(row for row in info["files"] if row["path"].endswith("_vh_clean_2.ply"))
            segments = next(row for row in info["files"] if row["path"].endswith(".segs.json"))
            evidence_root = Path("/home/lewisliu/datasets/scannet-sg-processed/research_cycle/projection_verification_partial")
            peer_path = evidence_root / job["dataset"] / job["scene"] / "verified_text_positive_peer_masks.npz"
            item = dict(dataset=job["dataset"], scene=job["scene"], domain_kind="unlabeled_mesh",
                        source=spec["source"], manifest=info["manifest"], domain=mesh["path"],
                        segments=segments["path"], peer=str(peer_path),
                        input_hashes=dict(manifest=info["manifest_sha256"], domain=mesh["sha256"],
                                          segments=segments["sha256"], peer=sha(peer_path)))
        if item["source"] != spec["source"] or item["manifest"] != spec["manifest"]["path"]:
            raise ValueError("Frozen core source/capture differs from proposal item")
        for key, digest in item["input_hashes"].items():
            if sha(item[key]) != digest:
                raise ValueError("Frozen observed construction input changed")
        if item["domain_kind"] == "unlabeled_mesh":
            original = next(row for row in full["results"] + extra["results"] if row["scene"] == item["scene"])
            proof_path = Path(item["peer"]).with_name("verified_text_positive_peer_receipt.json")
            proof = json.loads(proof_path.read_text())
            if (proof.get("complete") is not True or proof.get("positive_only") is not True
                    or proof.get("GT_in_construction") is not False
                    or proof["input_peer_sha256"] != original["prediction_sha256"]
                    or proof["output_sha256"] != item["input_hashes"]["peer"]
                    or original["preparation"]["manifest_sha256"] != item["input_hashes"]["manifest"]):
                raise ValueError("Signed positive original-image refinement differs from actual frozen peer")
            peer = copy.deepcopy(original)
            peer["original_prediction_sha256"] = peer["prediction_sha256"]
            peer["prediction_sha256"] = item["input_hashes"]["peer"]
            peer["refinement_receipt"] = record(proof_path)
        else:
            inference_path, prep_path = ROOT / "esam_hypersim_work/inference.json", ROOT / "esam_hypersim_work/prepared.json"
            inference, prep = json.loads(inference_path.read_text()), json.loads(prep_path.read_text())
            if (inference.get("GT_used") is not False or inference.get("strict_load") is not True
                    or prep.get("GT_used") is not False or prep["manifest_sha256"] != item["input_hashes"]["manifest"]
                    or inference["domain_sha256"] != item["input_hashes"]["domain"]):
                raise ValueError("Frozen peer/domain provenance is incomplete")
            peer = copy.deepcopy(inference)
            peer["original_prediction_sha256"] = peer["prediction_sha256"]
            peer["prediction_sha256"] = item["input_hashes"]["peer"]
            peer["preparation"] = prep
            peer["frozen_inference_receipt"] = record(inference_path)
            peer["frozen_preparation_receipt"] = record(prep_path)
        items.append(item)
        peers.append(dict(dataset=item["dataset"], scene=item["scene"], peer_provenance=peer))
    catalog = dict(complete=True, schema="eviscene.coherent_construction_items.v1", items=items,
                   peer_provenance=peers, core_capture_plan=record(BUNDLE / "core_capture_declarations/core_capture_plan.json"),
                   GT_used=False, new_API_calls=0, training=False, AP_computed=False,
                   formal_default="v19", prepared_by=record(__file__))
    target = BUNDLE / "coherent_construction_items.json"
    with target.open("x") as output:
        json.dump(catalog, output, indent=2)
        output.write("\n")
    print(json.dumps(dict(complete=True, items=len(items), catalog=str(target), catalog_sha256=sha(target))))


if __name__ == "__main__":
    main()
