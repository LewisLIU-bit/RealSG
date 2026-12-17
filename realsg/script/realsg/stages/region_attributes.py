#!/usr/bin/env python3
"""Publish per-region GPT semantics and DINOv3/SBERT vectors over frozen MV3DIS owners."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "realsg/script"
sys.path.insert(0, str(SCRIPT))
from realsg.entity_incidence import load_measurement_support
from realsg.frontend_contract import json_sha
from realsg.graph_contract import ContractError, source_uid
from realsg.graph_state import write_state
from realsg.stage_evidence import asset, begin, complete, nested_assets, save
from realsg.region_attribute_reduction import reduce_region_attributes
from realsg.text_features import TEXT_DIR, _text_manifest


def _native_target_row(row, region_id, region_uid, uid):
    rgb = row.get("rgb")
    if isinstance(rgb, dict):
        rgb_path, rgb_sha = rgb["path"], rgb["sha256"]
    else:
        rgb_path = str(rgb) if rgb else row["images"][0]["path"]
        rgb_sha = row.get("rgb_sha256") or asset(rgb_path)["sha256"]
    return {
        "observation_id": row["observation_id"],
        "proposal_id": region_id,
        "source_uid": uid,
        "frame_id": str(row["frame_id"]),
        "rgb": rgb_path,
        "rgb_sha256": rgb_sha,
        "kind": "gpt_region_target",
        "query_state": row["query_state"],
        "name_eligible": row.get("name_eligible") is True,
        "request_sha": row.get("request_sha"),
        "response": row.get("response"),
        "raw_target_response": row.get("raw_target_response"),
        "description": (row.get("raw_target_response") or {}).get("description", ""),
        "reason": (row.get("raw_target_response") or {}).get("reason", ""),
        **({"display_label":row["display_label"]} if "display_label" in row else {}),
        "region_id": region_id,
        "region_uid": region_uid,
        "group_id": str(row["group_id"]),
        "source_rows": row.get("source_rows", []),
        "mask": row.get("mask"),
        "images": row.get("images", []),
        "target_support": row.get("target_support"),
        "bbox_xyxy": row.get("bbox_xyxy"),
        "call": row.get("call"),
        "attempt_refs": row.get("attempt_refs", []),
        "semantic_estimator":row.get("coarse_semantic_estimator"),
        "jointly_interpreted_views":bool(row.get("coarse_semantic_estimator")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-manifest", "owner", "proposal-manifest", "policy",
                "prepared", "responses", "visual-features",
                "visual-observations", "visual-manifest", "output"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()

    source_path = Path(args.source_manifest).resolve(strict=True)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    owner_path = Path(args.owner).resolve(strict=True)
    owner = np.load(owner_path, allow_pickle=False)
    policy_path = Path(args.policy).resolve(strict=True)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    proposal_path = Path(args.proposal_manifest).resolve(strict=True)
    prepared = Path(args.prepared).resolve(strict=True)
    plan_path = prepared / "query_plan.json"
    support_path = prepared / "support/support_manifest.json"
    responses_path = Path(args.responses).resolve(strict=True)
    visual_dir = Path(args.visual_features).resolve(strict=True)
    visual_features_path = visual_dir / "features.json"
    visual_observations_path = Path(args.visual_observations).resolve(strict=True)
    visual_manifest_path = Path(args.visual_manifest).resolve(strict=True)

    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    proposal_run_id = proposal["metadata"]["run_id"]
    native_run_id = proposal_run_id + "/early_entity_uid_v1"
    region_ids = sorted(str(int(x)) for x in np.unique(owner) if int(x) > 0)
    if owner.ndim != 1 or owner.dtype.kind not in "iu" or np.any(owner < 0) or not region_ids:
        raise ContractError("MV3DIS owner must contain nonempty positive object IDs")
    support = load_measurement_support(support_path)
    if (support["owner_partition_sha256"] != json_sha(owner.astype(np.int64).tolist())
            or support["source_manifest_sha256"] != asset(source_path)["sha256"]):
        raise ContractError("Prepared visible-mask support belongs to another source/owner")

    query_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    replies = json.loads(responses_path.read_text(encoding="utf-8"))
    visual_manifest = json.loads(visual_manifest_path.read_text(encoding="utf-8"))
    visual_features = json.loads(visual_features_path.read_text(encoding="utf-8"))
    visual_observations = json.loads(visual_observations_path.read_text(encoding="utf-8"))
    if replies.get("plan") != asset(plan_path):
        raise ContractError("GPT responses differ from the frozen target plan")
    multiview=replies.get("schema")=="realsg_multiview_region_v1"
    planned = {row["target_uid"]: row for row in ( [v for q in query_plan["requests"] for v in q["views"]] if multiview else query_plan.get("requests", []))}
    target_rows = replies.get("observations", [])
    if (len(target_rows) != len(planned)
            or {row.get("target_uid") for row in target_rows} != set(planned)):
        raise ContractError("GPT responses do not cover the complete frozen region plan")
    for row in target_rows:
        frozen = planned[row["target_uid"]]
        for key in ("region_id", "region_uid", "frame_id", "group_id", "source_rows",
                    "images", "rgb", "mask", "target_support"):
            if row.get(key) != frozen.get(key):
                raise ContractError("GPT response changed frozen target field: " + key)
    if any(row.get("query_state") != "completed" for row in target_rows):
        raise ContractError("Every object needs a completed GPT response for a text description")
    if set(visual_features) != set(region_ids) or set(visual_observations) != set(region_ids):
        raise ContractError("DINOv3 feature/observation keys differ from all MV3DIS objects")
    if (visual_manifest.get("all_objects_have_visual_vectors") is not True
            or visual_manifest.get("owner_sha256") != asset(owner_path)["sha256"]
            or visual_manifest.get("source_manifest_sha256") != asset(source_path)["sha256"]):
        raise ContractError("DINOv3 feature manifest is incomplete or bound to another source")
    for region_id in region_ids:
        feature = visual_features[region_id]
        if (feature.get("valid") is not True or len(feature.get("values", [])) != 384
                or not visual_observations[region_id]):
            raise ContractError("Object lacks an actual DINOv3 mask-pooled vector: " + region_id)

    # Save all stage inputs and code identities before writing any semantic output.
    text_spec, text_assets = _text_manifest()
    text_spec = {
        **text_spec, "normalization": "encode_normalize_false",
        "pooling": "exact supported category name or GPT description for unknown category",
        "preprocessing": "exact English category or concise visual description; no prompt prefix",
        "dimension": 384, "modality": "text",
    }
    text_space_id = "sbert_name_or_description384_v1:" + json_sha(text_spec)
    text_spec["feature_space_id"] = text_space_id
    code_paths = [
        SCRIPT / "realsg/entity_incidence.py",
        SCRIPT / "realsg/region_attribute_reduction.py",
        SCRIPT / "realsg/frontend_export.py",
        SCRIPT / "realsg/graph_state.py",
        SCRIPT / "realsg/early_entity_semantics.py",
        SCRIPT / "realsg/multiview_targets.py",
    ]
    inputs = {
        "source": asset(source_path), "owner": asset(owner_path),
        "proposal": asset(proposal_path), "policy": asset(policy_path),
        "prepared": asset(prepared / "completion.json"),
        "query_plan": asset(plan_path), "responses": asset(responses_path),
        "support": asset(support_path), "visual_manifest": asset(visual_manifest_path),
        "visual_features": asset(visual_features_path),
        "visual_observations": asset(visual_observations_path),
        "text_assets": text_assets,
        "code": [asset(path) for path in code_paths],
        "worker": asset(__file__),
    }
    out, _, done = begin(args.output, inputs)
    if done:
        return

    sizes = {region_id: int(np.count_nonzero(owner == int(region_id)))
             for region_id in region_ids}
    members = {region_id: np.flatnonzero(owner == int(region_id)).tolist()
               for region_id in region_ids}
    frame_groups = support["view_groups"]["frame_to_group"]
    region_uid_by_id = {
        region_id: support["regions"][region_id]["region_uid"] for region_id in region_ids
    }
    source_uid_by_id = {
        region_id: source_uid(source["dataset"], source["scan_id"],
                              native_run_id + "/frontend_objects", region_id)
        for region_id in region_ids
    }

    native_target_rows = []
    target_observations_by_region = {region_id: [] for region_id in region_ids}
    descriptions_by_region = {region_id: [] for region_id in region_ids}
    for row in target_rows:
        region_id = str(row["region_id"])
        if region_id not in sizes:
            raise ContractError("GPT response references unknown owner region")
        native_row = _native_target_row(
            row, region_id, region_uid_by_id[region_id], source_uid_by_id[region_id])
        native_target_rows.append(native_row)
        target_observations_by_region[region_id].append(native_row)
        raw = row.get("raw_target_response")
        if not isinstance(raw, dict):
            raise ContractError("GPT did not preserve its strict visual description response")
        description = " ".join(str(raw.get("description", "")).split())
        if not description:
            raise ContractError("GPT returned no description for object " + region_id)
        descriptions_by_region[region_id].append({
            "description": description, "frame_order": int(row.get("round", 0)),
            "group_id": str(row["group_id"]), "observation_id": row["observation_id"],
        })

    if multiview:
        attrs={'schema':'realsg_multiview_attributes_v1','regions':{rid:{} for rid in region_ids}}
    else:
        attrs = reduce_region_attributes(native_target_rows, sizes, frame_groups, region_source_rows=members)
    if multiview:
        coarse=replies['coarse_regions']
        if set(coarse)!=set(region_ids):raise ContractError('Combined coarse semantics incomplete')
        for rid,attr in attrs['regions'].items():
            c=coarse[rid]
            if any(row.get('coarse_semantic')!=c for row in target_rows if str(row['region_id'])==rid):raise ContractError('Expanded view coarse semantics changed')
            attr.update(name=c['name'],name_status='supported_region_prediction' if c['name'] else 'unknown',
                evidence_refs=[o['observation_id'] for o in target_observations_by_region[rid]],
                semantic_estimator='one_multiview_response',independent_model_votes=1)
    save(out / "attributes.json", attrs)

    name_by_region, text_input_by_region, text_refs_by_region = {}, {}, {}
    for region_id in region_ids:
        attr = attrs["regions"][region_id]
        name = (attr["name"] if attr["name_status"] == "supported_region_prediction" else None)
        name_by_region[region_id] = name
        candidates = descriptions_by_region[region_id]
        # One description source: the earliest planned view in case of view-specific wording.
        representative = min(candidates, key=lambda row: (row["frame_order"], row["group_id"],
                                                          row["observation_id"]))
        text_input_by_region[region_id] = name or representative["description"]
        refs = attr["evidence_refs"]
        if not refs:
            refs = [row["observation_id"] for row in target_observations_by_region[region_id]]
        text_refs_by_region[region_id] = refs

    texts = sorted(set(text_input_by_region.values()))
    import torch
    from realsg.execution_tuning import automatic
    if not automatic():
        torch.set_num_threads(2)
    model = SentenceTransformer(str(TEXT_DIR), device="cpu")
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=False,
                           show_progress_bar=False).astype(np.float32)
    if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
        raise ContractError("MiniLM generated invalid name/description vectors")
    text_vectors = {text: vector.tolist() for text, vector in zip(texts, vectors)}
    text_values = {
        region_id: {
            "text": text_input_by_region[region_id],
            "source": "category_name" if name_by_region[region_id] else "gpt_description",
            "values": text_vectors[text_input_by_region[region_id]],
        }
        for region_id in region_ids
    }
    save(out / "text_features.json", {
        "schema": "realsg_object_text_features_v1",
        "feature_space": text_spec,
        "model_runtime": {"sentence_transformers_version": importlib.metadata.version("sentence_transformers"),
                          "torch_version": torch.__version__},
        "inputs": [asset(responses_path), *text_assets],
        "regions": text_values,
    })

    semantics, features, observations = {}, {}, {}
    from realsg.progress import report
    for region_index,region_id in enumerate(region_ids):
        report(region_index,len(region_ids),'regions','attributes')
        refs = text_refs_by_region[region_id]
        descriptor = descriptions_by_region[region_id][0]["description"]
        semantics[region_id] = {
            "name": name_by_region[region_id] or "unknown",
            "name_status": "predicted" if name_by_region[region_id] else "unknown",
            "provider": "RealSG_multiview_region_GPT" if multiview else "RealSG_AMG_MV3DIS_GPT_region_target",
            "coarse_scope": replies["coarse_regions"][region_id]["scope"] if multiview else None,
            "semantic_estimator": "one_multiview_response" if multiview else "independent_view_reduction",
            "evidence_refs": refs,
            "description": descriptor,
            "reason": "Category name supported by multi-view region evidence"
                      if name_by_region[region_id] else "Category unknown; text vector encodes the GPT visual description",
            "semantic_quality_verified": False,
            "region_evidence_status": attrs["regions"][region_id]["name_status"],
        }
        visual = dict(visual_features[region_id])
        if visual.get("feature_space_id") != visual_manifest["policy"]["feature_space_id"]:
            raise ContractError("DINOv3 feature-space ID mismatch")
        text_value = text_values[region_id]
        features[region_id] = {
            "visual": visual,
            "text": {
                "valid": True, "values": text_value["values"],
                "feature_space_id": text_space_id, "dimensions": 384,
                "source_observations": refs,
                "provenance": {key: text_spec[key]
                               for key in ("model", "weights_sha256", "preprocessing", "pooling")},
            },
        }
        dino_rows = []
        for row in visual_observations[region_id]:
            dino = dict(row)
            dino["proposal_id"] = region_id
            dino["source_uid"] = source_uid_by_id[region_id]
            dino_rows.append(dino)
        rows = target_observations_by_region[region_id] + dino_rows
        ids = [row["observation_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ContractError("Duplicate target/visual observation ID for object " + region_id)
        observations[region_id] = rows

    external_assets = (
        nested_assets(query_plan) + nested_assets(replies)
        + nested_assets(visual_manifest) + nested_assets(visual_observations)
        + nested_assets(text_values)
    )
    unique_assets = {}
    for row in external_assets + inputs["code"] + [asset(path) for path in
            (source_path, owner_path, proposal_path, policy_path, responses_path,
             plan_path, support_path, visual_manifest_path, visual_features_path,
             visual_observations_path)] + text_assets:
        if row["path"] in unique_assets and unique_assets[row["path"]]["sha256"] != row["sha256"]:
            raise ContractError("Semantic asset hash collision: " + row["path"])
        unique_assets[row["path"]] = row
    external_assets = list(unique_assets.values())

    visual_policy = visual_manifest["policy"]
    profile = {
        "profile_id": "native_dinov3_vits16_name_or_description384_v1",
        "visual_space_id": visual_policy["feature_space_id"],
        "text_space_id": text_space_id,
        "feature_registry": {
            visual_policy["feature_space_id"]: {
                "dimension": 384, "modality": "visual",
                "model": visual_policy["model"],
                "weights_sha256": visual_policy["weights_sha256"],
                "preprocessing": visual_policy["preprocessing"],
                "pooling": visual_policy["pooling"],
            },
            text_space_id: text_spec,
        },
    }
    semantic_manifest = {
        "schema": "realsg_amg_only_semantic_manifest_v1",
        "assets": external_assets,
        "build_frame_ids": [str(row["frame_id"]) for row in source["frames"]],
        "feature_spaces": profile["feature_registry"],
        "owner_partition_sha256": json_sha(owner.astype(np.int64).tolist()),
        "profile": profile, "GT_used": False, "holdout_opened": False,
    }
    save(out / "semantics.json", semantics)
    save(out / "features.json", features)
    save(out / "observations.json", observations)
    save(out / "semantic_manifest.json", semantic_manifest)
    state_path = write_state(out, source_path, owner_path)
    summary = {
        "regions": len(region_ids),
        "named_regions": sum(name is not None for name in name_by_region.values()),
        "description_only_regions": sum(name is None for name in name_by_region.values()),
        "visual_vectors": sum(features[key]["visual"]["valid"] for key in region_ids),
        "text_vectors": sum(features[key]["text"]["valid"] for key in region_ids),
        "all_nodes_have_visual_and_text": all(
            features[key]["visual"]["valid"] and features[key]["text"]["valid"]
            for key in region_ids),
        "state": asset(state_path),
        "semantic_quality_verified": False, "GT_used": False, "holdout_opened": False,
    }
    save(out / "result_summary.json", summary)
    complete(out, inputs, summary=asset(out / "result_summary.json"),
             all_nodes_have_visual_and_text=summary["all_nodes_have_visual_and_text"],
             GT_used=False, holdout_opened=False)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
