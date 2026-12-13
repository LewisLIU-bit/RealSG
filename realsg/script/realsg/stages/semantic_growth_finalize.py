#!/usr/bin/env python3
"""Revoke small identities, union survivors and recognize changed groups only."""
from __future__ import annotations

import argparse
import gc
import ctypes
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "realsg/script"
sys.path.insert(0, str(SCRIPT))

from realsg.entity_incidence import build_measurement_support
from realsg.graph_state import load_state, write_state
from realsg.frontend_contract import json_sha
from realsg.graph_contract import source_uid
from realsg.stage_evidence import asset
from realsg.gpt_vision import Settings
from realsg.text_features import TEXT_DIR


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _release_working_memory():
    """Return unreachable support arrays and free libc heap pages before a child."""
    gc.collect()
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None)
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            trim(0)


def _ensure_saved_support(source_path, owner_path, output_dir):
    """Parent needs a manifest path, never a second in-memory copy for DINO."""
    manifest_path = Path(output_dir) / "support_manifest.json"
    if not manifest_path.is_file():
        support = build_measurement_support(source_path, owner_path, output_dir=output_dir)
        del support
        _release_working_memory()
    metadata = json.loads(manifest_path.read_text())
    owner = np.load(owner_path, allow_pickle=False)
    if (metadata.get("source_manifest_sha256") != _digest(Path(source_path))
            or metadata.get("owner_partition_sha256") != json_sha(owner.astype(np.int64).tolist())
            or metadata.get("source_row_count") != len(owner)):
        raise ValueError("Saved semantic support belongs to another source/owner")
    # DINO validates the schema and every bound dependency/output before use.
    return manifest_path



def count_review_attempts(response_dir):
    """Both legacy bundled attempts and one-file-per-call local review receipts."""
    count=0
    for path in Path(response_dir).glob('gpt_*.json'):
        record=json.loads(path.read_text())
        if isinstance(record.get('attempts'),list):count+=len(record['attempts'])
        elif 'response' in record or 'error' in record:count+=1
        else:raise ValueError('Unknown GPT receipt format: '+str(path))
    return count


def complete_saved_union(output):
    """Finish statistics only after the published intermediate state fully validates."""
    from realsg.frontend_contract import verify_assets
    output=Path(output);state=load_state(output)
    verify_assets(state['semantic_manifest']['assets'])
    plan=json.loads((output/'merge_plan.json').read_text())
    verify_assets([plan['input_owner'],plan['input_semantics']])
    owner=state['owner'];semantics=state['semantics']
    from realsg.semantic_growth import filter_identity
    if not np.array_equal(owner,filter_identity(owner,semantics,minimum_points=plan['minimum_points'],
            minimum_unknown_points=plan['minimum_unknown_points'])):
        raise ValueError('Saved union violates identity thresholds')
    input_owner=np.load(plan['input_owner']['path'],allow_pickle=False)
    prior_semantics=json.loads(Path(plan['input_semantics']['path']).read_text())
    changed=sum(len(plan['groups'][rid])>1 for rid in semantics)
    summary={'status':'complete','source_points':len(owner),'input_regions':len(prior_semantics),
        'after_identity_filter':len(plan['member_evidence']),'output_regions':len(semantics),'changed_groups':changed,
        'reviewed_candidates':sum(bool(r['observations']) for r in plan['coarse_reviews']),
        'gpt_request_attempts':count_review_attempts(output/'recognition'),'unchanged_names_reused':len(semantics)-changed,
        'assigned_points_before':int(np.count_nonzero(input_owner)),'assigned_points_after':int(np.count_nonzero(owner)),
        'residual_points':int(np.count_nonzero(owner==0)),'source_rows_preserved':True,'state':str(output/'state.json')}
    _write_json(output/'completion.json',summary)
    return summary


def finalize(source_path, first_state, output, gpt_config, *,
             threshold=.55, minimum_points=300, minimum_unknown_points=500,
             product_index=None):
    """Filter identities, union surviving supports, and recognize only new unions."""
    import copy
    from realsg.semantic_growth import (
        filter_identity, _region_adjacency, build_semantic_merge_plan)

    source_path, first_state, output = map(Path, (source_path, first_state, output))
    output.mkdir(parents=True, exist_ok=True)
    if not product_index and (output/'state.json').exists():
        # An interrupted final summary must not re-run review, DINO or state writing.
        plan=json.loads((output/'merge_plan.json').read_text());prior=load_state(first_state)
        if (plan['input_owner']!=prior['record']['owner'] or plan['input_semantics']!=asset(first_state/'semantics.json')
            or prior['record']['source_manifest']['sha256']!=_digest(source_path)
            or (plan['threshold'],plan['minimum_points'],plan['minimum_unknown_points'])!=(threshold,minimum_points,minimum_unknown_points)):
            raise ValueError('Saved semantic union inputs differ')
        return complete_saved_union(output)
    aliases = {}
    by_sha = {}
    if product_index:
        index_path = Path(product_index)
        index = json.loads(index_path.read_text())
        for row in index["files"]:
            target = index_path.parent / row["path"]
            by_sha.setdefault(row["sha256"], target)
            for key in ("original_path", "resolved_original_path"):
                if key in row: aliases[row[key]] = (target, row["sha256"])
    checked = {}

    def resolve(raw, expected=None):
        path = Path(raw)
        if not path.is_file():
            if str(raw) not in aliases:
                if expected not in by_sha:
                    raise FileNotFoundError(raw)
                path, indexed_sha = by_sha[expected], expected
            else:
                path, indexed_sha = aliases[str(raw)]
            if expected and expected != indexed_sha:
                raise ValueError("Product index disagrees with asset: " + str(raw))
        if path not in checked:
            checked[path] = _digest(path)
        if expected and checked[path] != expected:
            raise ValueError("Changed cached asset: " + str(path))
        return path.resolve()

    def rebind(value):
        if isinstance(value, dict):
            result = {k: rebind(v) for k, v in value.items()}
            if isinstance(value.get("path"), str) and value.get("sha256"):
                result["path"] = str(resolve(value["path"], value["sha256"]))
            return result
        if isinstance(value, list):
            return [rebind(v) for v in value]
        return value

    source = json.loads(source_path.read_text())
    # Historical builder paths are provenance, not executable dependencies.
    for key in ("source_geometry", "raw_measurements", "source_assets"):
        source[key] = rebind(source[key])
    for row in source["frames"]:
        for field in ("rgb", "depth", "pose"):
            row[field] = str(resolve(row[field]))
    local_source = output / "source_manifest.json"
    _write_json(local_source, source)
    previous = load_state(first_state)
    original_owner = previous["owner"].copy()
    if previous["record"]["source_manifest"]["sha256"] != _digest(source_path):
        raise ValueError("Intermediate state geometry source differs")
    with np.load(source["source_geometry"]["path"], allow_pickle=False) as data:
        points = data["points"].copy()
    semantics, features = previous["semantics"], previous["features"]
    observations, old_manifest = previous["observations"], previous["semantic_manifest"]
    # Preserve the prior exporter's deterministic lexical proposal -> dense ID
    # convention for growth tie-breaking, without writing a native point cloud.
    dense_ids = {pid: str(index + 1) for index, pid in enumerate(sorted(semantics))}
    dense_owner = np.zeros_like(original_owner)
    for pid, nid in dense_ids.items():
        dense_owner[original_owner == int(pid)] = int(nid)
    original_owner = dense_owner
    semantics = {dense_ids[pid]: value for pid, value in semantics.items()}
    features = {dense_ids[pid]: value for pid, value in features.items()}
    observations = {dense_ids[pid]: value for pid, value in observations.items()}
    filtered = filter_identity(original_owner, semantics, minimum_points=minimum_points,
                               minimum_unknown_points=minimum_unknown_points)
    ids, counts = np.unique(filtered[filtered > 0], return_counts=True)
    ids = list(map(int, ids))
    count_map = dict(zip(ids, map(int, counts)))
    valid = {rid: semantics[str(rid)].get("name") not in (None, "unknown", "unresolved")
             for rid in ids}
    spaces = {features[str(rid)]["text"]["feature_space_id"] for rid in ids if valid[rid]}
    if len(spaces) > 1:
        raise ValueError("Semantic growth requires one category text feature space")
    from realsg.runtime_profile import PROFILE
    PROFILE.configure(output / 'recognition')
    semantic_started=__import__('time').perf_counter()
    result = build_semantic_merge_plan(
        region_ids=ids, point_counts=count_map,
        category_names={rid: semantics[str(rid)].get("name") for rid in ids},
        text_embeddings={rid: features[str(rid)]["text"].get("values") for rid in ids},
        feature_sources={rid: "category_name" if valid[rid] else "description" for rid in ids},
        adjacency=_region_adjacency(points, filtered, ids), threshold=threshold,
        max_distance=.12, minimum_source_points=minimum_points)
    PROFILE.add('semantic.text_and_adjacency',__import__('time').perf_counter()-semantic_started)
    # GPT stage 3 reviews proposed unions before any whole-node relabeling.
    from realsg.coarse_assemblies import plan_coarse_assemblies, review_coarse_assemblies, build_member_evidence
    input_support_dir = output / "input_support"
    support_started=__import__("time").perf_counter()
    from realsg.entity_incidence import load_measurement_support
    input_support = (load_measurement_support(input_support_dir / "support_manifest.json")
                     if (input_support_dir / "support_manifest.json").exists()
                     else build_measurement_support(local_source, filtered, output_dir=input_support_dir))
    if input_support["owner_partition_sha256"] != json_sha(filtered.astype(np.int64).tolist()):
        raise ValueError("Coarse review support belongs to another owner")
    PROFILE.add('semantic.input_support',__import__('time').perf_counter()-support_started)
    candidates = plan_coarse_assemblies(points, filtered, semantics, result.groups, features=features,pairs_only=True)
    settings = Settings.load(gpt_config)
    review_dir = output / "recognition"
    reviews = review_coarse_assemblies(candidates, source, input_support, semantics, settings, review_dir,
        geometry={"points": points, "owner": filtered, "features": features},batch_mode=True)
    from realsg.coarse_host_contamination import guard_reviews
    reviews, contamination_audit = guard_reviews(reviews, points, filtered, semantics)
    _write_json(output / "coarse_contamination_audit.json", contamination_audit)
    post_review_started=__import__('time').perf_counter()
    member_started=__import__('time').perf_counter()
    member_evidence=build_member_evidence(points,filtered,semantics,observations,input_support,
        {str(f['frame_id']):f for f in source['frames']})
    PROFILE.add('semantic.member_evidence',__import__('time').perf_counter()-member_started)
    state_started=__import__('time').perf_counter()
    del input_support
    _release_working_memory()
    accepted = {tuple(r["members"]): r for r in reviews
                if r["decision"]["decision"] == "accept" and r.get("active_for_partition", True)}
    used = {i for group in accepted for i in group}
    if sum(map(len, accepted)) != len(used):
        raise ValueError("Accepted coarse groups overlap")
    partition = sorted(list(accepted) + [(i,) for i in ids if i not in used], key=min)
    owner = np.zeros_like(original_owner, dtype=np.int32)
    groups = {}
    for final_id, group in enumerate(partition, 1):
        groups[str(final_id)] = list(group)
        owner[np.isin(filtered, group)] = final_id
    if not np.array_equal(owner > 0, filtered > 0):
        raise AssertionError("Union growth changed surviving source support")
    owner_path = output / "owner.npy"
    np.save(owner_path, owner)
    plan = {"schema": "realsg_semantic_union_v1", "threshold": threshold,
            "minimum_points": minimum_points, "minimum_unknown_points": minimum_unknown_points,
            "point_exponent": .5, "distance_exponent": 2., "distance_floor_m": .01,
            "max_boundary_distance_m": .12, "groups": groups,
            "semantic_candidates": list(result.accepted_merges),
            "coarse_reviews": reviews, "coarse_contamination_audit": contamination_audit, "member_to_coarse": {str(i):rid for rid,g in groups.items() for i in g},
            "member_id_namespace": "dense lexical joint proposal IDs",
            "joint_proposal_to_member": dense_ids, "member_evidence": member_evidence,
            "input_owner": previous["record"]["owner"],
            "input_semantics": asset(first_state / "semantics.json"),
            "GT_used": False, "holdout_opened": False}
    _write_json(output / "merge_plan.json", plan)
    support_dir = output / "support"
    with PROFILE.span('semantic.output_support'):
        _ensure_saved_support(local_source, owner_path, support_dir)
    frames = {str(row["frame_id"]): row for row in source["frames"]}
    metadata = {"dataset": source["dataset"], "scan_id": source["scan_id"],
                "frontend": "MV3DIS with semantic union", "run_id": source["run_id"] + "/semantic_union",
                "coordinate_frame": source["coordinate_frame"], "length_unit": "m",
                "GT_used_for_generation": False, "source_assets": source["source_assets"]}
    new_semantics, new_observations = {}, {}
    settings = Settings.load(gpt_config)
    response_dir = output / "recognition"
    response_dir.mkdir(exist_ok=True)
    changed = 0
    from realsg.progress import report
    for region_index,(rid, group) in enumerate(groups.items()):
        report(region_index,len(groups),'regions','coarse_union_state')
        uid = source_uid(source["dataset"], source["scan_id"],
                         metadata["run_id"] + "/early_entity_uid_v1/frontend_objects", rid)
        if len(group) > 1:
            review = accepted[tuple(group)]
            decision = review["decision"]
            rows = copy.deepcopy(review["observations"])
            for row in rows:
                row["proposal_id"], row["source_uid"] = rid, uid
                row["observation_id"] = "coarse_group_"+rid+"_"+row["observation_id"]
            name = decision["name"].strip().lower()
            new_semantics[rid] = {"name": name, "name_status": "predicted",
                "provider": "RealSG_coarse_assembly_GPT", "description": decision["description"],
                "reason": decision["reason"], "assembly_relation": decision["relation"],
                "member_ids": list(group),
                "evidence_refs": [x["observation_id"] for x in rows]}
            new_observations[rid] = rows
            changed += 1
            print(json.dumps({"merged_region": rid, "members": group, "name": name}), flush=True)
        else:
            old_id = str(group[0])
            new_semantics[rid] = copy.deepcopy(semantics[old_id])
            rows = rebind(copy.deepcopy(observations[old_id]))
            for row in rows:
                row["proposal_id"], row["source_uid"] = rid, uid
                row["rgb"] = str(resolve(row["rgb"], row["rgb_sha256"]))
            new_observations[rid] = rows
    proposal_indices = {"r" + rid: np.flatnonzero(owner == int(rid)).astype(np.int32)
                        for rid in new_semantics}
    np.savez_compressed(output / "proposal_indices.npz", **proposal_indices)
    final_proposal = {"schema_version": 1, "metadata": metadata,
        "source_geometry": source["source_geometry"],
        "raw_measurements": source["raw_measurements"],
        "proposal_indices": asset(output / "proposal_indices.npz"),
        "proposals": [{"proposal_id": rid, "indices_key": "r" + rid, "score": 1.,
                       "provider": {"method": "semantic growth owner partition"}}
                      for rid in new_semantics]}
    _write_json(output / "proposal_manifest.json", final_proposal)
    # A newly abstaining composite is subject to the same final identity rule.
    final = filter_identity(owner, new_semantics, minimum_points=minimum_points,
                            minimum_unknown_points=minimum_unknown_points)
    for rid in list(groups):
        if not np.any(final == int(rid)):
            del new_semantics[rid], new_observations[rid]
    if not np.array_equal(final, owner):
        owner = final
        np.save(owner_path, owner)
        support_dir = output / "final_support"
        _ensure_saved_support(local_source, owner_path, support_dir)
    PROFILE.add('semantic.partition_and_state',__import__('time').perf_counter()-state_started)
    visual_dir = output / "visual_features"
    _release_working_memory()
    visual_started=__import__('time').perf_counter()
    subprocess.run([sys.executable, str(SCRIPT / "realsg/stages/dinov3_visual_embeddings.py"),
                    "--source-manifest", str(local_source), "--owner", str(owner_path),
                    "--support-manifest", str(support_dir / "support_manifest.json"),
                    "--output", str(visual_dir)], check=True)
    PROFILE.add('semantic.final_visual',__import__('time').perf_counter()-visual_started)
    text_started=__import__('time').perf_counter()
    dino = json.loads((visual_dir / "features.json").read_text())
    dino_obs = json.loads((visual_dir / "observations.json").read_text())
    visual_spec = json.loads((visual_dir / "visual_manifest.json").read_text())["policy"]
    # Keep unchanged text values and feature spaces exactly; encode only new unions.
    text_space_id = (next(iter(spaces)) if spaces else
                     next(row["text"]["feature_space_id"] for row in features.values()))
    text_spec = old_manifest["feature_spaces"][text_space_id]
    texts = {rid: (new_semantics[rid].get("name") if new_semantics[rid].get("name") != "unknown"
                   else new_semantics[rid].get("description") or new_semantics[rid].get("reason"))
             for rid, group in groups.items() if len(group) > 1 and rid in new_semantics}
    new_text = {}
    if texts:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(TEXT_DIR), device="cpu")
        values = model.encode(list(texts.values()), convert_to_numpy=True,
                              normalize_embeddings=False, show_progress_bar=False)
        new_text = {rid: value.astype(np.float32).tolist() for rid, value in zip(texts, values)}
    PROFILE.add('semantic.final_text',__import__('time').perf_counter()-text_started)
    assets_started=__import__('time').perf_counter()
    final_features = {}
    for rid in new_semantics:
        # Remove obsolete visual observations while retaining all naming evidence.
        old_rows = [x for x in new_observations[rid]
                    if x.get("kind") != "dinov3_visible_owner_mask_feature"]
        new_observations[rid] = old_rows + dino_obs[rid]
        refs = [x["observation_id"] for x in new_observations[rid]]
        if rid in new_text:
            text = {"valid": True, "values": new_text[rid], "feature_space_id": text_space_id,
                    "source_observations": refs,
                    "provenance": {key: text_spec[key] for key in
                                   ("model", "weights_sha256", "preprocessing", "pooling")}}
        else:
            text = copy.deepcopy(features[str(groups[rid][0])]["text"])
        final_features[rid] = {"visual": dino[rid], "text": text}
    indices = {"r" + rid: np.flatnonzero(owner == int(rid)).astype(np.int32) for rid in new_semantics}
    np.savez_compressed(output / "proposal_indices.npz", **indices)
    proposal = {"schema_version": 1, "metadata": metadata,
                "source_geometry": source["source_geometry"],
                "proposal_indices": asset(output / "proposal_indices.npz"),
                "proposals": [{"proposal_id": rid, "indices_key": "r" + rid, "score": 1.,
                               "provider": {"method": "filtered MV3DIS semantic union"}}
                              for rid in new_semantics]}
    _write_json(output / "proposal_manifest.json", proposal)
    from realsg.semantic_native import _OBSERVATION_ASSETS
    assets = list(source["source_assets"])
    assets += [source["source_geometry"], source["raw_measurements"], asset(local_source)]
    for rows in new_observations.values():
        for row in rows:
            for key in _OBSERVATION_ASSETS:
                value = row.get(key)
                if isinstance(value, dict) and value.get("path"):
                    assets.append(value)
                elif isinstance(value, str):
                    assets.append(asset(value))
    for directory in (response_dir, support_dir, visual_dir):
        assets += [asset(path) for path in directory.rglob("*") if path.is_file()
                   and not any(part in {"checkpoints", "logs"} for part in path.parts)
                   and path.name not in {"runtime_profile.json","runtime_events.jsonl","batch_progress.json"}]
    assets += [asset(output / name) for name in
               ("owner.npy", "merge_plan.json", "proposal_indices.npz", "proposal_manifest.json")]
    assets += [asset(first_state / name) for name in
               ("state.json", "semantics.json", "features.json", "observations.json", "semantic_manifest.json")]
    manifest = {"schema": "realsg_semantic_union_manifest_v1", "assets":
                list({x["path"]: x for x in assets}.values()),
                "build_frame_ids": list(frames), "owner_partition_sha256": json_sha(owner.tolist()),
                "feature_spaces": {**old_manifest["feature_spaces"], visual_spec["feature_space_id"]:
                                   {**visual_spec, "modality": "visual"}},
                "profile": old_manifest["profile"], "GT_used": False, "holdout_opened": False}
    sidecars = {"semantics": new_semantics, "features": final_features,
                "observations": new_observations, "semantic_manifest": manifest}
    for key, value in sidecars.items():
        _write_json(output / (key + ".json"), value)
    write_state(output, local_source, owner_path)
    if not np.array_equal(owner == 0, filter_identity(owner, new_semantics,
                           minimum_points=minimum_points, minimum_unknown_points=minimum_unknown_points) == 0):
        raise AssertionError("Final identities violate size limits")
    summary = {"status": "complete", "source_points": len(owner),
               "input_regions": len(semantics), "after_identity_filter": len(ids),
               "output_regions": len(new_semantics), "changed_groups": changed,
               "reviewed_candidates": sum(bool(r["observations"]) for r in reviews),
               "gpt_request_attempts": count_review_attempts(response_dir), "unchanged_names_reused": len(new_semantics) - changed,
               "assigned_points_before": int(np.count_nonzero(original_owner)),
               "assigned_points_after": int(np.count_nonzero(owner)),
               "residual_points": int(np.count_nonzero(owner == 0)),
               "source_rows_preserved": True, "state": str(output / "state.json")}
    _write_json(output / "completion.json", summary)
    PROFILE.add('semantic.assets_and_serialization',__import__('time').perf_counter()-assets_started)
    PROFILE.add('semantic.post_review_total',__import__('time').perf_counter()-post_review_started)
    PROFILE.flush()
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-manifest", "first-state", "output", "gpt-config"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--threshold", type=float, default=.55)
    parser.add_argument("--minimum-points", type=int, default=300)
    parser.add_argument("--minimum-unknown-points", type=int, default=500)
    parser.add_argument("--product-index")
    args = parser.parse_args()
    finalize(args.source_manifest, args.first_state, args.output, args.gpt_config,
             threshold=args.threshold, minimum_points=args.minimum_points,
             minimum_unknown_points=args.minimum_unknown_points, product_index=args.product_index)


if __name__ == "__main__":
    main()


