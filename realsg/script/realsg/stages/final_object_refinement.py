#!/usr/bin/env python3
"""Finalize frozen coarse owners, identities, masks and attributes without extra GPT calls."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "realsg/script"
sys.path.insert(0, str(SCRIPT))

from realsg.early_entity_semantics import export_native_frontend, _unique_assets
from realsg.frontend_contract import OwnershipPolicy, json_sha
from realsg.graph_contract import source_uid
from realsg.stage_evidence import asset
from realsg.gpt_vision import Settings
from realsg.graph_state import load_state


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n", encoding="utf-8")


def bind_native_semantic_manifest(native, manifest_path):
    """Complete the native semantic sidecar contract without recomputing geometry."""
    from realsg.frontend_contract import verify_assets
    native, manifest_path = Path(native), Path(manifest_path)
    receipt_path = native / "completion_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("status") != "complete":
        raise ValueError("Cannot bind semantics to an incomplete native export")
    for row in receipt["assets"]:
        path = (native / row["path"]).resolve(strict=True)
        if not path.is_relative_to(native.resolve()) or sha(path) != row["sha256"]:
            raise ValueError("Native export asset changed: " + row["path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_assets(manifest["assets"])
    with np.load(native / "ownership.npz", allow_pickle=False) as data:
        row_count = len(data["owner"])
    if manifest["source_row_count"] != row_count:
        raise ValueError("Native semantic manifest/source row count differs")
    target = native / "semantic_manifest.json"
    if target.exists() and target.read_bytes() != manifest_path.read_bytes():
        raise ValueError("Native semantic manifest differs from final semantics")
    if not target.exists():
        target.write_bytes(manifest_path.read_bytes())
    row = {"path": target.name, "sha256": sha(target), "bytes": target.stat().st_size}
    if not any(item["path"] == target.name for item in receipt["assets"]):
        receipt["assets"].append(row)
        write_json(receipt_path, receipt)


def verify_or_create_binding(out, source_path, native, gpt_config, args):
    inputs = {"source_manifest": asset(source_path),
              "semantic_state": asset(native / "state.json"),
              "gpt_config_public": Settings.load(gpt_config).public(),
              "thresholds": {"minimum_object_points": args.minimum_object_points,
                  "minimum_unknown_points": args.minimum_unknown_points},
              "source_depth_reliability": asset(SCRIPT / "realsg/frontends/mv3dis_prepare_source.py"),
              "isolation_thresholds": {"applied": False, "reason": "depth_reliability_before_mv3dis"},
              "worker": asset(Path(__file__))}
    binding = {"schema": "realsg_final_object_refinement_binding_v1",
               "inputs": inputs, "binding_sha256": json_sha(inputs)}
    path = out / "input_binding.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != binding:
            raise ValueError("Final refinement dependencies changed; use a fresh run")
    elif any(out.iterdir()):
        raise ValueError("Refinement output is nonempty but has no frozen input binding")
    else:
        write_json(path, binding)
    return binding


def projected_support(source, owner):
    from realsg.entity_incidence import build_measurement_support
    return build_measurement_support(source, owner)


def filtered_source_manifest(source, source_path, keep_rows, output):
    """Materialize the exact final RGB-D source subset and remap raw rows."""
    source = copy.deepcopy(source)
    source_geom_path = Path(source["source_geometry"]["path"])
    raw_path = Path(source["raw_measurements"]["path"])
    with np.load(source_geom_path, allow_pickle=False) as z:
        geometry = {k: np.array(z[k], copy=True) for k in z.files}
    with np.load(raw_path, allow_pickle=False) as z:
        raw = {k: np.array(z[k], copy=True) for k in z.files}
    remap = np.full(len(keep_rows), -1, np.int32)
    remap[keep_rows] = np.arange(int(np.count_nonzero(keep_rows)), dtype=np.int32)
    old_inverse = raw["raw_to_source"]
    valid_inverse = (old_inverse >= 0) & (old_inverse < len(remap))
    mapped_inverse = np.full(old_inverse.shape, -1, np.int32)
    mapped_inverse[valid_inverse] = remap[old_inverse[valid_inverse]]
    raw_keep = mapped_inverse >= 0
    raw = {k: v[raw_keep] for k, v in raw.items()}
    raw["raw_to_source"] = mapped_inverse[raw_keep]
    geometry = {k: v[keep_rows] if v.ndim and len(v) == len(keep_rows) else v
                for k, v in geometry.items()}
    geometry_path = output / "final_source_geometry.npz"
    raw_out = output / "final_raw_measurements.npz"
    np.savez_compressed(geometry_path, **geometry)
    np.savez_compressed(raw_out, **raw)
    source["source_geometry"] = {"path": str(geometry_path), "sha256": sha(geometry_path)}
    source["raw_measurements"] = {"path": str(raw_out), "sha256": sha(raw_out)}
    source["counts"] = {**source.get("counts", {}), "source_voxels": int(keep_rows.sum()),
                         "raw_valid": int(len(raw["raw_to_source"])),
                         "physically_removed_source_rows": int(len(keep_rows) - keep_rows.sum())}
    source["source_assets"] = [x for x in source.get("source_assets", [])
                               if x.get("path") not in {str(source_geom_path), str(raw_path)}]
    source["source_assets"] += [asset(geometry_path), asset(raw_out)]
    manifest_path = output / "final_source_manifest.json"
    write_json(manifest_path, source)
    return source, manifest_path, geometry["points"], geometry["colors"], raw


def crop_observation(frame, frame_support, small_ids, context_ids, out, group_key, *,
                     image_layout="natural_union_members_v1", rgb_loader=None, render=True):
    h, w = map(int, frame["rgb_shape"][:2])
    pixels = np.asarray(frame_support["pixel_index"], np.int64)
    owners = np.asarray(frame_support["owner"], np.int64)
    small = np.isin(owners, small_ids)
    if not np.any(small):
        return None
    visible = small | np.isin(owners, context_ids)
    ys, xs = np.divmod(pixels[visible], w)
    x0, x1 = max(0, int(xs.min()) - 24), min(w, int(xs.max()) + 25)
    y0, y1 = max(0, int(ys.min()) - 24), min(h, int(ys.max()) + 25)
    if render:
        rgb = rgb_loader(frame["rgb"]) if rgb_loader else np.asarray(Image.open(frame["rgb"]).convert("RGB"))
        natural = rgb[y0:y1, x0:x1].copy()
        marked = natural.copy() if image_layout == "natural_union_members_v1" else None
        member_marked = natural.copy()
    else:
        natural = marked = member_marked = None
    local_pixels = pixels[(pixels // w >= y0) & (pixels // w < y1)
                          & (pixels % w >= x0) & (pixels % w < x1)]
    local_owner = owners[(pixels // w >= y0) & (pixels // w < y1)
                         & (pixels % w >= x0) & (pixels % w < x1)]
    context_colors = {}
    for index, rid in enumerate(context_ids):
        p = local_pixels[local_owner == rid]
        if len(p):
            yy, xx = np.divmod(p, w)
            ly, lx = yy - y0, xx - x0
            # Sparse projected support is rendered in a distinct node color.
            color = ([255, 64, 64], [64, 255, 64], [255, 200, 0])[index]
            context_colors[str(rid)] = list(color)
            if render:
                if marked is not None:marked[ly, lx] = np.asarray(color, np.uint8)
                if image_layout != "natural_union_members_v1":member_marked[ly, lx] = np.asarray(color, np.uint8)
    from realsg.review_images import MEMBER_PALETTE
    member_palette = MEMBER_PALETTE if image_layout != 'natural_union_members_v1' else MEMBER_PALETTE[:6]
    for index, rid in enumerate(small_ids):
        member_pixels = local_pixels[local_owner == rid]
        if render and len(member_pixels):
            yy, xx = np.divmod(member_pixels, w)
            member_marked[yy - y0, xx - x0] = member_palette[index % len(member_palette)]
    small_pixels = local_pixels[np.isin(local_owner, small_ids)]
    if render and marked is not None and len(small_pixels):
        yy, xx = np.divmod(small_pixels, w)
        marked[yy - y0, xx - x0] = [0, 255, 255]
    return {"natural": natural, "marked": marked, "members_marked": member_marked,
            "bbox_xyxy": [x0, y0, x1, y1], "frame_id": str(frame["frame_id"]),
            "context_colors": context_colors,
            "small_pixels": len(small_pixels), "source_rows": np.unique(
                np.asarray(frame_support["source_index"])[small]).astype(np.int64)}


def remap_source_observation_rows(observation, input_to_final_rows):
    value = observation.get("source_rows")
    if value is None:
        return observation
    rows = (np.load(value["path"], allow_pickle=False) if isinstance(value, dict)
            else np.asarray(value, dtype=np.int64))
    if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= len(input_to_final_rows)):
        raise ValueError("Observation source rows are outside frozen source")
    mapped = input_to_final_rows[rows]
    observation["source_rows"] = np.unique(mapped[mapped >= 0]).tolist()
    return observation


def same_npz_arrays(left, right):
    """Archive timestamps/compression are irrelevant; every named array must agree."""
    if left["sha256"] == right["sha256"]: return True
    with np.load(left["path"], allow_pickle=False) as a, np.load(right["path"], allow_pickle=False) as b:
        return set(a.files) == set(b.files) and all(
            ((a[k].dtype == b[k].dtype) or (a[k].dtype.kind in "iu" and b[k].dtype.kind in "iu"))
            and np.array_equal(a[k], b[k]) for k in a.files)


def _saved_support_metadata(path):
    """Validate saved assets without retaining every frame's arrays in RAM."""
    from realsg.entity_incidence import SUPPORT_SCHEMA
    from realsg.frontend_contract import verify_assets
    metadata = json.loads(Path(path).read_text())
    if metadata.get("schema") != SUPPORT_SCHEMA:
        raise ValueError("Unsupported final measurement support")
    records = metadata.get("assets", []) + metadata.get("stage_assets", [])
    records += [frame["arrays"] for frame in metadata["frames"].values()]
    records += [metadata["region_arrays"]]
    verify_assets(list({row["path"]: row for row in records}.values()))
    return metadata


def equivalent_visual_support(prior_support, final_support, old_to_final, *, same_measurements=False):
    """Compare the same pooling inputs while loading at most two saved frames."""
    def prepare(value):
        return (_saved_support_metadata(value) if isinstance(value, (str, Path)) else value)
    prior_support, final_support = prepare(prior_support), prepare(final_support)
    if (not same_measurements and (prior_support["source_geometry_sha256"] != final_support["source_geometry_sha256"]
            or prior_support["raw_measurements_sha256"] != final_support["raw_measurements_sha256"])):
        return False
    if (prior_support["view_groups"] != final_support["view_groups"]
            or prior_support["policy"] != final_support["policy"]
            or prior_support["frames"].keys() != final_support["frames"].keys()):
        return False
    keys = ("pixel_index", "source_index", "source_row_id", "raw_row_id", "axial_z", "owner")
    def frame_arrays(frame):
        if "arrays" not in frame:
            return frame
        with np.load(frame["arrays"]["path"], allow_pickle=False) as archive:
            return {key: archive[key] for key in keys}
    for fid, before_meta in prior_support["frames"].items():
        before = frame_arrays(before_meta)
        after = frame_arrays(final_support["frames"][fid])
        for key in keys[:-1]:
            if not np.array_equal(before[key], after[key]): return False
        mapped = np.asarray(before["owner"]).copy()
        mapped[mapped > 0] = 0
        for old, new in old_to_final.items(): mapped[np.asarray(before["owner"]) == old] = new
        if not np.array_equal(mapped, after["owner"]): return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-manifest", "semantic-state", "gpt-config", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--minimum-object-points", type=int, default=300)
    parser.add_argument("--minimum-unknown-points", type=int, default=500)
    args = parser.parse_args()
    if (args.minimum_object_points < 1
            or args.minimum_unknown_points < args.minimum_object_points):
        parser.error("Invalid frozen identity thresholds")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    source_path = Path(args.source_manifest).resolve(strict=True)
    source = json.loads(source_path.read_text())
    native = Path(args.semantic_state).resolve(strict=True)
    binding = verify_or_create_binding(out, source_path, native, args.gpt_config, args)
    if (out / "completion.json").is_file():
        summary = json.loads((out / "completion.json").read_text(encoding="utf-8"))
        if summary.get("input_binding_sha256") != binding["binding_sha256"]:
            raise ValueError("Completed final refinement belongs to different inputs")
        bind_native_semantic_manifest(out / "native", out / "final_semantic_manifest.json")
        print(json.dumps({"status": "reused_verified", "nodes": summary["final_node_count"]}), flush=True)
        return
    previous = load_state(native)
    owner = previous["owner"].astype(np.int64)
    with np.load(source["source_geometry"]["path"], allow_pickle=False) as z:
        points = z["points"].astype(np.float64)
        colors = z["colors"].copy()
    if len(points) != len(owner):
        raise ValueError("Source and final owner size differ")
    if previous["source"]["source_geometry"]["sha256"] != source["source_geometry"]["sha256"]:
        raise ValueError("Final refinement state/source geometry differs")
    semantics, features = previous["semantics"], previous["features"]
    observations = previous["observations"]
    new_owner = owner.copy()
    new_semantics, new_observations = copy.deepcopy(semantics), copy.deepcopy(observations)
    for rid in sorted(int(x) for x in np.unique(new_owner) if x > 0):
        count = int(np.count_nonzero(new_owner == rid))
        semantic = new_semantics.get(str(rid), {})
        minimum = (args.minimum_unknown_points if semantic.get("name", "unknown") == "unknown"
                   else args.minimum_object_points)
        if count < minimum:
            new_owner[new_owner == rid] = 0
            new_semantics.pop(str(rid), None)
            new_observations.pop(str(rid), None)
    # Final scene-graph refinement no longer deletes nodes by angular isolation.
    # Depth reliability is decided before MV3DIS; this stage preserves the
    # composed owner partition and only rewrites final observations/features.
    isolation_owner = new_owner.copy()
    isolation_audit = {
        "algorithm": "disabled_after_source_depth_reliability",
        "applied": False, "converged": True, "iterations": [],
        "physical_node_rows_removed": 0, "physical_residual_rows_removed": 0,
        "physical_removed_source_rows": [],
        "minimum_centroid_distance_m": None, "empty_angle_degrees": None,
    }
    removed_rows = np.empty(0, dtype=np.int64)
    keep_rows = np.ones(len(owner), dtype=bool)
    np.save(out / "removed_source_rows.npy", removed_rows)
    final_to_input_rows = np.flatnonzero(keep_rows).astype(np.int64)
    np.save(out / "final_to_input_source_rows.npy", final_to_input_rows)
    input_to_final_rows = np.full(len(owner), -1, dtype=np.int64)
    input_to_final_rows[keep_rows] = np.arange(len(final_to_input_rows), dtype=np.int64)
    if not np.any(keep_rows):
        raise ValueError("Final cleanup removed every source point")
    final_source, final_source_path, final_points, final_colors, _ = filtered_source_manifest(
        source, source_path, keep_rows, out)
    del final_points, final_colors, _, points, colors
    final_owner = isolation_owner[keep_rows].astype(np.int64)
    surviving_ids = sorted(int(x) for x in np.unique(final_owner) if x > 0)
    if not surviving_ids:
        raise ValueError("Final cleanup removed all object nodes")
    old_to_final = {old: new for new, old in enumerate(surviving_ids, 1)}
    final_to_old = {new: old for old, new in old_to_final.items()}
    remapped_owner = final_owner.copy()
    for old, new in old_to_final.items():
        remapped_owner[final_owner == old] = new
    final_owner = remapped_owner
    final_ids = list(range(1, len(surviving_ids) + 1))
    final_semantics = {f"{new:08d}": copy.deepcopy(new_semantics[str(old)])
                       for old, new in old_to_final.items()}
    final_observations = {}
    for old, new in old_to_final.items():
        prior = copy.deepcopy(new_observations.get(str(old), []))
        if isinstance(prior, dict):
            prior = prior.get("observations", [])
        if not isinstance(prior, list):
            raise ValueError(f"Invalid observation table for final node {new}")
        final_observations[f"{new:08d}"] = prior
    observation_id_maps = {}
    for new in final_ids:
        pid = f"{new:08d}"
        rewritten = []
        observation_id_maps[pid] = {}
        for observation in final_observations[pid]:
            observation = remap_source_observation_rows(copy.deepcopy(observation), input_to_final_rows)
            original_id = observation["observation_id"]
            observation["proposal_id"] = pid
            observation["observation_id"] = "final_obs_" + json_sha({
                "proposal_id": pid, "source_observation_id": original_id,
                "kind": observation.get("kind")})
            observation_id_maps[pid].setdefault(original_id, []).append(
                observation["observation_id"])
            observation["rgb"] = str(Path(observation["rgb"]).resolve())
            if observation.get("kind") == "small_node_composition_gpt":
                observation["source_uid"] = None
            else:
                observation["source_uid"] = source_uid(
                    source["dataset"], source["scan_id"],
                    source["run_id"] + "/final_object_refinement/frontend_objects", pid)
            observation.pop("source_observation_id", None)
            rewritten.append(observation)
        final_observations[pid] = rewritten
        final_semantics[pid]["evidence_refs"] = list(dict.fromkeys(
            new_ref for old_ref in final_semantics[pid].get("evidence_refs", [])
            for new_ref in observation_id_maps[pid].get(old_ref, [])))
    final_support_dir = out / "final_support"
    if final_support_dir.exists():
        cached_support = _saved_support_metadata(final_support_dir / "support_manifest.json")
        if (cached_support["owner_partition_sha256"] != json_sha(final_owner.tolist())
                or cached_support["source_manifest_sha256"] != sha(final_source_path)):
            raise ValueError("Existing final projected masks differ from frozen final owner/source")
        del cached_support
    else:
        final_support = projected_support(final_source_path, final_owner)
        from realsg.entity_incidence import save_measurement_support
        save_measurement_support(final_support, final_support_dir)
        del final_support
    support_manifest = final_support_dir / "support_manifest.json"
    owner_path = out / "final_owner.npy"; np.save(owner_path, final_owner)
    visual_dir = out / "visual_features"
    prior_visual_manifest = json.loads((native / "visual_features/visual_manifest.json").read_text())
    prior_support_ref = prior_visual_manifest["inputs"]["support_manifest"]
    if sha(prior_support_ref["path"]) != prior_support_ref["sha256"]:
        raise ValueError("Prior visual support changed")
    measurements_unchanged = all(same_npz_arrays(previous["source"][key], final_source[key])
                                 for key in ("source_geometry", "raw_measurements"))
    reused_visual = equivalent_visual_support(prior_support_ref["path"], support_manifest, old_to_final,
                                              same_measurements=measurements_unchanged)
    if reused_visual:
        for key in ("weights", "model_config", "worker"):
            ref = prior_visual_manifest["inputs"][key]
            if sha(ref["path"]) != ref["sha256"]:
                raise ValueError("Prior DINO implementation/model changed: " + key)
        # Values are copied bit-for-bit; the common loop below remaps evidence IDs.
        dino = {str(new):copy.deepcopy(features[str(old)]["visual"]) for old,new in old_to_final.items()}
        dino_obs = {str(new):[copy.deepcopy(row) for row in observations[str(old)]
                              if row.get("kind") == "dinov3_visible_owner_mask_feature"]
                    for old,new in old_to_final.items()}
        visual_policy = prior_visual_manifest["policy"]
    else:
        import subprocess
        from realsg.stages.semantic_growth_finalize import _release_working_memory
        _release_working_memory()
        subprocess.run([sys.executable, str(SCRIPT / "realsg/stages/dinov3_visual_embeddings.py"),
            "--source-manifest", str(final_source_path), "--owner", str(owner_path),
            "--support-manifest", str(support_manifest), "--output", str(visual_dir)], check=True)
        dino = json.loads((visual_dir / "features.json").read_text())
        dino_obs = json.loads((visual_dir / "observations.json").read_text())
        visual_policy = json.loads((visual_dir / "visual_manifest.json").read_text())["policy"]
    from realsg.progress import report
    for final_index,rid in enumerate(final_ids):
        report(final_index,len(final_ids),'nodes','final_state')
        old_rid = final_to_old[rid]
        pid = f"{rid:08d}"
        prior_rows = [copy.deepcopy(row) for row in final_observations[pid]
                      if row.get("kind") != "dinov3_visible_owner_mask_feature"]
        prior_ref_map = observation_id_maps[pid]
        rows = copy.deepcopy(dino_obs[str(rid)])
        dino_ref_map = {}
        for observation in rows:
            original_id = observation["observation_id"]
            observation["observation_id"] = "final_obs_" + json_sha({
                "proposal_id": pid, "source_observation_id": original_id,
                "kind": observation.get("kind")})
            observation["proposal_id"] = pid
            dino_ref_map[original_id] = observation["observation_id"]
            prior_ref_map.setdefault(original_id, []).append(observation["observation_id"])
        dino[str(rid)] = copy.deepcopy(dino[str(rid)])
        dino[str(rid)]["source_observations"] = [
            dino_ref_map[ref] for ref in dino[str(rid)].get("source_observations", [])
            if ref in dino_ref_map]
        final_observations[pid] = prior_rows + rows
        if not final_observations.get(pid):
            # DINO supplies real observations for every node with valid projected pixels.
            # A completely occluded node keeps only its own recognition evidence.
            raise ValueError(f"Final node {rid} has neither DINO masks nor valid RGB naming evidence")
        all_observation_ids = [row["observation_id"] for row in final_observations[pid]]
        if len(all_observation_ids) != len(set(all_observation_ids)):
            raise ValueError(f"Final observation IDs are not unique for node {rid}")
        final_semantics[pid]["evidence_refs"] = list(all_observation_ids)
        for field in ("conflict_evidence_refs", "positive_evidence_refs"):
            if field in final_semantics[pid]:
                remapped_refs = [new_ref for ref in final_semantics[pid][field]
                                 for new_ref in prior_ref_map.get(
                                     ref, observation_id_maps[pid].get(ref, [ref]))]
                final_semantics[pid][field] = [ref for ref in remapped_refs
                                               if ref in set(all_observation_ids)]
        # DINO feature references were remapped exactly once through dino_ref_map above.
    feature_records = {}
    for rid in final_ids:
        old_rid = final_to_old[rid]
        pid = f"{rid:08d}"
        if any(final_semantics[pid].get(k) != semantics[str(old_rid)].get(k)
               for k in ("name", "description", "name_status")):
            raise ValueError("Coarse finalizer must not alter semantic text inputs")
        text_feature = copy.deepcopy(features[str(old_rid)]["text"])
        text_feature["source_observations"] = list(dict.fromkeys(
            new_ref for ref in text_feature.get("source_observations", [])
            for new_ref in observation_id_maps[pid].get(ref, [])
            if new_ref in {r["observation_id"] for r in final_observations[pid]}))
        if not text_feature.get("valid") or not text_feature["source_observations"]:
            raise ValueError(f"Reused text vector for final node {rid} lost its evidence binding")
        feature_records[pid] = {"visual": dino[str(rid)], "text": text_feature}
    # Bind all final support masks and GPT evidence into the native observation manifest.
    all_assets = list(final_source.get("source_assets", [])) + [final_source["source_geometry"],
        final_source["raw_measurements"], asset(final_source_path)]
    all_assets.extend(asset(frame["rgb"]) for frame in final_source["frames"])
    for path in list(final_support_dir.rglob("*")) + list(visual_dir.rglob("*")):
        if path.is_file(): all_assets.append(asset(path))
    for rows in final_observations.values():
        for row in rows:
            for value in row.values():
                if isinstance(value, dict) and value.get("path") and value.get("sha256"):
                    all_assets.append(value)
    all_assets = _unique_assets(all_assets)
    frame_ids = [str(x["frame_id"]) for x in final_source["frames"]]
    feature_spaces = {**json.loads((native / "semantic_manifest.json").read_text()).get("feature_spaces", {}),
        visual_policy["feature_space_id"]: {**visual_policy, "modality": "visual"}}
    semantic_manifest = {"schema": "realsg_final_composition_manifest_v1", "assets": all_assets,
        "build_frame_ids": frame_ids, "feature_spaces": feature_spaces,
        "owner_partition_sha256": json_sha(final_owner.tolist()),
        "source_manifest_sha256": sha(final_source_path),
        "source_row_count": int(len(final_owner)),
        "GT_used": False, "holdout_opened": False}
    manifest_path = out / "final_semantic_manifest.json"; write_json(manifest_path, semantic_manifest)
    indices = {"r" + str(rid): np.flatnonzero(final_owner == rid).astype(np.int64) for rid in final_ids}
    index_path = out / "final_indices.npz"; np.savez_compressed(index_path, **indices)
    metadata = {"dataset": final_source["dataset"], "scan_id": final_source["scan_id"],
        "frontend": "source depth reliability -> MV3DIS -> reviewed coarse assemblies",
        "run_id": final_source["run_id"] + "/final_object_refinement", "coordinate_frame": final_source["coordinate_frame"],
        "length_unit": "m", "GT_used_for_generation": False, "source_assets": final_source.get("source_assets", [])}
    proposal_path = out / "final_proposals.json"
    write_json(proposal_path, {"schema_version": 1, "metadata": metadata,
        "source_geometry": final_source["source_geometry"], "proposal_indices": asset(index_path),
        "proposals": [{"proposal_id": f"{rid:08d}", "indices_key": "r" + str(rid), "score": 1.,
                       "provider": {"method": "final owner partition"}} for rid in final_ids]})
    features_path = out / "final_features.json"; observations_path = out / "final_observations.json"
    semantics_path = out / "final_semantics.json"
    write_json(features_path, feature_records); write_json(observations_path, final_observations)
    write_json(semantics_path, final_semantics)
    # Add all serialized semantic sidecars to the manifest dependency closure.
    semantic_manifest["assets"] += [asset(proposal_path), asset(features_path), asset(observations_path), asset(semantics_path)]
    write_json(manifest_path, semantic_manifest)
    native_out = out / "native"
    if not native_out.exists():
        export_native_frontend(proposal_path, native_out, semantics=semantics_path,
            features=features_path, observations=observations_path, policy=OwnershipPolicy(), native_readers=True)
    bind_native_semantic_manifest(native_out, manifest_path)
    with np.load(native_out / "ownership.npz", allow_pickle=False) as exported:
        exported_owner = exported["owner"].astype(np.int64, copy=False)
        export_rows = exported["export_to_source_row"].astype(np.int64, copy=False)
    native_id_map = json.loads((native_out / "id_map.json").read_text(encoding="utf-8"))
    proposal_to_native_final = {
        str(pid): int(nid)
        for pid, nid in native_id_map["proposal_to_native_id"].items()
    }
    expected_native_owner = np.zeros(len(final_owner), dtype=np.int64)
    for proposal_id, native_id in proposal_to_native_final.items():
        expected_native_owner[final_owner == int(proposal_id)] = native_id
    if (not np.array_equal(export_rows, np.arange(len(final_owner)))
            or not np.array_equal(exported_owner, expected_native_owner)):
        raise ValueError("Native exporter changed final owner/source-row mapping")
    exported_semantics = json.loads(semantics_path.read_text())
    exported_features = json.loads(features_path.read_text())
    exported_obs = json.loads(observations_path.read_text())
    if not (set(exported_features) == set(exported_semantics) == set(exported_obs)):
        raise ValueError("Final semantic, feature and observation IDs differ")
    expected_ids = {f"{rid:08d}" for rid in final_ids}
    if set(exported_features) != expected_ids:
        raise ValueError("Final sidecar keys do not match zero-padded owner proposal IDs")
    all_observation_ids = set()
    for pid, rows in exported_obs.items():
        refs = [row.get("observation_id") for row in rows]
        if any(not isinstance(ref, str) or not ref for ref in refs):
            raise ValueError(f"Final node {pid} has an invalid observation ID")
        if len(refs) != len(set(refs)) or all_observation_ids.intersection(refs):
            raise ValueError(f"Final observation IDs are duplicated for node {pid}")
        all_observation_ids.update(refs)
        if not set(exported_semantics[pid].get("evidence_refs", [])) <= set(refs):
            raise ValueError(f"Final semantic evidence is detached from node observations: {pid}")
    for pid, feature in exported_features.items():
        own_refs = {row["observation_id"] for row in exported_obs[pid]}
        for modality in ("visual", "text"):
            record = feature[modality]
            if (not record.get("valid") or len(record.get("values", [])) != 384
                    or not np.isfinite(record["values"]).all()):
                raise ValueError(f"Final node lacks a valid 384D {modality} feature: {pid}")
            refs = record.get("source_observations", [])
            if not refs or not set(refs) <= own_refs:
                raise ValueError(f"Final {modality} vector has dangling observation references: {pid}")
    plan = json.loads((native / "merge_plan.json").read_text())
    from realsg.coarse_assemblies import final_coarse_lineage
    write_json(out / "coarse_lineage.json", final_coarse_lineage(plan,old_to_final))

    audit = {"status": "complete", "final_node_count": len(final_ids),
        "source_point_count": len(final_owner), "gpt_requests": 0,
        "visual_values_reused": reused_visual, "text_values_reused": True,
        "node_isolation_applied_after_small_node_composition": False,
        "isolation": isolation_audit, "final_masks_are_from_final_owner": True,
        "input_binding_sha256": binding["binding_sha256"], "native": str(native_out)}
    write_json(out / "completion.json", audit)
    print(json.dumps({"status": "complete", "nodes": len(final_ids),
        "gpt_requests": 0,
        "native": str(native_out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
