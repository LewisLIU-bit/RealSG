#!/usr/bin/env python3
"""Freeze GPT views for every frozen MV3DIS object using RGB-D owner masks."""
from __future__ import annotations
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

S = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(S))
from realsg.stage_evidence import asset, save, begin, complete
from realsg.frontend_contract import json_sha
from realsg.entity_incidence import build_measurement_support


def main():
    parser = argparse.ArgumentParser()
    for key in ("source-manifest", "owner", "policy", "output", "amg-manifest"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    source_path = Path(args.source_manifest).resolve(strict=True)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    policy = json.loads(Path(args.policy).resolve(strict=True).read_text(encoding="utf-8"))
    owner_path = Path(args.owner).resolve(strict=True)
    owner = np.load(owner_path, allow_pickle=False)
    if owner.ndim != 1 or owner.dtype.kind not in "iu" or np.any(owner < 0):
        raise ValueError("MV3DIS owner must be a nonnegative integer per-source-row vector")
    if policy.get("GT_used") is not False or policy.get("holdout_opened") is not False:
        raise ValueError("GPT view planning must be GT-free and use build frames only")
    if not isinstance(policy.get("max_target_groups"), int) or policy["max_target_groups"] < 1:
        raise ValueError("A positive per-object view-group budget is required")

    inputs = {
        "source": asset(source_path), "owner": asset(owner_path), "amg": asset(args.amg_manifest),
        "policy": asset(args.policy), "worker": asset(__file__),
        "code": [asset(S / "realsg/entity_incidence.py"),
                 asset(S / "realsg/stage_evidence.py"),asset(S / "realsg/amg_backtracking.py"),asset(S / "realsg/multiview_targets.py")],
    }
    batched = policy.get('target_response_schema') == 'coarse_names_v2'
    if batched:
        inputs['code'].append(asset(S/'realsg/coarse_names.py'))
        ids, counts = np.unique(owner, return_counts=True)
        small = ids[(ids > 0) & (counts < policy['minimum_object_points'])]
        owner[np.isin(owner, small)] = 0
        if not np.any(owner):
            raise ValueError('No region meets the coarse point threshold; no GPT requests sent')
    out, stage_key, done = begin(args.output, inputs)
    if done:
        return

    support = build_measurement_support(source_path, owner, output_dir=out / "support")
    if batched:
        from realsg.coarse_names import build_plan
        np.save(out / 'eligible_owner.npy', owner)
        build_plan(out, inputs, source, support, policy, small.tolist())
        return
    frames = {str(row["frame_id"]): row for row in source["frames"]}
    groups = support["view_groups"]["frame_to_group"]
    all_candidates, selected_views, ledger, requests = {}, {}, {}, []
    target_dir = out / "targets"
    target_dir.mkdir()

    from realsg.progress import report
    for region_index,(region_id, region) in enumerate(support["regions"].items()):
        report(region_index,len(support['regions']),'regions','view_selection')
        if int(region_id) <= 0:
            continue
        candidates = []
        for frame_id, frame_support in support["frames"].items():
            hit = np.asarray(frame_support["owner"]) == int(region_id)
            pixels = np.asarray(frame_support["pixel_index"])[hit]
            if len(pixels) < 1:
                continue
            frame = frames[frame_id]
            height, width = map(int, frame["rgb_shape"][:2])
            xs, ys = pixels % width, pixels // width
            if int(xs.max() - xs.min() + 1) < 1 or int(ys.max() - ys.min() + 1) < 1:
                continue
            source_rows = np.unique(np.asarray(frame_support["source_index"])[hit]).astype(np.int64)
            candidates.append({
                "frame_id": frame_id, "group_id": str(groups[frame_id]),
                "pixel_count": int(len(pixels)), "source_rows": source_rows.tolist(),
            })
        all_candidates[region_id] = candidates
        best_by_group = {}
        for candidate in candidates:
            group_id = candidate["group_id"]
            previous = best_by_group.get(group_id)
            if previous is None or (-candidate["pixel_count"], candidate["frame_id"]) < (
                    -previous["pixel_count"], previous["frame_id"]):
                best_by_group[group_id] = candidate
        queue = list(best_by_group.values())
        seen_rows = set()
        selected = []
        while queue and len(selected) < policy["max_target_groups"]:
            queue.sort(key=lambda row: (
                -len(set(row["source_rows"]) - seen_rows),
                -row["pixel_count"], row["frame_id"]))
            row = queue.pop(0)
            seen_rows.update(row["source_rows"])
            selected.append(row)
        selected_views[region_id] = selected
        ledger[region_id] = {
            "region_id": region_id, "region_uid": region["region_uid"],
            "source_count": int(region["source_count"]),
            "eligible_frames": len(candidates), "eligible_groups": len(best_by_group),
            "planned_views": len(selected),
            "state": "planned" if selected else "no_queryable_view",
            "source_union_coverage": len(seen_rows) / max(1, int(region["source_count"])),
        }

    selection = {
        "schema": "realsg_amg_only_owner_view_selection_v1",
        "chosen_region_ids": list(selected_views),
        "regions": ledger, "candidates": all_candidates, "selected": selected_views,
        "selection": "all positive frozen MV3DIS owners; unique camera groups; maximize new source-row coverage; fixed per-object view budget",
        "source": inputs["source"], "owner": inputs["owner"],
        "view_groups": support["view_groups"],
    }
    save(out / "selection_before_queries.json", selection)

    rgb_cache = {}
    for region_id, selected in selected_views.items():
        for rank, candidate in enumerate(selected):
            frame_id = candidate["frame_id"]
            frame = frames[frame_id]
            fs = support["frames"][frame_id]
            height, width = map(int, frame["rgb_shape"][:2])
            hit = np.asarray(fs["owner"]) == int(region_id)
            pixels = np.asarray(fs["pixel_index"])[hit]
            if not len(pixels):
                continue
            exact = np.zeros((height, width), dtype=np.uint8)
            exact.reshape(-1)[pixels] = 1
            ys, xs = np.nonzero(exact)
            pad_x = max(12, math.ceil(.12 * (int(xs.max() - xs.min() + 1))))
            pad_y = max(12, math.ceil(.12 * (int(ys.max() - ys.min() + 1))))
            x0, x1 = max(0, int(xs.min()) - pad_x), min(width, int(xs.max()) + 1 + pad_x)
            y0, y1 = max(0, int(ys.min()) - pad_y), min(height, int(ys.max()) + 1 + pad_y)
            if frame_id not in rgb_cache:
                rgb_cache[frame_id] = np.asarray(Image.open(frame["rgb"]).convert("RGB"))
            natural = rgb_cache[frame_id][y0:y1, x0:x1].copy()
            crop_mask = exact[y0:y1, x0:x1].astype(bool)
            marked = natural.copy()
            display = cv2.dilate(
                crop_mask.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            ).astype(bool)
            marked[display] = np.rint(
                .18 * marked[display] + .82 * np.array([0, 255, 255])
            ).astype(np.uint8)

            uid = json_sha({
                "stage_key": stage_key, "region_uid": support["regions"][region_id]["region_uid"],
                "frame_id": frame_id, "round": rank,
            })
            natural_path = target_dir / (uid + "_natural.png")
            marked_path = target_dir / (uid + "_marked.png")
            mask_path = target_dir / (uid + "_exact_mask.png")
            rows_path = target_dir / (uid + "_source_rows.npy")
            metadata_path = target_dir / (uid + "_support.json")
            Image.fromarray(natural).save(natural_path)
            Image.fromarray(marked).save(marked_path)
            Image.fromarray(exact * 255).save(mask_path)
            np.save(rows_path, np.asarray(candidate["source_rows"], dtype=np.int64))
            request_uid = "target_" + uid
            metadata = {
                "region_id": region_id,
                "region_uid": support["regions"][region_id]["region_uid"],
                "frame_id": frame_id, "group_id": candidate["group_id"],
                "bbox_xyxy_original": [x0, y0, x1, y1],
                "exact_mask": asset(mask_path), "source_rows": asset(rows_path),
                "sample_count": int(len(pixels)),
                "display_dilation_radius": 3,
                "display_dilation_is_measurement": False,
                "mask_source": "raw RGB-D source pixel to frozen MV3DIS owner projection",
            }
            save(metadata_path, metadata)
            row = {
                "target_uid": request_uid,
                "region_id": region_id,
                "region_uid": metadata["region_uid"],
                "frame_id": frame_id, "group_id": candidate["group_id"],
                "round": rank, "name_eligible": True,
                "observation_kind": "amg_only_projected_owner_region",
                "source_rows": candidate["source_rows"],
                "bbox_xyxy": [x0, y0, x1, y1],
                "rgb": asset(frame["rgb"]),
                "mask": asset(mask_path),
                "images": [asset(natural_path), asset(marked_path)],
                "target_support": asset(metadata_path),
                "candidate_categories": [],
                "aligned_evidence": [],
            }
            requests.append(row)

    from realsg.amg_backtracking import attach_candidates
    attach_candidates(requests,support,json.loads(Path(args.amg_manifest).read_text()),out/'internal_candidates')
    from realsg.multiview_targets import bundle_views
    requests=bundle_views(requests)
    plan = {
        "schema": "realsg_multiview_region_plan_v1",
        "source": inputs["source"], "partition": inputs["owner"],
        "support": asset(out / "support/support_manifest.json"),
        "groups": support["view_groups"],
        "selection": asset(out / "selection_before_queries.json"),
        "policy": inputs["policy"],
        "prompt": asset(policy["target_prompt"]),
        "requests": requests, "all_region_ledger": ledger,
        "max_requests": len(requests), "max_attempts": int(policy["max_api_attempts"]) * len(requests),
        "scope": "all frozen MV3DIS object owners; direct RGB-D visible-owner masks; no first-pass scene tags or named-mask fusion",
        "GT_used": False, "holdout_opened": False,
    }
    save(out / "query_plan.json", plan)
    complete(out, inputs, regions=len(ledger),
             selected_regions=sum(bool(rows) for rows in selected_views.values()),
             requests=len(requests), GT_used=False, holdout_opened=False)
    print(json.dumps({"regions": len(ledger),
                      "queryable_regions": sum(bool(rows) for rows in selected_views.values()),
                      "requests": len(requests),
                      "no_queryable_view": sum(not rows for rows in selected_views.values())}), flush=True)


if __name__ == "__main__":
    main()
