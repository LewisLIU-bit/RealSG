#!/usr/bin/env python3
"""Pool DINOv3 patch features through exact RGB-D visible owner masks."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file
import timm

S = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(S))
from realsg.entity_incidence import load_measurement_support
from realsg.frontend_contract import json_sha
from realsg.graph_contract import ContractError, sha256_file
from realsg.stage_evidence import begin, complete


MODEL_DIR = Path("/home/lewisliu/models/dinov3_timm_vits16")
MODEL_ID = "timm/vit_small_patch16_dinov3.lvd1689m"
MODEL_NAME = "vit_small_patch16_dinov3"
PATCH = 16
DIM = 384


def asset(path):
    p = Path(path).expanduser().resolve(strict=True)
    return {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def normalize(value):
    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(value).all() or not math.isfinite(norm) or norm <= 1e-8:
        raise ContractError("DINOv3 produced a nonfinite or zero feature")
    return value / norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--support-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_path = Path(args.source_manifest).expanduser().resolve(strict=True)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    owner_path = Path(args.owner).expanduser().resolve(strict=True)
    owner = np.load(owner_path, allow_pickle=False)
    if owner.ndim != 1 or owner.dtype.kind not in "iu" or np.any(owner < 0):
        raise ContractError("MV3DIS owner must be a nonnegative integer per-source-row vector")
    ids = sorted(int(x) for x in np.unique(owner) if int(x) > 0)
    if not ids:
        raise ContractError("No positive MV3DIS object nodes")

    support_path = Path(args.support_manifest).expanduser().resolve(strict=True)
    support = load_measurement_support(support_path)
    if support["source_manifest_sha256"] != sha256_file(source_path):
        raise ContractError("Projected masks belong to another source manifest")
    if support["owner_partition_sha256"] != json_sha(owner.astype(np.int64).tolist()):
        raise ContractError("Projected masks belong to another frozen MV3DIS owner")
    if support["source_row_count"] != len(owner):
        raise ContractError("Source support and MV3DIS owner lengths differ")

    SUPPORTED_TIMM = "1.0.31"
    if timm.__version__ != SUPPORTED_TIMM:
        raise ContractError("DINOv3 feature extraction requires timm==" + SUPPORTED_TIMM)
    model_file = MODEL_DIR / "model.safetensors"
    config_file = MODEL_DIR / "config.json"
    license_file = MODEL_DIR / "LICENSE.md"
    assets = {"weights": asset(model_file), "config": asset(config_file),
              "license": asset(license_file)}
    stage_inputs = {
        "source_manifest": asset(source_path), "owner": asset(owner_path),
        "support_manifest": asset(support_path), "weights": assets["weights"],
        "model_config": assets["config"], "model_license": assets["license"],
        "worker": asset(__file__),
    }
    out, _, done = begin(args.output, stage_inputs)
    if done:
        return
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, dynamic_img_size=True)
    state = load_file(str(model_file), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    torch.set_grad_enabled(False)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device)[None, :, None, None]
    prefix = int(model.num_prefix_tokens)
    if prefix < 1:
        raise ContractError("DINOv3 model did not declare prefix tokens")

    frames = {str(row["frame_id"]): row for row in source["frames"]}
    frame_groups = support["view_groups"]["frame_to_group"]
    contributions = {str(region_id): [] for region_id in ids}
    mask_dir = out / "projected_masks"
    mask_dir.mkdir()
    frame_ledger = []
    region_observations = {str(region_id): [] for region_id in ids}

    for frame_id in [str(row["frame_id"]) for row in source["frames"]]:
        frame = frames[frame_id]
        support_frame = support["frames"][frame_id]
        pixel_index = np.asarray(support_frame["pixel_index"], dtype=np.int64)
        visible_owner = np.asarray(support_frame["owner"], dtype=np.int64)
        if pixel_index.shape != visible_owner.shape:
            raise ContractError("Visible mask pixels and owners differ in length")
        height, width = map(int, frame["rgb_shape"][:2])
        if np.any(pixel_index < 0) or np.any(pixel_index >= height * width):
            raise ContractError("Projected owner mask pixel is outside its RGB frame")
        if len(np.unique(pixel_index)) != len(pixel_index):
            raise ContractError("Projected owner support contains duplicate RGB pixels")
        owner_map = np.zeros((height, width), dtype=np.int32)
        owner_map.reshape(-1)[pixel_index] = visible_owner.astype(np.int32)
        mask_path = mask_dir / (frame_id + ".npz")
        np.savez_compressed(mask_path, owner_map=owner_map)
        mask_asset = asset(mask_path)
        visible = visible_owner > 0
        visible_owner = visible_owner[visible]
        pixel_index = pixel_index[visible]
        if not len(pixel_index):
            frame_ledger.append({"frame_id": frame_id, "rgb": asset(frame["rgb"]),
                                 "projected_owner_mask": mask_asset,
                                 "state": "no_visible_object_pixels",
                                 "visible_object_pixels": 0})
            continue

        rgb_path = Path(frame["rgb"]).expanduser().resolve(strict=True)
        image = Image.open(rgb_path).convert("RGB")
        width, height = image.size
        scale = min(1.0, 896.0 / max(width, height))
        target_w = max(PATCH, int(round((width * scale) / PATCH)) * PATCH)
        target_h = max(PATCH, int(round((height * scale) / PATCH)) * PATCH)
        resized = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32) / 255.
        tensor = torch.from_numpy(array).permute(2, 0, 1)[None].to(device)
        tensor = (tensor - mean) / std
        with torch.inference_mode():
            tokens = model.forward_features(tensor)
        if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[2] != DIM:
            raise ContractError("Unexpected DINOv3 forward_features shape: " + str(tuple(tokens.shape)))
        gh, gw = target_h // PATCH, target_w // PATCH
        patch_tokens = tokens[0, prefix:, :]
        if patch_tokens.shape[0] != gh * gw:
            raise ContractError("DINOv3 patch token grid differs from resized RGB")
        record = {
            "tokens": patch_tokens.detach().float().cpu().numpy().astype(np.float32),
            "width": width, "height": height, "target_w": target_w, "target_h": target_h,
            "grid_w": gw, "grid_h": gh, "rgb_sha256": sha256_file(rgb_path),
        }
        del image, resized, array, tensor, tokens, patch_tokens
        if record["height"] * record["width"] <= int(pixel_index.max()):
            raise ContractError("Projected owner mask pixel lies outside its RGB frame")

        xs = pixel_index % record["width"]
        ys = pixel_index // record["width"]
        patch_x = np.floor((xs + .5) * record["target_w"] / record["width"] / PATCH).astype(np.int64)
        patch_y = np.floor((ys + .5) * record["target_h"] / record["height"] / PATCH).astype(np.int64)
        patch_x = np.clip(patch_x, 0, record["grid_w"] - 1)
        patch_y = np.clip(patch_y, 0, record["grid_h"] - 1)
        patch_id = patch_y * record["grid_w"] + patch_x
        keys = np.column_stack((visible_owner, patch_id))
        unique, counts = np.unique(keys, axis=0, return_counts=True)
        token_rows = record["tokens"]
        unit_tokens = token_rows / np.maximum(np.linalg.norm(token_rows, axis=1, keepdims=True), 1e-8)

        region_pixel_count = {}
        for region_id in np.unique(unique[:, 0]):
            region_id = int(region_id)
            selected = unique[:, 0] == region_id
            if not np.any(selected):
                continue
            token_ids = unique[selected, 1]
            pixel_weights = counts[selected].astype(np.float64)
            vector = np.average(unit_tokens[token_ids].astype(np.float64), axis=0, weights=pixel_weights)
            vector = normalize(vector)
            region_pixels = int(pixel_weights.sum())
            observation_id = "dino_" + json_sha({
                "source": support["source_manifest_sha256"],
                "owner": support["owner_partition_sha256"],
                "region_id": region_id, "frame_id": frame_id,
                "rgb_sha256": record["rgb_sha256"], "pixel_count": region_pixels,
                "patch_ids": token_ids.tolist(),
            })
            contributions[str(region_id)].append({
                "frame_id": frame_id, "group_id": str(frame_groups[frame_id]),
                "rgb": str(rgb_path), "rgb_sha256": record["rgb_sha256"],
                "observation_id": observation_id, "visible_pixel_count": region_pixels,
                "patch_count": int(len(token_ids)), "values": vector.astype(np.float32).tolist(),
            })
            region_observations[str(region_id)].append({
                "observation_id": observation_id, "proposal_id": str(region_id),
                "frame_id": frame_id, "rgb": str(rgb_path),
                "rgb_sha256": record["rgb_sha256"],
                "kind": "dinov3_visible_owner_mask_feature",
                "visible_pixel_count": region_pixels, "patch_count": int(len(token_ids)),
            })
            region_pixel_count[str(region_id)] = region_pixels

        frame_ledger.append({
            "frame_id": frame_id, "rgb": asset(rgb_path),
            "projected_owner_mask": mask_asset,
            "state": "pooled", "visible_object_pixels": int(len(pixel_index)),
            "projected_region_count": len(region_pixel_count),
            "region_visible_pixel_counts": region_pixel_count,
            "resize": {"from_wh": [record["width"], record["height"]],
                       "to_wh": [record["target_w"], record["target_h"]],
                       "patch_size": PATCH, "grid_wh": [record["grid_w"], record["grid_h"]]},
        })
        print(json.dumps({"frame_id": frame_id, "regions": len(region_pixel_count),
                          "visible_object_pixels": int(len(pixel_index))}), flush=True)
        del record, token_rows, unit_tokens, unique, counts, keys

    policy = {
        "model": MODEL_ID, "weights_sha256": assets["weights"]["sha256"],
        "timm_version": timm.__version__, "dimension": DIM, "patch_size": PATCH,
        "prefix_tokens_excluded": prefix,
        "preprocessing": "original RGB; bicubic resize preserving aspect ratio with long side at most 896 and dimensions rounded to multiples of 16; ImageNet mean/std",
        "pooling": "unit patch tokens weighted by exact visible RGB pixels per frozen MV3DIS owner; unit per-view; one equal contribution per camera-anchor view group; final L2",
        "visibility": "raw RGB-D pixel correspondence; first-surface measured-depth support; conflicting owner pixels excluded",
        "feature_space_id": "dinov3_vits16_lvd1689m_384:" + json_sha({
            "model": MODEL_ID, "weights_sha256": assets["weights"]["sha256"],
            "preprocessing": "RGB aspect-preserving bicubic long side <=896, dimensions rounded to multiples of 16, ImageNet normalization",
            "pooling": "visible-owner-mask pixel-weighted patches, balanced view groups, L2",
        }),
    }
    features = {}
    missing = []
    for region_id in ids:
        rows = contributions[str(region_id)]
        group_rows = {}
        for row in rows:
            group_rows.setdefault(row["group_id"], []).append(row)
        group_vectors = []
        group_refs = []
        group_support = []
        for group_id in sorted(group_rows):
            values = np.asarray([row["values"] for row in group_rows[group_id]], dtype=np.float64)
            group_vector = normalize(values.mean(axis=0))
            group_vectors.append(group_vector)
            group_refs.extend(row["observation_id"] for row in group_rows[group_id])
            group_support.append({
                "group_id": group_id,
                "frame_ids": [row["frame_id"] for row in group_rows[group_id]],
                "visible_pixel_count": sum(row["visible_pixel_count"] for row in group_rows[group_id]),
                "patch_count": sum(row["patch_count"] for row in group_rows[group_id]),
            })
        if not group_vectors:
            missing.append(region_id)
            continue
        pooled = normalize(np.mean(group_vectors, axis=0))
        features[str(region_id)] = {
            "valid": True, "values": pooled.astype(np.float32).tolist(),
            "feature_space_id": policy["feature_space_id"], "dimensions": DIM,
            "source_observations": group_refs,
            "provenance": {
                "model": policy["model"], "weights_sha256": policy["weights_sha256"],
                "preprocessing": policy["preprocessing"], "pooling": policy["pooling"],
            },
            "visible_view_groups": group_support,
            "visible_pixel_count": sum(x["visible_pixel_count"] for x in group_support),
            "patch_count": sum(x["patch_count"] for x in group_support),
        }
    if missing:
        raise ContractError("DINOv3 has no visible RGB-D mask support for object IDs: " +
                            ", ".join(map(str, missing)))

    write_json(out / "features.json", features)
    write_json(out / "observations.json", region_observations)
    visual_manifest = {
        "schema": "realsg_dinov3_visible_owner_features_v1",
        "policy": policy, "frames": frame_ledger,
        "inputs": stage_inputs, "source_manifest_sha256": sha256_file(source_path),
        "owner_sha256": sha256_file(owner_path),
        "support_manifest_sha256": sha256_file(support_path),
        "region_count": len(ids), "valid_region_count": len(features),
        "all_objects_have_visual_vectors": len(features) == len(ids),
        "features": asset(out / "features.json"),
        "observations": asset(out / "observations.json"),
        "projected_masks": [asset(path) for path in sorted(mask_dir.glob("*.npz"))],
        "GT_used": False, "holdout_opened": False,
    }
    write_json(out / "visual_manifest.json", visual_manifest)
    complete(out, stage_inputs, region_count=len(ids), valid_region_count=len(features),
             all_objects_have_visual_vectors=True, GT_used=False, holdout_opened=False)
    print(json.dumps({"status": "complete", "regions": len(ids),
                      "visual_vectors": len(features),
                      "feature_space_id": policy["feature_space_id"]}), flush=True)


if __name__ == "__main__":
    main()
