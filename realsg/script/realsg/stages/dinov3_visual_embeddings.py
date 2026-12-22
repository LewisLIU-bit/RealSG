#!/usr/bin/env python3
"""Pool DINOv3 patch features through exact RGB-D visible owner masks."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import tempfile
import re
import stat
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
from realsg.deployment import installed_path


MODEL_DIR = installed_path('dinov3_root', '/home/lewisliu/models/dinov3_timm_vits16')
MODEL_ID = "timm/vit_small_patch16_dinov3.lvd1689m"
MODEL_NAME = "vit_small_patch16_dinov3"
PATCH = 16
DIM = 384
PATCH_CACHE_MAX_BYTES = 256 * 1024 * 1024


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


def trim_patch_cache(cache, *, maximum_bytes=PATCH_CACHE_MAX_BYTES):
    """Bound only recomputable RGB tokens; never traverse/delete outside cache."""
    cache=Path(cache)
    if cache.is_symlink(): raise ContractError("DINO cache root cannot be a symlink")
    cache=cache.resolve(strict=True)
    entries=[]
    for path in cache.iterdir():
        if not re.fullmatch(r"[0-9a-f]{64}\.npz",path.name): continue
        info=path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ContractError("DINO cache entry must be a regular file")
        entries.append((info.st_mtime_ns,path,info.st_size,info.st_ino))
    total=sum(row[2] for row in entries)
    for _,path,size,inode in sorted(entries):
        if total<=maximum_bytes: break
        info=path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_ino!=inode or info.st_size!=size):
            raise ContractError("DINO cache changed during eviction")
        record={"path":str(path),"bytes":size,"sha256":sha256_file(path),
                "purpose":"recomputable DINO RGB patch work cache",
                "action":"evict least recently used; recompute on demand","migration":None}
        with (cache/"evictions.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(record)+"\n")
        path.unlink();total-=size
    return total


def cached_patch_record(cache, binding, compute):
    """One lossless float32 frame at a time; ownership never enters this cache."""
    key = json_sha(binding)
    cache = Path(cache)
    if cache.is_symlink(): raise ContractError("DINO cache root cannot be a symlink")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (key + ".npz")
    if path.is_symlink(): raise ContractError("DINO cache entry cannot be a symlink")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata"]))
            tokens = z["tokens"].copy()
        if metadata.get("binding") != binding:
            raise ContractError("DINO patch cache binding mismatch")
        record = metadata["record"]
        if (tokens.dtype != np.float32 or tokens.shape != (record["grid_h"] * record["grid_w"], DIM)
                or not np.isfinite(tokens).all()
                or hashlib.sha256(tokens.tobytes()).hexdigest() != metadata["token_sha256"]):
            raise ContractError("DINO patch cache tokens changed")
        os.utime(path,None)
        trim_patch_cache(cache)
        return {**record, "tokens": tokens}, True
    record = compute()
    tokens = record["tokens"]
    if (tokens.dtype != np.float32 or tokens.shape != (record["grid_h"] * record["grid_w"], DIM)
            or not np.isfinite(tokens).all()):
        raise ContractError("Invalid computed DINO patch grid")
    metadata = {"binding": binding, "record": {k:v for k,v in record.items() if k != "tokens"},
                "token_sha256": hashlib.sha256(tokens.tobytes()).hexdigest()}
    fd, temporary = tempfile.mkstemp(prefix=".patch-", suffix=".npz", dir=cache)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, tokens=tokens, metadata=json.dumps(metadata, sort_keys=True))
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    trim_patch_cache(cache)
    return record, False


def support_signatures(support):
    """Identity-independent fingerprints of exact per-frame pooling inputs."""
    hashes = {}
    for fid, row in sorted(support['frames'].items()):
        labels = np.asarray(row['owner']); pixels = np.asarray(row['pixel_index'], dtype='<i8')
        order = np.argsort(labels, kind='stable')
        ids, starts, sizes = np.unique(labels[order], return_index=True, return_counts=True)
        for rid, start, size in zip(ids, starts, sizes):
            if rid <= 0: continue
            h = hashes.setdefault(str(rid), hashlib.sha256())
            h.update(json.dumps([fid, support['view_groups']['frame_to_group'][fid], int(size)]).encode())
            h.update(pixels[order[start:start+size]].tobytes())
    return {rid:h.hexdigest() for rid,h in hashes.items()}


def reuse_unchanged(prior, signatures, inputs, images, runtime):
    if not prior:return {},{},0
    previous = json.loads(prior.read_text())
    if (previous.get('runtime') != runtime or previous.get('rgb_inputs') != images or
            any(previous['inputs'][k]['sha256'] != inputs[k]['sha256'] for k in ('weights','model_config','worker'))):
        return {},{},0
    for key in ('features','observations'):
        ref = previous[key]
        if sha256_file(ref['path']) != ref['sha256']:raise ContractError('Changed prior visual '+key)
    features = json.loads(Path(previous['features']['path']).read_text())
    observations = json.loads(Path(previous['observations']['path']).read_text())
    by_signature = {v:k for k,v in previous.get('support_signatures',{}).items()}
    reused, rows = {}, {}
    for rid, signature in signatures.items():
        old = by_signature.get(signature)
        if old is None:continue
        reused[rid] = features[old]
        rows[rid] = [{**r,'proposal_id':rid} for r in observations[old]]
    return reused, rows, previous['policy']['prefix_tokens_excluded']


def group_patch_pixels(owners, patch_ids, patch_count):
    """Return the same lexicographic (owner, patch) order as unique(axis=0)."""
    if patch_count <= 0 or owners.shape != patch_ids.shape:
        raise ValueError("Invalid DINO patch grid")
    if not len(owners):
        return np.empty((0, 2), np.int64), np.empty(0, np.intp)
    if owners.min() <= 0 or patch_ids.min() < 0 or patch_ids.max() >= patch_count:
        raise ValueError("DINO pixel outside owner or patch domain")
    # Fall back to two columns if even the last patch could overflow int64.
    if int(owners.max()) > (np.iinfo(np.int64).max - (patch_count - 1)) // patch_count:
        return np.unique(np.column_stack((owners, patch_ids)), axis=0, return_counts=True)
    codes = owners.astype(np.int64, copy=False) * patch_count + patch_ids
    unique, counts = np.unique(codes, return_counts=True)
    return np.column_stack(np.divmod(unique, patch_count)), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--support-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reuse-visual", type=Path)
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
    if args.reuse_visual:
        stage_inputs['reuse_visual'] = asset(args.reuse_visual)
    out, _, done = begin(args.output, stage_inputs)
    if done:
        return
    # Load the model only for an uncached RGB frame; pooling still runs per owner.
    model = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime = {"torch": torch.__version__, "timm": timm.__version__, "numpy": np.__version__,
               "pillow": Image.__version__, "device": str(device),
               "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "threads": torch.get_num_threads(), "dtype": "float32", "autocast": False,
               "cudnn_benchmark":torch.backends.cudnn.benchmark,
               "cudnn_deterministic":torch.backends.cudnn.deterministic,
               "deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
               "cublas_workspace_config":os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
               "sdp_flash":torch.backends.cuda.flash_sdp_enabled(),
               "sdp_math":torch.backends.cuda.math_sdp_enabled(),
               "sdp_mem_efficient":torch.backends.cuda.mem_efficient_sdp_enabled(),
               "float32_matmul_precision": torch.get_float32_matmul_precision(),
               "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
               "cudnn_tf32": torch.backends.cudnn.allow_tf32}
    cache = os.environ.get("REALSG_DINO_PATCH_CACHE", str(out.parent / "dino_patch_cache"))
    reused_frames = computed_frames = 0

    def compute_frame(rgb_path):
        nonlocal model
        if model is None:
            model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, dynamic_img_size=True)
            state = load_file(str(model_file), device="cpu")
            model.load_state_dict(state, strict=True)
            del state
            model.eval().to(device)
            torch.set_grad_enabled(False)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device)[None,:,None,None]
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device)[None,:,None,None]
        image = Image.open(rgb_path).convert("RGB")
        width, height = image.size
        scale = min(1.0, 896.0 / max(width, height))
        target_w = max(PATCH, int(round((width * scale) / PATCH)) * PATCH)
        target_h = max(PATCH, int(round((height * scale) / PATCH)) * PATCH)
        resized = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32) / 255.
        tensor = torch.from_numpy(array).permute(2,0,1)[None].to(device)
        tensor = (tensor - mean) / std
        with torch.inference_mode():
            tokens = model.forward_features(tensor)
        if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[2] != DIM:
            raise ContractError("Unexpected DINOv3 forward_features shape: " + str(tuple(tokens.shape)))
        prefix = int(model.num_prefix_tokens)
        if prefix < 1: raise ContractError("DINOv3 model did not declare prefix tokens")
        gh, gw = target_h // PATCH, target_w // PATCH
        patch_tokens = tokens[0,prefix:,:]
        if patch_tokens.shape[0] != gh * gw:
            raise ContractError("DINOv3 patch token grid differs from resized RGB")
        return {"tokens":patch_tokens.detach().float().cpu().numpy().astype(np.float32),
                "width":width,"height":height,"target_w":target_w,"target_h":target_h,
                "grid_w":gw,"grid_h":gh,"prefix":prefix,"rgb_sha256":sha256_file(rgb_path)}

    frames = {str(row["frame_id"]): row for row in source["frames"]}
    frame_groups = support["view_groups"]["frame_to_group"]
    contributions = {str(region_id): [] for region_id in ids}
    mask_dir = out / "projected_masks"
    mask_dir.mkdir()
    frame_ledger = []
    signatures = support_signatures(support)
    rgb_inputs = {fid:[sha256_file(frame['rgb']),frame['rgb_shape']] for fid,frame in frames.items()}
    reused_features, reused_obs, prefix = reuse_unchanged(args.reuse_visual, signatures, stage_inputs, rgb_inputs, runtime)
    reused_ids = np.asarray([int(rid) for rid in reused_features], dtype=np.int64)
    region_observations = {str(region_id): reused_obs.get(str(region_id),[]) for region_id in ids}

    from realsg.progress import report
    for frame_index,frame_id in enumerate([str(row["frame_id"]) for row in source["frames"]]):
        report(frame_index,len(source['frames']),'frames','DINO_pooling')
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

        all_counts = None
        if reused_features:
            ids_in_frame, sizes_in_frame = np.unique(visible_owner, return_counts=True)
            all_counts = {str(i):int(n) for i,n in zip(ids_in_frame, sizes_in_frame)}
            needed = ~np.isin(visible_owner, reused_ids)
            if not needed.any():
                frame_ledger.append({'frame_id':frame_id,'rgb':asset(frame['rgb']),
                    'projected_owner_mask':mask_asset,'state':'reused_exact_support',
                    'visible_object_pixels':int(len(pixel_index)), 'region_visible_pixel_counts':all_counts,
                    'projected_region_count':len(all_counts)})
                continue
            pixel_index, visible_owner = pixel_index[needed], visible_owner[needed]
        rgb_path = Path(frame["rgb"]).expanduser().resolve(strict=True)
        patch_binding = {"schema":"dinov3_rgb_patch_v1", "rgb_sha256":sha256_file(rgb_path),
                         "weights_sha256":assets["weights"]["sha256"],
                         "config_sha256":assets["config"]["sha256"],
                         "implementation_sha256":stage_inputs["worker"]["sha256"],
                         "model":MODEL_NAME,"runtime":runtime,
                         "preprocessing":"RGB bicubic <=896 nearest multiple16 ImageNet float32"}
        record, reused = cached_patch_record(cache, patch_binding, lambda: compute_frame(rgb_path))
        reused_frames += int(reused); computed_frames += int(not reused)
        prefix = record["prefix"]
        if record["height"] * record["width"] <= int(pixel_index.max()):
            raise ContractError("Projected owner mask pixel lies outside its RGB frame")

        xs = pixel_index % record["width"]
        ys = pixel_index // record["width"]
        patch_x = np.floor((xs + .5) * record["target_w"] / record["width"] / PATCH).astype(np.int64)
        patch_y = np.floor((ys + .5) * record["target_h"] / record["height"] / PATCH).astype(np.int64)
        patch_x = np.clip(patch_x, 0, record["grid_w"] - 1)
        patch_y = np.clip(patch_y, 0, record["grid_h"] - 1)
        patch_id = patch_y * record["grid_w"] + patch_x
        unique, counts = group_patch_pixels(
            visible_owner, patch_id, record["grid_h"] * record["grid_w"])
        token_rows = record["tokens"]
        unit_tokens = token_rows / np.maximum(np.linalg.norm(token_rows, axis=1, keepdims=True), 1e-8)

        region_pixel_count = all_counts or {}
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
            "state": "pooled", "visible_object_pixels": sum(region_pixel_count.values()),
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
        if str(region_id) in reused_features:
            features[str(region_id)] = reused_features[str(region_id)]
            continue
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
        "support_signatures": signatures, "rgb_inputs": rgb_inputs, "runtime": runtime,
        "reused_exact_regions": sorted(reused_features),
        "patch_cache": {"reused_frames":reused_frames,"computed_frames":computed_frames,"maximum_bytes":PATCH_CACHE_MAX_BYTES,"eviction":"least_recently_used_recompute","delivered":False},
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
