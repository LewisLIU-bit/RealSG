"""OASIS-Map style dense patch correspondences for RealSG products.

This module implements the paper's equations (1)--(6) on selected RGB frames.
It keeps the raw directional aggregate so a candidate can later be a fine node,
a split/merge group, or a coarse node expanded to its fine support.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file
import timm

from .patch_views import pairs as pair_views
from .patch_views import views as select_views
from realsg.deployment import installed_path


MODEL_DIR = installed_path("dinov3_root", "/home/lewisliu/projects/RealSG/realsg/script/thirdparty/dinov3")
MODEL_NAME = "vit_small_patch16_dinov3"
MODEL_ID = "timm/vit_small_patch16_dinov3.lvd1689m"
PATCH = 16
DIM = 384

# These are candidate-recall thresholds. The final association still has to
# compete with all other hypotheses in the joint set-packing problem.
MIN_PATCH_SCORE = 0.50
MIN_PATCH_SIGMA = 0.025
MAX_ATOMIC_CANDIDATES_PER_NODE = 8


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _grid(shape):
    h, w = shape
    scale = min(1.0, 896.0 / max(h, w))
    return max(1, int(round(h * scale / PATCH))), max(1, int(round(w * scale / PATCH)))


def _frame_binding(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "model": MODEL_ID, "patch": PATCH, "dim": DIM}


class _Extractor:
    def __init__(self, cache):
        if timm.__version__ != "1.0.31":
            raise RuntimeError("DINOv3 patch extraction requires timm==1.0.31")
        self.cache = Path(cache).expanduser().resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load(self):
        if self.model is not None:
            return
        model_file = MODEL_DIR / "model.safetensors"
        if not model_file.is_file():
            raise FileNotFoundError("Missing DINOv3 weights: " + str(model_file))
        self.model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, dynamic_img_size=True)
        state = load_file(str(model_file), device="cpu")
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.eval().to(self.device)
        torch.set_grad_enabled(False)

    def __call__(self, path):
        path = Path(path).resolve()
        binding = _frame_binding(path)
        key = _json_sha(binding)
        cached = self.cache / (key + ".npz")
        if cached.is_file():
            with np.load(cached, allow_pickle=False) as data:
                tokens = data["tokens"].copy()
                meta = json.loads(str(data["metadata"]))
            if any(meta.get(key) != value for key, value in binding.items()) \
                    or tokens.dtype != np.float32 or tokens.ndim != 2:
                raise ValueError("DINOv3 patch cache binding mismatch: " + str(cached))
            return tokens, tuple(meta["shape"]), tuple(meta["grid"])

        self._load()
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            scale = min(1.0, 896.0 / max(height, width))
            target_w = max(PATCH, int(round(width * scale / PATCH)) * PATCH)
            target_h = max(PATCH, int(round(height * scale / PATCH)) * PATCH)
            resized = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)[None].to(self.device)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=self.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=self.device)[None, :, None, None]
        with torch.inference_mode():
            tokens = self.model.forward_features((tensor - mean) / std)
        if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[2] != DIM:
            raise RuntimeError("Unexpected DINOv3 patch shape: " + str(tuple(tokens.shape)))
        prefix = int(self.model.num_prefix_tokens)
        gh, gw = target_h // PATCH, target_w // PATCH
        tokens = tokens[0, prefix:, :].detach().float().cpu().numpy().astype(np.float32)
        if tokens.shape != (gh * gw, DIM):
            raise RuntimeError("DINOv3 grid mismatch: " + str(tokens.shape))
        tokens /= np.maximum(np.linalg.norm(tokens, axis=1, keepdims=True), 1e-8)
        binding.update(shape=[height, width], grid=[gh, gw])
        temporary = cached.with_name("." + cached.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, tokens=tokens, metadata=json.dumps(binding, sort_keys=True))
        os.replace(temporary, cached)
        return tokens, (height, width), (gh, gw)


def _corr(tokens_a, tokens_b, owners_a, owners_b):
    """Equations (1)--(4), using the union of forward and backward matches."""
    corr = np.asarray(tokens_a @ tokens_b.T, dtype=np.float32)
    forward = corr.argmax(axis=1)
    backward = corr.argmax(axis=0)
    matches = {}
    for p, q in enumerate(forward.tolist()):
        matches[p, q] = max(float(corr[p, q]), matches.get((p, q), -1.0))
    for q, p in enumerate(backward.tolist()):
        matches[p, q] = max(float(corr[p, q]), matches.get((p, q), -1.0))
    totals_a = Counter()
    totals_b = Counter()
    count = Counter()
    score = Counter()
    for (p, q), value in matches.items():
        a, b = int(owners_a[p]), int(owners_b[q])
        if a <= 0:
            continue
        totals_a[a] += 1
        if b <= 0:
            continue
        totals_b[b] += 1
        count[a, b] += 1
        score[a, b] += value
    return totals_a, totals_b, count, score, len(matches)


class PatchEvidence:
    """Aggregated equation (6) evidence, with group queries over atomic IDs."""
    def __init__(self, source_ids, target_ids):
        self.source_ids = set(map(str, source_ids))
        self.target_ids = set(map(str, target_ids))
        self.total_a = Counter()
        self.total_b = Counter()
        self.count = Counter()
        self.score = Counter()
        self.frame_pairs = 0

    def add(self, totals_a, totals_b, count, score):
        self.total_a.update({str(k): v for k, v in totals_a.items()})
        self.total_b.update({str(k): v for k, v in totals_b.items()})
        self.count.update({(str(a), str(b)): v for (a, b), v in count.items()})
        self.score.update({(str(a), str(b)): v for (a, b), v in score.items()})
        self.frame_pairs += 1

    def query(self, source_ids, target_ids):
        source_ids = [str(x).removeprefix("F") for x in source_ids]
        target_ids = [str(x).removeprefix("F") for x in target_ids]
        count = sum(self.count[a, b] for a in source_ids for b in target_ids)
        score = sum(self.score[a, b] for a in source_ids for b in target_ids)
        total_a = sum(self.total_a[a] for a in source_ids)
        total_b = sum(self.total_b[b] for b in target_ids)
        sigma_a = count / total_a if total_a else 0.0
        sigma_b = count / total_b if total_b else 0.0
        quality = score / count if count else 0.0
        return {"quality": round(float(quality), 5), "sigma_source": round(float(sigma_a), 5),
                "sigma_target": round(float(sigma_b), 5), "support": int(count),
                "frame_pairs": self.frame_pairs,
                "strong": bool(quality >= .68 and min(sigma_a, sigma_b) >= .15)}

    def atomic_candidates(self, source_ids, target_ids, top_k=MAX_ATOMIC_CANDIDATES_PER_NODE):
        rows = defaultdict(list)
        for (a, b), n in self.count.items():
            if n < 2:
                continue
            item = self.query([a], [b])
            if item["quality"] < MIN_PATCH_SCORE or min(item["sigma_source"], item["sigma_target"]) < MIN_PATCH_SIGMA:
                continue
            rows[a].append((item["quality"] * min(item["sigma_source"], item["sigma_target"]), b, item))
        result = []
        for a, values in rows.items():
            for _, b, item in sorted(values, reverse=True)[:top_k]:
                result.append(("F" + a, "F" + b, item))
        return result


def build(source, target, fine_a, fine_b, registration, cache, view_limit=16, pair_limit=24):
    """Extract selected views and aggregate dense Patch correspondences."""
    wanted_a = fine_a.ids
    wanted_b = fine_b.ids
    views_a = select_views(source, wanted_a, view_limit)
    views_b = select_views(target, wanted_b, view_limit)
    matrix = None if registration.get("matrix") is None else np.asarray(registration["matrix"])
    view_pairs = pair_views(views_a, views_b, matrix, limit=pair_limit)
    result = PatchEvidence(wanted_a, wanted_b)
    extractor = _Extractor(cache)
    for ia, ib in view_pairs:
        va, vb = views_a[ia], views_b[ib]
        tokens_a, shape_a, grid_a = extractor(va.path)
        tokens_b, shape_b, grid_b = extractor(vb.path)
        if tuple(grid_a) != tuple(va.grid) or tuple(grid_b) != tuple(vb.grid):
            raise ValueError("Patch grid does not match measured mask")
        ta, tb, count, score, _ = _corr(tokens_a, tokens_b, va.owners, vb.owners)
        result.add(ta, tb, count, score)
    return result, {"source_views": len(views_a), "target_views": len(views_b),
                    "paired_views": len(view_pairs), "cache": str(cache),
                    "model": MODEL_ID, "formula": "oasis_map_eq_1_6"}
