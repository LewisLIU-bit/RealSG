"""Signed, original-pixel CropFormer outputs; no model/evaluator/API imports.

Local IDs identify rows of ONE original image only. They are not temporal
identities. Official CropFormer outputs are already exclusive after its own
score-priority suppression, so they cannot prove absence of a common raw whole.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


CACHE_SCHEMA = "eviscene.frozen_cropformer_entities.v1"
CAPTURE_SCHEMA = "eviscene.frozen_entity_rgb_capture.v1"
CONTRACT = dict(GT_used=False, new_API_calls=0, training=False,
                original_cached_views=True)
SCORE_PROVENANCE = "official CropFormer Instances.scores, uncalibrated"
MASK_PROVENANCE = "official inference_whole_views original-pixel exclusive pred_masks"
NUMERIC_MASK_PROVENANCE = "CropFormer original-pixel exclusive pred_masks via numerical memory compatibility adapter"
NUMERIC_SCORE_PROVENANCE = "uncalibrated official CropFormer score algebra via numerical memory compatibility adapter"


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_json(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_record(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("A regular local file is required")
    return dict(path=str(path), sha256=sha_file(path))


def verified_file(record):
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise ValueError("Each input must bind an absolute path and SHA256")
    path = Path(record["path"])
    if (not path.is_absolute() or not path.is_file()
            or sha_file(path) != record["sha256"]):
        raise ValueError("Signed file changed, disappeared, or uses a relative path")
    return path


def read_capture(path):
    capture = json.loads(Path(path).read_text(encoding="utf-8"))
    if (set(capture) != {"schema", "manifest", "frames", "capture_scope", "construction_contract"}
            or capture["schema"] != CAPTURE_SCHEMA
            or capture["construction_contract"] != CONTRACT
            or capture["capture_scope"] not in {"all_original_frames", "first_original_frames_pilot"}
            or not isinstance(capture["frames"], list) or not capture["frames"]):
        raise ValueError("Explicit signed RGB-only cached-view contract required")
    verified_file(capture["manifest"])
    seen = set()
    for frame in capture["frames"]:
        if (set(frame) != {"frame_id", "rgb"}
                or not isinstance(frame["frame_id"], str) or not frame["frame_id"]
                or frame["frame_id"] in seen):
            raise ValueError("Unique opaque original frame IDs required")
        seen.add(frame["frame_id"])
        verified_file(frame["rgb"])
    return capture


def validate_arrays(masks, scores, image_shape):
    masks, scores = np.asarray(masks), np.asarray(scores)
    if (len(image_shape) != 2 or any(not isinstance(v, (int, np.integer)) or v < 1
                                   for v in image_shape)
            or masks.dtype != np.bool_ or masks.ndim != 3
            or tuple(masks.shape[1:]) != tuple(image_shape)
            or scores.dtype != np.float32 or scores.shape != (len(masks),)
            or not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1)
            or np.any(masks.sum(0, dtype=np.int64) > 1)):
        raise ValueError("Original-grid exclusive bool masks and actual finite float32 scores required")
    return masks, scores


def write_cache(destination, *, frame, model_record, runtime_record,
                masks, scores, image_shape):
    """Save EVERY official row, including empty rows; add no threshold or NMS."""
    destination = Path(destination)
    rgb = verified_file(frame["rgb"])
    if (set(frame) != {"frame_id", "rgb"}
            or not isinstance(frame["frame_id"], str) or not frame["frame_id"]):
        raise ValueError("An opaque frame ID and signed original RGB required")
    if (not isinstance(model_record, dict) or "model_signature" not in model_record
            or model_record["model_signature"] != sha_json(
                {key: value for key, value in model_record.items() if key != "model_signature"})
            or runtime_record.get("strict_checkpoint_load") is not True
            or runtime_record.get("all_parameters_frozen") is not True
            or runtime_record.get("full_model_image_forward") is not True):
        raise ValueError("Actual strictly loaded frozen image-forward provenance required")
    masks, scores = validate_arrays(masks, scores, image_shape)
    destination.mkdir(parents=True, exist_ok=False)
    data_path = destination / "entities.npz"
    np.savez_compressed(data_path,
                        packed_masks=np.packbits(masks, axis=2, bitorder="big"),
                        shape=np.asarray(masks.shape, np.int64), scores=scores,
                        local_ids=np.arange(1, len(masks) + 1, dtype=np.int32),
                        pixel_counts=masks.sum((1, 2), dtype=np.int64))
    receipt = dict(schema=CACHE_SCHEMA, complete=True, frame_id=frame["frame_id"],
                   original_rgb=frame["rgb"], image_shape=list(image_shape),
                   model_record=model_record, runtime_record=runtime_record,
                   mask_provenance=MASK_PROVENANCE, score_provenance=SCORE_PROVENANCE,
                   features=None, feature_provenance="not exported by official Instances output",
                   class_labels_consumed=False, external_threshold_or_NMS=False,
                   crop_views_are_independent_observations=False,
                   local_ids_are_temporal_identities=False,
                   can_prove_no_common_raw_whole=False,
                   construction_contract=CONTRACT, data=file_record(data_path),
                   adapter_sha256=sha_file(__file__))
    if runtime_record.get("postprocessing_mode") == "chunked_numeric":
        receipt["mask_provenance"] = NUMERIC_MASK_PROVENANCE
        receipt["score_provenance"] = NUMERIC_SCORE_PROVENANCE
    receipt["cache_signature"] = sha_json(receipt)
    (destination / "entities.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Check the RGB after output creation too; a changed input cannot be committed.
    if sha_file(rgb) != frame["rgb"]["sha256"]:
        raise ValueError("Original RGB changed during inference")
    return receipt


def read_cache(receipt_path, *, expected_rgb=None, expected_model_signature=None):
    receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    signed = {key: value for key, value in receipt.items() if key != "cache_signature"}
    if (receipt.get("schema") != CACHE_SCHEMA or receipt.get("complete") is not True
            or receipt.get("cache_signature") != sha_json(signed)
            or receipt.get("construction_contract") != CONTRACT
            or receipt.get("features") is not None
            or receipt.get("score_provenance") not in {SCORE_PROVENANCE, NUMERIC_SCORE_PROVENANCE}
            or receipt.get("mask_provenance") not in {MASK_PROVENANCE, NUMERIC_MASK_PROVENANCE}
            or receipt.get("class_labels_consumed") is not False
            or receipt.get("runtime_record", {}).get("strict_checkpoint_load") is not True
            or receipt.get("runtime_record", {}).get("all_parameters_frozen") is not True
            or receipt.get("runtime_record", {}).get("full_model_image_forward") is not True
            or receipt.get("local_ids_are_temporal_identities") is not False
            or receipt.get("can_prove_no_common_raw_whole") is not False):
        raise ValueError("Incomplete, altered or incompatible entity cache provenance")
    numeric = receipt["runtime_record"].get("postprocessing_mode") == "chunked_numeric"
    if (receipt["mask_provenance"] != (NUMERIC_MASK_PROVENANCE if numeric else MASK_PROVENANCE)
            or receipt["score_provenance"] != (NUMERIC_SCORE_PROVENANCE if numeric else SCORE_PROVENANCE)
            or (numeric and (receipt["runtime_record"].get("declared_score_maximum_ULP") != 2
                             or receipt["runtime_record"].get("NOT_bitwise_score_equivalence") is not True))):
        raise ValueError("Official/numerical compatibility output provenance differs")
    model = receipt["model_record"]
    if (model.get("model_signature") != sha_json(
            {key: value for key, value in model.items() if key != "model_signature"})
            or (expected_model_signature is not None
                and model["model_signature"] != expected_model_signature)
            or (expected_rgb is not None and receipt["original_rgb"] != expected_rgb)):
        raise ValueError("Entity cache RGB or frozen model signature differs")
    verified_file(receipt["original_rgb"])
    data_path = verified_file(receipt["data"])
    with np.load(data_path, allow_pickle=False) as saved:
        if set(saved.files) != {"packed_masks", "shape", "scores", "local_ids", "pixel_counts"}:
            raise ValueError("Unexpected entity data fields or untracked features")
        packed, shape = saved["packed_masks"], saved["shape"]
        if (shape.dtype != np.int64 or shape.shape != (3,) or np.any(shape < 0)
                or np.any(shape[1:] < 1) or packed.dtype != np.uint8
                or tuple(packed.shape) != (shape[0], shape[1], (shape[2] + 7) // 8)):
            raise ValueError("Invalid original-pixel packed mask shape")
        masks = np.unpackbits(packed, axis=2, count=int(shape[2]), bitorder="big").astype(bool)
        scores = saved["scores"].copy()
        ids, counts = saved["local_ids"].copy(), saved["pixel_counts"].copy()
    validate_arrays(masks, scores, receipt["image_shape"])
    if (ids.dtype != np.int32 or not np.array_equal(ids, np.arange(1, len(masks) + 1))
            or counts.dtype != np.int64 or counts.shape != (len(masks),)
            or not np.array_equal(counts, masks.sum((1, 2), dtype=np.int64))):
        raise ValueError("Entity row identities or pixel counts changed")
    return dict(masks=masks, scores=scores, local_ids=ids, pixel_counts=counts), receipt


def pixel_labels(masks, uv):
    """Opaque exclusive image-local IDs; zero means no model entity assigned."""
    masks, uv = np.asarray(masks), np.asarray(uv)
    if (masks.ndim != 3 or masks.dtype != np.bool_ or uv.ndim != 2 or uv.shape[1] != 2
            or not np.issubdtype(uv.dtype, np.integer) or np.any(uv < 0)
            or np.any(uv[:, 0] >= masks.shape[2]) or np.any(uv[:, 1] >= masks.shape[1])):
        raise ValueError("Original integer RGB pixels within cached mask grid required")
    membership = masks[:, uv[:, 1], uv[:, 0]]
    if np.any(membership.sum(0) > 1):
        raise ValueError("Exclusive source output expected; ambiguity must not become an ID")
    return ((np.arange(1, len(masks) + 1, dtype=np.int32)[:, None] * membership)
            .sum(0, dtype=np.int32))
