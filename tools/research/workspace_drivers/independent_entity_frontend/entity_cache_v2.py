"""Explicit v2 full-shape bool cache contract; v1 is never relabeled or read here."""

import json
from pathlib import Path

import numpy as np

from entity_cache import CONTRACT, file_record, sha_file, sha_json, validate_arrays, verified_file


SCHEMA = "eviscene.frozen_cropformer_entities.v2"
POLICY = "official_full_query_shape_bool_memory_adapter"
MASK_SOURCE = "full-query original-pixel CropFormer bool memory adapter; final float32 masks"
SCORE_SOURCE = "uncalibrated official full-query CropFormer score algebra; real-subset bitwise guard"


def write_cache(destination, *, frame, model_record, runtime_record, masks, scores, image_shape):
    verified_file(frame["rgb"])
    if (model_record.get("backend_policy") != POLICY
            or model_record.get("model_signature") != sha_json(
                {key: value for key, value in model_record.items() if key != "model_signature"})
            or runtime_record.get("strict_checkpoint_load") is not True
            or runtime_record.get("all_parameters_frozen") is not True
            or runtime_record.get("full_model_image_forward") is not True
            or runtime_record.get("postprocessing_mode") != POLICY
            or runtime_record.get("actual_intermediate_guard", {}).get("all_fields_bitwise_equal") is not True):
        raise ValueError("Actual frozen full-shape v2 forward and exact real-subset guard required")
    masks, scores = validate_arrays(masks, scores, image_shape)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    data_path = destination / "entities.npz"
    np.savez_compressed(data_path, packed_masks=np.packbits(masks, axis=2, bitorder="big"),
                        shape=np.asarray(masks.shape, np.int64), scores=scores,
                        local_ids=np.arange(1, len(masks) + 1, dtype=np.int32),
                        pixel_counts=masks.sum((1, 2), dtype=np.int64))
    receipt = dict(schema=SCHEMA, complete=True, frame_id=frame["frame_id"],
                   original_rgb=frame["rgb"], image_shape=list(image_shape),
                   model_record=model_record, runtime_record=runtime_record,
                   mask_provenance=MASK_SOURCE, score_provenance=SCORE_SOURCE,
                   features=None, feature_provenance="not exported by official Instances output",
                   class_labels_consumed=False, external_threshold_or_NMS=False,
                   crop_views_are_independent_observations=False,
                   local_ids_are_temporal_identities=False, can_prove_no_common_raw_whole=False,
                   v1_cache_relabelled=False, real_guard_scope="four actual queries; full-frame output separately validated",
                   construction_contract=CONTRACT, data=file_record(data_path),
                   cache_adapter=file_record(__file__))
    receipt["cache_signature"] = sha_json(receipt)
    verified_file(frame["rgb"])
    (destination / "entities.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def read_cache(path, *, expected_rgb=None, expected_model_signature=None):
    receipt = json.loads(Path(path).read_text())
    if (receipt.get("schema") != SCHEMA or receipt.get("complete") is not True
            or receipt.get("cache_signature") != sha_json(
                {key: value for key, value in receipt.items() if key != "cache_signature"})
            or receipt.get("mask_provenance") != MASK_SOURCE
            or receipt.get("score_provenance") != SCORE_SOURCE
            or receipt.get("features") is not None
            or receipt.get("v1_cache_relabelled") is not False
            or receipt.get("construction_contract") != CONTRACT):
        raise ValueError("Only complete signed v2 cache provenance is accepted")
    model = receipt["model_record"]
    runtime = receipt["runtime_record"]
    if (model.get("backend_policy") != POLICY
            or model.get("model_signature") != sha_json({key: value for key, value in model.items() if key != "model_signature"})
            or any(runtime.get(key) is not True for key in
                   ["strict_checkpoint_load", "all_parameters_frozen", "full_model_image_forward"])
            or runtime.get("actual_intermediate_guard", {}).get("all_fields_bitwise_equal") is not True
            or (expected_model_signature is not None and model["model_signature"] != expected_model_signature)
            or (expected_rgb is not None and receipt["original_rgb"] != expected_rgb)):
        raise ValueError("Frozen v2 model/actual guard/RGB binding differs")
    verified_file(receipt["original_rgb"])
    with np.load(verified_file(receipt["data"]), allow_pickle=False) as saved:
        if set(saved.files) != {"packed_masks", "shape", "scores", "local_ids", "pixel_counts"}:
            raise ValueError("Unexpected v2 entity tensor fields")
        packed, shape = saved["packed_masks"], saved["shape"]
        if (shape.dtype != np.int64 or shape.shape != (3,) or np.any(shape < 0)
                or np.any(shape[1:] < 1) or packed.dtype != np.uint8
                or tuple(packed.shape) != (shape[0], shape[1], (shape[2] + 7) // 8)):
            raise ValueError("Original-pixel v2 mask shape differs")
        masks = np.unpackbits(packed, axis=2, count=int(shape[2]), bitorder="big").astype(bool)
        scores, ids, counts = saved["scores"].copy(), saved["local_ids"].copy(), saved["pixel_counts"].copy()
    validate_arrays(masks, scores, receipt["image_shape"])
    if (ids.dtype != np.int32 or not np.array_equal(ids, np.arange(1, len(masks) + 1))
            or counts.dtype != np.int64 or not np.array_equal(counts, masks.sum((1, 2), dtype=np.int64))):
        raise ValueError("V2 source rows/counts changed")
    return dict(masks=masks, scores=scores, local_ids=ids, pixel_counts=counts), receipt
