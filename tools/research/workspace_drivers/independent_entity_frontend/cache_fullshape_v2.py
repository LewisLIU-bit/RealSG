"""Isolated frozen full-shape bool runner with explicit v2-only provenance.

Never mutates or resumes v1 outputs. Resize/crops/checkpoint/float32 and official
prediction algebra are unchanged. Every new frame must pass a strict actual
four-query mask/score/class/dtype comparison before its v2 output is accepted.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

from cache_frozen_cropformer import ENVIRONMENT, describe_model, gpu_lock, verify_model
from entity_cache import CONTRACT, file_record, read_capture as read_v1_capture, sha_json, verified_file
from entity_cache_v2 import POLICY, read_cache, write_cache


HERE = Path(__file__).resolve().parent
CAPTURE_SCHEMA = "eviscene.frozen_entity_rgb_capture.v2"
INDEX_SCHEMA = "eviscene.frozen_cropformer_cache_index.v2"


def descriptor():
    model = describe_model()
    model.update(backend_policy=POLICY, original_preprocessing_and_postprocessing=False,
                 original_preprocessing=True, full_query_interpolation_sigmoid_reduction_shapes=True,
                 score_guard="actual four-query masks/scores/classes/dtype bitwise, zero tolerance",
                 output_memory_adapter=file_record(HERE / "fullshape_bool_postprocessing.py"),
                 output_memory_adapter_equivalence=file_record(HERE / "fullshape_bool_cuda_equivalence.json"),
                 CPU_equivalence=file_record(HERE / "fullshape_bool_cpu_equivalence.json"),
                 frontend_runner=file_record(__file__), v2_cache_contract=file_record(HERE / "entity_cache_v2.py"),
                 v1_cache_compatible=False, mixed_v1_v2_frame_index_allowed=False)
    for name, device in [("output_memory_adapter_equivalence", "cuda"), ("CPU_equivalence", "cpu")]:
        proof = json.loads(verified_file(model[name]).read_text())
        if (proof.get("complete") is not True or proof.get("device") != device
                or proof.get("cases") != 16
                or any(not all(row["exact_fields_and_dtype"].values()) for row in proof["results"])):
            raise ValueError("Actual recorded strict full-shape CPU/CUDA reference tests required")
    model["model_signature"] = sha_json({key: value for key, value in model.items() if key != "model_signature"})
    return model


def verify_descriptor(model):
    verify_model(model)
    if model.get("backend_policy") != POLICY or model.get("mixed_v1_v2_frame_index_allowed") is not False:
        raise ValueError("Declared v2 full-shape-only backend required")
    for key in ["CPU_equivalence", "frontend_runner", "v2_cache_contract"]:
        verified_file(model[key])


def prepare_capture(source_capture, destination, frame_id=None):
    original = read_v1_capture(source_capture)
    frames = original["frames"] if frame_id is None else [frame for frame in original["frames"] if frame["frame_id"] == frame_id]
    if not frames or (frame_id is not None and len(frames) != 1):
        raise ValueError("Unique explicitly selected original frame required")
    capture = dict(schema=CAPTURE_SCHEMA, manifest=original["manifest"], frames=frames,
                   original_capture=file_record(source_capture), construction_contract=CONTRACT,
                   capture_scope="all_original_frames" if frame_id is None else "declared_original_frame_pilot",
                   v1_output_relabelled=False)
    capture["capture_signature"] = sha_json(capture)
    with Path(destination).open("x") as stream:
        json.dump(capture, stream, indent=2); stream.write("\n")
    return capture


def read_capture(path):
    capture = json.loads(Path(path).read_text())
    if (capture.get("schema") != CAPTURE_SCHEMA
            or capture.get("capture_signature") != sha_json({key: value for key, value in capture.items() if key != "capture_signature"})
            or capture.get("construction_contract") != CONTRACT
            or capture.get("v1_output_relabelled") is not False
            or capture.get("capture_scope") not in {"all_original_frames", "declared_original_frame_pilot"}):
        raise ValueError("Signed explicit v2 original RGB capture required")
    original = read_v1_capture(verified_file(capture["original_capture"]))
    verified_file(capture["manifest"])
    original_frames = {frame["frame_id"]: frame for frame in original["frames"]}
    ids = [frame["frame_id"] for frame in capture["frames"]]
    if (not ids or len(set(ids)) != len(ids)
            or any(original_frames.get(frame["frame_id"]) != frame for frame in capture["frames"])
            or (capture["capture_scope"] == "all_original_frames" and capture["frames"] != original["frames"])):
        raise ValueError("V2 capture differs from the exact declared original input set")
    for frame in capture["frames"]:
        verified_file(frame["rgb"])
    return capture


def infer(capture_path, destination):
    if Path(sys.prefix).resolve() != ENVIRONMENT.resolve():
        raise ValueError("Existing isolated cropformer-preflight-env is required")
    capture = read_capture(capture_path)
    capture_record = file_record(capture_path)
    model_record = descriptor()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    runtime = dict(strict_checkpoint_load=False, all_parameters_frozen=False,
                   full_model_image_forward=False, postprocessing_mode=POLICY,
                   all_query_shapes_preserved=True, v1_cache_relabelled=False,
                   runner=file_record(__file__), new_API_calls=0, training=False,
                   guard_scope="four actual model queries per original frame; full200 output contract separately checked")
    rows = []
    try:
        sys.path[:0] = [model_record["executed_source"]["root"],
                       str(Path(model_record["attention_binary"]["path"]).parent)]
        import importlib.abc
        import cv2
        import numpy as np
        import torch
        from detectron2.config import get_cfg
        from detectron2.projects.deeplab import add_deeplab_config
        from detectron2.modeling import build_model
        from mask2former import add_maskformer2_config
        from demo_cropformer.predictor import CropFormerPredictor
        from fullshape_bool_postprocessing import inference_whole_views_bool_exact
        cfg = get_cfg(); add_deeplab_config(cfg); add_maskformer2_config(cfg)
        cfg.merge_from_file(str(verified_file(model_record["top_config"])))
        cfg.MODEL.DEVICE = "cpu"; cfg.MODEL.WEIGHTS = str(verified_file(model_record["full_checkpoint"]))
        model = build_model(cfg).eval()
        checkpoint = torch.load(cfg.MODEL.WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
        state = checkpoint["model"]
        expected = model.state_dict()
        if set(state) != set(expected) or any(state[key].shape != value.shape for key, value in expected.items()):
            raise ValueError("Actual full checkpoint does not cover the official architecture")
        model.load_state_dict(state, strict=True)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        del state, checkpoint, expected
        if cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES != 1:
            raise ValueError("Official class-agnostic one-class configuration required")
        cfg.MODEL.DEVICE = "cuda"; cfg.freeze()
        runtime.update(strict_checkpoint_load=True, all_parameters_frozen=True,
                       parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                       effective_config_sha256=sha_json(cfg.dump()), configured_short_side=cfg.INPUT.MIN_SIZE_TEST,
                       configured_long_side=cfg.INPUT.MAX_SIZE_TEST, crop_sample_num_test=cfg.ENTITY.CROP_SAMPLE_NUM_TEST,
                       crop_area_ratio=cfg.ENTITY.CROP_AREA_RATIO, precision="float32; no AMP",
                       torch=str(torch.__version__), CUDA=str(torch.version.cuda),
                       actual_intermediate_guard=None, full_frame_output=None)
        original_method = model.inference_whole_views
        def compatible(instance, *arguments):
            pred_cls, pred_masks, pred_cls_2d, pred_masks_2d, *metadata = arguments
            count = min(4, len(pred_cls))
            stub = SimpleNamespace(num_queries=count, sem_seg_head=instance.sem_seg_head, device=instance.device)
            subset = (pred_cls[:count], pred_masks[:count], pred_cls_2d[:, :count], pred_masks_2d[:, :count], *metadata)
            reference = original_method.__func__(stub, *subset).to("cpu")
            checked = inference_whole_views_bool_exact(stub, *subset)
            fields = {field: bool(torch.equal(getattr(reference, field), getattr(checked, field))
                                  and getattr(reference, field).dtype == getattr(checked, field).dtype)
                      for field in ["pred_masks", "scores", "pred_classes"]}
            guard = dict(actual_model_intermediates=True, query_count=count, fields=fields,
                         all_fields_bitwise_equal=all(fields.values()),
                         reference_scores=reference.scores.tolist(), candidate_scores=checked.scores.tolist(),
                         scores_finite_reference=int(torch.isfinite(reference.scores).sum()),
                         scores_finite_candidate=int(torch.isfinite(checked.scores).sum()),
                         maximum_score_absolute_difference=float((reference.scores - checked.scores).abs().max()),
                         zero_score_tolerance=True)
            runtime["actual_intermediate_guard"] = guard
            if not guard["all_fields_bitwise_equal"]:
                raise RuntimeError("V2 actual full-shape subset guard failed: " + json.dumps(guard))
            del reference, checked
            return inference_whole_views_bool_exact(instance, *arguments)
        model.inference_whole_views = MethodType(compatible, model)
        with gpu_lock():
            torch.cuda.reset_peak_memory_stats()
            model.cuda()
            predictor = CropFormerPredictor.__new__(CropFormerPredictor)
            predictor.cfg, predictor.input_format, predictor.model = cfg, cfg.INPUT.FORMAT, model
            for number, frame in enumerate(capture["frames"]):
                runtime["full_model_image_forward"] = False
                runtime["actual_intermediate_guard"] = None
                runtime["active_frame_id"] = frame["frame_id"]
                image = cv2.imread(str(verified_file(frame["rgb"])), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Original RGB decoding failed")
                with torch.inference_mode():
                    prediction = predictor(image)
                instances = prediction["instances"].to("cpu")
                raw_masks, scores = instances.pred_masks.numpy(), instances.scores.numpy()
                if (raw_masks.dtype != np.float32 or scores.dtype != np.float32
                        or tuple(raw_masks.shape[1:]) != image.shape[:2]
                        or not np.all((raw_masks == 0) | (raw_masks == 1))
                        or not np.isfinite(scores).all() or np.any(instances.pred_classes.numpy() != 0)):
                    raise ValueError("Actual v2 full-frame mask/score/class contract failed")
                runtime["full_model_image_forward"] = True
                runtime["full_frame_output"] = dict(original_shape=list(image.shape[:2]),
                    output_shape=list(raw_masks.shape), score_dtype=str(scores.dtype),
                    scores_finite=int(np.isfinite(scores).sum()), score_min=float(scores.min()),
                    score_max=float(scores.max()), mask_dtype=str(raw_masks.dtype), masks_binary=True,
                    all_source_rows_retained=True, source_model_features_exported=False)
                cached = write_cache(destination / f"frame_{number:06d}", frame=frame,
                                     model_record=model_record, runtime_record=runtime.copy(),
                                     masks=raw_masks.astype(bool), scores=scores, image_shape=image.shape[:2])
                rows.append(dict(frame_id=frame["frame_id"], receipt=file_record(destination / f"frame_{number:06d}/entities.json"),
                                 cache_signature=cached["cache_signature"]))
                print(json.dumps(dict(frame_id=frame["frame_id"], schema="v2", complete=True)), flush=True)
                del prediction, instances, raw_masks, scores
            runtime["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            runtime["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        verified_file(capture_record); read_capture(capture_path); verify_descriptor(model_record)
        index = dict(schema=INDEX_SCHEMA, complete=True, capture=capture_record,
                     capture_scope=capture["capture_scope"], frames=rows, model_record=model_record,
                     runtime_record=runtime, construction_contract=CONTRACT,
                     v1_cache_relabelled=False, mixed_v1_v2_frame_index_allowed=False,
                     scene_AP_computed=False, production_registered=False,
                     ended_at_utc=datetime.now(timezone.utc).isoformat())
        index["index_signature"] = sha_json(index)
        (destination / "cache_index.json").write_text(json.dumps(index, indent=2, allow_nan=False) + "\n")
        return index
    except Exception as error:
        if "torch" in locals() and torch.cuda.is_initialized():
            try:
                runtime["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
                runtime["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            except Exception:
                pass
        failure = dict(complete=False, error_type=type(error).__name__, error_message=str(error),
                       runtime_record=runtime, completed_v2_frames=len(rows), model_record=model_record,
                       new_API_calls=0, training=False, scene_AP_computed=False)
        (destination / "failure.json").write_text(json.dumps(failure, indent=2, allow_nan=False) + "\n")
        raise


def validate_index(path):
    index = json.loads(Path(path).read_text())
    if (index.get("schema") != INDEX_SCHEMA or index.get("complete") is not True
            or index.get("v1_cache_relabelled") is not False
            or index.get("mixed_v1_v2_frame_index_allowed") is not False
            or index.get("index_signature") != sha_json({key: value for key, value in index.items() if key != "index_signature"})):
        raise ValueError("Complete v2-only cache index required")
    capture = read_capture(verified_file(index["capture"]))
    verify_descriptor(index["model_record"])
    if [row["frame_id"] for row in index["frames"]] != [frame["frame_id"] for frame in capture["frames"]]:
        raise ValueError("Every declared v2 original must appear exactly once")
    for row, frame in zip(index["frames"], capture["frames"]):
        _, receipt = read_cache(verified_file(row["receipt"]), expected_rgb=frame["rgb"],
                               expected_model_signature=index["model_record"]["model_signature"])
        if receipt["cache_signature"] != row["cache_signature"]:
            raise ValueError("V2 cache index/per-frame binding differs")
    return dict(complete=True, schema=INDEX_SCHEMA, validated_original_frames=len(index["frames"]),
                v1_relabelled=False, scene_AP_computed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("prepare-capture")
    preparation.add_argument("--source-capture", required=True); preparation.add_argument("--frame-id")
    preparation.add_argument("--output", required=True)
    run = sub.add_parser("infer"); run.add_argument("--capture", required=True); run.add_argument("--output", required=True)
    validation = sub.add_parser("validate-index"); validation.add_argument("--index", required=True)
    args = parser.parse_args()
    if args.command == "prepare-capture":
        result = prepare_capture(args.source_capture, args.output, args.frame_id)
    elif args.command == "infer":
        result = infer(args.capture, args.output)
    else:
        result = validate_index(args.index)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
