"""Isolated, precisely signed real-intermediate diagnosis; no entity cache.

Preparation reads frozen failures/success bytes only. Runtime is separately
explicit, requires the unaffected dispatcher to have exited, and stops after
recording the original four-query guard's actual scalar/tensor evidence.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

from bulk_cache_service import verified_spec
from cache_frozen_cropformer import GPU_LOCK, gpu_lock
from entity_cache import file_record, read_capture, sha_json, verified_file


HERE = Path(__file__).resolve().parent


class DiagnosticCaptured(Exception):
    pass


def finite_json(value):
    """Keep failure evidence serializable if a nonfinite tensor caused the guard."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def prepare(source_spec, failed_cache, dispatch_root, output):
    original = verified_spec(source_spec)
    failed_cache = Path(failed_cache)
    entry = next(item for item in original["entries"]
                 if Path(item["cache_directory"]).resolve() == failed_cache.resolve())
    failure = json.loads((failed_cache / "failure.json").read_text())
    capture = read_capture(entry["capture"]["path"])
    count = failure["completed_cache_frames"]
    success = sorted(failed_cache.glob("frame_*/entities.json"))
    if count != len(success) or count >= len(capture["frames"]):
        raise ValueError("Failure position and signed completed frame count disagree")
    # Preserve a digest of every previous success receipt/data, never replace it.
    preserved = []
    for path in success:
        receipt = json.loads(path.read_text())
        preserved.append(dict(receipt=file_record(path), data=receipt["data"]))
        verified_file(receipt["data"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    spec = dict(schema="eviscene.actual_score_guard_diagnosis.v1", state="prepared_not_run",
                source_spec=file_record(source_spec), failed_scene=entry["scene"],
                source_capture=entry["capture"], failed_frame_index=count,
                failed_frame=capture["frames"][count], failure=file_record(failed_cache / "failure.json"),
                preserved_success_bytes=preserved, dispatcher_root=str(Path(dispatch_root)),
                diagnostic_source=file_record(__file__), model_record=original["model_record"],
                original_query_subset=4, original_score_maximum_ULP=2,
                original_score_absolute_cap=1.1920928955078125e-7,
                no_score_bound_change=True, no_resolution_crop_weight_change=True,
                new_API_calls=0, training=False, scene_AP_computed=False,
                entity_cache_created=False, prepared_at_utc=datetime.now(timezone.utc).isoformat())
    spec["signature"] = sha_json(spec)
    (output / "diagnosis_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(dict(state=spec["state"], failed_scene=entry["scene"],
                          failed_frame=spec["failed_frame"]["frame_id"],
                          signed_success_frames_preserved=count,
                          spec=file_record(output / "diagnosis_spec.json")), indent=2))


def run(spec_path):
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    if spec["signature"] != sha_json({key: value for key, value in spec.items() if key != "signature"}):
        raise ValueError("Signed diagnosis changed")
    verified_file(spec["diagnostic_source"])
    verified_spec(verified_file(spec["source_spec"]))
    dispatcher_root = Path(spec["dispatcher_root"])
    if not (dispatcher_root / "dispatch.exit").is_file():
        raise RuntimeError("Unaffected dispatcher has not exited; diagnosis remains queued without GPU/model")
    for item in spec["preserved_success_bytes"]:
        verified_file(item["receipt"]); verified_file(item["data"])
    rgb = verified_file(spec["failed_frame"]["rgb"])
    root = spec_path.parent
    with gpu_lock():
        model_record = spec["model_record"]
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
        from chunked_postprocessing import inference_whole_views_chunked, score_numerical_equivalence
        cfg = get_cfg(); add_deeplab_config(cfg); add_maskformer2_config(cfg)
        cfg.merge_from_file(str(verified_file(model_record["top_config"])))
        cfg.MODEL.DEVICE = "cpu"; cfg.MODEL.WEIGHTS = str(verified_file(model_record["full_checkpoint"]))
        model = build_model(cfg).eval()
        checkpoint = torch.load(cfg.MODEL.WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        cfg.MODEL.DEVICE = "cuda"; cfg.freeze(); model.cuda()
        official_method = model.inference_whole_views
        def capture(instance, pred_cls, pred_masks, pred_cls_2d, pred_masks_2d,
                    batched_inputs, image_sizes, crop_regions):
            count = spec["original_query_subset"]
            stub = SimpleNamespace(num_queries=count, sem_seg_head=instance.sem_seg_head,
                                   device=instance.device)
            arguments = (pred_cls[:count], pred_masks[:count], pred_cls_2d[:, :count],
                         pred_masks_2d[:, :count], batched_inputs, image_sizes, crop_regions)
            reference = official_method.__func__(stub, *arguments).to("cpu")
            candidates = {chunk: inference_whole_views_chunked(stub, *arguments, chunk_size=chunk)
                          for chunk in [1, 4]}
            tensor_rows = {}
            for name, tensor in zip(["pred_cls", "pred_masks", "pred_cls_2d", "pred_masks_2d"], arguments[:4]):
                tensor_rows[name] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                                         finite=int(torch.isfinite(tensor).sum()),
                                         elements=tensor.numel(),
                                         minimum=float(tensor.min()), maximum=float(tensor.max()))
            comparisons = {}
            for chunk, candidate in candidates.items():
                check = score_numerical_equivalence(reference.scores, candidate.scores)
                left, right = reference.scores.numpy(), candidate.scores.numpy()
                differences = np.abs(left - right)
                ulp = np.maximum(np.nextafter(left, np.float32(np.inf)) - left,
                                 np.nextafter(right, np.float32(np.inf)) - right)
                comparisons[str(chunk)] = dict(score_check=check,
                    reference_scores=left.tolist(), candidate_scores=right.tolist(),
                    reference_score_bits=left.view(np.uint32).tolist(), candidate_score_bits=right.view(np.uint32).tolist(),
                    absolute_differences=differences.tolist(), ULP_differences=(differences / ulp).tolist(),
                    dtype_reference=str(reference.scores.dtype), dtype_candidate=str(candidate.scores.dtype),
                    reference_finite=int(torch.isfinite(reference.scores).sum()),
                    candidate_finite=int(torch.isfinite(candidate.scores).sum()),
                    pred_masks_exact=bool(torch.equal(reference.pred_masks, candidate.pred_masks)),
                    pred_classes_exact=bool(torch.equal(reference.pred_classes, candidate.pred_classes)))
            tensor_path = root / "actual_four_query_intermediates.pt"
            torch.save(dict(pred_cls=arguments[0].cpu().contiguous().clone(),
                            pred_masks=arguments[1].cpu().contiguous().clone(),
                            pred_cls_2d=arguments[2].cpu().contiguous().clone(),
                            pred_masks_2d=arguments[3].cpu().contiguous().clone(),
                            batched_inputs=[dict(height=item["height"], width=item["width"]) for item in batched_inputs],
                            image_sizes=[list(map(int, size)) for size in image_sizes],
                            crop_regions=[list(map(int, region)) for region in crop_regions]), tensor_path)
            result = dict(complete=True, diagnostic_only=True, failed_frame=spec["failed_frame"],
                          model_record=model_record, tensor_finite_counts=tensor_rows,
                          comparisons=comparisons, actual_intermediates=file_record(tensor_path),
                          no_score_bound_change=True, no_resolution_crop_weight_change=True,
                          all_parameters_frozen=True, actual_model_intermediates=True,
                          entity_cache_created=False, new_API_calls=0, training=False, scene_AP_computed=False)
            (root / "actual_score_diagnosis.json").write_text(json.dumps(finite_json(result), indent=2, allow_nan=False) + "\n")
            raise DiagnosticCaptured()
        model.inference_whole_views = MethodType(capture, model)
        predictor = CropFormerPredictor.__new__(CropFormerPredictor)
        predictor.cfg, predictor.input_format, predictor.model = cfg, cfg.INPUT.FORMAT, model
        try:
            with torch.inference_mode():
                predictor(cv2.imread(str(rgb), cv2.IMREAD_COLOR))
        except DiagnosticCaptured:
            pass
        else:
            raise RuntimeError("Expected actual intermediate diagnosis hook did not execute")
    for item in spec["preserved_success_bytes"]:
        verified_file(item["receipt"]); verified_file(item["data"])
    (root / "diagnosis.exit").write_text("0\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preparation = sub.add_parser("prepare")
    for name in ["source-spec", "failed-cache", "dispatch-root", "output"]:
        preparation.add_argument("--" + name, required=True)
    execution = sub.add_parser("run"); execution.add_argument("--spec", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source_spec, args.failed_cache, args.dispatch_root, args.output)
    else:
        run(args.spec)
