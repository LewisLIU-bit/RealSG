"""Isolated official frozen CropFormer RGB cache adapter.

No API, new training, evaluator, SAM cache, GT, object prompts or graph nodes.
The only model configuration changes are DEVICE and the actual full WEIGHTS.
The official predictor supplies preprocessing, crops and output suppression.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

from entity_cache import (CAPTURE_SCHEMA, CONTRACT, file_record, read_capture,
                          read_cache, sha_file, sha_json, verified_file, write_cache)


HERE = Path(__file__).resolve().parent
PREFLIGHT = HERE.parent / "cropformer_preflight"
ENVIRONMENT = Path("/home/lewisliu/baselines/cropformer-preflight-env")
CONFIG_RELATIVE = "configs/entityv2/entity_segmentation/cropformer_hornet_3x.yaml"
GPU_LOCK = Path("/home/lewisliu/.cache/partaware-sg/gpu.lock")


def _source_files(root, prefixes, suffixes):
    paths = []
    for prefix in prefixes:
        path = root / prefix
        candidates = [path] if path.is_file() else path.rglob("*")
        paths.extend(file for file in candidates if file.suffix in suffixes
                     and "__pycache__" not in file.parts and "build" not in file.parts
                     and file.is_file())
    return sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())


def tree_record(root, prefixes, suffixes):
    root = Path(root).resolve(strict=True)
    files = _source_files(root, prefixes, suffixes)
    if not files:
        raise ValueError("Signed model/runtime source tree is empty")
    rows = [dict(relative_path=file.relative_to(root).as_posix(), sha256=sha_file(file))
            for file in files]
    return dict(root=str(root), prefixes=prefixes, suffixes=sorted(suffixes),
                file_count=len(rows), tree_sha256=sha_json(rows))


def verify_tree(record):
    current = tree_record(record["root"], record["prefixes"], set(record["suffixes"]))
    if current != record:
        raise ValueError("Model/runtime source or binary changed after signing")


def describe_model(preflight=PREFLIGHT):
    """Read/hash existing official materials only; create no model or GPU work."""
    preflight = Path(preflight).resolve(strict=True)
    source = preflight / "cropformer_model_source"
    official_receipt = json.loads((preflight / "primary_source_retrieval.json").read_text())
    strict = json.loads((preflight / "strict_model_load.json").read_text())
    checkpoint = json.loads((preflight / "checkpoint_retrieval.json").read_text())
    official = (preflight / "source" / ("Entity-" + official_receipt["source_commit"])
                / "Entityv2" / "CropFormer")
    weights = preflight / "weights" / checkpoint["expected_filename"]
    config = source / CONFIG_RELATIVE
    prefixes = ["mask2former", "configs", "demo_cropformer/predictor.py"]
    suffixes = {".py", ".yaml", ".yml", ".cpp", ".cu", ".h", ".cuh"}
    compared = []
    for path in _source_files(source, prefixes, suffixes):
        relative = path.relative_to(source)
        original = official / relative
        if not original.is_file() or sha_file(path) != sha_file(original):
            raise ValueError("Isolated executed CropFormer code/config differs from retrieved official source: "
                             + relative.as_posix())
        compared.append(relative.as_posix())
    if (not strict.get("strict_model_load_passed")
            or sha_file(weights) != checkpoint["local_SHA256"]
            or sha_file(weights) != strict["actual_checkpoint_sha256"]
            or sha_file(config) != strict["config_sha256"]):
        raise ValueError("Existing strict-load/actual-weight/config receipt is incompatible")
    extension = json.loads((preflight / "compat_extension_build_receipt.json").read_text())
    attention = json.loads((preflight / "cuda_compatibility_test.json").read_text())
    detectron = json.loads((preflight / "detectron_installation.json").read_text())
    ops = preflight / "compat_cdis_ops"
    binaries = list(ops.glob("*.so"))
    if (len(binaries) != 1 or not extension.get("extension_compilation_passed")
            or sha_file(binaries[0]) != extension["binaries"][0]["sha256"]
            or not attention.get("actual_sm120_forward_backward_verified")):
        raise ValueError("Actual compatible attention binary and CUDA receipt required")
    d2 = preflight / "source" / ("detectron2-" + detectron["source_commit"])
    model = dict(model_name="CropFormer HorNet official entity segmentation checkpoint",
                 source_repository=official_receipt["source_repository"],
                 source_commit=official_receipt["source_commit"],
                 official_archive=file_record(preflight / "Entity_source.zip"),
                 executed_source=tree_record(source, prefixes, suffixes),
                 executed_source_verified_against_official=True,
                 compared_official_file_count=len(compared),
                 full_checkpoint=file_record(weights), top_config=file_record(config),
                 attention_source=tree_record(ops, ["."], suffixes),
                 attention_binary=file_record(binaries[0]),
                 attention_compatibility_patch=file_record(preflight / "msda_torch_api.patch"),
                 compatibility_is_two_Tensor_type_API_changes=True,
                 detectron_source=tree_record(d2, ["detectron2"], {".py", ".so"}),
                 detectron_commit=detectron["source_commit"],
                 evidence_receipts={name: file_record(preflight / name) for name in
                                    ["strict_model_load.json", "checkpoint_retrieval.json",
                                     "compat_extension_build_receipt.json",
                                     "cuda_compatibility_test.json", "detectron_installation.json"]},
                 learned_instance_classes=1, class_agnostic_instance_output=True,
                 original_preprocessing_and_postprocessing=True,
                 new_training=False, features_exported=False,
                 model_import_or_forward_executed_for_this_record=False)
    model["model_signature"] = sha_json(model)
    return model


def verify_model(model):
    if model["model_signature"] != sha_json(
            {key: value for key, value in model.items() if key != "model_signature"}):
        raise ValueError("Frozen model record changed")
    for key in ["executed_source", "attention_source", "detectron_source"]:
        verify_tree(model[key])
    for key in ["official_archive", "full_checkpoint", "top_config",
                "attention_binary", "attention_compatibility_patch"]:
        verified_file(model[key])
    for value in model["evidence_receipts"].values():
        verified_file(value)
    for optional in ["output_memory_adapter", "output_memory_adapter_equivalence"]:
        if optional in model:
            verified_file(model[optional])


@contextmanager
def gpu_lock():
    """Nonblocking shared GPU lock; a running project worker wins immediately."""
    import fcntl
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with GPU_LOCK.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Shared project GPU is busy; no model forward started") from error
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def prepare_capture(manifest, expected_sha256, output, repository, frame_limit=None):
    manifest = Path(manifest).resolve(strict=True)
    if sha_file(manifest) != expected_sha256:
        raise ValueError("Original manifest differs from the declared frozen input")
    sys.path.insert(0, str(Path(repository) / "scannet" / "script"))
    from partaware.geometry import load_capture
    _, jobs, *_ = load_capture(manifest)
    available_frames = len(jobs)
    if frame_limit is not None:
        if frame_limit < 1:
            raise ValueError("A positive generic first-frame pilot limit required")
        jobs = jobs[:frame_limit]
    capture = dict(schema=CAPTURE_SCHEMA, manifest=file_record(manifest),
                   frames=[dict(frame_id=str(job["frame_id"]), rgb=file_record(job["rgb"]))
                           for job in jobs],
                   capture_scope="all_original_frames" if frame_limit is None else "first_original_frames_pilot",
                   construction_contract=CONTRACT)
    # Exclusive output creation prevents accidental replacement of another input set.
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(capture, stream, indent=2, allow_nan=False)
        stream.write("\n")
    read_capture(output)
    return dict(prepared=True, frames=len(jobs), available_original_frames=available_frames,
                capture_scope=capture["capture_scope"], model_inference=False,
                capture=file_record(output))


def matching_completed_frames(destination, capture, model_record):
    """Reuse only signed success bytes; prior failures/unfinished files abstain."""
    destination = Path(destination)
    if (destination / "failure.json").exists():
        raise ValueError("Prior failure requires causal review; automatic failed-frame retry refused")
    rows = {}
    for number, frame in enumerate(capture["frames"]):
        directory = destination / f"frame_{number:06d}"
        if not directory.exists():
            continue
        path = directory / "entities.json"
        if not path.is_file():
            raise ValueError("Unfinished frame output requires inspection; no automatic replacement")
        _, receipt = read_cache(path, expected_rgb=frame["rgb"],
                                expected_model_signature=model_record["model_signature"])
        if receipt["frame_id"] != frame["frame_id"]:
            raise ValueError("Signed completed frame no longer matches the original frame identity")
        rows[number] = dict(frame_id=frame["frame_id"], receipt=file_record(path),
                            cache_signature=receipt["cache_signature"])
    return rows


def infer(capture_path, destination, device, postprocess_mode="official", resume=False):
    """Actual official model calls occur only in this explicit CLI subcommand."""
    if Path(sys.prefix).resolve() != ENVIRONMENT.resolve():
        raise ValueError("Use the existing isolated cropformer-preflight-env interpreter")
    if device != "cuda":
        raise ValueError("CPU deformable-attention model inference has not been verified")
    capture = read_capture(capture_path)
    capture_record = file_record(capture_path)
    model_record = describe_model()
    if postprocess_mode == "chunked_numeric":
        model_record["output_memory_adapter"] = file_record(HERE / "chunked_postprocessing.py")
        model_record["output_memory_adapter_equivalence"] = file_record(HERE / "chunked_postprocessing_equivalence.json")
        model_record["original_preprocessing_and_postprocessing"] = False
        model_record["original_preprocessing"] = True
        model_record["official_postprocessing_algebra_preserved"] = True
        model_record["model_signature"] = sha_json(
            {key: value for key, value in model_record.items() if key != "model_signature"})
    destination = Path(destination)
    completed_rows = {}
    if destination.exists():
        if not resume:
            raise ValueError("Existing output requires explicit signed-success resume")
        if (destination / "cache_index.json").is_file():
            validate_index(destination / "cache_index.json")
            index = json.loads((destination / "cache_index.json").read_text())
            if (index["model_record"]["model_signature"] != model_record["model_signature"]
                    or index["capture"] != capture_record):
                raise ValueError("Completed index differs from this frozen capture/model")
            return index
        completed_rows = matching_completed_frames(destination, capture, model_record)
    else:
        destination.mkdir(parents=True, exist_ok=False)
    runtime = dict(strict_checkpoint_load=False, all_parameters_frozen=False,
                   full_model_image_forward=False, training=False, new_API_calls=0,
                   adapter=file_record(__file__), cache_contract=file_record(HERE / "entity_cache.py"))
    try:
        # No environment changes or pip installations occur here.
        sys.path[:0] = [model_record["executed_source"]["root"],
                       str(Path(model_record["attention_binary"]["path"]).parent)]
        import importlib.abc  # Python compatibility expected by the isolated source.
        import cv2
        import numpy as np
        import torch
        import detectron2
        import timm
        from PIL import __version__ as pillow_version
        from detectron2.config import get_cfg
        from detectron2.projects.deeplab import add_deeplab_config
        from detectron2.modeling import build_model
        from mask2former import add_maskformer2_config
        from demo_cropformer.predictor import CropFormerPredictor
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; no image forward started")
        cfg = get_cfg(); add_deeplab_config(cfg); add_maskformer2_config(cfg)
        cfg.merge_from_file(str(verified_file(model_record["top_config"])))
        if cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES != 1:
            raise ValueError("Actual official one-class entity configuration required")
        cfg.MODEL.DEVICE = "cpu"
        cfg.MODEL.WEIGHTS = str(verified_file(model_record["full_checkpoint"]))
        model = build_model(cfg).eval()
        checkpoint = torch.load(cfg.MODEL.WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
        state = checkpoint["model"]
        if (set(state) != set(model.state_dict())
                or any(state[key].shape != value.shape for key, value in model.state_dict().items())):
            raise ValueError("Actual full model checkpoint coverage or shape differs")
        model.load_state_dict(state, strict=True)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        del state, checkpoint
        cfg.MODEL.DEVICE = device
        cfg.freeze()
        runtime.update(strict_checkpoint_load=True, all_parameters_frozen=True,
                       parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                       effective_config_sha256=sha_json(cfg.dump()),
                       configured_short_side=cfg.INPUT.MIN_SIZE_TEST,
                       configured_long_side=cfg.INPUT.MAX_SIZE_TEST,
                       crop_sample_num_test=cfg.ENTITY.CROP_SAMPLE_NUM_TEST,
                       crop_area_ratio=cfg.ENTITY.CROP_AREA_RATIO,
                       torch=str(torch.__version__), cuda=str(torch.version.cuda),
                       detectron2=str(detectron2.__version__), timm=str(timm.__version__),
                       pillow=pillow_version, precision="official float32; no AMP",
                       feature_provenance="official Instances has no embedding output",
                       global_gpu_lock=str(GPU_LOCK),
                       official_predictor=file_record(Path(model_record["executed_source"]["root"])
                                                      / "demo_cropformer/predictor.py"))
        runtime["postprocessing_mode"] = postprocess_mode
        if postprocess_mode == "chunked_numeric":
            from types import MethodType
            from chunked_postprocessing import inference_whole_views_chunked, verify_actual_subset
            original_method = model.inference_whole_views
            def compatible(instance, *arguments):
                if "actual_intermediate_output_equivalence" not in runtime:
                    runtime["actual_intermediate_output_equivalence"] = verify_actual_subset(
                        instance, original_method, arguments, query_count=4)
                return inference_whole_views_chunked(instance, *arguments, chunk_size=4)
            model.inference_whole_views = MethodType(compatible, model)
            runtime["memory_compatibility_adapter"] = model_record["output_memory_adapter"]
            runtime["memory_equivalence_receipt"] = model_record["output_memory_adapter_equivalence"]
            runtime["query_chunk_size"] = 4
            runtime["original_source_mutated"] = False
            runtime["declared_score_maximum_ULP"] = 2
            runtime["declared_score_absolute_cap"] = 1.1920928955078125e-7
            runtime["NOT_bitwise_score_equivalence"] = True
        rows = []
        with gpu_lock():
            torch.cuda.reset_peak_memory_stats()
            model.to(device)
            predictor = CropFormerPredictor.__new__(CropFormerPredictor)
            predictor.cfg, predictor.input_format, predictor.model = cfg, cfg.INPUT.FORMAT, model
            for number, frame in enumerate(capture["frames"]):
                if number in completed_rows:
                    rows.append(completed_rows[number])
                    print(json.dumps(dict(frame_id=frame["frame_id"], signed_success_reused=True,
                                          cache_signature=rows[-1]["cache_signature"])), flush=True)
                    continue
                rgb_path = verified_file(frame["rgb"])
                image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
                if image is None or image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError("Original RGB could not be decoded")
                # The official predictor receives BGR and performs its own RGB conversion.
                # Every newly inferred original frame gets its own real-intermediate guard.
                runtime.pop("actual_intermediate_output_equivalence", None)
                with torch.inference_mode():
                    predictions = predictor(image)
                instances = predictions["instances"].to("cpu")
                raw_masks = instances.pred_masks.numpy()
                if not np.all((raw_masks == 0) | (raw_masks == 1)):
                    raise ValueError("Official entity output is not a binary original-pixel mask")
                if (not instances.has("scores") or not instances.has("pred_classes")
                        or np.any(instances.pred_classes.numpy() != 0)):
                    raise ValueError("Actual official one-class score output required")
                runtime["full_model_image_forward"] = True
                receipt = write_cache(destination / f"frame_{number:06d}", frame=frame,
                                      model_record=model_record, runtime_record=runtime.copy(),
                                      masks=raw_masks.astype(bool),
                                      scores=instances.scores.numpy().astype(np.float32),
                                      image_shape=image.shape[:2])
                rows.append(dict(frame_id=frame["frame_id"],
                                 receipt=file_record(destination / f"frame_{number:06d}" / "entities.json"),
                                 cache_signature=receipt["cache_signature"]))
                print(json.dumps(dict(frame_id=frame["frame_id"], complete=True,
                                      official_rows=len(raw_masks))), flush=True)
                del predictions, instances, raw_masks
            runtime["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            runtime["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        # Sign and recheck inputs after the whole run; no complete index on failure.
        verify_model(model_record)
        read_capture(capture_path)
        verified_file(capture_record)
        index = dict(schema="eviscene.frozen_cropformer_cache_index.v1", complete=True,
                     capture=capture_record, manifest=capture["manifest"],
                     capture_scope=capture["capture_scope"],
                     model_record=model_record, runtime_record=runtime, frames=rows,
                     construction_contract=CONTRACT, scene_AP_computed=False,
                     new_graph_nodes_published=False, production_registered=False,
                     signed_completed_frames_reused=len(completed_rows),
                     ended_at_utc=datetime.now(timezone.utc).isoformat())
        index["index_signature"] = sha_json(index)
        (destination / "cache_index.json").write_text(json.dumps(index, indent=2) + "\n")
        return index
    except Exception as error:
        if "torch" in locals() and torch.cuda.is_initialized():
            try:
                runtime["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
                runtime["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            except Exception:
                runtime["CUDA_peak_unavailable_after_error"] = True
        failure = dict(complete=False, error_type=type(error).__name__, error_message=str(error),
                       runtime_record=runtime, completed_cache_frames=len(list(destination.glob("frame_*/entities.json"))),
                       new_API_calls=0, training=False, scene_AP_computed=False,
                       production_registered=False)
        (destination / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise


def validate_index(path):
    index = json.loads(Path(path).read_text())
    if (index.get("schema") != "eviscene.frozen_cropformer_cache_index.v1"
            or index.get("complete") is not True
            or index.get("index_signature") != sha_json(
                {key: value for key, value in index.items() if key != "index_signature"})):
        raise ValueError("Complete signed cache index required")
    capture = read_capture(verified_file(index["capture"]))
    if index.get("capture_scope") != capture["capture_scope"]:
        raise ValueError("Pilot/full-original-frame capture scope changed")
    verify_model(index["model_record"])
    if ([row["frame_id"] for row in index["frames"]]
            != [row["frame_id"] for row in capture["frames"]]):
        raise ValueError("All declared original frames must be present exactly once")
    for row, frame in zip(index["frames"], capture["frames"]):
        _, receipt = read_cache(verified_file(row["receipt"]), expected_rgb=frame["rgb"],
                                expected_model_signature=index["model_record"]["model_signature"])
        if row["cache_signature"] != receipt["cache_signature"]:
            raise ValueError("Cache index and per-frame signature differ")
    return dict(complete=True, frames=len(index["frames"]), model_inference=False,
                new_API_calls=0, training=False, scene_AP_computed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-capture")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--manifest-sha256", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--repository", default="/home/lewisliu/PartAware-SG")
    prepare.add_argument("--frame-limit", type=int, help="Generic first-frame pilot; never a full-scene result")
    description = sub.add_parser("describe-model")
    description.add_argument("--output", required=True)
    run = sub.add_parser("infer")
    run.add_argument("--capture", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--device", choices=["cuda"], default="cuda")
    run.add_argument("--postprocess-mode", choices=["official", "chunked_numeric"], default="official")
    run.add_argument("--resume", action="store_true", help="Reuse signed completed frames only; prior failures refused")
    validation = sub.add_parser("validate-index")
    validation.add_argument("--index", required=True)
    args = parser.parse_args()
    if args.command == "prepare-capture":
        result = prepare_capture(args.manifest, args.manifest_sha256, args.output, args.repository,
                                 args.frame_limit)
    elif args.command == "describe-model":
        result = describe_model()
        with Path(args.output).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2); stream.write("\n")
    elif args.command == "infer":
        result = infer(args.capture, args.output, args.device, args.postprocess_mode, args.resume)
    else:
        result = validate_index(args.index)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
