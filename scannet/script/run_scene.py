#!/usr/bin/env python3
"""Canonical one-command RealSG scene-graph build for supported RGB-D folders."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scannet/script"
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Supported RGB-D scene folder")
    ap.add_argument("--output", required=True, help="Fresh product directory")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--holdout-count", type=int, default=12)
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from frozen inputs in an existing product directory")
    ap.add_argument("--stop-after", help="Stop after a pipeline stage; --resume continues the frozen run")
    args = ap.parse_args(argv)
    if args.stride < 1 or args.holdout_count < 0:
        ap.error("stride must be positive and holdout-count must not be negative")

    out = Path(args.output).expanduser().resolve()
    if args.resume:
        if not out.is_dir():
            raise FileNotFoundError("Resume product directory not found: " + str(out))
    elif out.exists():
        raise FileExistsError("Fresh output required: " + str(out))

    target_prompt = ROOT / "scannet/script/realsg/config/region_target_prompt.txt"
    name_policy = ROOT / "scannet/script/realsg/config/name_consensus_policy.json"
    name_calibration = ROOT / "scannet/script/realsg/config/name_consensus_calibration.json"
    gpt_config = ROOT / ".gpt-vision.local.json"
    for required in (target_prompt, name_policy, name_calibration, gpt_config):
        if not required.is_file():
            raise FileNotFoundError("Required region-semantic asset is missing: " + str(required))
    if not target_prompt.read_text(encoding="utf-8").strip():
        raise ValueError("GPT region-target prompt must be nonempty")
    json.loads(name_policy.read_text(encoding="utf-8"))
    json.loads(name_calibration.read_text(encoding="utf-8"))

    internal = out / "construction/input"
    if args.resume:
        manifest = internal / "capture_manifest.json"
        sampling = internal / "sampling_policy.json"
        policy_path = internal / "execution_policy.json"
        plan_path = internal / "single_command_plan.json"
        settings_path = internal / "gpt_public_settings.json"
        for path in (manifest, sampling, policy_path, plan_path, settings_path):
            if not path.is_file():
                raise FileNotFoundError("Frozen resume input is missing: " + str(path))
        frozen_sampling = json.loads(sampling.read_text(encoding="utf-8"))
        if Path(frozen_sampling["input_root"]).resolve() != Path(args.input).expanduser().resolve():
            raise ValueError("Resume input path differs from frozen run")
        if (frozen_sampling["frame_stride"] != args.stride
                or frozen_sampling["holdout_count"] != args.holdout_count):
            raise ValueError("Resume stride/holdout differs from frozen run")
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        if policy.get("mask_source") != "SAM2.1_AMG_only":
            raise ValueError("Resume run does not freeze the AMG-only mask source")
        capture = json.loads(manifest.read_text(encoding="utf-8"))
        if len(capture["frames"]) != policy["named_frames"]:
            raise ValueError("Frozen capture and policy frame counts differ")
        sampling_value = json.loads(sampling.read_text(encoding="utf-8"))
    else:
        sys.path.insert(0, str(SCRIPT))
        from realsg.gpt_vision import Settings
        gpt_settings = Settings.load(gpt_config)
        from realsg.scan_input import prepare_capture
        manifest, sampling_path = prepare_capture(
            args.input, internal, frame_stride=args.stride,
            holdout_count=args.holdout_count)
        sampling = Path(sampling_path)
        capture = json.loads(manifest.read_text(encoding="utf-8"))
        sampling_value = json.loads(sampling.read_text(encoding="utf-8"))

        policy = {
            "schema": "realsg_single_command_policy_v1",
            "mask_source": "SAM2.1_AMG_only",
            "design": str(ROOT / "docs/SCENE_GRAPH_IMPROVEMENT_PROPOSAL.md"),
            "source_voxel_m": .01,
            "named_frames": len(capture["frames"]),
            "limited_provider": False,
            "target_region_count": "all",
            "max_target_groups": 3,
            "orientation_clockwise_degrees": 0,
            "target_prompt": str(target_prompt),
            "gpt_config": str(gpt_config),
            "target_backend": "original_project_relay_gpt",
            "paid_api_user_authorized": True,
            "target_response_schema": "v7_name_scope_reason_description",
            "target_requests_concurrency": 3,
            "max_api_attempts": 2,
            "allow_empty_frame_observations": True,
            "name_policy": str(name_policy),
            "name_calibration": str(name_calibration),
            "target_prompt_sha256": hashlib.sha256(target_prompt.read_bytes()).hexdigest(),
            "name_policy_sha256": hashlib.sha256(name_policy.read_bytes()).hexdigest(),
            "name_calibration_sha256": hashlib.sha256(name_calibration.read_bytes()).hexdigest(),
            "native_profile": "native_dinov3_vits16_name_or_description384_v1",
            "GT_used": False, "holdout_opened": False,
            "export": {"ownership_policy": {
                "min_score": 0.0, "overlap_margin": .05,
                "min_points": 1, "tie_tolerance": 1e-12}},
        }
        policy_path = internal / "execution_policy.json"
        policy_path.write_text(json.dumps(policy, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        settings_path = internal / "gpt_public_settings.json"
        settings_path.write_text(json.dumps(gpt_settings.public(), ensure_ascii=False,
                                            indent=2) + "\n", encoding="utf-8")
        plan = {
            "schema": "realsg_single_command_plan_v1",
            "input": str(Path(args.input).resolve()),
            "output": str(out),
            "capture_manifest": str(manifest),
            "sampling_policy": str(sampling),
            "execution_policy": str(policy_path),
            "mask_source": "SAM2.1_AMG_only",
            "frontend": "source → normals → superpoints → AMG → MV3DIS → target GPT → DINOv3 → consensus/joint → ScanNet-SG",
            "frame_stride": args.stride,
            "holdout_count": len(sampling_value["holdout_frame_ids"]),
            "source_voxel_m": .01,
            "GT_used": False,
        }
        (internal / "single_command_plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.check_inputs:
        print((internal / "single_command_plan.json").read_text(encoding="utf-8"))
        return

    build = out / "construction/build"
    command = [sys.executable, str(SCRIPT / "realsg/stages/pipeline.py"),
               "--manifest", str(manifest), "--policy", str(policy_path),
               "--output", str(build)]
    if args.stop_after:
        command.extend(["--stop-after", args.stop_after])
    env = {**os.environ, "PYTHONPATH": str(SCRIPT), "PYTHONUNBUFFERED": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    if args.stop_after:
        print(json.dumps({"status": "paused_after_stage", "stage": args.stop_after,
                          "output": str(out), "resume": "Repeat input/output and sampling arguments with --resume; omit --stop-after"}, ensure_ascii=False))
        return
    native = build / "semantic_refinement/predicted/native"
    from realsg.product_bundle import build_product_bundle
    product = build_product_bundle(
        build, native, manifest, out,
        extra_inputs=(target_prompt, name_policy, name_calibration))
    if not product["scene_file_closure_complete"]:
        raise ValueError("Product construction dependencies are unresolved; inspect product.json")
    print(out)


if __name__ == "__main__":
    main()
