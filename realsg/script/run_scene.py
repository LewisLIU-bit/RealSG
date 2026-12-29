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
sys.dont_write_bytecode = True
import signal
import time
from contextlib import nullcontext

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "realsg/script"
def run_pipeline(command, env):
    # Keep the inner pipeline tied to this launcher.  The queue starts this
    # process in its own session; forwarding SIGTERM prevents a stopped
    # launcher from leaving pipeline.py alive while it still owns .pipeline.lock.
    child = subprocess.Popen(command, cwd=ROOT, env=env)
    previous_signal = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    stopping = {"signal": None, "deadline": None}
    def forward(signum, _frame):
        if stopping["signal"] is not None:
            return
        stopping.update(signal=signum, deadline=time.monotonic() + 15)
        # Do not call wait inside a signal handler: Popen.wait may hold its lock.
        try:
            os.kill(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    try:
        while True:
            try:
                return_code = child.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if stopping["deadline"] is not None and time.monotonic() >= stopping["deadline"]:
                    child.kill()
                    return_code = child.wait()
                    break
    finally:
        signal.signal(signal.SIGTERM, previous_signal)
        signal.signal(signal.SIGINT, previous_int)
    if stopping["signal"] is not None:
        raise SystemExit(128 + stopping["signal"])
    return return_code

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Calibrated RGB-D, ARKitScenes RAW folder, ScanNet .sens/folder, MultiScan RAW folder, or Princeton ReScan scene_X/color/scene_X_N.h264")
    ap.add_argument("--input-cache-root", help="Persistent decoded-native-input cache outside the repository; default REALSG_INPUT_CACHE_ROOT or ~/datasets/realsg_input_cache")
    ap.add_argument("--output", required=True, help="Fresh product directory")
    ap.add_argument('--seed-workers', type=int, choices=(1, 2, 3),
                    help='Maximum concurrent GPT parents for automatic fine_seeds (default 1)')
    ap.add_argument('--seed-max-mib', type=int, default=48,
        help='Total request budget in MiB for new fine_seeds (default and maximum 48). Keep native size; JPEG quality floor 80, then drop redundant views.')
    ap.add_argument("--max-frames", type=int,
                    help="Override the per-scene cap (default 1000, minimum argument 2). Adaptive coverage keeps at least 600 frames when available and allowed by the cap. Frozen runs keep their frames.")
    ap.add_argument("--stride", type=int, default=None, help="Check the stride of a legacy frozen run on resume")
    ap.add_argument("--holdout-count", type=int, default=0)
    ap.add_argument("--region-growth-threshold", type=float, default=None,
                    help="MV3DIS affinity threshold in [0,1]; fresh default 0.6, resume keeps frozen value")
    ap.add_argument("--minimum-object-points", type=int, default=300)
    ap.add_argument("--minimum-unknown-points", type=int, default=500)
    ap.add_argument("--source-sor-neighbors", type=int, default=50,
                    help="SOR after source voxel fusion; 0 disables, e.g. 50 enables")
    ap.add_argument("--source-sor-std-ratio", type=float, default=2.0)
    ap.add_argument("--reuse-preprocessing-from",
                    help="Reuse verified source/normal/superpoint/AMG/segmentation from a persistent cache or run")
    ap.add_argument('--preprocessing-reuse-mode',choices=['all','inputs'],default='all',
                    help='inputs reuses source/normals/base superpoints/AMG and recomputes segmentation')
    ap.add_argument('--reuse-coarse-product', help='Reuse a published coarse graph and restart fine identities')
    ap.add_argument('--coarse-history', help='Retained construction_history.tar.gz for that product')
    ap.add_argument("--depth-visibility-mode",choices=["legacy","occlusion-aware"],default="occlusion-aware",help="Named depth-vote comparison; production default ignores foreground occlusion")
    ap.add_argument("--reuse-amg-from",help="Verified shared AMG pool; cross-view masks require identical calibrated observations")
    ap.add_argument("--prepare-inputs-only", action="store_true", help="Decode/verify the input cache and stop before build configuration or model/API work")
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from frozen inputs in an existing product directory")
    ap.add_argument("--stop-after", help="Stop after a pipeline stage; --resume continues the frozen run")
    args = ap.parse_args(argv)
    if args.seed_max_mib < 1:
        ap.error('--seed-max-mib must be a positive integer')
    if args.max_frames is not None and args.max_frames < 2:
        ap.error("--max-frames must be at least 2")
    if (args.stride is not None and args.stride < 1) or args.holdout_count < 0:
        ap.error("stride must be positive and holdout-count must not be negative")
    if not args.resume and (args.stride is not None or args.holdout_count):
        ap.error("New builds use adaptive coverage sampling without holdout")
    if args.source_sor_neighbors < 0 or not 0 < args.source_sor_std_ratio < float('inf'):
        ap.error("SOR requires nonnegative neighbor count and finite positive std ratio")
    if (args.minimum_object_points < 1
            or args.minimum_unknown_points < args.minimum_object_points):
        ap.error("Invalid identity support policy")
    if args.region_growth_threshold is not None and not 0 <= args.region_growth_threshold <= 1:
        ap.error("region-growth-threshold must be finite and in [0,1]")
    out = Path(args.output).expanduser().resolve()
    if (out / "preprocessing_cache.json").is_file() and args.stop_after not in {
            "source", "normals", "superpoints", "amg", "segmentation"}:
        raise ValueError("Persistent preprocessing cache is sealed; use a separate experiment output")
    if args.resume:
        if not out.is_dir():
            raise FileNotFoundError("Resume product directory not found: " + str(out))
    elif out.exists():
        raise FileExistsError("Fresh output required: " + str(out))

    sys.path.insert(0, str(SCRIPT))
    from realsg import mask_source
    from realsg.native_inputs import adapt_input
    original_input = str(Path(args.input).expanduser().resolve(strict=True))
    prepared_input = adapt_input(args.input, args.input_cache_root,
                                 frozen_resume=args.resume and (out / "construction/input/capture_manifest.json").is_file())
    if args.prepare_inputs_only:
        print(json.dumps({"stage": "input_adaptation", "status": "ready",
                          "original_input": original_input, "prepared_input": str(prepared_input)}), flush=True)
        return
    input_binding_path = out / "construction/input/native_source.json"
    input_binding = {"original_input": original_input, "prepared_input": str(prepared_input)}
    if args.resume and input_binding_path.is_file():
        if json.loads(input_binding_path.read_text()) != input_binding:
            raise ValueError("Resume native source/cache path differs from the frozen run")
    args.input = str(prepared_input)

    target_prompt = ROOT / "realsg/script/realsg/config/coarse_names.txt"
    name_policy = ROOT / "realsg/script/realsg/config/name_consensus_policy.json"
    name_calibration = ROOT / "realsg/script/realsg/config/name_consensus_calibration.json"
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
        sys.path.insert(0, str(SCRIPT))
        from realsg.scan_input import resolve_scan_root
        if Path(frozen_sampling["input_root"]).resolve() != resolve_scan_root(args.input):
            raise ValueError("Resume input path differs from frozen run")
        if ((args.stride is not None and frozen_sampling["frame_stride"] != args.stride)
                or (args.stride is not None and frozen_sampling["holdout_count"] != args.holdout_count)):
            raise ValueError("Resume stride/holdout differs from frozen run")
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        target_prompt = Path(policy["target_prompt"])
        if (args.region_growth_threshold is not None
                and policy.get("mv3dis_region_growth_threshold") != args.region_growth_threshold):
            raise ValueError("Resume MV3DIS growth threshold differs from frozen run")
        for key in ("minimum_object_points", "minimum_unknown_points"):
            if policy.get(key) != getattr(args, key):
                raise ValueError("Resume identity/semantic policy differs: " + key)
        for key, default in (("source_sor_neighbors", 0), ("source_sor_std_ratio", 2.0)):
            if policy.get(key, default) != getattr(args, key):
                raise ValueError("Resume source SOR policy differs: " + key)
        if args.reuse_amg_from and policy.get("amg_reuse_pool") != str(Path(args.reuse_amg_from).resolve()):
            raise ValueError("Resume AMG cache differs")
        if policy["depth_reliability"].get("visibility_mode","occlusion-aware") != args.depth_visibility_mode:
            raise ValueError("Resume depth visibility mode differs")
        mask_source.require_current(policy.get('mask_source'))
        capture = json.loads(manifest.read_text(encoding="utf-8"))
        if len(capture["frames"]) != policy["named_frames"]:
            raise ValueError("Frozen capture and policy frame counts differ")
        sampling_value = json.loads(sampling.read_text(encoding="utf-8"))
    else:
        sys.path.insert(0, str(SCRIPT))
        if not args.reuse_preprocessing_from:
            mask_source.assets()
        if args.reuse_amg_from:
            mask_source.verify_manifest(mask_source.DEFAULT,
                json.loads((Path(args.reuse_amg_from)/'mask_manifest.json').read_text()))
        from realsg.gpt_vision import Settings
        gpt_settings = Settings.load(gpt_config)
        from realsg.scan_input import prepare_capture
        manifest, sampling_path = prepare_capture(
            args.input, internal, frame_stride=args.stride,
            holdout_count=args.holdout_count, max_frames=args.max_frames)
        if original_input != str(prepared_input):
            input_binding_path.write_text(json.dumps(input_binding, indent=2) + "\n")
        sampling = Path(sampling_path)
        capture = json.loads(manifest.read_text(encoding="utf-8"))
        sampling_value = json.loads(sampling.read_text(encoding="utf-8"))

        from realsg.spatial_boundary import frozen_policy, load_policy
        boundary_policy=frozen_policy() if args.depth_visibility_mode=="occlusion-aware" else None
        from realsg.mirror_detection import frozen_policy as frozen_mirror_policy
        mirror_policy=frozen_mirror_policy()
        if boundary_policy:load_policy(boundary_policy)
        from realsg.fine_match_evidence import reciprocal_matcher_binding
        from realsg.segmast3r_adapter import CHECKPOINT
        from realsg.deployment import installed_path
        head = os.environ.get('REALSG_MATCH_HEAD', 'auto')
        if head == 'auto':
            weights = installed_path('lgv2_checkpoint', CHECKPOINT.with_name('muviseg_lgv2.pth'))
            head = 'lgv2' if weights.is_file() else 'cosine'
        if head not in ('lgv2', 'cosine'):
            raise ValueError('REALSG_MATCH_HEAD must be auto, lgv2 or cosine')
        if head == 'lgv2':
            reciprocal_matcher_binding()
        from realsg.execution_tuning import mode
        policy = {
            "execution_mode": mode(),
            "schema": "realsg_single_command_policy_v1",
            "mask_source": mask_source.DEFAULT,
            "amg_reuse_pool":str(Path(args.reuse_amg_from).resolve()) if args.reuse_amg_from else None,
            "hierarchy": {"enabled": True, "route":"fixed_identity_segmast3r", "association_mode":"joint_camera_metric", "match_head":head, "fine_excludes_envelope": True},
            "design": str(ROOT / "docs/PIPELINE.md"),
            "source_voxel_m": .01,
            "spatial_boundary": boundary_policy,
            "mirror_detection": mirror_policy,
            "source_sor_neighbors": args.source_sor_neighbors,
            "source_sor_std_ratio": args.source_sor_std_ratio,
            "depth_reliability": {"visibility_mode":args.depth_visibility_mode,"enabled": True, "min_support": 2, "min_consistent_fraction": .5,
                                  "absolute_depth_m": .12, "relative_depth_m": .05},
            "small_node_distance_m": .10,
            "mv3dis_region_growth_threshold": .6 if args.region_growth_threshold is None else args.region_growth_threshold,
            "minimum_object_points": args.minimum_object_points,
            "minimum_unknown_points": args.minimum_unknown_points,
            "named_frames": len(capture["frames"]),
            "limited_provider": False,
            "target_region_count": "eligible",
            "target_batch_size": 8,
            "max_target_groups": 3,
            "orientation_clockwise_degrees": 0,
            "target_prompt": str(target_prompt),
            "gpt_config": str(gpt_config),
            "target_backend": "original_project_relay_gpt",
            "paid_api_user_authorized": True,
            "target_response_schema": "coarse_names_v2",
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
            "mask_source": policy["mask_source"],
            "frontend": "DAM finite-mirror verification/depth exclusion -> depth fusion/dual reliability/SOR/SpatialLM legacy perimeter crop -> superpoints/UnSAMv2+ RGB-D consensus/MV3DIS -> shared keyframe GPT naming -> multiview coarse assembly; fine final-parent up-to-twelve complementary-view fixed identities/SegMASt3R shared pair matching/conditional batched mask and point GPT review/complete measured export -> matched wall-free domains and final features",
            "frame_stride": sampling_value["frame_stride"],
            "mv3dis_region_growth_threshold": .6 if args.region_growth_threshold is None else args.region_growth_threshold,
            "holdout_count": len(sampling_value["holdout_frame_ids"]),
            "source_voxel_m": .01,
            "source_sor_neighbors": args.source_sor_neighbors,
            "source_sor_std_ratio": args.source_sor_std_ratio,
            "depth_reliability": {"visibility_mode":args.depth_visibility_mode,"enabled": True, "min_support": 2, "min_consistent_fraction": .5,
                                  "absolute_depth_m": .12, "relative_depth_m": .05},
            "small_node_distance_m": .10,
            "GT_used": False,
        }
        plan.update(max_frames=sampling_value["max_frames"], sampling_mode=sampling_value["sampling_mode"],
                    build_count=len(capture["frames"]))
        (internal / "single_command_plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not args.check_inputs:
        print(json.dumps({"stage": "frame_selection", "status": "frozen" if args.resume else "selected",
                          "source_frames": sampling_value.get("source_frame_count"), "build_frames": len(capture["frames"]),
                          "max_frames": sampling_value.get("max_frames"), "requested_max_frames": args.max_frames,
                          "stop_reason": (sampling_value.get("automatic_sampling_rule") or {}).get("stop_reason"),
                          "sampling_mode": sampling_value.get("sampling_mode")}), flush=True)
    if args.check_inputs:
        print((internal / "single_command_plan.json").read_text(encoding="utf-8"))
        return

    build = out / "construction/build"
    reuse_receipt = build / "preprocessing_reuse.json"
    if args.resume and reuse_receipt.is_file():
        frozen_parent = json.loads(reuse_receipt.read_text(encoding="utf-8"))["parent"]
        if args.reuse_preprocessing_from:
            from realsg.preprocessing_cache import build_path
            if build_path(args.reuse_preprocessing_from) != Path(frozen_parent):
                raise ValueError("Resume preprocessing cache differs from frozen import")
        args.reuse_preprocessing_from = frozen_parent
    command = [sys.executable, str(SCRIPT / "realsg/stages/pipeline.py"),
               "--manifest", str(manifest), "--policy", str(policy_path),
               "--output", str(build), "--seed-max-mib", str(args.seed_max_mib)]
    if args.stop_after:
        command.extend(["--stop-after", args.stop_after])
    if args.reuse_preprocessing_from:
        command.extend(["--reuse-preprocessing-from", str(Path(args.reuse_preprocessing_from).resolve())])
        command.extend(['--preprocessing-reuse-mode',args.preprocessing_reuse_mode])
    if bool(args.reuse_coarse_product) != bool(args.coarse_history):
        ap.error('--reuse-coarse-product and --coarse-history must be supplied together')
    if args.reuse_coarse_product:
        if not args.reuse_preprocessing_from:
            ap.error('Coarse recovery requires --reuse-preprocessing-from for the measured source/AMG cache')
        command.extend(['--reuse-coarse-product', str(Path(args.reuse_coarse_product).resolve()),
                        '--coarse-history', str(Path(args.coarse_history).resolve())])
    from realsg.proxy_env import child_environment
    env = {**child_environment(), "PYTHONPATH": str(SCRIPT), "PYTHONUNBUFFERED": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    if args.seed_workers is not None:
        env['REALSG_SEED_WORKERS'] = str(args.seed_workers)
    return_code = run_pipeline(command, env)
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    if args.stop_after:
        print(json.dumps({"status": "paused_after_stage", "stage": args.stop_after,
                          "output": str(out), "resume": "Repeat input/output and sampling arguments with --resume; omit --stop-after"}, ensure_ascii=False))
        return
    from realsg.runtime_profile import PROFILE
    PROFILE.configure(out / 'construction' / 'timings')
    from realsg.run_usage import summarize_usage
    with PROFILE.span('product.usage_accounting'):
        (internal / "usage_summary.json").write_text(json.dumps(summarize_usage(build),ensure_ascii=False,indent=2)+"\n")
    native = build / "final_object_refinement/native"
    from realsg.product_bundle import build_product_bundle
    print(json.dumps({'stage':'product','status':'running','percent':0,'progress_bar':'[--------------------]'}),flush=True)
    bundle_started=__import__('time').perf_counter()
    lease = nullcontext()
    if os.environ.get('REALSG_RESOURCE_BROKER'):
        from realsg.resource_budget import ResourceLease
        lease = ResourceLease('product',os.environ['REALSG_RESOURCE_BROKER'],len(capture['frames']))
    product_out = out
    if os.environ.get('REALSG_LOCAL_PRODUCT_OUTPUT'):
        product_out = Path(os.environ['REALSG_LOCAL_PRODUCT_OUTPUT']).resolve()
        from realsg.local_workspace import filesystem
        product_out.parent.mkdir(parents=True, exist_ok=True)
        if filesystem(product_out.parent) != 'ext4' or product_out == out or product_out.exists():
            raise ValueError('Local product publication requires a fresh WSL ext4 output')
    with lease:
        product = build_product_bundle(
            build, native, manifest, product_out,
            extra_inputs=(target_prompt, name_policy, name_calibration),
            published_output=os.environ.get("REALSG_ARCHIVE_DESTINATION"))
    if not product["scene_file_closure_complete"]:
        raise ValueError("Product construction dependencies are unresolved; inspect product.json")
    print(json.dumps({'stage':'product','status':'complete','percent':100,'progress_bar':'[####################]','elapsed_s':__import__('time').perf_counter()-bundle_started}),flush=True)
    print(product_out)


if __name__ == "__main__":
    main()
