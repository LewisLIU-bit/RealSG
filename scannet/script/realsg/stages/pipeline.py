#!/usr/bin/env python3
"""Build a single scan with AMG-only MV3DIS, region GPT, DINOv3, consensus and ScanNet-SG export."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scannet/script"
sys.path.insert(0, str(SCRIPT))


def asset(path):
    p = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return {"path": str(p), "sha256": h.hexdigest(), "size": p.stat().st_size}


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def validate_stage_contract(name, *, capture, policy, source, out, refinement):
    if name == "targets":
        plan = json.loads((out / "prepared/query_plan.json").read_text(encoding="utf-8"))
        responses = json.loads((out / "targets/responses.json").read_text(encoding="utf-8"))
        rows = responses.get("observations", [])
        requests = plan.get("requests", [])
        if (len(rows) != len(requests)
                or {x.get("target_uid") for x in rows} != {x.get("target_uid") for x in requests}
                or any(x.get("query_state") != "completed" for x in rows)):
            raise ValueError("A required GPT object-region request failed; graph cannot continue")
    elif name == "joint":
        plan = json.loads((refinement / "joint/plan.json").read_text(encoding="utf-8"))
        responses = json.loads((refinement / "joint/responses.json").read_text(encoding="utf-8"))
        rows = responses.get("regions", [])
        if len(rows) != len(plan.get("requests", [])) or any(x.get("state") != "completed" for x in rows):
            raise ValueError("A scheduled GPT joint-recognition request failed; graph cannot complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "policy", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--stop-after", help="Stop after this stage; resume with the same inputs")
    parser.add_argument("--reuse-preprocessing-from",
                        help="Read-only verified source/normal/superpoint/AMG parent run")
    args = parser.parse_args()

    manifest, policy_path, out = (Path(x).resolve() for x in
                                  (args.manifest, args.policy, args.output))
    capture = json.loads(manifest.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if capture.get("GT_used", False) or policy.get("GT_used") is not False:
        raise ValueError("Generation must not use GT")
    if capture.get("frame_role") != "build":
        raise ValueError("Only the frozen build manifest may construct a scan")
    if len(capture["frames"]) != policy["named_frames"] or policy.get("source_voxel_m") != .01:
        raise ValueError("Frozen build-frame count / source voxel mismatch")
    if policy.get("mask_source") != "SAM2.1_AMG_only":
        raise ValueError("Main pipeline requires the frozen AMG-only mask pool")
    for key in ("gpt_config", "target_prompt", "name_policy", "name_calibration"):
        if not policy.get(key) or not Path(policy[key]).is_file():
            raise FileNotFoundError("Required region semantic asset is missing: " + key)

    out.mkdir(parents=True, exist_ok=True)
    records = out / "execution"
    records.mkdir(exist_ok=True)
    binding = {
        "manifest": asset(manifest), "policy": asset(policy_path), "runner": asset(__file__),
        "dataset": capture["dataset"], "scan_id": capture["scene_id"],
        "GT_used": False, "holdout_opened": False,
    }
    run_binding = out / "run_binding.json"
    if run_binding.exists():
        if json.loads(run_binding.read_text(encoding="utf-8")) != binding:
            raise ValueError("Run inputs/code changed; use a new output directory")
    else:
        save(run_binding, binding)

    imported = {}
    if args.reuse_preprocessing_from:
        parent = Path(args.reuse_preprocessing_from).resolve(strict=True)
        parent_binding = json.loads((parent / "run_binding.json").read_text(encoding="utf-8"))
        if parent_binding["manifest"] != binding["manifest"] or parent == out:
            raise ValueError("Preprocessing reuse requires exact same capture manifest and a different run")
        parent_policy = json.loads(Path(parent_binding["policy"]["path"]).read_text(encoding="utf-8"))
        for key in ("source_voxel_m", "named_frames"):
            if parent_policy.get(key) != policy.get(key):
                raise ValueError("Preprocessing policy changed: " + key)
        for name in ("source", "normals", "superpoints", "amg"):
            receipt_path = parent / "execution" / (name + ".json")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("exit_code") != 0 or any(
                    asset(row["path"]) != row for row in receipt.get("outputs", [])):
                raise ValueError("Parent preprocessing stage is incomplete or changed: " + name)
            worker = receipt["binding"]["worker"]
            if asset(worker["path"]) != worker:
                raise ValueError("Parent preprocessing worker changed: " + name)
            imported[name] = {"receipt": asset(receipt_path), "outputs": receipt["outputs"]}
        for name in ("source", "source_oriented", "superpoints.npy", "superpoints.json", "amg"):
            target = out / name
            source_path = parent / name
            if not target.exists():
                target.symlink_to(source_path, target_is_directory=source_path.is_dir())
            if target.resolve() != source_path.resolve():
                raise ValueError("Imported preprocessing link differs: " + name)
        save(out / "preprocessing_reuse.json", {
            "parent": str(parent), "read_only_preprocessing": True, "stages": imported,
        })

    py = sys.executable
    source = out / "source_oriented/source_manifest.json"
    owner = out / "segmentation/min200/instance_labels.npy"
    proposal = out / "segmentation/min200/proposal_manifest.json"
    superpoints = out / "superpoints.npy"
    prepared = out / "prepared"
    visual_root = out / "visual_features"
    refinement = out / "semantic_refinement"
    stages = []

    def stage(name, worker, command_args, outputs, inputs=(), python=None):
        worker_path = SCRIPT / worker
        stages.append((name, worker_path, list(map(str, command_args)),
                       [out / item for item in outputs], [Path(item) for item in inputs], python or py))

    stage("source", "realsg/frontends/mv3dis_prepare_source.py",
          ["--manifest", manifest, "--output", out / "source",
           "--frame-count", "0", "--voxel-m", ".01"],
          ["source/source_manifest.json", "source/source_rgb.ply",
           "source/source_visualization_config.json"], [manifest])
    stage("normals", "realsg/frontends/mv3dis_orient_normals.py",
          ["--source-manifest", out / "source/source_manifest.json",
           "--output", out / "source_oriented"],
          ["source_oriented/source_manifest.json", "source_oriented/source_rgb.ply",
           "source_oriented/source_visualization_config.json"],
          [out / "source/source_manifest.json"])
    stage("superpoints", "realsg/frontends/aq3d_source_superpoints.py",
          ["--source", out / "source_oriented/source_geometry.npz", "--output", superpoints,
           "--k", "12", "--radius", ".10", "--threshold", ".01", "--min-size", "20"],
          ["superpoints.npy", "superpoints.json"], [source])
    stage("amg", "realsg/frontends/mv3dis_generate_masks.py",
          ["--source-manifest", source, "--output", out / "amg", "--crop-n-layers", "0"],
          ["amg/mask_manifest.json"], [source])
    stage("segmentation", "realsg/frontends/mv3dis_run.py",
          ["--source-manifest", source, "--mask-manifest", out / "amg/mask_manifest.json",
           "--superpoints", superpoints, "--output", out / "segmentation",
           "--contract-version", "v5"],
          ["segmentation/min200/instance_labels.npy",
           "segmentation/min200/proposal_manifest.json"],
          [source, out / "amg/mask_manifest.json", superpoints])
    stage("plan", "realsg/stages/target_plan.py",
          ["--source-manifest", source, "--owner", owner, "--policy", policy_path,
           "--output", prepared],
          ["prepared/query_plan.json", "prepared/selection_before_queries.json",
           "prepared/support/support_manifest.json", "prepared/completion.json"],
          [source, owner, policy_path])
    visual_outputs = ["visual_features/features.json", "visual_features/observations.json",
                      "visual_features/visual_manifest.json", "visual_features/completion.json"]
    visual_outputs.extend("visual_features/projected_masks/" + str(row["frame_id"]) + ".npz"
                          for row in capture["frames"])
    stage("dino_visual", "realsg/stages/dinov3_visual_embeddings.py",
          ["--source-manifest", source, "--owner", owner,
           "--support-manifest", prepared / "support/support_manifest.json",
           "--output", visual_root],
          visual_outputs,
          [source, owner, prepared / "support/support_manifest.json"])
    stage("targets", "realsg/stages/target_recognition.py",
          ["--plan", prepared / "query_plan.json", "--policy", policy_path,
           "--output", out / "targets"],
          ["targets/responses.json"], [prepared / "query_plan.json", policy_path])
    stage("attributes", "realsg/stages/region_attributes.py",
          ["--source-manifest", source, "--owner", owner,
           "--proposal-manifest", proposal, "--policy", policy_path,
           "--prepared", prepared, "--responses", out / "targets/responses.json",
           "--visual-features", visual_root, "--visual-observations",
           visual_root / "observations.json", "--visual-manifest",
           visual_root / "visual_manifest.json", "--output", out / "finished"],
          ["finished/attributes.json", "finished/semantics.json", "finished/features.json",
           "finished/observations.json", "finished/semantic_manifest.json",
           "finished/export_bridge_policy.json",
           "finished/native/completion_receipt.json"],
          [source, owner, proposal, policy_path, prepared / "completion.json",
           out / "targets/responses.json", visual_root / "visual_manifest.json"])
    stage("consensus", "realsg/stages/name_consensus.py",
          ["--base-root", out, "--source-manifest", source, "--owner", owner,
           "--responses", out / "targets/responses.json",
           "--support-manifest", prepared / "support/support_manifest.json",
           "--query-plan", prepared / "query_plan.json",
           "--name-policy", policy["name_policy"],
           "--calibration", policy["name_calibration"],
           "--execution-plan", policy["design"], "--output", refinement / "consensus"],
          ["semantic_refinement/consensus/consensus.json"],
          [source, owner, out / "targets/responses.json", policy["name_policy"],
           prepared / "query_plan.json", prepared / "support/support_manifest.json"])
    stage("joint_prepare", "realsg/stages/joint_recognition.py",
          ["--stage", "prepare", "--output", refinement / "joint",
           "--source-manifest", source, "--owner", owner,
           "--responses", out / "targets/responses.json",
           "--base-semantics", out / "finished/semantics.json",
           "--config", policy["gpt_config"], "--execution-plan", policy["design"]],
          ["semantic_refinement/joint/plan.json"],
          [source, owner, out / "targets/responses.json", out / "finished/semantics.json"])
    stage("joint", "realsg/stages/joint_recognition.py",
          ["--stage", "run", "--output", refinement / "joint"],
          ["semantic_refinement/joint/responses.json"],
          [refinement / "joint/plan.json"])
    stage("export", "realsg/stages/native_export.py",
          ["--run", refinement, "--source-manifest", source, "--owner", owner,
           "--proposal-manifest", proposal, "--base", out / "finished",
           "--bridge-policy", out / "finished/export_bridge_policy.json"],
          ["semantic_refinement/predicted/native/instance_cloud.ply",
           "semantic_refinement/predicted/native/source_rgb.ply",
           "semantic_refinement/predicted/native/topology_map.json",
           "semantic_refinement/predicted/native/visualization_config.json",
           "semantic_refinement/predicted/native/VISUALIZE.md",
           "semantic_refinement/reliable/native/instance_cloud.ply",
           "semantic_refinement/reliable/native/source_rgb.ply",
           "semantic_refinement/reliable/native/topology_map.json",
           "semantic_refinement/result_summary.json"],
          [source, owner, proposal, refinement / "consensus/consensus.json",
           refinement / "joint/responses.json", out / "finished/semantics.json",
           out / "finished/features.json", out / "finished/observations.json"])

    stage_names = [row[0] for row in stages]
    if args.stop_after and args.stop_after not in stage_names:
        raise ValueError("Unknown stop stage")

    env = {
        **os.environ, "PYTHONPATH": str(SCRIPT), "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if args.stop_after and args.stop_after not in {row[0] for row in stages}:
        raise ValueError("Unknown/unconfigured stop stage: " + args.stop_after)
    for name, worker, command_args, outputs, inputs, worker_python in stages:
        if name in imported:
            if imported[name]["outputs"] != [asset(path) for path in outputs]:
                raise ValueError("Imported preprocessing outputs changed: " + name)
            validate_stage_contract(name, capture=capture, policy=policy,
                                    source=source, out=out, refinement=refinement)
            print(json.dumps({"stage": name, "status": "imported_verified",
                              "parent": args.reuse_preprocessing_from}), flush=True)
            if args.stop_after == name:
                return
            continue

        command = [worker_python, str(worker)] + command_args
        expected = {
            "argv": command, "cwd": str(ROOT), "worker": asset(worker),
            "inputs": [asset(path) for path in inputs], "policy": binding["policy"],
        }
        receipt_path = records / (name + ".json")
        if receipt_path.exists():
            previous = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (previous.get("binding") != expected
                    or previous.get("exit_code") != 0
                    or previous.get("outputs") != [asset(path) for path in outputs]):
                raise ValueError("Completed stage changed: " + name)
            validate_stage_contract(name, capture=capture, policy=policy,
                                    source=source, out=out, refinement=refinement)
            print(json.dumps({"stage": name, "status": "reused_verified"}), flush=True)
        else:
            started = time.monotonic()
            save(records / (name + "_preflight.json"), {
                "binding": expected, "started_utc": utc(),
                "env_overrides": {key: env[key] for key in
                                  ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                   "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")},
                "GT_used": False, "holdout_opened": False,
            })
            print(json.dumps({"stage": name, "status": "running", "utc": utc()}), flush=True)
            with (records / (name + ".stdout.log")).open("a", encoding="utf-8") as stdout, \
                 (records / (name + ".stderr.log")).open("a", encoding="utf-8") as stderr:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
            if result.returncode:
                save(records / (name + "_failure.json"), {
                    "exit_code": result.returncode, "finished_utc": utc(),
                    "elapsed_s": time.monotonic() - started,
                    "logs": [asset(records / (name + ".stdout.log")),
                             asset(records / (name + ".stderr.log"))],
                })
                raise SystemExit(result.returncode)
            validate_stage_contract(name, capture=capture, policy=policy,
                                    source=source, out=out, refinement=refinement)
            if expected["inputs"] != [asset(path) for path in inputs]:
                raise ValueError("Stage mutated frozen inputs: " + name)
            save(receipt_path, {
                "binding": expected, "exit_code": 0, "finished_utc": utc(),
                "elapsed_s": time.monotonic() - started,
                "outputs": [asset(path) for path in outputs],
                "logs": [asset(records / (name + ".stdout.log")),
                         asset(records / (name + ".stderr.log"))],
            })
            print(json.dumps({"stage": name, "status": "complete",
                              "elapsed_s": time.monotonic() - started}), flush=True)
        if args.stop_after == name:
            return

    native = out / "semantic_refinement/predicted/native"
    assets = ["instance_cloud.ply", "source_rgb.ply", "topology_map.json",
              "visualization_config.json", "VISUALIZE.md"]
    result_summary = json.loads((refinement / "result_summary.json").read_text(encoding="utf-8"))
    profiles = result_summary.get("profiles", {})
    expected_regions = int(result_summary.get("regions", 0))
    if expected_regions <= 0 or not profiles:
        raise ValueError("Final ScanNet-SG graph has no validated modality summary")
    for profile_name, values in profiles.items():
        if (values.get("both_features") != expected_regions
                or values.get("visual_valid") != expected_regions
                or values.get("text_valid") != expected_regions):
            raise ValueError("Final ScanNet-SG graph lacks visual/text features in profile " + profile_name)
    save(out / "completion.json", {
        "schema": "realsg_complete_single_scan_v1", "binding": binding,
        "finished_utc": utc(), "mask_source": "SAM2.1_AMG_only",
        "native": str(native), "all_stages_complete": True,
        "all_nodes_have_visual_and_text": True,
        "quality_independently_accepted": False, "denoising_used": False,
        "GT_used": False, "holdout_opened": False,
        "product_assets": [asset(native / name) for name in assets],
        "result_summary": asset(refinement / "result_summary.json"),
    })
    print(json.dumps({"status": "complete", "native": str(native)}), flush=True)


if __name__ == "__main__":
    main()
