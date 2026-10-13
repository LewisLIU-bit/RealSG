"""Verify the pure v2 reader on sampled actual measured stage masks, no AP.

Sampling bounds this interface probe's CPU memory. It is not a new proposal,
full candidate replay, accuracy experiment or extra independent view.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.context.read_text())
    bundle = Path(spec["runtime_sources"]["bundle_replay"]["path"]).parent
    sys.path.insert(0, str(bundle))
    import bundle_replay
    from final_package_export import (export_exact_final_package, load_capture_files,
                                      sign_file, verify_file)
    for binding in spec["runtime_sources"].values():
        verify_file(binding)
    graph = json.loads(verify_file(spec["inputs"]["graph"]).read_text())
    observed = verify_file(spec["inputs"]["observed_cloud"])
    import open3d as o3d
    measured = o3d.io.read_point_cloud(str(observed))
    xyz = np.asarray(measured.points).copy()
    colors = np.asarray(measured.colors)
    if colors.shape != xyz.shape or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Actual upstream observed point/color cloud required")
    channels = np.rint(colors * 255).astype(np.int64)
    ids = channels[:, 0] + 255 * channels[:, 1] + 255**2 * channels[:, 2]
    selection = np.unique(np.linspace(0, len(xyz) - 1, min(4096, len(xyz)), dtype=np.int64))
    xyz, ids = xyz[selection], ids[selection]
    keys = list(graph["object_nodes"]["nodes"])
    masks = np.asarray([ids == int(key) for key in keys], dtype=bool)
    _, jobs, kd, kc, scale, registration = load_capture_files(
        spec["inputs"]["manifest"]["path"], registration_proof_record=spec.get("rgbd_registration_proof"))
    anchor = json.loads(verify_file(spec["anchor_receipt"]).read_text())
    originals = [dict(frame_id=job["frame_id"], rgb=sign_file(job["rgb"]),
                     **{key: frame[key] for key in ["pose", "depth", "original_mask", "raw_mask_cache", "instance_json"]})
                 for job, frame in zip(jobs, anchor["frame_inputs"])]
    args.output.mkdir(parents=True, exist_ok=False)
    _, capture = export_exact_final_package(args.output / "exact_sampled_package", xyz=xyz,
        native_masks=masks, final_residuals=np.zeros((0, len(xyz)), bool), native_keys=keys,
        source_peer_indices=np.zeros(0, np.int64),
        pre_binding={key: spec["inputs"][key] for key in ["graph", "tracks", "cloud", "observed_cloud"]},
        original_frames=originals, intrinsics_depth=kd, intrinsics_color=kc,
        depth_scale=scale, registration_proof=registration)
    data, proof = bundle_replay._independent_evidence(spec, capture, args.output)
    if data["independent_labels"].shape != (len(jobs), len(xyz)):
        raise ValueError("Actual v2 original-point source shape differs")
    from independent_adjudication import validate_source_binding
    # Validate through the public adjudicator's usual source-binding contract
    # without constructing identities or reading a GT annotation.
    binding = data["independent_binding"]
    centers = np.asarray([np.loadtxt(job["pose"])[:3, 3] for job in jobs], np.float64)
    validate_source_binding(binding, data["independent_labels"], data["independent_pixel_ids"],
                            centers, source="independent")
    if (binding["measured_domain_sha256"] != bundle_replay.array_sha256(xyz)
            or binding["labels_sha256"] != bundle_replay.array_sha256(data["independent_labels"])
            or binding["pixel_ids_sha256"] != bundle_replay.array_sha256(data["independent_pixel_ids"])):
        raise ValueError("Actual v2 source labels/pixels are not bound to this measured sample")
    receipt = dict(complete=True, sampled_measured_stage_interface_only=True,
        context=sign_file(args.context), probe=sign_file(__file__),
        actual_original_frames_consumed=len(jobs), sampled_measured_points=len(xyz),
        independent_source=sign_file(args.output / "bundle_independent_evidence/source_entity_evidence_v2.json"),
        v1_frames_consumed=False, model_inference=False, new_API_calls=0, GT_used=False,
        full_candidate_replay=False, new_graph_nodes_published=False, AP_computed=False)
    (args.output / "probe_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
