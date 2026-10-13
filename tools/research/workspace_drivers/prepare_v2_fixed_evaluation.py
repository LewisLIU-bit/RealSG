"""Prepare separate fixed evaluator declarations; never build candidates."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuation-seed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed = json.loads(args.continuation_seed.read_text())
    bundle = Path(seed["supervisor"]["path"]).parent
    sys.path.insert(0, str(bundle))
    from continue_coherent_cycle import inspect_seed, record, read, save_new
    _, jobs = inspect_seed(args.continuation_seed, record(args.continuation_seed)["sha256"])
    root = bundle.parent.parent
    scan = root / "scan200_work"
    expansion = root / "scan200_expansion_work"
    hypersim = root / "esam_hypersim_work"
    native_baselines = [scan / "evaluation_results.json", expansion / "first_completed_scan_evaluation.json"]
    native_baselines += sorted(expansion.glob("*_independent_evaluation.json"))
    contexts = []
    for job in jobs:
        dataset, scene = job["identity"]
        if job["input"]["item"]["domain_kind"] == "unlabeled_mesh":
            native = [path for path in native_baselines if any(
                row.get("scene_id") == scene and row.get("profile") == "v19"
                for row in read(path).get("results", []))]
            if len(native) != 1:
                raise ValueError("Each scan needs exactly one frozen native baseline receipt")
            references = [record(native[0])]
            if not any(row.get("scene_id") == scene and row.get("profile") == "ESAM"
                       for row in read(native[0]).get("results", [])):
                references.append(record(expansion / "esam_only_evaluation.json"))
            protocol = dict(kind="scannet_native_mesh_points", baselines=references)
        else:
            manifest = read(job["core"]["manifest"]["path"])
            native = Path(manifest["ground_truth_source"])
            gt_sources = dict(scene_metadata=record(native / "_detail/metadata_scene.csv"))
            for key, suffix in (("bbox_positions", "positions"), ("bbox_extents", "extents"),
                                ("bbox_orientations", "orientations")):
                gt_sources[key] = record(native / "_detail/mesh" /
                    ("metadata_semantic_instance_bounding_box_object_aligned_2d_" + suffix + ".hdf5"))
            for frame in manifest["frames"]:
                prefix = native / f"images/scene_{frame['source_camera']}_geometry_hdf5/frame.{frame['source_camera_frame']:04d}"
                gt_sources["semantic:" + str(frame["frame_id"])] = record(str(prefix) + ".semantic.hdf5")
                gt_sources["instance:" + str(frame["frame_id"])] = record(str(prefix) + ".semantic_instance.hdf5")
            repo = Path("/home/lewisliu/PartAware-SG")
            runtime = dict(partaware_geometry=record(repo / "scannet/script/partaware/geometry.py"),
                point_official_implementation=record(scan / "reference/mmdet3d/evaluation/functional/scannet_utils/evaluate_semantic_instance.py"),
                clip_checkpoint=record(repo / "checkpoints/clip/ViT-B-16.pt"))
            protocol = dict(kind="hypersim_fixed_boxes_and_common_observed_points",
                point_wrapper=record(hypersim / "evaluate.py"), domain_source=record(hypersim / "domain.py"),
                box_evaluator=record(repo / "scannet/script/evaluate_hypersim.py"),
                registration=record(hypersim / "registration.json"),
                observed_domain=record(hypersim / "observed_domain.npz"),
                domain_receipt=record(hypersim / "domain_receipt.json"),
                evaluation_GT=record(hypersim / "evaluation_GT.npz"), GT_receipt=record(hypersim / "GT_receipt.json"),
                comparison=record(hypersim / "comparison.json"),
                box_baseline=record(Path(job["core"]["source"]) / "evaluation.json"),
                GT_sources=gt_sources, runtime_sources=runtime, expected_point_GT_instances=104,
                expected_box_GT_instances=109)
        contexts.append(dict(dataset=dataset, scene=scene, protocol=protocol))
    value = dict(schema="eviscene.coherent_fixed_evaluation_seed.v1",
        supervisor=record(bundle / "evaluate_coherent_suite.py"), continuation_seed=record(args.continuation_seed),
        scan_wrapper=record(scan / "evaluate_scan200.py"),
        score_audit_helper=record(bundle.parent / "native_anchor_candidate/evaluator_input_audit.py"),
        construction_record_publisher=record(bundle / "publish_construction_record.py"),
        official_evaluator_manifest=record(scan / "scannet_evaluator_source.json"), contexts=contexts,
        output_root=str(args.output.parent / "fixed_evaluation"),
        evaluation_contract=dict(fixed_evaluators_unchanged=True, GT_used_only_in_evaluation=True,
            new_API_calls=0, training=False, no_baseline_rerun=True, same_policy_all_scenes=True))
    from evaluate_coherent_suite import inspect_evaluation_seed, scan_baselines
    save_new(args.output, value)
    inspect_evaluation_seed(args.output, record(args.output)["sha256"])
    for context in contexts:
        if context["protocol"]["kind"] == "scannet_native_mesh_points":
            scan_baselines(context["protocol"], context["scene"])
    print(json.dumps(dict(prepared=True, contexts=len(contexts), seed=record(args.output),
        candidate_construction_executed=False, AP_computed=False, evaluators_unchanged=True), indent=2))


if __name__ == "__main__":
    main()
