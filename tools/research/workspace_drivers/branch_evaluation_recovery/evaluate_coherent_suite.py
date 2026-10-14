"""Independent unchanged-protocol evaluation of verified coherent publications.

No builder or evaluator source is edited. Construction, point AP and historical
109GT boxes remain separate. Existing ESAM scores are read from frozen receipts,
never inferred again. The default invocation only inspects available completed
contexts. --execute is explicit; missing/incomplete contexts never receive AP.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "branch_preserving_bundle"))
from continue_coherent_cycle import (completed_context, inspect_seed, now, read, record,
                                     run_stage, safe_identity, save_new, sha, status_write, verified)

HERE = Path(__file__).resolve().parent
SCHEMA = "eviscene.coherent_fixed_evaluation_seed.v1"
PINNED_SCAN = "0ecbb4fde815af2973acd1f493fee7ab42d777c0c36a5174076dbae22594c64c"
PINNED_SCORE_AUDIT = "a2e9c994ae7ff624ce1e5eb43ff2d69a9254114dd8a91008e6481075500ef233"
PINNED_POINT = "220cd32eb3e40d45ed61e5db5a030ab13736fc5aa1bc6425037283c2102f92b1"
PINNED_DOMAIN = "c75696971b902f3ec151888235382fc8b6497abf102366530bbac87c14aad173"
PINNED_BOX = "f2e0d6352962d802899e149d27db9fa85439b345023fc9d127e0963dbba5b614"
PINNED_OFFICIAL_MANIFEST = "6bb996ea52abf51a71071355dfa0cdecb73bd77703270714239a1ed2275debc4"
PINNED_CATEGORY_MAP = "68674782476d967c35e8d0776933b70e10d21f1ea8019eba20221d38275139c0"
PINNED_CATEGORY_CONSTANTS = "28a365821a1d9a5db1adf4873d87e740b8dcbc89f9ae68e03591815d666f216f"
POINT_KEYS = ("all_ap_25%", "all_ap_50%", "all_ap")
BOX_KEYS = ("geometry_only_box_AP25", "geometry_only_box_AP50", "geometry_only_box_AP")


def verify_recursive(value):
    if isinstance(value, dict):
        if set(value) == {"path", "sha256"}:
            verified(value)
        else:
            for child in value.values():
                verify_recursive(child)
    elif isinstance(value, list):
        for child in value:
            verify_recursive(child)


def import_signed(binding, name):
    path = verified(binding).resolve()
    loaded = sys.modules.get(name)
    if loaded is not None:
        if Path(inspect.getsourcefile(loaded)).resolve() != path:
            raise ValueError("Evaluator module imported a different signed source: " + name)
        return loaded
    specification = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(specification)
    sys.modules[name] = result
    try:
        specification.loader.exec_module(result)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return result


def inspect_evaluation_seed(path, digest):
    if sha(path) != digest:
        raise ValueError("Independent evaluation seed changed")
    value = read(path)
    required = {"schema", "supervisor", "continuation_seed", "scan_wrapper", "score_audit_helper", "construction_record_publisher",
                "official_evaluator_manifest", "contexts", "output_root", "evaluation_contract"}
    if (set(value) != required or value["schema"] != SCHEMA
            or value["evaluation_contract"] != dict(fixed_evaluators_unchanged=True, GT_used_only_in_evaluation=True,
                 new_API_calls=0, training=False, no_baseline_rerun=True, same_policy_all_scenes=True)):
        raise ValueError("Exact separate fixed-protocol evaluation declaration required")
    if verified(value["supervisor"]).resolve() != Path(__file__).resolve():
        raise ValueError("Frozen evaluator supervisor differs from actually executed source")
    for name, digest_expected in (("scan_wrapper", PINNED_SCAN), ("score_audit_helper", PINNED_SCORE_AUDIT)):
        verified(value[name])
        if value[name]["sha256"] != digest_expected:
            raise ValueError("Pinned evaluator/score-audit hash differs: " + name)
    publisher_path = verified(value["construction_record_publisher"])
    if publisher_path.resolve() != (HERE / "publish_construction_record.py").resolve():
        raise ValueError("Truthful post-completion record publisher is not the adjacent declared module")
    source = verified(value["official_evaluator_manifest"])
    if value["official_evaluator_manifest"]["sha256"] != PINNED_OFFICIAL_MANIFEST:
        raise ValueError("The official OpenMMLab source manifest differs from the frozen reference")
    manifest = read(source)
    for row in manifest["files"]:
        verified(dict(path=str(verified(value["scan_wrapper"]).parent / "reference" / row["path"]), sha256=row["sha256"]))
    verified(dict(path=str(verified(value["scan_wrapper"]).parent /
                          "reference/data/scannet200-mv/meta_data/scannetv2-labels.combined.tsv"), sha256=PINNED_CATEGORY_MAP))
    verified(dict(path="/home/lewisliu/ScanNet/BenchmarkScripts/ScanNet200/scannet200_constants.py",
                  sha256=PINNED_CATEGORY_CONSTANTS))
    continuation_path = verified(value["continuation_seed"])
    seed, jobs = inspect_seed(continuation_path, value["continuation_seed"]["sha256"])
    if not Path(value["output_root"]).is_absolute():
        raise ValueError("Absolute isolated evaluation receipt directory required")
    scope = {(job["identity"]): job for job in jobs}
    contexts = {}
    for row in value["contexts"]:
        if set(row) != {"dataset", "scene", "protocol"}:
            raise ValueError("Evaluation rows contain only opaque identity and frozen protocol")
        identity = row["dataset"], row["scene"]
        safe_identity(*identity)
        if identity not in scope or identity in contexts:
            raise ValueError("Evaluation context is duplicated or outside the frozen construction scope")
        protocol = row["protocol"]
        if protocol["kind"] == "scannet_native_mesh_points":
            if set(protocol) != {"kind", "baselines"}:
                raise ValueError("Mesh AP uses only the unchanged native wrapper and frozen baselines")
            for binding in protocol["baselines"]:
                if read(verified(binding)).get("complete") is not True:
                    raise ValueError("Frozen ScanNet baseline receipt is incomplete")
        elif protocol["kind"] == "hypersim_fixed_boxes_and_common_observed_points":
            required_protocol = {"kind", "point_wrapper", "domain_source", "box_evaluator", "registration",
                "observed_domain", "domain_receipt", "evaluation_GT", "GT_receipt", "comparison",
                "box_baseline", "GT_sources", "runtime_sources", "expected_point_GT_instances",
                "expected_box_GT_instances"}
            if set(protocol) != required_protocol:
                raise ValueError("Both fixed observed-point and historical box closures are required")
            for name, expected in (("point_wrapper", PINNED_POINT), ("box_evaluator", PINNED_BOX), ("domain_source", PINNED_DOMAIN)):
                if protocol[name]["sha256"] != expected:
                    raise ValueError("Pinned Hypersim evaluator source differs")
            verify_recursive(protocol)
            if scope[identity]["input"]["item"]["domain_kind"] != "observed_rgbd_voxels":
                raise ValueError("Observed-point protocol requires the signed observed voxel domain")
        else:
            raise ValueError("Unknown protocol; do not silently substitute statistics")
        contexts[identity] = row
    if set(contexts) != set(scope):
        raise ValueError("All declared cached contexts need independent protocols before evaluation")
    return value, seed, jobs, contexts


def context_bindings(seed, job):
    stem = safe_identity(*job["identity"])
    path = Path(seed["execution_root"]) / "contexts" / (stem + ".json")
    if not path.is_file():
        return None
    sidecar = read(path.with_name(stem + "_binding.json"))
    spec_record = sidecar["context_spec"]
    verified(spec_record)
    completion = completed_context(spec_record, seed)
    if completion is None:
        return None
    spec = read(path)
    target = Path(spec["target"])
    row = read(verified(completion))
    if (sha(target / "validated_object_tracks.json") != row["tracks_sha256"]
            or sha(target / "topology_map.json") != row["graph_sha256"]):
        raise ValueError("Actual graph/score tracks differ from signed completed full replay")
    graph = read(target / "topology_map.json")
    name = graph["geometry_provenance"]["source"]
    if Path(name).name != name or not name.endswith(".ply") or sha(target / name) != row["geometry_sha256"]:
        raise ValueError("Graph points to a changed or escaped final measured publication")
    files = dict(row["files"])
    files.update(completion=completion, context_spec=spec_record, context_binding=record(path.with_name(stem + "_binding.json")))
    verify_recursive(files)
    verify_recursive(spec)
    sys.path[:0] = [str(HERE), *sorted({str(Path(binding["path"]).parent) for binding in seed["runtime_sources"].values()})]
    import bundle_replay
    audit = bundle_replay.validate_completed_publication(target, path)
    if audit != row["final_publication_audit"]:
        raise ValueError("Callable final real-cloud/label/entity audit differs from completed full replay")
    verify_recursive(files)
    return dict(spec=spec, target=target, files=files, completion=completion)


def scan_baselines(protocol, scene):
    result = {}
    for binding in protocol["baselines"]:
        receipt = read(verified(binding))
        for row in receipt["results"]:
            if row.get("scene_id") == scene and row.get("profile") in {"v19", "ESAM"}:
                if row["profile"] in result and result[row["profile"]]["row"] != row:
                    raise ValueError("Two frozen baseline receipts disagree")
                result[row["profile"]] = dict(row=row, receipt=binding)
    if set(result) != {"v19", "ESAM"}:
        raise ValueError("Both already completed v19/ESAM frozen baselines required")
    return result


def metric_deltas(metrics, baselines, keys):
    return {name: {key: 100 * (metrics[key] - row[key]) for key in keys} for name, row in baselines.items()}


def evaluate_scan(declaration, protocol, job, bindings):
    audit_helper = import_signed(declaration["score_audit_helper"], "coherent_pinned_score_input_audit")
    baselines = scan_baselines(protocol, job["identity"][1])
    def callback():
        ref = import_signed(declaration["scan_wrapper"], "coherent_pinned_scan_evaluator")
        ref.verify_evaluator()
        return ref.result_for(job["identity"][1], bindings["target"])
    (row, _, _), audit = audit_helper.audit_then_invoke(bindings["target"],
                                                      verified(declaration["scan_wrapper"]), callback)
    for baseline in baselines.values():
        if baseline["row"]["GT_hashes"] != row["GT_hashes"]:
            raise ValueError("Candidate and frozen baseline use different official GT")
    row["profile"] = "branch_preserving_native_geometry"
    row["baselines"] = {name: value["row"]["metrics"] for name, value in baselines.items()}
    row["baseline_receipts"] = {name: value["receipt"] for name, value in baselines.items()}
    row["delta_percentage_points"] = metric_deltas(row["metrics"], row["baselines"], POINT_KEYS)
    row["necessary_per_scan_ESAM_improvement"] = all(row["metrics"][key] > row["baselines"]["ESAM"][key] for key in POINT_KEYS)
    return dict(complete=True, protocol="scannet_native_mesh_points", result=row,
                primary_mean_AP_thresholds=".50 through .90", score_input_audit=audit,
                full_cloud_and_graph_verified=True, statistical_significance_claimed=False)


def verify_hypersim_GT_sources(protocol, bindings):
    manifest = read(bindings["spec"]["inputs"]["manifest"]["path"])
    native = Path(manifest["ground_truth_source"])
    actual = {"scene_metadata": native / "_detail/metadata_scene.csv"}
    mesh = native / "_detail/mesh"
    for key, suffix in (("bbox_positions", "positions"), ("bbox_extents", "extents"), ("bbox_orientations", "orientations")):
        actual[key] = mesh / ("metadata_semantic_instance_bounding_box_object_aligned_2d_" + suffix + ".hdf5")
    for frame in manifest["frames"]:
        prefix = native / f"images/scene_{frame['source_camera']}_geometry_hdf5/frame.{frame['source_camera_frame']:04d}"
        actual["semantic:" + str(frame["frame_id"])] = Path(str(prefix) + ".semantic.hdf5")
        actual["instance:" + str(frame["frame_id"])] = Path(str(prefix) + ".semantic_instance.hdf5")
    if set(protocol["GT_sources"]) != set(actual):
        raise ValueError("Every raw official semantic/instance/bbox/scale input must be signed before GT is read")
    for key, path in actual.items():
        if verified(protocol["GT_sources"][key]).resolve() != path.resolve():
            raise ValueError("Declared official GT input differs from fixed evaluator input: " + key)


def verify_actual_eval_sources(protocol, point_ref=None, box_ref=None):
    closure = protocol["runtime_sources"]
    verify_recursive(closure)
    if point_ref is not None:
        functions = {"partaware_geometry": point_ref.load_capture,
                     "point_official_implementation": point_ref.scannet_eval}
        if Path(inspect.getsourcefile(point_ref.box_overlap)).resolve() != verified(protocol["box_evaluator"]).resolve():
            raise ValueError("Point wrapper imported a different frozen historical box helper")
        for key, function in functions.items():
            if Path(inspect.getsourcefile(function)).resolve() != verified(closure[key]).resolve():
                raise ValueError("Actual point evaluator import escaped signed source closure: " + key)
    if box_ref is not None:
        if Path(inspect.getsourcefile(box_ref.load_capture)).resolve() != verified(closure["partaware_geometry"]).resolve():
            raise ValueError("Box evaluator imported a different capture loader")
        # Existing evaluator will use this exact offline checkpoint. A missing
        # file must not cause clip.load to download while evaluating.
        expected_clip = Path(protocol["box_evaluator"]["path"]).resolve().parents[2] / "checkpoints/clip/ViT-B-16.pt"
        if verified(closure["clip_checkpoint"]).resolve() != expected_clip.resolve():
            raise ValueError("Fixed evaluator's actual local frozen CLIP checkpoint is not signed")


def verify_construction_metadata(target, bindings):
    path = target / "gpt_comparison.json"
    if not path.is_file():
        raise FileNotFoundError("Pinned point wrapper requires a truthful post-completion gpt_comparison.json binding")
    value = read(path)
    if (value.get("schema") != "eviscene.coherent_construction_publication.v1"
            or value.get("complete") is not True or value.get("completion") != bindings["completion"]
            or value.get("GT_used") is not False or value.get("new_API_calls") != 0
            or value.get("training") is not False):
        raise ValueError("Point wrapper metadata is not a truthful record of this actual coherent completion")
    verify_recursive(value)
    return record(path)


def evaluate_hypersim(declaration, protocol, job, bindings, output_root):
    verify_hypersim_GT_sources(protocol, bindings)
    registration = read(verified(protocol["registration"]))
    comparison = read(verified(protocol["comparison"]))
    baseline = read(verified(protocol["box_baseline"]))
    if (registration["manifest_sha256"] != bindings["spec"]["inputs"]["manifest"]["sha256"]
            or comparison.get("complete") is not True
            or comparison["point_GT_instances"] != protocol["expected_point_GT_instances"]
            or comparison["GT_instances"] != protocol["expected_box_GT_instances"]
            or baseline["gt_objects"] != protocol["expected_box_GT_instances"]):
        raise ValueError("Fixed paired Hypersim protocols differ from frozen source/eligible GT counts")
    baseline_points = {"v19": next(row for row in comparison["results"] if row["profile"] == "GPT v19 saved")["point_metrics"],
                       "ESAM": next(row for row in comparison["results"] if row["profile"] == "ESAM frozen ScanNet200 pretrained")["point_metrics"]}
    audit_helper = import_signed(declaration["score_audit_helper"], "coherent_pinned_score_input_audit")
    scan_wrapper = verified(declaration["scan_wrapper"])
    sys.path[:0] = [str(verified(protocol["point_wrapper"]).parent), str(scan_wrapper.parent),
                   str(verified(protocol["box_evaluator"]).parent)]
    result = dict(protocol="hypersim_fixed_boxes_and_common_observed_points", box=None, point=None,
                  box_failure=None, point_failure=None, full_cloud_and_graph_verified=True)
    raw_path = output_root / (safe_identity(*job["identity"]) + "_fixed_box_raw.json")
    try:
        if raw_path.exists():
            raise FileExistsError("A prior fixed-box attempt artifact remains; do not overwrite/retry")
        def box_callback():
            ref = import_signed(protocol["box_evaluator"], "evaluate_hypersim")
            verify_actual_eval_sources(protocol, box_ref=ref)
            # Existing complete evaluator preserves threshold >=, 109GT,
            # original bounds, exclusions, visibility and .50-.95 box mean.
            ref.evaluate(SimpleNamespace(manifest=bindings["spec"]["inputs"]["manifest"]["path"],
                          processed_scene=str(bindings["target"]), output=str(raw_path),
                          graph_file=None, geometry_source=None))
            return read(raw_path)
        box, box_audit = audit_helper.audit_then_invoke(bindings["target"], scan_wrapper, box_callback)
        protocol_fields = ["protocol", "frames", "voxel_m", "projection_stride", "minimum_observed_gt_voxels",
                           "excluded_nyu40_ids", "label_space", "gt_objects", "gt_labels_sha256", "gt_bbox_source",
                           "prediction_bbox_source", "ground_truth_objects"]
        if any(box[key] != baseline[key] for key in protocol_fields):
            raise ValueError("Historical strict-box GT/bounds/visibility/exclusions changed")
        metrics = {key: box[key] for key in BOX_KEYS}
        old = {key: baseline[key] for key in BOX_KEYS}
        result["box"] = dict(complete=True, historical_name="109GT strict boxes", threshold_operator=">=",
                             primary_mean_AP_thresholds=".50 through .95", metrics=metrics,
                             baseline_v19=old, delta_percentage_points=metric_deltas(metrics, {"v19": old}, BOX_KEYS),
                             raw_result=record(raw_path), score_input_audit=box_audit,
                             necessary_v19_improvement=all(metrics[key] > old[key] for key in BOX_KEYS))
    except Exception as error:
        result["box_failure"] = dict(error_type=type(error).__name__, reason=str(error), metrics_unavailable=True)
    try:
        metadata = verify_construction_metadata(bindings["target"], bindings)
        def point_callback():
            import numpy as np
            ref = import_signed(protocol["point_wrapper"], "coherent_pinned_hypersim_point")
            if Path(inspect.getsourcefile(ref.keys)).resolve() != verified(protocol["domain_source"]).resolve():
                raise ValueError("Point wrapper imported a different fixed domain helper")
            verify_actual_eval_sources(protocol, point_ref=ref)
            ref.verify_evaluator()
            with np.load(verified(protocol["observed_domain"]), allow_pickle=False) as saved:
                xyz = saved["xyz"]
            with np.load(verified(protocol["evaluation_GT"]), allow_pickle=False) as saved:
                gt = saved["gt"]
            gt_receipt = read(verified(protocol["GT_receipt"]))
            if (len(xyz) != comparison["domain_points"] or len(gt) != len(xyz)
                    or gt_receipt["domain_sha256"] != protocol["observed_domain"]["sha256"]
                    or gt_receipt["GT_sha256"] != comparison["GT_sha256"]
                    or gt_receipt["point_AP_eligible_instances"] != protocol["expected_point_GT_instances"]):
                raise ValueError("Common observed point domain/GT differs from frozen comparison")
            pred, transfer = ref.our_prediction(str(bindings["target"].parents[1]), xyz)
            if Path(transfer["processed_scene"]).resolve() != bindings["target"].resolve():
                raise ValueError("Fixed point wrapper resolved a different candidate publication")
            metrics = ref.scannet_eval([pred], [gt], None, (3,), ("object",), {3: "object"})
            return dict(metrics=metrics, predictions=len(pred), GT=ref.diagnostic(pred, gt, gt_receipt["objects"]), transfer=transfer)
        point, point_audit = audit_helper.audit_then_invoke(bindings["target"], scan_wrapper, point_callback)
        verified(metadata)
        point.update(complete=True, eligible_GT_instances=protocol["expected_point_GT_instances"],
                     primary_mean_AP_thresholds=".50 through .90", baselines=baseline_points,
                     delta_percentage_points=metric_deltas(point["metrics"], baseline_points, POINT_KEYS),
                     actual_construction_metadata=metadata, score_input_audit=point_audit,
                     legacy_transfer_metadata_label="historical_construction contains actual coherent completion metadata",
                     necessary_v19_improvement=all(point["metrics"][key] > baseline_points["v19"][key] for key in POINT_KEYS))
        result["point"] = point
    except Exception as error:
        result["point_failure"] = dict(error_type=type(error).__name__, reason=str(error), metrics_unavailable=True)
    verify_recursive(protocol)
    result["complete"] = result["point"] is not None and result["box"] is not None
    result["same_statistics_as_frozen_v19"] = result["complete"]
    result["candidate_promoted"] = False
    return result


def evaluate_context(path, digest, index):
    declaration, seed, jobs, contexts = inspect_evaluation_seed(path, digest)
    if index < 0 or index >= len(jobs):
        raise ValueError("Context index is outside the previously frozen source scope")
    job = jobs[index]
    bindings = context_bindings(seed, job)
    if bindings is None:
        raise ValueError("No verified complete actual cloud/graph; independent metrics unavailable")
    publisher = import_signed(declaration["construction_record_publisher"], "coherent_construction_record_publisher")
    metadata = publisher.publish(bindings["target"], expected_algorithm=seed["policy"])
    if metadata.get("completion_sha256") != bindings["completion"]["sha256"]:
        raise ValueError("Truthful post-completion metadata differs from actual coherent full replay")
    bindings["files"]["actual_construction_metadata"] = dict(path=metadata["path"], sha256=metadata["sha256"])
    output = Path(declaration["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    stem = safe_identity(*job["identity"])
    result_path = output / (stem + "_independent_evaluation.json")
    if result_path.exists():
        raise FileExistsError("Independent result already exists; preserve rather than reevaluate")
    for binding in bindings["files"].values():
        verified(binding)
    protocol = contexts[job["identity"]]["protocol"]
    result = (evaluate_scan(declaration, protocol, job, bindings)
              if protocol["kind"] == "scannet_native_mesh_points"
              else evaluate_hypersim(declaration, protocol, job, bindings, output))
    for binding in bindings["files"].values():
        verified(binding)
    inspect_evaluation_seed(path, digest)
    valid_metrics = (result["protocol"] == "scannet_native_mesh_points"
                     or result.get("box") is not None or result.get("point") is not None)
    out = dict(schema="eviscene.coherent_independent_context_evaluation.v1", complete=result["complete"],
               dataset=job["identity"][0], scene=job["identity"][1], result=result,
               evaluation_seed=record(path), evaluator_supervisor=record(__file__),
               publication_files=bindings["files"], full_geometry_replay=True, GT_in_construction=False,
               baseline_inference_repeated=False, API_calls=0, training=False, formal_default="v19",
               candidate_promoted=False, valid_metrics_available=valid_metrics, evaluated_at_utc=now())
    save_new(result_path, out)
    print(json.dumps(dict(complete=out["complete"], dataset=out["dataset"], scene=out["scene"], result=str(result_path))))
    return 0 if out["complete"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--seed-sha256", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--context-index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    path = args.seed.resolve(strict=True)
    declaration, seed, jobs, _ = inspect_evaluation_seed(path, args.seed_sha256)
    if args.context_index is not None:
        if not args.execute:
            raise ValueError("Worker evaluation requires explicit --execute")
        return evaluate_context(path, args.seed_sha256, args.context_index)
    if not args.execute:
        states = [dict(dataset=job["identity"][0], scene=job["identity"][1],
                       verified_complete_publication=context_bindings(seed, job) is not None, AP_computed=False)
                  for job in jobs]
        print(json.dumps(dict(inspection_only=True, AP_computed=False, contexts=states), indent=2))
        return 0
    import fcntl
    root = Path(declaration["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "evaluation.lock").open("a+") as lock, (Path(seed["execution_root"]) / "continuation.lock").open("a+") as build_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(build_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        states = []
        for index, job in enumerate(jobs):
            stem = safe_identity(*job["identity"])
            state = dict(dataset=job["identity"][0], scene=job["identity"][1], AP_computed=False)
            try:
                if context_bindings(seed, job) is None:
                    state["state"] = "waiting_for_verified_full_publication"
                else:
                    result = root / (stem + "_independent_evaluation.json")
                    if result.is_file():
                        value = read(result)
                        if value["evaluation_seed"] != record(path):
                            raise ValueError("Existing independent receipt belongs to a different declaration")
                        verify_recursive(value["publication_files"])
                        state.update(state="evaluation_complete" if value["complete"] else "evaluation_partial_failure",
                                     result=record(result), AP_computed=value["valid_metrics_available"])
                    else:
                        code = run_stage(root / "stage_logs", stem + "_evaluation",
                               [seed["python"], str(HERE / "evaluate_coherent_suite.py"), "--seed", str(path),
                                "--seed-sha256", args.seed_sha256, "--execute", "--context-index", str(index)], seed)
                        state.update(state="evaluation_complete" if code == 0 else "evaluation_failed", exit_code=code)
                        if result.is_file():
                            state.update(result=record(result), AP_computed=read(result)["valid_metrics_available"])
            except Exception as error:
                state.update(state="evaluation_guard_failure", error_type=type(error).__name__, reason=str(error))
            states.append(state)
            status_write(root / "evaluation_status.json", dict(updated_at_utc=now(), evaluation_seed=record(path),
                         states=states, unavailable=seed["unavailable"], formal_default="v19", candidate_promoted=False))
        if all(row["state"] == "evaluation_complete" for row in states):
            save_new(root / "suite_evaluation_receipt.json", dict(complete=True, available_contexts=states,
                       unavailable=seed["unavailable"], all_required_contexts_complete=not seed["unavailable"],
                       evaluation_seed=record(path), formal_default="v19", candidate_promoted=False,
                       pooled_average_not_promotion=True, statistical_significance_claimed=False))
        print(json.dumps(dict(contexts=states, candidate_promoted=False), indent=2))
        return 0 if all(row["state"] == "evaluation_complete" for row in states) else 1


if __name__ == "__main__":
    raise SystemExit(main())
