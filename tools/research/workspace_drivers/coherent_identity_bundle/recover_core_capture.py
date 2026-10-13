"""Seal a proven pre-publication capture after a metadata-only interruption.

The old failure/declaration/code remain immutable.  Recovery may finish the
unchanged canonical publication; it never reruns fusion, parts, models, GT or AP.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path, PureWindowsPath
import sys

HERE = Path(__file__).resolve().parent
SNAPSHOT_SCHEMA = "eviscene.cached_core_pre_stage.v1"
FROZEN_CORE = "250368fb6d5d99eb5a9129ef3d51ed44be10176789d8d7ea4c8d9bd882b2f894"


def host_path(value):
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    windows = PureWindowsPath(value)
    if windows.drive and len(windows.drive) == 2 and windows.drive[1] == ":":
        return Path("/mnt") / windows.drive[0].lower() / Path(*windows.parts[1:])
    raise ValueError("Explicit absolute provenance paths required")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def sign(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def verify(record):
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise ValueError("Exact signed file record required")
    path = host_path(record["path"])
    if not path.is_file() or sha(path) != record["sha256"]:
        raise ValueError("Recovery input changed: " + str(path))
    return path


def read(record):
    return json.loads(verify(record).read_text(encoding="utf-8"))


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate_capture_only_patch(old_path, new_path):
    """The two builtin-module guards must be the entire semantic code change."""
    before, after = (ast.parse(Path(path).read_text(encoding="utf-8")) for path in [old_path, new_path])

    class GuardBuiltins(ast.NodeTransformer):
        changed = 0

        def visit_FunctionDef(self, node):
            if node.name != "_capture_construct":
                return node
            for entry in ast.walk(node):
                if (isinstance(entry, ast.If) and isinstance(entry.test, ast.Call)
                        and isinstance(entry.test.func, ast.Attribute)
                        and isinstance(entry.test.func.value, ast.Name)
                        and entry.test.func.value.id == "inspect" and entry.test.func.attr == "ismodule"
                        and len(entry.test.args) == 1 and isinstance(entry.test.args[0], ast.Name)
                        and entry.test.args[0].id in {"value", "component"}):
                    name = entry.test.args[0].id
                    extra = ast.parse(f'getattr({name}, "__file__", None)', mode="eval").body
                    entry.test = ast.BoolOp(op=ast.And(), values=[entry.test, extra])
                    self.changed += 1
            return node

    transformer = GuardBuiltins()
    patched = transformer.visit(before)
    if transformer.changed != 2 or ast.dump(patched, include_attributes=False) != ast.dump(after, include_attributes=False):
        raise ValueError("Recovery code change exceeds the two capture-inventory builtin guards")
    return dict(complete=True, modified_function="_capture_construct", builtin_guards_added=2,
                candidate_identity_score_logic_changed=False, old_source=sign(old_path), new_source=sign(new_path))


def archive_inputs(archive_record):
    archive = read(archive_record)
    if archive.get("complete") is not True or archive.get("full_capture_completion_claimed") is not False:
        raise ValueError("Signed preserved metadata-failure archive required")
    files = {}
    for row in archive["files"]:
        path = verify(dict(path=row["archive_path"], sha256=row["sha256"]))
        original = str(host_path(row["original_path"]))
        if original in files:
            raise ValueError("Ambiguous archived source identity")
        files[original] = dict(path=str(path), sha256=row["sha256"])
    return archive, files


def archived_copy(files, original_path):
    path = host_path(original_path)
    direct = files.get(str(path))
    if direct is not None:
        return direct
    # Windows/DrvFS directory spelling may retain different case in two
    # declarations. Match the actual existing file, never a basename alone.
    matches = [record for filename, record in files.items()
               if Path(filename).is_file() and Path(filename).samefile(path)]
    if len(matches) != 1:
        raise ValueError("Old declared file lacks one unambiguous archived copy")
    return matches[0]


def configure_frozen_core(spec):
    script = verify(spec["runtime_sources"]["run_pipeline"]).parent
    sys.path[:0] = [str(HERE), str(script), str(script.parent.parent / "tools/research"), str(HERE.parent / "research")]
    os.environ.update(PARTAWARE_COMPARISON_PROFILE="v19", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      PYTHONUNBUFFERED="1", DISPLAY=":0", XDG_SESSION_TYPE="x11", LIBGL_ALWAYS_SOFTWARE="true")
    os.environ.pop("WAYLAND_DISPLAY", None)
    import run_pipeline
    from run_gpt_comparison import configure_profile, construction_fingerprint
    configure_profile("v19", run_pipeline.components)
    if construction_fingerprint() != FROZEN_CORE:
        raise ValueError("Original v19 construction changed; no unchanged-core recovery permitted")
    return run_pipeline, construction_fingerprint


def build_audit(plan_record, spec_record, archive_record):
    plan, spec = read(plan_record), read(spec_record)
    if (plan.get("schema") != "eviscene.full_core_capture_plan.v1" or plan.get("complete") is not True
            or plan.get("API_calls") != 0 or plan.get("GT_used") is not False
            or spec.get("schema") != "eviscene.live_core_stage_capture.v1"
            or spec.get("construction_contract") != dict(GT_used=False, new_API_calls=0, training=False,
                                                           original_v19_policy=True, AP_computed=False)):
        raise ValueError("Previously declared original local-only control required")
    jobs = [row for row in plan["jobs"] if row["spec"] == spec_record]
    if len(jobs) != 1 or spec["runtime_sources"] != plan["runtime_sources"]:
        raise ValueError("Recovery scene was not uniquely declared in the old frozen plan")
    archive, archived = archive_inputs(archive_record)
    if archive["old_plan_sha256"] != plan_record["sha256"]:
        raise ValueError("Failure archive belongs to a different old plan")
    for record in [plan_record, spec_record]:
        preserved = archived_copy(archived, record["path"])
        if preserved is None or preserved["sha256"] != record["sha256"]:
            raise ValueError("Old declaration is not preserved exactly in the failure archive")
    old_component = spec["runtime_sources"]["bundle_replay"]
    old_copy = archived_copy(archived, old_component["path"])
    if old_copy is None or old_copy["sha256"] != old_component["sha256"]:
        raise ValueError("Actual failed capture component bytes are not preserved")
    patch = validate_capture_only_patch(verify(old_copy), host_path(old_component["path"]))
    for key, record in spec["runtime_sources"].items():
        if key != "bundle_replay":
            verify(record)
    source, target = host_path(spec["source"]), host_path(spec["target"])
    if (source == target or source.name != spec["scene"] or target.name != spec["scene"]
            or source.parent.name != spec["dataset"] or target.parent.name != spec["dataset"]):
        raise ValueError("Distinct same-scene original source/control target required")
    snapshot = target / "core_pre_stage_snapshot"
    names = {"graph": "pre_stage_topology_map.json", "tracks": "pre_stage_validated_object_tracks.json",
             "cloud": "pre_stage_native_cloud.ply", "observed_cloud": "pre_stage_observed_cloud.ply"}
    if set(p.name for p in snapshot.iterdir()) != set(names.values()):
        raise ValueError("Recovery needs exactly the four unsealed pre-stage copies")
    if (target / "core_capture_completion.json").exists():
        raise ValueError("A completed control must not be retrospectively replaced")
    execution = host_path(plan_record["path"]).parent / "execution"
    stem = spec["dataset"] + "__" + spec["scene"]
    failure_log, failure_exit = execution / (stem + ".log"), execution / (stem + ".exit")
    failure_records = {"log": sign(failure_log), "exit": sign(failure_exit)}
    for record in failure_records.values():
        preserved = archived_copy(archived, record["path"])
        if preserved != record:
            if preserved is None or preserved["sha256"] != record["sha256"]:
                raise ValueError("Current failed-attempt receipt differs from archived failure")
    log = failure_log.read_text(encoding="utf-8")
    if (failure_exit.read_text().strip() != "1" or "in _capture_construct" not in log
            or "TypeError:" not in log or "is a built-in module" not in log
            or "完整主流程完成" in log):
        raise ValueError("Only the evidenced capture-inventory builtin TypeError is recoverable")
    graph = json.loads((snapshot / names["graph"]).read_text(encoding="utf-8"))
    geometry = graph.get("geometry_provenance", {})
    native_name, observed_name = geometry.get("source"), geometry.get("observed_ply")
    if any(not isinstance(name, str) or Path(name).name != name for name in [native_name, observed_name]):
        raise ValueError("Failed stage lacks explicit scene-local native/observed geometry")
    live = dict(graph=target / "topology_map.json", tracks=target / "validated_object_tracks.json",
                cloud=target / native_name, observed_cloud=target / observed_name)
    files = {key: sign(snapshot / name) for key, name in names.items()}
    live_records = {key: sign(path) for key, path in live.items()}
    if any(files[key]["sha256"] != live_records[key]["sha256"] for key in files):
        raise ValueError("Partial four-copy snapshot no longer equals the actual pre-publication stage")
    run_pipeline, fingerprint = configure_frozen_core(spec)
    from final_package_export import load_capture_files
    manifest, jobs, _, _, _, registration = load_capture_files(
        spec["manifest"]["path"], registration_proof_record=spec.get("rgbd_registration_proof"))
    verify(spec["manifest"])
    provenance = sign(source / "recognition_provenance.json")
    recognition = read(provenance)
    if (recognition.get("complete") is not True
            or recognition.get("request_fingerprint") != json.loads((target / "recognition_provenance.json").read_text()).get("request_fingerprint")
            or recognition.get("expected_frame_ids") != [job["frame_id"] for job in jobs]):
        raise ValueError("The interrupted control did not preserve one complete original shared cache")
    frames, effective_frontends = [], {}
    rgb_hashes = {row["frame_id"]: row["image_sha256"] for row in recognition["frames"]}
    for job in jobs:
        fid = job["frame_id"]
        if sha(job["rgb"]) != rgb_hashes.get(fid):
            raise ValueError("Original image differs from frozen shared recognition")
        for suffix in [".png", "_instance.json", ".json"]:
            original, copied = source / "refined_instance" / (fid + suffix), target / "refined_instance" / (fid + suffix)
            effective_frontends[str(original)] = sha(original)
            effective_frontends[str(copied)] = sha(copied)
            if effective_frontends[str(original)] != effective_frontends[str(copied)]:
                raise ValueError("Source/target original mask, feature or identity cache changed")
        frames.append(dict(frame_id=fid, rgb=sign(job["rgb"]), pose=sign(job["pose"]), depth=sign(job["depth"]),
                           original_mask=sign(source / "refined_instance" / (fid + ".png")),
                           raw_mask_cache=sign(source / "sam3_cache" / (fid + ".npz")),
                           instance_json=sign(source / "refined_instance" / (fid + "_instance.json"))))
    executed = {}
    for value in vars(run_pipeline.components).values():
        for component in value if isinstance(value, list) else [value]:
            if inspect.ismodule(component) and getattr(component, "__file__", None):
                path = inspect.getsourcefile(component)
                if path and Path(path).is_file():
                    record = sign(path)
                    if record not in spec["runtime_sources"].values():
                        raise ValueError("Current reconstructed registry inventory differs from old declared sources")
                    executed[component.__name__] = record
    audit = dict(complete=True, schema="eviscene.core_capture_metadata_recovery.v1", dataset=spec["dataset"], scene=spec["scene"],
                 source=str(source), target=str(target), old_plan=plan_record, old_spec=spec_record, failure_archive=archive_record,
                 failure=failure_records, four_snapshot_files=files, live_pre_publication_files=live_records,
                 manifest=spec["manifest"], recognition_provenance=provenance, frames=frames,
                 effective_frontend_files_sha256=effective_frontends, source_request_fingerprint=recognition["request_fingerprint"],
                 unchanged_core_fingerprint=fingerprint(), metadata_patch=patch, reconstructed_registry_sources=executed,
                 original_runtime_sources=spec["runtime_sources"], rgbd_registration=registration,
                 can_resume_from_actual_cached_stage_without_repeated_models=True,
                 historical_live_module_trace_reconstructed=False, inventory_basis="unchanged_declared_registry_reloaded_for_metadata",
                 stage="after_v19_final_geometry_before_canonical_publication", snapshot_bytes_rewritten=False,
                 fusion_or_model_stages_repeated=False, full_capture_completed=False, GT_used=False, API_calls=0, training=False,
                 AP_computed=False, recovery_driver=sign(__file__))
    recheck_audit(audit)
    return audit


def recheck_audit(audit, include_live=True):
    for record in [audit["old_plan"], audit["old_spec"], audit["failure_archive"], audit["manifest"],
                   audit["recognition_provenance"], audit["recovery_driver"], audit["metadata_patch"]["old_source"],
                   audit["metadata_patch"]["new_source"]]:
        verify(record)
    for collection in [audit["failure"], audit["four_snapshot_files"], audit["reconstructed_registry_sources"]]:
        for record in collection.values():
            verify(record)
    if include_live:
        for record in audit["live_pre_publication_files"].values():
            verify(record)
    for path, digest in audit["effective_frontend_files_sha256"].items():
        verify(dict(path=path, sha256=digest))
    for frame in audit["frames"]:
        for key, record in frame.items():
            if key != "frame_id":
                verify(record)


def seal_snapshot(audit, audit_record):
    recheck_audit(audit)
    target = host_path(audit["target"])
    path = target / "core_pre_stage_snapshot/core_pre_stage_receipt.json"
    record = dict(complete=True, schema=SNAPSHOT_SCHEMA, dataset=audit["dataset"], scene=audit["scene"],
                  source=audit["source"], target=audit["target"], manifest=audit["manifest"],
                  recognition_provenance=audit["recognition_provenance"], files=audit["four_snapshot_files"], frames=audit["frames"],
                  source_request_fingerprint=audit["source_request_fingerprint"], frozen_core_fingerprint=audit["unchanged_core_fingerprint"],
                  stage=audit["stage"], capture_component=audit["metadata_patch"]["old_source"],
                  executed_sources=audit["reconstructed_registry_sources"], rgbd_registration=audit["rgbd_registration"],
                  actual_cached_fusion_and_graph_stage=True, full_geometry_replay=False, full_scene_AP_computed=False,
                  new_method_family_count_claimed=False, GT_used=False, new_API_calls=0, training=False,
                  metadata_recovery=dict(audit=audit_record, sealer=sign(__file__), patched_capture_component=audit["metadata_patch"]["new_source"],
                      sealing_after_evidenced_metadata_failure=True, live_module_trace_reconstructed=False,
                      inventory_basis=audit["inventory_basis"], fusion_and_model_stages_repeated=False))
    write_new(path, record)
    return sign(path)


def publish_only(audit, audit_record, snapshot_record):
    """Actual resume: unchanged core canonical publication, no GT diagnostics."""
    recheck_audit(audit)
    verify(snapshot_record)
    spec = read(audit["old_spec"])
    run_pipeline, fingerprint = configure_frozen_core(spec)
    target = host_path(audit["target"])
    complete_path = target / "core_capture_completion.json"
    if complete_path.exists():
        raise FileExistsError("Completed control recovery cannot be run twice")
    # Independent GT review is explicitly outside this metadata/construction recovery.
    run_pipeline.components.POST_PUBLICATION = []
    original_context = run_pipeline.Context
    signed_native_geometry = host_path(audit["live_pre_publication_files"]["cloud"]["path"])

    class BoundPublicationContext(original_context):
        def __setattr__(self, name, value):
            # run_pipeline's generic resume chooses completed-or-cleaned by
            # filename existence. Recovery must use the already-proved actual
            # stage geometry, even if a different completion file also exists.
            if name == "graph_geometry":
                value = signed_native_geometry
            super().__setattr__(name, value)

    run_pipeline.Context = BoundPublicationContext
    sys.argv = [str(verify(spec["runtime_sources"]["run_pipeline"])), "--manifest", spec["manifest"]["path"],
                "--processed-scene", str(target), "--start-stage", "publish"]
    run_pipeline.main()
    if fingerprint() != FROZEN_CORE:
        raise ValueError("Original core changed during publication-only recovery")
    recheck_audit(audit, include_live=False)
    graph_path, tracks_path = target / "topology_map.json", target / "validated_object_tracks.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    cloud_name = graph["geometry_provenance"]["source"]
    if Path(cloud_name).name != cloud_name:
        raise ValueError("Published core geometry escaped its declared scene")
    completion = dict(complete=True, purpose="same_stage_input_binding_only", actual_full_cached_core_replay=True,
        actual_full_core_construction_completed_by_resuming_publication=True, construction_resume_stage="publish",
        canonical_geometry_selected_from_signed_actual_stage=True,
        original_stage_execution_interrupted_by_metadata_error=True, model_stages_replayed_in_recovery=False,
        independent_GT_post_publication_review_executed=False, new_algorithm_attempt=False, AP_computed=False,
        dataset=audit["dataset"], scene=audit["scene"], target=audit["target"], source=audit["source"],
        GT_used=False, new_API_calls=0, training=False, manifest_sha256=audit["manifest"]["sha256"],
        source_request_fingerprint=audit["source_request_fingerprint"], frozen_core_fingerprint=FROZEN_CORE,
        stage_receipt=snapshot_record, final_graph=sign(graph_path), final_tracks=sign(tracks_path), final_cloud=sign(target / cloud_name),
        recovery_audit=audit_record,
        runtime_sources={**audit["original_runtime_sources"], "bundle_replay": audit["metadata_patch"]["new_source"],
                         "recover_core_capture": sign(__file__)},
        original_execution_runtime_sources={**audit["original_runtime_sources"],
                                             "bundle_replay": audit["metadata_patch"]["old_source"]},
        original_capture_component_path=audit["metadata_patch"]["new_source"]["path"],
        metadata_fix_source=audit["metadata_patch"]["new_source"], recovery_driver=sign(__file__),
        context_spec_sha256=audit["old_spec"]["sha256"], original_context_spec_sha256=audit["old_spec"]["sha256"],
        original_plan_sha256=audit["old_plan"]["sha256"],
        original_frontend_files_sha256=audit["effective_frontend_files_sha256"],
        completed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_new(complete_path, completion)
    return sign(complete_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--seal-and-publish", action="store_true")
    args = parser.parse_args()
    import fcntl
    with (HERE / "core_stage_capture.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = build_audit(dict(path=str(args.plan.resolve()), sha256=args.plan_sha256),
                            dict(path=str(args.spec.resolve()), sha256=args.spec_sha256),
                            dict(path=str(args.archive.resolve()), sha256=args.archive_sha256))
        write_new(args.audit_output, audit)
        audit_record = sign(args.audit_output)
        if args.seal_and_publish:
            snapshot_record = seal_snapshot(audit, audit_record)
            complete_record = publish_only(audit, audit_record, snapshot_record)
            print(json.dumps(dict(complete=True, completion=complete_record, fusion_or_models_repeated=False, AP_computed=False)))
        else:
            print(json.dumps(dict(audit_complete=True, actual_publish_not_run=True, audit=audit_record,
                                  can_resume_without_repeated_models=audit["can_resume_from_actual_cached_stage_without_repeated_models"])))


if __name__ == "__main__":
    main()
