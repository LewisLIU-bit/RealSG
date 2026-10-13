"""Reuse a signed actual completed upstream stage; never a frozen final proxy."""
import json
from pathlib import Path
import shutil

from final_package_export import sign_file, verify_file

FINGERPRINT = "250368fb6d5d99eb5a9129ef3d51ed44be10176789d8d7ea4c8d9bd882b2f894"


def validate_core_reuse(spec, request_fingerprint):
    record = spec.get("completed_core_stage")
    completion = json.loads(verify_file(record).read_text())
    snapshot_record = spec["inputs"]["core_snapshot_receipt"]
    snapshot = json.loads(verify_file(snapshot_record).read_text())
    if (completion.get("complete") is not True
            or completion.get("actual_full_cached_core_replay") is not True
            or completion.get("stage_receipt") != snapshot_record
            or completion.get("source") != spec["source"]
            or completion.get("dataset") != spec["dataset"] or completion.get("scene") != spec["scene"]
            or completion.get("manifest_sha256") != spec["inputs"]["manifest"]["sha256"]
            or completion.get("source_request_fingerprint") != request_fingerprint
            or completion.get("frozen_core_fingerprint") != FINGERPRINT
            or completion.get("GT_used") is not False or completion.get("new_API_calls") != 0
            or completion.get("AP_computed") is not False or completion.get("training") is not False
            or snapshot.get("stage") != "after_v19_final_geometry_before_canonical_publication"
            or snapshot.get("complete") is not True or snapshot.get("actual_cached_fusion_and_graph_stage") is not True
            or snapshot.get("GT_used") is not False or snapshot.get("target") != completion.get("target")
            or snapshot.get("source") != spec["source"] or snapshot.get("manifest") != spec["inputs"]["manifest"]):
        raise ValueError("Only the actually completed same-input upstream stage may be reused")
    for key in ["run_pipeline", "run_gpt_comparison", "registry"]:
        if completion["runtime_sources"].get(key) != spec["runtime_sources"].get(key):
            raise ValueError("Actual upstream production source differs from the declared candidate")
        verify_file(completion["runtime_sources"][key])
    for key in ["graph", "tracks", "cloud", "observed_cloud"]:
        if snapshot["files"][key] != spec["inputs"][key]:
            raise ValueError("Exact source-stage files differ from the candidate anchor evidence")
        verify_file(snapshot["files"][key])
    control = Path(completion["target"])
    if (control.name != spec["scene"] or control.parent.name != spec["dataset"]
            or verify_file(record).resolve() != (control / "core_capture_completion.json").resolve()):
        raise ValueError("Actual completed control identity/path changed")
    graph = json.loads(verify_file(snapshot["files"]["graph"]).read_text())
    geometry = graph["geometry_provenance"]
    cloud_name, observed_name = geometry["source"], geometry["observed_ply"]
    if any(not isinstance(name, str) or Path(name).name != name for name in [cloud_name, observed_name]):
        raise ValueError("Pre-stage native/observed cloud names must remain scene-local")
    if cloud_name == observed_name and snapshot["files"]["cloud"]["sha256"] != snapshot["files"]["observed_cloud"]["sha256"]:
        raise ValueError("One cloud name cannot hide different native and measured arrays")
    part_files = {}
    for key in graph.get("part_nodes", {}):
        if not isinstance(key, str) or Path(key).name != key:
            raise ValueError("Unsafe native part identifier")
        path = control / "parts" / (key + ".points.npy")
        if path.is_file():
            part_files[key] = sign_file(path)
    return dict(complete=True, completion=record, snapshot=snapshot_record,
        actual_control_target=str(control), exact_stage_files=snapshot["files"],
        native_cloud_name=cloud_name, observed_cloud_name=observed_name,
        actual_part_files=part_files, frozen_core_fingerprint=FINGERPRINT,
        original_request_fingerprint=request_fingerprint, model_stages_repeated=False,
        candidate_callback_and_canonical_publication_still_required=True,
        AP_computed=False, GT_used=False, new_API_calls=0, training=False)


def materialize_core_stage(spec, reuse):
    target = Path(spec["target"])
    if target.exists():
        raise FileExistsError("Existing candidate target cannot be silently reused")
    target.mkdir(parents=True)
    files = reuse["exact_stage_files"]
    for key, name in [("graph", "topology_map.json"), ("tracks", "validated_object_tracks.json"),
                      ("cloud", reuse["native_cloud_name"]), ("observed_cloud", reuse["observed_cloud_name"])]:
        source = verify_file(files[key]); destination = target / name
        if destination.exists():
            if sign_file(destination)["sha256"] != files[key]["sha256"]:
                raise ValueError("Conflicting actual stage copies")
        else:
            shutil.copy2(source, destination)
        if sign_file(destination)["sha256"] != files[key]["sha256"]:
            raise ValueError("Copied native stage bytes changed")
    # Genuine original caches are reused; no frontend/model is executed here.
    shutil.copytree(Path(spec["source"]) / "refined_instance", target / "refined_instance")
    shutil.copy2(verify_file(spec["inputs"]["recognition_provenance"]), target / "recognition_provenance.json")
    for key, record in reuse["actual_part_files"].items():
        source = verify_file(record); destination = target / "parts" / source.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(source, destination)
        if sign_file(destination)["sha256"] != record["sha256"]:
            raise ValueError("Actual part samples changed during upstream reuse")
    (target / "actual_core_stage_reuse.json").write_text(json.dumps(reuse, indent=2) + "\n")
