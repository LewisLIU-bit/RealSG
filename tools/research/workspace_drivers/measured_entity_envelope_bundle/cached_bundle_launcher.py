"""Run one declared coherent policy from cached observations through publication.

No GT, evaluator, API or alternative recognizer is imported. This launcher is
isolated from the default registry and refuses automatic partial-target reuse.
Whole-scene AP is a separate subsequent step after the full bundle is frozen.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REPO = Path("/home/lewisliu/PartAware-SG")
POLICY = "core_proved_measured_entity_envelopes"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def original_frontend_records(source):
    """Capture every effective cached original input before the replay mutates a target."""
    provenance_path = source / "recognition_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if not provenance.get("complete") or not provenance.get("request_fingerprint"):
        raise ValueError("Complete original shared recognition provenance required")
    frames = provenance.get("expected_frame_ids")
    if not isinstance(frames, list) or not frames or len(set(frames)) != len(frames):
        raise ValueError("Unique frozen original frame IDs required")
    records = {str(provenance_path): sha(provenance_path)}
    for frame in frames:
        if not isinstance(frame, str) or not frame or Path(frame).name != frame:
            raise ValueError("Unsafe original frame identity")
        for suffix in [".png", "_instance.json", ".json"]:
            path = source / "refined_instance" / (frame + suffix)
            records[str(path)] = sha(path)
    return records, provenance["request_fingerprint"]


def recheck_files(records):
    for filename, digest in records.items():
        if sha(filename) != digest:
            raise ValueError("Signed source changed during full cached replay: " + filename)


def _worker(spec_path, expected_spec_sha):
    if sha(spec_path) != expected_spec_sha:
        raise ValueError("Declared context specification changed before replay")
    sys.path[:0] = [str(HERE), str(REPO / "scannet/script"), str(REPO / "tools/research"),
                    str(WORK / "research")]
    import bundle_replay
    spec = bundle_replay.validate_context_spec(spec_path, require_evidence=True)
    source, target = Path(spec["source"]), Path(spec["target"])
    if (not source.is_absolute() or not target.is_absolute() or source.resolve() == target.resolve()
            or source.name != spec["scene"] or target.name != spec["scene"]
            or source.parent.name != spec["dataset"] or target.parent.name != spec["dataset"]):
        raise ValueError("Separate source/target must preserve dataset and scene identity")
    if target.exists():
        raise FileExistsError("Target exists; inspect its receipts rather than automatically rerun or resume")
    records, request_fingerprint = original_frontend_records(source)
    os.environ.update(PARTAWARE_COMPARISON_PROFILE="v19", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1", DISPLAY=":0",
                      XDG_SESSION_TYPE="x11", LIBGL_ALWAYS_SOFTWARE="true")
    os.environ.pop("WAYLAND_DISPLAY", None)
    import run_pipeline
    from run_gpt_comparison import configure_profile, construction_fingerprint
    configure_profile("v19", run_pipeline.components)
    frozen_core_fingerprint = construction_fingerprint()
    from publication_configuration import validate_publication_configuration
    publication_fitting, stage_binding = validate_publication_configuration(run_pipeline.components, spec)
    from completed_core_reuse import validate_core_reuse, materialize_core_stage
    reuse = validate_core_reuse(spec, request_fingerprint)
    materialize_core_stage(spec, reuse)
    original_context = run_pipeline.Context

    class BundleContext(original_context):
        def __init__(self, options):
            super().__init__(options)
            bundle_replay.install_context_fields(self, spec)
            self.research_bundle_spec_path = Path(spec_path)
            self.research_resume_native_cloud = target / reuse["native_cloud_name"]
            self.research_resume_bind_next_geometry = True

        def __setattr__(self, name, value):
            if name == "graph_geometry" and getattr(self, "research_resume_bind_next_geometry", False):
                object.__setattr__(self, "research_resume_bind_next_geometry", False)
                value = self.research_resume_native_cloud
            super().__setattr__(name, value)

    run_pipeline.Context = BundleContext
    # The signed actual upstream v19 stage has already executed all native
    # geometry/model components. Resume the candidate callback, then the normal
    # canonical publisher and the unchanged final proof guard.
    run_pipeline.components.BOX_FITTING = publication_fitting
    run_pipeline.components.FINAL_GEOMETRY = [bundle_replay]
    # This is a declared candidate change. The final entity proof replaces the
    # old post-publication review, which could mutate masks after their proof.
    run_pipeline.components.POST_PUBLICATION = [bundle_replay.final_publication_guard]
    run_pipeline.components.VERSION = "research_" + POLICY
    manifest = spec["inputs"]["manifest"]["path"]
    sys.argv = [str(REPO / "scannet/script/run_pipeline.py"), "--manifest", manifest,
                "--processed-scene", str(target), "--start-stage", "final_geometry"]
    run_pipeline.main()
    final_audit = bundle_replay.validate_completed_publication(target, spec_path)
    if not final_audit.get("complete"):
        raise ValueError("Final measured publication proof did not complete")
    recheck_files(records)
    if sha(spec_path) != expected_spec_sha:
        raise ValueError("Context specification changed during replay")
    bundle_replay.validate_context_spec(spec_path, require_evidence=True)
    graph_path = target / "topology_map.json"
    tracks_path = target / "validated_object_tracks.json"
    graph = json.loads(graph_path.read_text())
    cloud_name = graph["geometry_provenance"]["source"]
    if Path(cloud_name).name != cloud_name or not cloud_name.endswith(".ply"):
        raise ValueError("Final published cloud is not local to the candidate scene")
    files = {"graph": graph_path, "tracks": tracks_path, "geometry": target / cloud_name}
    for name in ["instance_cloud_cleaned.ply", "topology_map_observed.json",
                 "bundle_final_publication_audit.json", "bundle_publication_proof.json"]:
        path = target / name
        if not path.is_file():
            raise FileNotFoundError("Full measured publication artifact missing: " + name)
        files[name] = path
    for path in target.glob("instance_cloud_bundle*.ply"):
        files[path.name] = path
    completion = dict(complete=True, algorithm=POLICY, dataset=spec["dataset"], scene=spec["scene"],
        target=str(target), source=str(source), full_pipeline_from_cached_masks=True,
        GT_in_construction=False, new_API_calls=0, training=False, formal_default="v19",
        candidate_promoted=False, domain_kind=spec["domain_kind"],
        actual_full_construction_completed_by_reusing_signed_upstream_stage=True,
        upstream_stage_reuse=reuse, publication_stage_configuration=stage_binding,
        fusion_and_model_stages_repeated_in_candidate=False,
        manifest_sha256=sha(manifest), context_spec_sha256=expected_spec_sha,
        source_request_fingerprint=request_fingerprint, frozen_core_fingerprint=frozen_core_fingerprint,
        graph_sha256=sha(graph_path), tracks_sha256=sha(tracks_path), geometry_sha256=sha(target / cloud_name),
        final_publication_audit=final_audit, source_frontend_files_sha256=records,
        post_publication_policy="frozen_final_entity_publication",
        files={name: dict(path=str(path), sha256=sha(path)) for name, path in files.items()},
        runtime_sources=spec["runtime_sources"], launcher_sha256=sha(__file__),
        completed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    final_path = target / "research_completion.json"
    if final_path.exists():
        raise FileExistsError("A completion receipt must not be overwritten")
    final_path.write_text(json.dumps(completion, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(complete=True, full_geometry_replay=True, algorithm=POLICY,
                          dataset=spec["dataset"], scene=spec["scene"], AP_computed=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    spec_path = args.spec.resolve()
    if sha(spec_path) != args.spec_sha256:
        raise ValueError("Context specification does not match the frozen suite declaration")
    if args.validate_only:
        sys.path[:0] = [str(HERE), str(REPO / "scannet/script"), str(REPO / "tools/research"), str(WORK / "research")]
        import bundle_replay
        spec = bundle_replay.validate_context_spec(spec_path, require_evidence=True)
        _, request_fingerprint = original_frontend_records(Path(spec["source"]))
        import run_pipeline
        from run_gpt_comparison import configure_profile
        from publication_configuration import validate_publication_configuration
        from completed_core_reuse import validate_core_reuse
        configure_profile("v19", run_pipeline.components)
        validate_publication_configuration(run_pipeline.components, spec)
        validate_core_reuse(spec, request_fingerprint)
        print(json.dumps(dict(validated=True, full_geometry_replay=False, AP_computed=False,
                              dataset=spec["dataset"], scene=spec["scene"])))
        return
    import fcntl
    lock_path = HERE / "coherent_replay.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _worker(spec_path, args.spec_sha256)


if __name__ == "__main__":
    main()
