"""Capture a signed live v19 pre-bundle stage from actual cached full replay.

This prepares stage provenance only; it has no candidate algorithm or AP test.
The unchanged v19 pipeline still completes its normal geometry/publication.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = Path("/home/lewisliu/PartAware-SG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    args = parser.parse_args()
    from cached_bundle_launcher import sha, original_frontend_records, recheck_files
    spec_path = args.spec.resolve()
    if sha(spec_path) != args.spec_sha256:
        raise ValueError("Core-stage capture declaration changed")
    spec = json.loads(spec_path.read_text())
    required = {"schema", "dataset", "scene", "source", "target", "manifest", "runtime_sources", "construction_contract"}
    if (not required <= set(spec) or set(spec) - required - {"rgbd_registration_proof"}
            or spec["schema"] != "eviscene.live_core_stage_capture.v1"
            or spec["construction_contract"] != dict(GT_used=False, new_API_calls=0, training=False,
                                                        original_v19_policy=True, AP_computed=False)):
        raise ValueError("Signed unchanged-core input capture declaration required")
    source, target = Path(spec["source"]), Path(spec["target"])
    if (source.resolve() == target.resolve() or not source.is_absolute() or not target.is_absolute()
            or source.name != spec["scene"] or target.name != spec["scene"]
            or source.parent.name != spec["dataset"] or target.parent.name != spec["dataset"]):
        raise ValueError("Core capture needs distinct matching source and target identities")
    if target.exists():
        raise FileExistsError("Inspect an existing partial/completed core capture rather than replacing it")
    manifest_record = spec["manifest"]
    if sha(manifest_record["path"]) != manifest_record["sha256"]:
        raise ValueError("Frozen capture manifest differs")
    runtime_records = {record["path"]: record["sha256"] for record in spec["runtime_sources"].values()}
    recheck_files(runtime_records)
    frontends, request_fingerprint = original_frontend_records(source)
    sys.path[:0] = [str(HERE), str(REPO / "scannet/script"), str(REPO / "tools/research"), str(HERE.parent / "research")]
    import bundle_replay
    import run_pipeline
    from run_gpt_comparison import configure_profile, construction_fingerprint
    os.environ.update(PARTAWARE_COMPARISON_PROFILE="v19", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      PYTHONUNBUFFERED="1", DISPLAY=":0", XDG_SESSION_TYPE="x11", LIBGL_ALWAYS_SOFTWARE="true")
    os.environ.pop("WAYLAND_DISPLAY", None)
    configure_profile("v19", run_pipeline.components)
    core_fingerprint = construction_fingerprint()
    original = run_pipeline.Context

    class CaptureContext(original):
        def __init__(self, options):
            super().__init__(options)
            self.research_core_capture_source = source
            self.research_core_capture_fingerprint = core_fingerprint
            self.research_core_capture_spec = spec_path
            self.research_core_capture_runtime_sources = spec["runtime_sources"]
            self.research_core_registration_proof = spec.get("rgbd_registration_proof")

    run_pipeline.Context = CaptureContext
    run_pipeline.components.FINAL_GEOMETRY = list(run_pipeline.components.FINAL_GEOMETRY) + [bundle_replay.core_pre_stage_capture]
    # Construction controls have no independent GT review. The unchanged
    # canonical publisher still executes after the actual captured stage.
    run_pipeline.components.POST_PUBLICATION = []
    sys.argv = [str(REPO / "scannet/script/run_pipeline.py"), "--manifest", manifest_record["path"],
                "--processed-scene", str(target), "--reuse-scene", str(source), "--start-stage", "fusion"]
    import fcntl
    with (HERE / "core_stage_capture.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_pipeline.main()
    recheck_files(runtime_records)
    recheck_files(frontends)
    if sha(spec_path) != args.spec_sha256 or sha(manifest_record["path"]) != manifest_record["sha256"]:
        raise ValueError("Frozen control declaration/input changed during replay")
    snapshots = list((target / "core_pre_stage_snapshot").glob("core_pre_stage_receipt.json"))
    if len(snapshots) != 1 or json.loads(snapshots[0].read_text()).get("complete") is not True:
        raise ValueError("Core full replay ended without one unambiguous signed live-stage receipt")
    graph_path = target / "topology_map.json"
    graph = json.loads(graph_path.read_text())
    cloud = graph["geometry_provenance"]["source"]
    if Path(cloud).name != cloud:
        raise ValueError("Core geometry escaped the control target")
    receipt = dict(complete=True, actual_full_cached_core_replay=True,
                   purpose="same_stage_input_binding_only", new_algorithm_attempt=False, AP_computed=False,
                   dataset=spec["dataset"], scene=spec["scene"], target=str(target), source=str(source),
                   GT_used=False, new_API_calls=0, training=False,
                   independent_GT_post_publication_review_executed=False,
                   manifest_sha256=manifest_record["sha256"], source_request_fingerprint=request_fingerprint,
                   frozen_core_fingerprint=core_fingerprint,
                   stage_receipt=dict(path=str(snapshots[0]), sha256=sha(snapshots[0])),
                   final_graph=dict(path=str(graph_path), sha256=sha(graph_path)),
                   final_cloud=dict(path=str(target / cloud), sha256=sha(target / cloud)),
                   runtime_sources=spec["runtime_sources"], original_frontend_files_sha256=frontends,
                   control_launcher_sha256=sha(__file__), context_spec_sha256=args.spec_sha256,
                   completed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with (target / "core_capture_completion.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(complete=True, same_stage_capture=True, AP_computed=False,
                          dataset=spec["dataset"], scene=spec["scene"])))


if __name__ == "__main__":
    main()
