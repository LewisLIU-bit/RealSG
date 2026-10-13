"""Freeze generic full-core input-capture jobs from the existing seven-domain scope."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = Path("/home/lewisliu/PartAware-SG")
DATA = Path("/home/lewisliu/datasets/scannet-sg-processed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk-spec", type=Path, required=True)
    parser.add_argument("--bulk-spec-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registration-proof", type=Path)
    args = parser.parse_args()
    from cached_bundle_launcher import sha, original_frontend_records
    bulk_path, output = args.bulk_spec.resolve(), args.output.resolve()
    if sha(bulk_path) != args.bulk_spec_sha256:
        raise ValueError("Previously declared original-frame scope changed")
    bulk = json.loads(bulk_path.read_text())
    if (bulk.get("complete") is not True or bulk.get("GT_used") is not False
            or bulk.get("new_API_calls") != 0 or bulk.get("training") is not False):
        raise ValueError("Complete frozen local-only original-frame scope required")
    entries = bulk["entries"]
    identities = [(row["dataset"], row["scene"]) for row in entries]
    if len(set(identities)) != len(entries) or not entries:
        raise ValueError("Unique previously declared scene scope required")
    proof = json.loads(args.registration_proof.read_text()) if args.registration_proof else None
    sys.path.insert(0, str(REPO / "scannet/script"))
    import inspect
    import run_pipeline
    from run_gpt_comparison import configure_profile, construction_fingerprint
    configure_profile("v19", run_pipeline.components)
    if construction_fingerprint() != "250368fb6d5d99eb5a9129ef3d51ed44be10176789d8d7ea4c8d9bd882b2f894":
        raise ValueError("Frozen v19 core changed before source-stage capture")
    files = {path.stem: path for path in HERE.glob("*.py") if not path.name.startswith("test_")}
    files.update(run_pipeline=Path(inspect.getsourcefile(run_pipeline)),
                 run_gpt_comparison=REPO / "scannet/script/run_gpt_comparison.py",
                 registry=REPO / "scannet/script/pipeline_components/__init__.py")
    for value in vars(run_pipeline.components).values():
        modules = value if isinstance(value, list) else [value]
        for module in modules:
            if inspect.ismodule(module):
                if not getattr(module, "__file__", None):
                    continue
                path = inspect.getsourcefile(module)
                if path and Path(path).is_file():
                    files[module.__name__] = Path(path)
    runtime = {name: dict(path=str(path.resolve()), sha256=sha(path)) for name, path in files.items()}
    output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for entry in entries:
        dataset, scene = entry["dataset"], entry["scene"]
        source = DATA / "partaware_v19" / dataset / scene
        original_frontend_records(source)
        if sha(entry["manifest"]) != entry["manifest_sha256"]:
            raise ValueError("Frozen original capture differs from cache scope")
        spec = dict(schema="eviscene.live_core_stage_capture.v1", dataset=dataset, scene=scene,
                    source=str(source), target=str(DATA / "research_cycle/coherent_core_capture" / dataset / scene),
                    manifest=dict(path=entry["manifest"], sha256=entry["manifest_sha256"]), runtime_sources=runtime,
                    construction_contract=dict(GT_used=False, new_API_calls=0, training=False,
                                               original_v19_policy=True, AP_computed=False))
        if proof and proof["manifest"] == spec["manifest"]:
            spec["rgbd_registration_proof"] = dict(path=str(args.registration_proof.resolve()), sha256=sha(args.registration_proof))
        path = output / (dataset + "__" + scene + "_core_capture.json")
        path.write_text(json.dumps(spec, indent=2) + "\n")
        jobs.append(dict(dataset=dataset, scene=scene, spec=dict(path=str(path), sha256=sha(path)), target=spec["target"]))
    plan = dict(complete=True, schema="eviscene.full_core_capture_plan.v1", jobs=jobs, runtime_sources=runtime,
                source_scope=dict(path=str(bulk_path), sha256=args.bulk_spec_sha256),
                same_frozen_v19_policy=True, purpose="actual_same_stage_source_binding_not_candidate_test",
                full_scene_AP_computed=False, new_method_family=False, API_calls=0, GT_used=False, training=False)
    plan_path = output / "core_capture_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(dict(complete=True, prepared_jobs=len(jobs), plan=str(plan_path), plan_sha256=sha(plan_path))))


if __name__ == "__main__":
    main()
