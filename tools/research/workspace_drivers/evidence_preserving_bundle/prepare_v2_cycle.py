"""Freeze one v2 consumer policy while reusing three actual recovered controls.

This creates declarations only. It never imports an evaluator or starts a
pipeline/model/API call. The running independent frontend remains unchanged.
"""
from __future__ import annotations
import argparse
import copy
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OLD = WORK / "coherent_identity_bundle"
REPO = Path("/home/lewisliu/PartAware-SG")
DATA = Path("/home/lewisliu/datasets/scannet-sg-processed")
PY = "/home/lewisliu/miniconda3/envs/scannet-sg/bin/python"


def main():
    from continue_coherent_cycle import record, verified, save_new, read
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--service-spec", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Keep declarations immutable; inspect existing output")
    frontend = WORK / "independent_entity_frontend"
    sys.path[:0] = [str(frontend), str(REPO / "scannet/script"), str(REPO / "tools/research")]
    from fullshape_v2_service import verified_spec
    service = verified_spec(args.service_spec)
    import run_pipeline
    from run_gpt_comparison import configure_profile, construction_fingerprint
    configure_profile("v19", run_pipeline.components)
    if construction_fingerprint() != "250368fb6d5d99eb5a9129ef3d51ed44be10176789d8d7ea4c8d9bd882b2f894":
        raise ValueError("Frozen v19 core changed")
    runtime = {path.stem: record(path) for path in HERE.glob("*.py") if not path.name.startswith("test_")}
    runtime.update(run_pipeline=record(REPO / "scannet/script/run_pipeline.py"),
                   run_gpt_comparison=record(REPO / "scannet/script/run_gpt_comparison.py"),
                   registry=record(REPO / "scannet/script/pipeline_components/__init__.py"))
    for value in vars(run_pipeline.components).values():
        for module in value if isinstance(value, list) else [value]:
            if inspect.ismodule(module) and getattr(module, "__file__", None):
                path = inspect.getsourcefile(module)
                if path and Path(path).is_file():
                    runtime[module.__name__] = record(path)
    runtime.update(
        final_residual_identity=record(WORK / "final_residual_identity_candidate/final_residual_identity.py"),
        cached_original_adapter=record(WORK / "final_residual_identity_candidate/cached_original_adapter.py"),
        legacy_adapter_contract=record(WORK / "native_anchor_candidate/adapter_contract.py"),
        legacy_native_anchor_residual=record(WORK / "native_anchor_candidate/native_anchor_residual.py"),
        legacy_publication=record(WORK / "native_anchor_candidate/publication.py"),
        source_agreement=record(REPO / "tools/research/source_agreement.py"),
        proposal_ensemble=record(REPO / "tools/research/proposal_ensemble.py"),
        mask_proposals=record(REPO / "tools/research/mask_proposals.py"),
        capture_loader=record(REPO / "scannet/script/partaware/geometry.py"),
        canonical_geometry=record(inspect.getsourcefile(run_pipeline.components.GEOMETRY_OUTPUT)),
        independent_source_entity_evidence=record(frontend / "source_entity_evidence_v2.py"),
        independent_entity_cache=record(frontend / "entity_cache_v2.py"),
        independent_entity_cache_base=record(frontend / "entity_cache.py"),
        independent_frozen_runner=record(frontend / "cache_fullshape_v2.py"),
        independent_original_runner=record(frontend / "cache_frozen_cropformer.py"),
        independent_projection_helpers=record(frontend / "source_entity_evidence.py"))
    fitting = getattr(run_pipeline.components, "BOX_FITTING", None)
    if fitting is not None:
        runtime["active_box_fitting"] = record(inspect.getsourcefile(fitting))
    configuration = dict(box_fitting_component_sha256=fitting.component_sha256() if fitting else None,
                         canonical_edge_threshold_m=2.0)
    original_plan_record = record(OLD / "core_capture_declarations/core_capture_plan.json")
    original_plan = read(original_plan_record["path"])
    recovery_record = record(OLD / "recovered_core_capture_sources.json")
    recovery = read(recovery_record["path"])
    recovered = {(row["dataset"], row["scene"]): row for row in recovery["controls"]}
    original_jobs = {(row["dataset"], row["scene"]): row for row in original_plan["jobs"]}
    scope_entries, jobs, missing_jobs = [], [], []
    for entry in service["entries"]:
        identity = entry["dataset"], entry["scene"]
        old_job = original_jobs[identity]
        old_spec = read(verified(old_job["spec"]))
        if old_spec["manifest"] != entry["source_manifest"]:
            raise ValueError("Uniform v2 originals differ from the core controls")
        scope_entries.append(dict(dataset=identity[0], scene=identity[1],
            manifest=entry["source_manifest"]["path"], manifest_sha256=entry["source_manifest"]["sha256"],
            capture=entry["full_original_capture"], cache_directory=entry["cache_directory"],
            cache_index_path=str(Path(entry["cache_directory"]) / "cache_index.json"),
            reusable_v2_rows=entry["reusable_v2_rows"], model_signature=service["model_record"]["model_signature"],
            v2_reader=runtime["independent_frozen_runner"]))
        if identity in recovered:
            if recovered[identity]["original_spec"] != old_job["spec"]:
                raise ValueError("Recovered control differs from the original declaration")
            jobs.append(copy.deepcopy(old_job))
        else:
            spec = copy.deepcopy(old_spec)
            spec["runtime_sources"] = runtime
            spec["target"] = str(DATA / "research_cycle/coherent_core_capture_v2" / identity[0] / identity[1])
            if Path(spec["target"]).exists():
                raise FileExistsError("New legal control target already exists")
            path = output / "core_specs" / (identity[0] + "__" + identity[1] + ".json")
            save_new(path, spec)
            job = dict(dataset=identity[0], scene=identity[1], spec=record(path), target=spec["target"])
            jobs.append(job); missing_jobs.append(job)
    plan_common = dict(complete=True, schema="eviscene.full_core_capture_plan.v1", runtime_sources=runtime,
        source_scope=record(args.service_spec), same_frozen_v19_policy=True,
        purpose="actual_same_stage_source_binding_not_candidate_test", full_scene_AP_computed=False,
        new_method_family=False, API_calls=0, GT_used=False, training=False)
    joined = output / "joined_core_plan.json"
    save_new(joined, dict(**plan_common, jobs=jobs, preserved_original_plan=original_plan_record,
                         recovered_controls=recovery_record))
    missing = output / "missing_core_plan.json"
    save_new(missing, dict(**plan_common, jobs=missing_jobs))
    scope = output / "uniform_v2_scope.json"
    save_new(scope, dict(complete=True, schema="eviscene.uniform_v2_completed_index_scope.v1",
        service_spec=record(args.service_spec), entries=scope_entries,
        mixed_v1_v2_frames=False, GT_used=False, new_API_calls=0, training=False))
    catalog = read(OLD / "coherent_construction_items.json")
    catalog["core_capture_plan"] = record(joined)
    catalog["prepared_by"] = record(__file__)
    catalog["original_catalog"] = record(OLD / "coherent_construction_items.json")
    catalog_path = output / "construction_items.json"
    save_new(catalog_path, catalog)
    unavailable = [dict(dataset="scannet", scene="scene0050_00", reason="User stopped final failed image attempt permanently"),
                   dict(dataset="scannet", scene="scene0063_00", reason="No shared recognition cache or constructed map")]
    seed = dict(schema="eviscene.coherent_continuation_seed.v2", policy="coherent_final_entity_identity",
        supervisor=record(HERE / "continue_coherent_cycle.py"), python=PY, core_plan=record(joined),
        construction_catalogs=[record(catalog_path)], runtime_sources=runtime, runtime_configuration=configuration,
        independent_scope=record(scope), independent_availability_policy="signed_completed_original_frames_missing_unknown",
        core_recovery_sources=recovery_record, candidate_root=str(DATA / "research_cycle/coherent_identity_v2"),
        execution_root=str(output / "continuation"),
        required_contexts=[dict(dataset=row["dataset"], scene=row["scene"]) for row in jobs + unavailable],
        unavailable=unavailable, construction_contract=dict(GT_used=False, new_API_calls=0, training=False,
            same_shared_cache=True, same_policy_all_scenes=True))
    seed_path = output / "continuation_seed.json"
    save_new(seed_path, seed)
    print(json.dumps(dict(prepared=True, preserved_actual_controls=len(recovered),
        missing_core_jobs=len(missing_jobs), seed=record(seed_path), missing_core_plan=record(missing),
        model_inference=False, GT_used=False, candidate_AP_available=False), indent=2))


if __name__ == "__main__":
    main()
