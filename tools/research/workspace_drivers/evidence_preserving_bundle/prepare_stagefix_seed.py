"""Freeze corrected publication binding while reusing all seven actual cores."""
import argparse
import copy
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = Path("/home/lewisliu/PartAware-SG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-seed", type=Path, required=True)
    parser.add_argument("--previous-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from continue_coherent_cycle import record, read, save_new, sha, verified, inspect_seed
    if sha(args.previous_seed) != args.previous_sha256 or args.output.exists():
        raise ValueError("Immutable previous seed and a fresh isolated declaration root required")
    prior = read(args.previous_seed)
    for binding in prior["runtime_sources"].values():
        verified(binding)
    old_directory = Path(prior["supervisor"]["path"]).parent
    runtime = copy.deepcopy(prior["runtime_sources"])
    for key, binding in list(runtime.items()):
        if Path(binding["path"]).parent.resolve() == old_directory.resolve():
            runtime[key] = record(HERE / Path(binding["path"]).name)
    for path in HERE.glob("*.py"):
        if not path.name.startswith("test_"):
            runtime[path.stem] = record(path)
    sys.path[:0] = [str(REPO / "scannet/script"), str(REPO / "tools/research")]
    import run_pipeline
    from run_gpt_comparison import configure_profile, construction_fingerprint
    from publication_configuration import resolve_publication_fitting
    configure_profile("v19", run_pipeline.components)
    if construction_fingerprint() != "250368fb6d5d99eb5a9129ef3d51ed44be10176789d8d7ea4c8d9bd882b2f894":
        raise ValueError("Original v19 core changed before reuse")
    publication, binding = resolve_publication_fitting(run_pipeline.components)
    runtime["active_box_fitting"] = record(inspect.getsourcefile(publication))
    configuration = dict(box_fitting_component_sha256=publication.component_sha256(), canonical_edge_threshold_m=2.0)
    seed = copy.deepcopy(prior)
    seed.update(supervisor=record(HERE / "continue_coherent_cycle.py"), runtime_sources=runtime,
                runtime_configuration=configuration,
                candidate_root="/home/lewisliu/datasets/scannet-sg-processed/research_cycle/coherent_identity_stagefix",
                execution_root=str(args.output.resolve() / "continuation"))
    seed_path = args.output / "continuation_seed.json"
    save_new(seed_path, seed)
    _, jobs = inspect_seed(seed_path, record(seed_path)["sha256"])
    completed = []
    for job in jobs:
        path = Path(job["core"]["target"]) / "core_capture_completion.json"
        value = read(path)
        if value.get("complete") is not True or value.get("AP_computed") is not False:
            raise ValueError("Every declared actual upstream control must already be complete")
        completed.append(dict(dataset=job["identity"][0], scene=job["identity"][1], completion=record(path)))
    save_new(args.output / "publication_configuration_receipt.json", dict(complete=True,
        resolution=binding, runtime_configuration=configuration, resolver=record(HERE / "publication_configuration.py"),
        previous_seed=record(args.previous_seed), actual_completed_controls=completed,
        candidate_identity_and_ranking_policy_changed=False, GT_used=False, model_forward=False, AP_computed=False))
    # Compatibility queue step has no jobs; all actual controls are reused.
    prior_plan = read(verified(prior["core_plan"]))
    no_jobs = copy.deepcopy(prior_plan)
    no_jobs.update(jobs=[], runtime_sources=runtime, purpose="all_actual_upstream_controls_already_complete_no_replay")
    save_new(args.output / "missing_core_plan.json", no_jobs)
    print(json.dumps(dict(complete=True, seed=record(seed_path), actual_cores_reused=len(completed),
        publication_fitter=binding["publication"], full_scene_AP=False, model_replay=False), indent=2))


if __name__ == "__main__":
    main()
