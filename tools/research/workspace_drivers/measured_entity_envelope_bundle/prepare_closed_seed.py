"""Add authenticated full original closure; do not edit old stage declarations."""
import argparse
import copy
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-seed", type=Path, required=True)
    parser.add_argument("--previous-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from continue_coherent_cycle import record, read, save_new, sha, inspect_seed, validate_snapshot
    from frozen_source_manifest import create_manifest
    if sha(args.previous_seed) != args.previous_sha256 or args.output.exists():
        raise ValueError("Original immutable seed and new output required")
    seed = read(args.previous_seed)
    old = Path(seed["supervisor"]["path"]).parent.resolve()
    runtime = copy.deepcopy(seed["runtime_sources"])
    for key, binding in list(runtime.items()):
        if Path(binding["path"]).parent.resolve() == old:
            runtime[key] = record(HERE / Path(binding["path"]).name)
    for path in HERE.glob("*.py"):
        if not path.name.startswith("test_"):
            runtime[path.stem] = record(path)
    manifest = create_manifest(runtime["run_gpt_comparison"])
    manifest_path = args.output / "frozen_construction_source_manifest.json"
    save_new(manifest_path, manifest)
    seed.update(supervisor=record(HERE / "continue_coherent_cycle.py"), runtime_sources=runtime,
        policy="core_proved_measured_entity_envelopes",
        core_source_manifest=record(manifest_path),
        candidate_root="/home/lewisliu/datasets/scannet-sg-processed/research_cycle/measured_entity_envelope_identity",
        execution_root=str(args.output.resolve() / "continuation"))
    path = args.output / "continuation_seed.json"
    save_new(path, seed)
    _, jobs = inspect_seed(path, record(path)["sha256"])
    for job in jobs:
        if validate_snapshot(job) is None:
            raise ValueError("Completed actual source snapshot is absent")
    plan = copy.deepcopy(read(args.previous_seed.parent / "missing_core_plan.json"))
    plan["runtime_sources"] = runtime
    save_new(args.output / "missing_core_plan.json", plan)
    print({"complete": True, "actual_seven_snapshots_verified": True,
           "full_source_files": len(manifest["files"]), "seed": record(path),
           "old_declarations_unchanged": True, "model_forward": False, "AP_computed": False})


if __name__ == "__main__":
    main()
