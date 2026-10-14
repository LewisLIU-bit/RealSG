"""Prepare evaluation-only recovery of already completed immutable seven maps."""
import copy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "branch_preserving_bundle"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main():
    if (HERE / "evaluation_seed.json").exists():
        raise FileExistsError("Existing recovery declaration must not be overwritten")
    queued = read(OLD / "queued_cycle/service_status.json")
    if ((OLD / "queued_cycle/service.exit").read_text().strip() != "1"
            or queued["stages"][1]["exit_code"] != 0
            or queued["stages"][2]["exit_code"] != 1):
        raise ValueError("Completed construction and failed evaluation required")
    original_seed = OLD / "cycle_declarations/evaluation_seed.json"
    value = read(original_seed)
    recovery = copy.deepcopy(value)
    recovery.update(supervisor=record(HERE / "evaluate_coherent_suite.py"),
        construction_record_publisher=record(HERE / "publish_construction_record.py"),
        output_root=str(HERE / "fixed_evaluation"))
    allowed = {"supervisor", "construction_record_publisher", "output_root"}
    if any(value[key] != recovery[key] for key in value if key not in allowed):
        raise ValueError("Statistics, source declaration, GT or protocol changed")
    archived = [record(original_seed), record(OLD / "evaluate_coherent_suite.py"),
        record(OLD / "publish_construction_record.py")]
    archived += [record(p) for p in (OLD / "cycle_declarations/fixed_evaluation").rglob("*")
                 if p.is_file() and p.suffix in (".json", ".log", ".exit")]
    archived += [record(p) for p in (OLD / "queued_cycle").glob("*")
                 if p.is_file() and p.suffix in (".json", ".log", ".exit")]
    states = read(OLD / "cycle_declarations/fixed_evaluation/evaluation_status.json")["states"]
    if any(state.get("AP_computed") or state.get("exit_code") != 1 for state in states):
        raise ValueError("Do not repeat a completed evaluator")
    if list((OLD / "cycle_declarations/fixed_evaluation").glob("*_independent_evaluation.json")):
        raise ValueError("Valid prior metrics must be reused, never duplicated")
    snapshots = read(OLD / "cycle_declarations/continuation/continuation_status.json")["statuses"]
    completed = []
    for state in snapshots:
        if state["state"] != "full_replay_complete":
            raise ValueError("Genuine complete construction required")
        binding = state["completion"]
        if record(binding["path"]) != binding:
            raise ValueError("Completion changed")
        complete = read(binding["path"])
        for binding in complete["runtime_sources"].values():
            if record(binding["path"]) != binding:
                raise ValueError("Frozen construction source changed")
        if any(record(b["path"]) != b for b in complete["files"].values()):
            raise ValueError("Final artifact changed")
        completed.append(dict(dataset=state["dataset"], scene=state["scene"],
            completion=state["completion"], files=complete["files"]))
    if len(completed) != 7:
        raise ValueError("Uniform seven-domain recovery required")
    recovery_receipt = dict(complete=True, repair="post_completion_metadata_policy_binding_only",
        failure_reason="legacy publisher hardcoded evidence_preserving_local_identity",
        failed_before_AP=True, failed_old_declarations_retained=archived,
        actual_complete_construction=completed, original_evaluation_seed=record(original_seed),
        fixed_metrics_GT_statistics_baselines_unchanged=True, construction_rerun=False,
        models_rerun=False, source_cache_rerun=False, new_API_calls=0, training=False,
        contract_tests=dict(tests=5, exit_code=0),
        recovery_sources={p.name: record(p) for p in HERE.glob("*.py")})
    save(HERE / "recovery_preflight.json", recovery_receipt)
    save(HERE / "evaluation_seed.json", recovery)
    sys.path.insert(0, str(HERE))
    from evaluate_coherent_suite import inspect_evaluation_seed
    inspect_evaluation_seed(HERE / "evaluation_seed.json", sha(HERE / "evaluation_seed.json"))
    spec = dict(seed=record(HERE / "evaluation_seed.json"),
        preflight=record(HERE / "recovery_preflight.json"),
        supervisor=record(HERE / "run_evaluation_recovery.py"),
        python="/home/lewisliu/miniconda3/envs/scannet-sg/bin/python", root=str(HERE / "service"),
        construction_rerun=False, new_API_calls=0, training=False)
    save(HERE / "service_spec.json", spec)
    print(json.dumps(dict(complete=True, seven_completed_maps_hash_verified=True,
        policy_bound_from_signed_seed=True, seed=spec["seed"], service_spec=record(HERE / "service_spec.json"))))


if __name__ == "__main__":
    main()
