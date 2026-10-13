"""Reuse verified sole-producer anchor output; this is not another producer."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--previous-execution", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.seed.read_text())
    directory = Path(raw["supervisor"]["path"]).parent
    sys.path.insert(0, str(directory))
    from continue_coherent_cycle import inspect_seed, record, read, verified, save_new, validate_snapshot
    from prepare_stage_anchor_evidence import validate_spec, _validate_output
    seed, jobs = inspect_seed(args.seed, record(args.seed)["sha256"])
    root = Path(seed["execution_root"])
    adopted = []
    for job in jobs:
        stem = job["identity"][0] + "__" + job["identity"][1]
        old_context = args.previous_execution / "contexts" / (stem + ".json")
        if not old_context.is_file():
            continue
        old = read(old_context)
        anchor = read(verified(old["anchor_receipt"]))
        output = Path(old["anchor_receipt"]["path"]).parent
        cli = read(output / "stage_anchor_preparation_cli_receipt.json")
        preparation = validate_spec(verified(cli["preparation_spec"]))
        snapshot = validate_snapshot(job)
        if (cli.get("complete") is not True or snapshot is None
                or preparation["item"] != job["input"]["item"]
                or preparation["snapshot_receipt"] != record(snapshot)
                or cli["producer"]["sha256"] != seed["runtime_sources"]["final_package_export"]["sha256"]):
            raise ValueError("Existing anchor output is not the identical sole producer on this actual stage")
        _validate_output(output, anchor, job["input"]["item"])
        context = dict(old)
        context.update(target=str(Path(seed["candidate_root"]) / job["identity"][0] / job["identity"][1]),
            runtime_sources=seed["runtime_sources"], runtime_configuration=seed["runtime_configuration"],
            completed_core_stage=record(Path(job["core"]["target"]) / "core_capture_completion.json"))
        path = root / "contexts" / (stem + ".json")
        save_new(path, context)
        old_binding = read(old_context.with_name(stem + "_binding.json"))
        old_binding.update(context_spec=record(path), original_sole_anchor_preparation=record(
            output / "stage_anchor_preparation_cli_receipt.json"),
            anchor_producer_not_rerun=True, prepared_source_code_bytes_identical=True)
        save_new(path.with_name(stem + "_binding.json"), old_binding)
        adopted.append(dict(dataset=job["identity"][0], scene=job["identity"][1], context=record(path),
                            producer=cli["producer"], anchor_receipt=old["anchor_receipt"]))
    save_new(root / "adopted_sole_producer_receipts.json", dict(complete=True, contexts=adopted,
        new_anchor_producer=False, model_inference=False, GT_used=False, new_API_calls=0, AP_computed=False))
    print({"complete": True, "existing_sole_producer_outputs_reused": len(adopted), "model_replay": False})


if __name__ == "__main__":
    main()
