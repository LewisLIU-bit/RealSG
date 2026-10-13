"""Sequential declared full cached replays, with durable logs/exit receipts.

This driver deliberately does not import GT or compute AP. Independent fixed
evaluation follows only after the integrated policy has been frozen and every
available declared replay has a verified complete cloud/graph publication.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCHEMA = "eviscene.coherent_replay_suite.v1"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(record):
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise ValueError("Declared sources need exact path/SHA256 records")
    path = Path(record["path"])
    if not path.is_absolute() or sha(path) != record["sha256"]:
        raise ValueError("Declared suite source changed: " + str(path))
    return path


def inspect_declaration(path, digest):
    if sha(path) != digest:
        raise ValueError("Suite declaration changed")
    data = json.loads(Path(path).read_text())
    required = {"schema", "policy", "launcher", "python", "runtime_sources", "items", "unavailable",
                "construction_contract", "evaluation_policy", "promotion_policy"}
    if (set(data) != required or data["schema"] != SCHEMA
            or data["policy"] != "coherent_final_entity_identity"
            or data["construction_contract"] != dict(GT_used=False, new_API_calls=0, training=False,
                                                        same_shared_cache=True, same_policy_all_scenes=True)):
        raise ValueError("Complete unified zero-new-recognition construction declaration required")
    launcher = verified(data["launcher"])
    if launcher.resolve() != (HERE / "cached_bundle_launcher.py").resolve():
        raise ValueError("Suite launcher differs from this isolated bundle")
    python = Path(data["python"])
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Explicit existing production interpreter required")
    if not data["runtime_sources"]:
        raise ValueError("Frozen policy source closure is required")
    for record in data["runtime_sources"].values():
        verified(record)
    items = data["items"]
    if not isinstance(items, list) or not items:
        raise ValueError("Declare all available scenes before running")
    identities = []
    for item in items:
        if set(item) != {"dataset", "scene", "spec"}:
            raise ValueError("Scene entries contain only identity and signed construction spec")
        spec_path = verified(item["spec"])
        spec = json.loads(spec_path.read_text())
        if (spec["dataset"] != item["dataset"] or spec["scene"] != item["scene"]
                or spec["runtime_sources"] != data["runtime_sources"]):
            raise ValueError("Per-scene policy or declared identity differs")
        identities.append((item["dataset"], item["scene"]))
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate scene would count a replay twice")
    if (data["evaluation_policy"] != "separate_fixed_independent_evaluation_after_available_full_replays"
            or data["promotion_policy"] != "all_required_scans_and_both_010_protocols_no_pooled_or_scene_strategy_selection"):
        raise ValueError("Fixed independent full-scene acceptance policy required")
    return data


def check_complete(item, declaration):
    spec_path = verified(item["spec"])
    spec = json.loads(spec_path.read_text())
    target = Path(spec["target"])
    completion_path = target / "research_completion.json"
    if not completion_path.exists():
        return None
    row = json.loads(completion_path.read_text())
    if (row.get("complete") is not True or row.get("algorithm") != declaration["policy"]
            or row.get("full_pipeline_from_cached_masks") is not True
            or row.get("context_spec_sha256") != item["spec"]["sha256"]
            or row.get("runtime_sources") != declaration["runtime_sources"]
            or row.get("dataset") != item["dataset"] or row.get("scene") != item["scene"]
            or row.get("target") != str(target) or row.get("GT_in_construction") is not False
            or row.get("new_API_calls") != 0 or row.get("training") is not False):
        raise ValueError("Existing completion does not match the full frozen policy")
    for record in row["files"].values():
        verified(record)
    import bundle_replay
    bundle_replay.validate_completed_publication(target, spec_path)
    return dict(completion_path=str(completion_path), completion_sha256=sha(completion_path),
                dataset=item["dataset"], scene=item["scene"], full_geometry_replay=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", type=Path, required=True)
    parser.add_argument("--declaration-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    declaration_path = args.declaration.resolve()
    declaration = inspect_declaration(declaration_path, args.declaration_sha256)
    import fcntl
    log_root = declaration_path.parent / "suite_execution"
    log_root.mkdir(exist_ok=True)
    with (HERE / "coherent_suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        successes, failures = [], []
        for item in declaration["items"]:
            inspect_declaration(declaration_path, args.declaration_sha256)
            complete = check_complete(item, declaration)
            if complete is not None and not args.validate_only:
                successes.append(complete)
                continue
            stem = item["dataset"] + "__" + item["scene"]
            if any(Path(value).name != value for value in [item["dataset"], item["scene"]]):
                raise ValueError("Unsafe scene identity")
            suffix = "preflight" if args.validate_only else "replay"
            log_path, exit_path = log_root / f"{stem}_{suffix}.log", log_root / f"{stem}_{suffix}.exit"
            if log_path.exists() or exit_path.exists():
                raise FileExistsError("Prior attempt receipts remain; audit before a new declared attempt")
            command = [declaration["python"], str(verified(declaration["launcher"])), "--spec",
                       str(verified(item["spec"])), "--spec-sha256", item["spec"]["sha256"]]
            if args.validate_only:
                command.append("--validate-only")
            env = os.environ.copy()
            env.update(PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            print("COHERENT_SUITE_BEGIN", item["dataset"], item["scene"], suffix, flush=True)
            with log_path.open("x") as output:
                process = subprocess.run(command, cwd=HERE, env=env, stdout=output, stderr=subprocess.STDOUT)
            exit_path.write_text(str(process.returncode) + "\n")
            if process.returncode:
                failures.append(dict(dataset=item["dataset"], scene=item["scene"],
                                     log=str(log_path), exit_code=process.returncode))
                # A per-scene failure must not block other available cached
                # scenes. No fallback policy or scene-specific threshold runs.
                continue
            if args.validate_only:
                successes.append(dict(dataset=item["dataset"], scene=item["scene"], validated=True,
                                      full_geometry_replay=False))
            else:
                complete = check_complete(item, declaration)
                if complete is None:
                    raise ValueError("Exited zero without a verified full completion receipt")
                successes.append(complete)
        inspect_declaration(declaration_path, args.declaration_sha256)
        receipt = dict(complete=not failures, phase="preflight" if args.validate_only else "full_cached_replay",
                       full_available_scene_replay_complete=not args.validate_only and not failures,
                       all_required_scene_goal_complete=False, AP_computed=False, candidate_promoted=False,
                       declaration_path=str(declaration_path), declaration_sha256=args.declaration_sha256,
                       policy=declaration["policy"], successes=successes, failures=failures,
                       unavailable=declaration["unavailable"], runtime_sources=declaration["runtime_sources"],
                       API_calls=0, training=False, GT_used=False, driver_sha256=sha(__file__),
                       finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        receipt_path = log_root / ("preflight_receipt.json" if args.validate_only else "replay_receipt.json")
        with receipt_path.open("x") as output:
            json.dump(receipt, output, indent=2, allow_nan=False)
            output.write("\n")
        print(json.dumps(dict(complete=not failures, AP_computed=False, full_available_replay=receipt["full_available_scene_replay_complete"],
                              successes=len(successes), failures=len(failures))))
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
