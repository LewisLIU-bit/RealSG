"""Resume declared preparation/full replays without API, GT or new inference.

The seed is reviewable and immutable. Actual same-stage snapshots are the only
source of native stage bindings. The adjacent anchor CLI is the sole evidence
producer; this supervisor never substitutes a final graph for a stage graph.
Independent receipts are frozen per original frame before each context starts;
missing frames are explicit unknown, under one availability policy everywhere.
Evaluation is a separate executable and is never imported by this builder.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCHEMA = "eviscene.coherent_continuation_seed.v2"
POLICY = "core_proved_measured_entity_envelopes"
AVAILABILITY = "signed_completed_original_frames_missing_unknown"
CORE_STAGE = "after_v19_final_geometry_before_canonical_publication"
FROZEN_CORE_FINGERPRINT = "250368fb6d5d99eb5a9129ef3d51ed44be10176789d8d7ea4c8d9bd882b2f894"
CONTRACT = dict(GT_used=False, new_API_calls=0, training=False,
                same_shared_cache=True, same_policy_all_scenes=True)
ITEM_FIELDS = {"dataset", "scene", "domain_kind", "source", "manifest", "domain",
               "peer", "segments", "input_hashes"}
RUNTIME_KEYS = {"bundle_replay", "final_package_export", "independent_adjudication", "final_quality",
                "final_residual_identity", "cached_original_adapter", "legacy_adapter_contract",
                "legacy_native_anchor_residual", "legacy_publication", "source_agreement", "capture_loader",
                "canonical_geometry", "part_ownership", "independent_source_entity_evidence",
                "independent_entity_cache", "independent_frozen_runner", "cached_bundle_launcher",
                "prepare_stage_anchor_evidence"}


class PendingIndependentInterface(ValueError):
    """Partial source exists, but the frozen consumer cannot yet use it."""

    def __init__(self, available, unknown):
        super().__init__("Signed bundle lacks reviewed per-frame missing-unknown consumption; "
                         "successful partial independent masks have NOT been consumed")
        self.available, self.unknown = available, unknown


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def record(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=sha(path))


def verified(value):
    if (not isinstance(value, dict) or set(value) != {"path", "sha256"}
            or not isinstance(value["sha256"], str)
            or re.fullmatch(r"[a-f0-9]{64}", value["sha256"]) is None):
        raise ValueError("Complete absolute path/SHA256 record required")
    path = Path(value["path"])
    if not path.is_absolute() or not path.is_file() or sha(path) != value["sha256"]:
        raise ValueError("Frozen input is absent or changed: " + str(path))
    return path


def safe_identity(dataset, scene):
    for value in (dataset, scene):
        if (not isinstance(value, str) or not value or value in {".", ".."}
                or Path(value).name != value or "/" in value or "\\" in value):
            raise ValueError("Opaque dataset/scene names must be single safe path components")
    return dataset + "__" + scene


def save_new(path, value):
    path = Path(path)
    serialized = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise ValueError("Immutable declaration/receipt already differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
        stream.flush()
        os.fsync(stream.fileno())


def status_write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def validate_item(item):
    if not isinstance(item, dict) or set(item) != ITEM_FIELDS:
        raise ValueError("Exact generic GT-free preparation item required")
    safe_identity(item["dataset"], item["scene"])
    if item["domain_kind"] not in {"unlabeled_mesh", "observed_rgbd_voxels"}:
        raise ValueError("Explicit observed domain kind required")
    source = Path(item["source"])
    if (not source.is_absolute() or not source.is_dir() or source.name != item["scene"]
            or source.parent.name != item["dataset"]):
        raise ValueError("Frozen source path and opaque identity differ")
    fields = {"manifest", "domain", "peer"}
    if item["domain_kind"] == "unlabeled_mesh":
        fields.add("segments")
    elif item["segments"] is not None:
        raise ValueError("Observed voxel inputs have no fabricated mesh segments")
    if set(item["input_hashes"]) != fields:
        raise ValueError("Exact signed measured-domain/peer/manifest closure required")
    for key in fields:
        verified(dict(path=item[key], sha256=item["input_hashes"][key]))
    return item


def inspect_seed(path, digest):
    if sha(path) != digest:
        raise ValueError("Continuation seed changed")
    seed = read(path)
    required = {"schema", "policy", "python", "supervisor", "core_plan", "construction_catalogs", "runtime_sources",
                "runtime_configuration", "independent_scope", "independent_availability_policy",
                "candidate_root", "execution_root", "required_contexts", "unavailable", "construction_contract",
                "core_recovery_sources"}
    if (not required <= set(seed) or set(seed) - required - {"core_source_manifest"}
            or seed["schema"] != SCHEMA or seed["policy"] != POLICY
            or seed["construction_contract"] != CONTRACT
            or seed["independent_availability_policy"] != AVAILABILITY):
        raise ValueError("Exact unified cached-only continuation declaration required")
    if verified(seed["supervisor"]).resolve() != Path(__file__).resolve():
        raise ValueError("Frozen continuation supervisor differs from the actually executed source")
    for key in ("python", "candidate_root", "execution_root"):
        if not Path(seed[key]).is_absolute():
            raise ValueError("Explicit absolute interpreter/output root required")
    if not Path(seed["python"]).is_file():
        raise ValueError("Declared production interpreter is unavailable")
    runtime = seed["runtime_sources"]
    if not isinstance(runtime, dict) or not RUNTIME_KEYS <= set(runtime):
        raise ValueError("One complete bundle/frontend/legacy source closure is required")
    for value in runtime.values():
        verified(value)
    for key, filename in (("bundle_replay", "bundle_replay.py"),
                          ("final_package_export", "final_package_export.py"),
                          ("cached_bundle_launcher", "cached_bundle_launcher.py"),
                          ("prepare_stage_anchor_evidence", "prepare_stage_anchor_evidence.py")):
        if verified(runtime[key]).resolve() != (HERE / filename).resolve():
            raise ValueError("Source closure does not address the adjacent frozen callable bundle")
    configuration = seed["runtime_configuration"]
    if (set(configuration) != {"box_fitting_component_sha256", "canonical_edge_threshold_m"}
            or not isinstance(configuration["canonical_edge_threshold_m"], (int, float))
            or configuration["canonical_edge_threshold_m"] <= 0):
        raise ValueError("Explicit common active canonical/box configuration required")
    if configuration["box_fitting_component_sha256"] is not None and "active_box_fitting" not in runtime:
        raise ValueError("Active box/plane source is absent from closure")
    plan = read(verified(seed["core_plan"]))
    if (plan.get("schema") != "eviscene.full_core_capture_plan.v1" or plan.get("complete") is not True
            or plan.get("GT_used") is not False or plan.get("API_calls") != 0
            or plan.get("training") is not False or plan.get("same_frozen_v19_policy") is not True):
        raise ValueError("Frozen actual-core capture plan required")
    for value in plan["runtime_sources"].values():
        verified(value)
    recovery = read(verified(seed["core_recovery_sources"]))
    if (recovery.get("complete") is not True
            or recovery.get("schema") != "eviscene.actual_core_metadata_recovery_sources.v1"
            or recovery.get("GT_used") is not False or recovery.get("AP_computed") is not False):
        raise ValueError("Explicit signed actual metadata-recovery chain required")
    authenticated_sources = None
    if "core_source_manifest" in seed:
        from frozen_source_manifest import validate_manifest
        authenticated_sources = validate_manifest(seed["core_source_manifest"])
        if authenticated_sources["original_method"] != runtime["run_gpt_comparison"]:
            raise ValueError("Complete source manifest uses a different authoritative method")
    scope = read(verified(seed["independent_scope"]))
    if (scope.get("complete") is not True or scope.get("GT_used") is not False
            or scope.get("new_API_calls") != 0 or scope.get("training") is not False):
        raise ValueError("Frozen local original-view frontend scope required")
    scope_rows = {(row["dataset"], row["scene"]): row for row in scope["entries"]}
    if len(scope_rows) != len(scope["entries"]):
        raise ValueError("Duplicate independent original-view scope")
    inputs = {}
    for binding in seed["construction_catalogs"]:
        catalog = read(verified(binding))
        if (catalog.get("schema") != "eviscene.coherent_construction_items.v1"
                or catalog.get("GT_used") is not False or catalog.get("complete") is not True
                or catalog.get("new_API_calls") != 0 or catalog.get("training") is not False
                or catalog.get("core_capture_plan") != seed["core_plan"]):
            raise ValueError("Complete GT-free construction item catalog required")
        peers = {(row["dataset"], row["scene"]): row["peer_provenance"] for row in catalog["peer_provenance"]}
        if len(peers) != len(catalog["peer_provenance"]):
            raise ValueError("Duplicate opaque identity in declared peer provenance")
        for declared_item in catalog["items"]:
            item = validate_item(declared_item)
            identity = (item["dataset"], item["scene"])
            if identity in inputs:
                raise ValueError("Duplicate construction item")
            peer = peers[identity]
            if (peer.get("prediction_sha256") != item["input_hashes"]["peer"]
                    or peer.get("preparation", {}).get("manifest_sha256") != item["input_hashes"]["manifest"]):
                raise ValueError("Peer provenance is not bound to the exact frozen capture/prediction")
            inputs[identity] = dict(item=item, peer_provenance=peer)
        if set(peers) != {(item["dataset"], item["scene"]) for item in catalog["items"]}:
            raise ValueError("Construction items and their frozen peer provenance differ in scope")
    jobs, identities = [], []
    for job in plan["jobs"]:
        identity = job["dataset"], job["scene"]
        safe_identity(*identity)
        core = read(verified(job["spec"]))
        if identity not in inputs or identity not in scope_rows:
            raise ValueError("Every declared core job needs an input item and independent original-view scope")
        item = inputs[identity]["item"]
        if (core.get("dataset") != identity[0] or core.get("scene") != identity[1]
                or core.get("source") != item["source"] or core.get("target") != job["target"]
                or core.get("manifest") != dict(path=item["manifest"], sha256=item["input_hashes"]["manifest"])
                or scope_rows[identity]["manifest"] != item["manifest"]
                or scope_rows[identity]["manifest_sha256"] != item["input_hashes"]["manifest"]):
            raise ValueError("Actual core job, input item and independent capture differ")
        frozen_source = Path(item["source"]).resolve()
        candidate_target = (Path(seed["candidate_root"]) / identity[0] / identity[1]).resolve()
        execution_root = Path(seed["execution_root"]).resolve()
        if (candidate_target == frozen_source or frozen_source in candidate_target.parents
                or execution_root == frozen_source or frozen_source in execution_root.parents):
            raise ValueError("Candidate/preparation outputs cannot mutate or nest within the frozen source")
        matching_recovery = [row for row in recovery["controls"]
                             if (row["dataset"], row["scene"]) == identity]
        if len(matching_recovery) > 1:
            raise ValueError("Ambiguous actual control recovery")
        jobs.append(dict(identity=identity, core=core, core_job=job, input=inputs[identity],
                         independent=scope_rows[identity], recovery=matching_recovery[0] if matching_recovery else None,
                         recovery_sources=seed["core_recovery_sources"], authenticated_sources=authenticated_sources))
        identities.append(identity)
    if len(set(identities)) != len(identities) or set(inputs) != set(identities):
        raise ValueError("Continuation scope must equal its frozen core jobs, without scene strategy selection")
    required_scope = []
    for row in seed["required_contexts"]:
        if set(row) != {"dataset", "scene"}:
            raise ValueError("Required acceptance contexts must be explicit opaque identities")
        safe_identity(row["dataset"], row["scene"])
        required_scope.append((row["dataset"], row["scene"]))
    unavailable_scope = []
    for row in seed["unavailable"]:
        if set(row) != {"dataset", "scene", "reason"} or not isinstance(row["reason"], str) or not row["reason"]:
            raise ValueError("Unavailable required context needs an explicit predeclared reason")
        safe_identity(row["dataset"], row["scene"])
        unavailable_scope.append((row["dataset"], row["scene"]))
    if (len(set(required_scope)) != len(required_scope) or len(set(unavailable_scope)) != len(unavailable_scope)
            or set(identities) & set(unavailable_scope)
            or set(required_scope) != set(identities) | set(unavailable_scope)):
        raise ValueError("Required scope must equal available jobs plus explicitly unavailable contexts")
    return seed, jobs


def validate_snapshot(job):
    path = Path(job["core"]["target"]) / "core_pre_stage_snapshot/core_pre_stage_receipt.json"
    if not path.is_file():
        return None
    value = read(path)
    core = job["core"]
    if (value.get("schema") != "eviscene.cached_core_pre_stage.v1" or value.get("complete") is not True
            or value.get("actual_cached_fusion_and_graph_stage") is not True
            or value.get("stage") != CORE_STAGE or value.get("source") != core["source"]
            or value.get("target") != core["target"] or value.get("manifest") != core["manifest"]
            or value.get("frozen_core_fingerprint") != FROZEN_CORE_FINGERPRINT
            or value.get("dataset") != core["dataset"] or value.get("scene") != core["scene"]
            or value.get("GT_used") is not False or value.get("new_API_calls") != 0
            or value.get("training") is not False):
        raise ValueError("Actual source-stage receipt differs from its frozen control job")
    for binding in value["files"].values():
        verified(binding)
    for name, binding in value["executed_sources"].items():
        if binding != core["runtime_sources"].get(name):
            closure = job.get("authenticated_sources")
            if (closure is None or closure["source_fingerprint"] != value["frozen_core_fingerprint"]
                    or binding not in closure["files"]):
                raise ValueError("Captured source was not the frozen actually active core: " + name)
        verified(binding)
    if job.get("recovery") is not None:
        from recovered_control_binding import validate_recovered_control
        validate_recovered_control(job, path, value)
    elif value["capture_component"] != core["runtime_sources"]["bundle_replay"]:
        raise ValueError("Core capture callback differs from frozen actual code")
    for frame in value["frames"]:
        for name, binding in frame.items():
            if name != "frame_id":
                verified(binding)
    return path


def frozen_independent_frames(job, frame_ids):
    """Consume completed bytes only; never invoke or retry the frozen model."""
    from uniform_v2_binding import completed_v2_frames
    return completed_v2_frames(job, frame_ids)


def _archived_v1_frame_reader(job, frame_ids):
    """Preserved source only; the v2 supervisor never calls this old consumer."""
    entry = job["independent"]
    capture = read(verified(entry["capture"]))
    expected = [str(row["frame_id"]) for row in capture["frames"]]
    if expected != frame_ids:
        raise ValueError("Independent scope is not the same ordered original frames")
    found = {}
    directory = Path(entry["cache_directory"])
    # Incomplete runs have no complete index. Their completed per-frame signed
    # receipts remain useful, and all absent originals remain explicit unknown.
    for path in sorted(directory.glob("frame_*/entities.json")):
        binding = record(path)
        value = read(path)
        fid = str(value.get("frame_id", ""))
        if fid not in expected or fid in found or value.get("complete") is not True:
            raise ValueError("Independent cache has an incomplete/duplicate/foreign original-frame receipt")
        frame = capture["frames"][expected.index(fid)]
        if value.get("original_rgb") != frame["rgb"]:
            raise ValueError("Independent receipt was not produced from the frozen original RGB")
        # The bundle subsequently checks model/runtime/source signature and
        # actual NPZ arrays. Here we also sign each completed actual data file.
        verified(value["data"]); verified(value["original_rgb"])
        signed = {key: child for key, child in value.items() if key != "cache_signature"}
        digest = hashlib.sha256(json.dumps(signed, sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
        if value.get("cache_signature") != digest:
            raise ValueError("Independent completed receipt signature changed")
        found[fid] = binding
    index = Path(entry["cache_index_path"])
    index_binding = None
    if index.is_file():
        value = read(index)
        signed_index = {key: child for key, child in value.items() if key != "index_signature"}
        index_digest = hashlib.sha256(json.dumps(signed_index, sort_keys=True, separators=(",", ":"),
                                                ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
        if (value.get("complete") is not True or value.get("capture") != entry["capture"]
                or value.get("index_signature") != index_digest
                or value.get("manifest") != job["core"]["manifest"]
                or [str(row["frame_id"]) for row in value["frames"]] != expected
                or {str(row["frame_id"]): row["receipt"] for row in value["frames"]} != found):
            raise ValueError("Complete independent index does not match the actual completed original-frame receipts")
        index_binding = record(index)
    return found, dict(policy=AVAILABILITY, capture=entry["capture"], cache_index=index_binding,
                       available_frames=list(found), unknown_frames=[fid for fid in expected if fid not in found],
                       unknown_is_negative_evidence=False, model_called=False, API_calls=0)


def guard_partial_independent_policy(seed, available, availability):
    """Reject pretending the old all-or-none consumer uses successful partials.

    A newly isolated, reviewed partial consumer must explicitly publish this
    literal interface contract. Active frozen control/callback sources are
    never edited, patched at runtime or normalized to make the check pass.
    """
    if not available or not availability["unknown_frames"]:
        return
    path = verified(seed["runtime_sources"]["bundle_replay"])
    tree = ast.parse(path.read_text(encoding="utf-8"))
    declarations = [node.value.value for node in tree.body
                    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                    and any(isinstance(target, ast.Name) and target.id == "INDEPENDENT_CACHE_AVAILABILITY_POLICY"
                            for target in node.targets)]
    if declarations != [AVAILABILITY]:
        raise PendingIndependentInterface(len(available), len(availability["unknown_frames"]))


def source_environment(seed):
    env = os.environ.copy()
    paths = {str(HERE)}
    paths.update(str(Path(binding["path"]).parent) for binding in seed["runtime_sources"].values())
    paths.update(str(HERE.parent / name) for name in ("final_residual_identity_candidate", "independent_entity_frontend"))
    env.update(PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(sorted(paths)))
    return env


def run_stage(root, stem, command, seed):
    log_path, exit_path, start_path = (root / (stem + suffix) for suffix in (".log", ".exit", ".started.json"))
    if log_path.exists() or exit_path.exists() or start_path.exists():
        raise FileExistsError("Prior stage attempt remains; no automatic retry/resume: " + stem)
    root.mkdir(parents=True, exist_ok=True)
    save_new(start_path, dict(started_at_utc=now(), supervisor=record(__file__), parent_pid=os.getpid(), command=command))
    with log_path.open("x", encoding="utf-8") as output:
        process = subprocess.Popen(command, cwd=HERE, env=source_environment(seed), stdout=output, stderr=subprocess.STDOUT)
        status_write(root / "active_process.json", dict(stem=stem, pid=process.pid, started_receipt=record(start_path)))
        code = process.wait()
    save_new(exit_path, code)
    return code


def prepare_context(seed, job, root):
    dataset, scene = job["identity"]
    stem = safe_identity(dataset, scene)
    context_path = root / "contexts" / (stem + ".json")
    if context_path.is_file():
        state = read(root / "contexts" / (stem + "_binding.json"))
        verified(state["context_spec"])
        return dict(dataset=dataset, scene=scene, state="context_prepared", spec=state["context_spec"])
    snapshot = validate_snapshot(job)
    if snapshot is None:
        return dict(dataset=dataset, scene=scene, state="pending_actual_core_snapshot", full_geometry_replay=False)
    completed_core = Path(job["core"]["target"]) / "core_capture_completion.json"
    if not completed_core.is_file():
        return dict(dataset=dataset, scene=scene, state="pending_completed_actual_core", full_geometry_replay=False)
    preparation_spec = dict(schema="eviscene.stage_anchor_preparation.v1", item=job["input"]["item"],
                            snapshot_receipt=record(snapshot), runtime_sources=seed["runtime_sources"],
                            construction_contract=dict(GT_used=False, new_API_calls=0, training=False,
                                                       original_cached_views=True, full_geometry_replay=False))
    if "rgbd_registration_proof" in job["core"]:
        preparation_spec["rgbd_registration_proof"] = job["core"]["rgbd_registration_proof"]
    spec_path = root / "preparation_specs" / (stem + ".json")
    save_new(spec_path, preparation_spec)
    output = root / "anchors" / dataset / scene
    receipt_path = output / "positive_anchor_receipt.json"
    cli_receipt_path = output / "stage_anchor_preparation_cli_receipt.json"
    if cli_receipt_path.exists():
        cli = read(cli_receipt_path)
        if cli.get("complete") is not True or cli.get("preparation_spec") != record(spec_path):
            raise ValueError("Existing anchor preparation is not the frozen actual-stage producer")
        verified(cli["evidence"]); verified(cli["anchor_receipt"])
    else:
        code = run_stage(root / "stage_logs", stem + "_anchor_prepare",
                         [seed["python"], str(HERE / "prepare_stage_anchor_evidence.py"),
                          "--spec", str(spec_path), "--output", str(output)], seed)
        if code:
            return dict(dataset=dataset, scene=scene, state="anchor_preparation_failed", exit_code=code)
    receipt = read(receipt_path)
    if (receipt.get("complete") is not True or receipt.get("proof", {}).get("actual_same_stage_snapshot") is not True
            or receipt.get("files", {}).get("core_snapshot_receipt") != record(snapshot)):
        raise ValueError("Anchor producer lacks the exact actual source-stage receipt")
    independent, availability = frozen_independent_frames(job, list(map(str, receipt["frame_ids"])))
    guard_partial_independent_policy(seed, independent, availability)
    manifest_path = Path(job["input"]["item"]["manifest"])
    manifest = read(manifest_path)
    context = dict(schema="eviscene.coherent_identity_bundle.context.v2", dataset=dataset, scene=scene,
                   domain_kind=job["input"]["item"]["domain_kind"], source=job["input"]["item"]["source"],
                   target=str(Path(seed["candidate_root"]) / dataset / scene), inputs=receipt["files"],
                   camera_info=record(manifest_path.parent / manifest["camera_info"]),
                   anchor_receipt=record(receipt_path), anchor_evidence=record(output / "positive_anchor_evidence.npz"),
                   peer_provenance=job["input"]["peer_provenance"], runtime_sources=seed["runtime_sources"],
                   runtime_configuration=seed["runtime_configuration"], independent_entity_receipts=independent,
                   independent_cache_index=availability["cache_index"],
                   completed_core_stage=record(completed_core),
                   construction_contract=dict(GT_used=False, new_API_calls=0, training=False),
                   post_publication_policy="frozen_final_entity_publication")
    if "rgbd_registration_proof" in job["core"]:
        context["rgbd_registration_proof"] = job["core"]["rgbd_registration_proof"]
    save_new(context_path, context)
    save_new(root / "contexts" / (stem + "_binding.json"), dict(context_spec=record(context_path),
             core_snapshot=record(snapshot), sole_anchor_producer=record(HERE / "prepare_stage_anchor_evidence.py"),
             independent_availability=availability, same_policy_all_scenes=True))
    return dict(dataset=dataset, scene=scene, state="context_prepared", spec=record(context_path),
                independent_available=len(independent), independent_unknown=len(availability["unknown_frames"]))


def completed_context(spec_record, seed):
    spec = read(verified(spec_record))
    path = Path(spec["target"]) / "research_completion.json"
    if not path.is_file():
        return None
    value = read(path)
    if (value.get("complete") is not True or value.get("algorithm") != POLICY
            or value.get("full_pipeline_from_cached_masks") is not True
            or value.get("context_spec_sha256") != spec_record["sha256"]
            or value.get("runtime_sources") != seed["runtime_sources"]
            or value.get("GT_in_construction") is not False or value.get("new_API_calls") != 0
            or value.get("training") is not False or value.get("dataset") != spec["dataset"]
            or value.get("scene") != spec["scene"] or value.get("target") != spec["target"]
            or value.get("source") != spec["source"]
            or value.get("manifest_sha256") != spec["inputs"]["manifest"]["sha256"]
            or value.get("frozen_core_fingerprint") != FROZEN_CORE_FINGERPRINT
            or value.get("launcher_sha256") != seed["runtime_sources"]["cached_bundle_launcher"]["sha256"]):
        raise ValueError("Completed full replay differs from its frozen unified context")
    for binding in value["files"].values():
        verified(binding)
    # This signed audit decodes/compares both real clouds, labels, entities,
    # graph, tracks and parts. The evaluator repeats the callable final audit.
    audit = value.get("final_publication_audit", {})
    if (audit.get("complete") is not True or audit.get("context_spec_sha256") != spec_record["sha256"]
            or audit.get("final_mask_mutation_after_proof") is not False):
        raise ValueError("Complete real-cloud final entity proof is absent")
    return record(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--seed-sha256", required=True)
    parser.add_argument("--phase", choices=("status", "prepare", "replay"), default="status")
    args = parser.parse_args(argv)
    path = args.seed.resolve(strict=True)
    seed, jobs = inspect_seed(path, args.seed_sha256)
    root = Path(seed["execution_root"])
    if args.phase == "status":
        states = []
        for job in jobs:
            dataset, scene = job["identity"]
            context = root / "contexts" / (safe_identity(dataset, scene) + ".json")
            states.append(dict(dataset=dataset, scene=scene, actual_core_snapshot_ready=validate_snapshot(job) is not None,
                               context_prepared=context.is_file(), full_geometry_replay=False, AP_computed=False))
        print(json.dumps(dict(seed_sha256=args.seed_sha256, statuses=states, no_work_dispatched=True), indent=2))
        return 0
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / "continuation.lock").open("a+") as local_lock, (HERE / "coherent_suite.lock").open("a+") as suite_lock:
        fcntl.flock(local_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(suite_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_new(root / "continuation_declaration.json", dict(seed=record(path), supervisor=record(__file__)))
        states = []
        for job in jobs:
            dataset, scene = job["identity"]
            stem = safe_identity(dataset, scene)
            try:
                inspect_seed(path, args.seed_sha256)
                state = prepare_context(seed, job, root)
                if state["state"] == "context_prepared" and args.phase == "replay":
                    complete = completed_context(state["spec"], seed)
                    if complete is None:
                        target = Path(read(verified(state["spec"]))["target"])
                        if target.exists():
                            raise FileExistsError("Incomplete existing target requires audit; automatic failed replay refused")
                        code = run_stage(root / "stage_logs", stem + "_full_replay",
                            [seed["python"], str(HERE / "cached_bundle_launcher.py"), "--spec", state["spec"]["path"],
                             "--spec-sha256", state["spec"]["sha256"]], seed)
                        if code:
                            state.update(state="full_replay_failed", exit_code=code)
                        else:
                            complete = completed_context(state["spec"], seed)
                            if complete is None:
                                raise ValueError("Launcher exited zero without verified full-cloud/graph completion")
                    if complete is not None:
                        state.update(state="full_replay_complete", completion=complete, full_geometry_replay=True)
            except PendingIndependentInterface as error:
                state = dict(dataset=dataset, scene=scene, state="pending_partial_independent_consumer",
                             independent_completed_source_frames=error.available,
                             independent_missing_original_frames=error.unknown,
                             independent_partial_frames_consumed=False, full_geometry_replay=False,
                             reason=str(error))
            except Exception as error:
                # Source/guard failure is terminal for this context. Other
                # available contexts keep the same policy and may proceed.
                state = dict(dataset=dataset, scene=scene, state="context_guard_failure",
                             error_type=type(error).__name__, reason=str(error), full_geometry_replay=False)
            state["AP_computed"] = False
            states.append(state)
            status_write(root / "continuation_status.json", dict(updated_at_utc=now(), supervisor_pid=os.getpid(),
                         seed=record(path), phase=args.phase, statuses=states, unavailable=seed["unavailable"],
                         formal_default="v19", candidate_promoted=False, AP_computed=False))
        all_complete = all(row["state"] == "full_replay_complete" for row in states)
        if all_complete and args.phase == "replay":
            save_new(root / "full_replay_suite_receipt.json", dict(complete=True, policy=POLICY,
                       seed=record(path), runtime_sources=seed["runtime_sources"], results=states,
                       unavailable=seed["unavailable"], all_required_contexts_complete=not seed["unavailable"],
                       full_cloud_and_graph=True, AP_computed=False, construction_contract=CONTRACT,
                       candidate_promoted=False, formal_default="v19"))
        print(json.dumps(dict(all_available_full_replays_complete=all_complete, phase=args.phase,
                              states=states, AP_computed=False), indent=2))
        return 0 if all(row["state"] not in {"context_guard_failure", "anchor_preparation_failed", "full_replay_failed"}
                        for row in states) else 1


if __name__ == "__main__":
    raise SystemExit(main())
