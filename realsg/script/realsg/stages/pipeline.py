#!/usr/bin/env python3
"""Build AMG-only MV3DIS with shared keyframe naming and derived fine level."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import signal
import shutil
import threading

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "realsg/script"
sys.path.insert(0, str(SCRIPT))
from realsg.deployment import installed_path
from realsg import mask_source


def asset(path):
    p = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return {"path": str(p), "sha256": h.hexdigest(), "size": p.stat().st_size}


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def record_stage_failure(records, name, returncode, elapsed):
    """Keep the worker exit code even when storage cannot record its failure."""
    logs=[]
    for suffix in ('.stdout.log','.stderr.log'):
        path=Path(records)/(name+suffix)
        try:logs.append(asset(path))
        except OSError as error:
            logs.append({'path':str(path),'unavailable':True,'errno':error.errno,'error':str(error)})
    try:
        save(Path(records)/(name+'_failure.json'),{'exit_code':returncode,
            'finished_utc':utc(),'elapsed_s':elapsed,'logs':logs})
    except OSError as error:
        TERMINAL.event({'stage':name,'status':'failure_record_unavailable',
            'worker_exit_code':returncode,'errno':error.errno,'error':str(error)})


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def validate_stage_contract(name, *, capture, policy, source, out, refinement):
    np = __import__("numpy")
    if name == 'amg':
        mask_source.verify_manifest(policy['mask_source'], json.loads((out/'amg/mask_manifest.json').read_text()))
    if name == 'scene_relations':
        from realsg.stage_evidence import nested_assets
        from realsg.scene_relations import validate_relations,read
        root=out/'relations'
        nested_assets(read(root/'completion.json')['outputs'])
        validate_relations(read(root/'scene_relations.json'),
            {level:read(root/('topology_map_'+level+'.json')) for level in ('coarse','fine')})
    if name == "source" and policy.get("spatial_boundary",{}):
        from realsg.spatial_boundary import boundary_keep
        m=json.loads((out/"source/source_manifest.json").read_text())
        crop=m.get("spatial_boundary",{})
        if crop.get("policy")!=policy["spatial_boundary"]:
            raise ValueError("Spatial boundary receipt differs from frozen policy")
        with np.load(out/"source/source_geometry.npz",allow_pickle=False) as z:
            points=z["points"]
            if crop.get('applied') is True:
                if crop.get('status')!='boundary_validated' or not crop.get('boundary'):
                    raise ValueError("Applied SpatialLM crop lacks validated boundary evidence")
                if len(points)!=crop["retained_points"] or not boundary_keep(points,crop["boundary"]).all():
                    raise ValueError("Final source escapes its applied spatial boundary")
            elif crop.get('applied') is False:
                if crop.get('status')!='fallback_uncropped' or crop.get('reason')!='spatial_boundary_not_validated':
                    raise ValueError("Uncropped SpatialLM fallback lacks bounded-recovery evidence")
                if (len(points)!=crop.get('retained_points') or crop.get('removed_points')!=0
                        or crop.get('validation_error') is None):
                    raise ValueError("SpatialLM fallback did not preserve the filtered source unchanged")
            else:
                raise ValueError("Spatial boundary result has no explicit applied/fallback state")
    if name == "source" and policy.get("mirror_detection",{}).get("enabled"):
        m=json.loads((out/"source/source_manifest.json").read_text())
        mirror=m.get("mirror_detection")
        if (not mirror or mirror.get("policy")!=policy["mirror_detection"]
                or len(mirror.get("frames",[]))!=len(capture["frames"])
                or mirror.get("removed_depth_observations",-1)<0
                or (mirror.get("changed_frames",0)>0 and mirror.get("verified_planes",0)<2)):
            raise ValueError("Source mirror geometry receipt differs from frozen verified policy")
    elif name == "targets":
        plan = json.loads((out / "prepared/query_plan.json").read_text(encoding="utf-8"))
        responses = json.loads((out / "targets/responses.json").read_text(encoding="utf-8"))
        rows, requests = responses.get("region_responses", responses.get("observations", [])), plan.get("requests", [])
        if (len(rows) != len(requests)
                or {row.get("target_uid") for row in rows} != {row.get("target_uid") for row in requests}
                or any(row.get("query_state") != "completed" for row in rows)):
            raise ValueError("A required GPT object-region request failed; graph cannot continue")
    elif name == "joint":
        plan = json.loads((refinement / "joint/plan.json").read_text(encoding="utf-8"))
        responses = json.loads((refinement / "joint/responses.json").read_text(encoding="utf-8"))
        rows = responses.get("regions", [])
        if len(rows) != len(plan.get("requests", [])) or any(row.get("state") != "completed" for row in rows):
            raise ValueError("A scheduled GPT joint-recognition request failed; graph cannot complete")
    elif name in {"attributes", "export", "semantic_growth", "coarse_review"}:
        if name == "coarse_review":name = "semantic_growth"
        from realsg.graph_state import load_state
        root = out / {"attributes": "finished", "export": "semantic_refinement",
                      "semantic_growth": "semantic_growth"}[name]
        state = load_state(root)
        if name == "semantic_growth":
            summary = json.loads((root / "completion.json").read_text())
            if summary.get("status") != "complete" or summary.get("output_regions") != len(state["semantics"]):
                raise ValueError("Semantic growth state is incomplete")
    elif name == 'coarse_objects':
        from realsg.stages.coarse_objects import validate_objects
        validate_objects(out / 'final_object_refinement/native', out / 'coarse_objects')
    elif name in {'fine_seeds','fine_match','fine_review','fine_point_grow','fine_point_review'}:
        root=out/'hierarchy';phase=name.removeprefix('fine_')
        receipt=json.loads((root/(phase+'_completion.json')).read_text())
        if receipt.get('status')!='complete':raise ValueError('Incomplete fixed identity phase')
        from realsg.stage_evidence import nested_assets
        nested_assets(receipt['outputs'])
    elif name in {'fine_partition','fine_consensus','fine_joint','fine_assembly'}:
        root=out/'hierarchy';phase=name.removeprefix('fine_')
        if json.loads((root/(phase+'_completion.json')).read_text()).get('status')!='complete':
            raise ValueError('Incomplete fine phase: '+phase)
        filename='assembled_owner.npy' if phase=='assembly' else ('initial_owner.npy' if phase=='partition' else 'owner.npy')
        fine=np.load(root/filename);original=np.load(out/'segmentation/min200/instance_labels.npy')
        if not np.array_equal(fine>0,original>0):raise ValueError('Fine derivation lost geometric source domain')
    elif name == "fine_export":
        root = out / "hierarchy"
        summary = json.loads((root / "completion.json").read_text())
        graph = json.loads((root / "topology_map_fine.json").read_text())
        hierarchy = json.loads((root / "hierarchy.json").read_text())
        if (summary.get("status") != "complete" or summary.get("fine_nodes") != len(graph["object_nodes"]["nodes"])
                or set(hierarchy["child_to_parent"]) != set(graph["object_nodes"]["nodes"])):
            raise ValueError("Fine hierarchy completion/graph contract failed")
        with np.load(root / "hierarchy.npz", allow_pickle=False) as z:
            fine, coarse, structure = (z[k] for k in ("fine_owner", "coarse_owner", "structure"))
            unresolved = z["unresolved"] if "unresolved" in z.files else np.zeros(len(fine),dtype=bool)
            if (np.any(structure & unresolved) or np.any((structure | unresolved) & (fine > 0))
                    or hierarchy.get('unresolved_points',0)!=int(unresolved.sum())
                    or not np.array_equal((fine > 0) | structure | unresolved, coarse > 0)):
                raise ValueError("Fine hierarchy partition failed")
        from realsg.structure_reconciliation import final_coarse_roots
        coarse_root, objects_root = final_coarse_roots(out)
        if not np.array_equal(coarse, np.load(coarse_root/'final_owner.npy', allow_pickle=False)):
            raise ValueError('Fine hierarchy differs from final coarse ownership')
        if hierarchy.get('schema')=='realsg_hierarchy_v2':
            with np.load(objects_root/'coarse_objects.npz',allow_pickle=False) as objects:
                if not np.array_equal(np.flatnonzero(fine>0),objects['export_to_source_row']):raise ValueError('Incomplete fine object domain')
            if np.any(unresolved) or 'unresolved_points' in hierarchy:raise ValueError('Residual category in fixed identity product')
        for modality in ("features", "semantics", "observations"):
            if set(json.loads((root / (modality + ".json")).read_text())) != set(hierarchy["child_to_parent"]):
                raise ValueError("Fine hierarchy sidecar IDs disagree")
    elif name == "final_object_refinement":
        root = out / "final_object_refinement"
        summary = json.loads((root / "completion.json").read_text(encoding="utf-8"))
        owner = np.load(root / "final_owner.npy", allow_pickle=False)
        id_map = json.loads((root / "native/id_map.json").read_text(encoding="utf-8"))
        proposal_to_native = {str(pid): int(nid) for pid, nid in id_map["proposal_to_native_id"].items()}
        mapped_owner = np.zeros(len(owner), dtype=np.int64)
        for pid, nid in proposal_to_native.items():
            mapped_owner[owner == int(pid)] = nid
        with np.load(root / "native/ownership.npz", allow_pickle=False) as exported:
            native_owner = exported["owner"].astype(np.int64, copy=False)
            row_map = exported["export_to_source_row"]
        semantics = json.loads((root / "native/semantics.json").read_text(encoding="utf-8"))
        features = json.loads((root / "native/features.json").read_text(encoding="utf-8"))
        observations = json.loads((root / "native/observations.json").read_text(encoding="utf-8"))
        expected_native_keys = {str(nid) for nid in proposal_to_native.values()}
        if (summary.get("node_isolation_applied_after_small_node_composition")
                or not summary.get("isolation", {}).get("converged")
                or not summary.get("final_masks_are_from_final_owner")
                or summary.get("final_node_count") != len(semantics)
                or set(semantics) != expected_native_keys
                or set(semantics) != set(features) or set(features) != set(observations)
                or set(proposal_to_native) != {f"{rid:08d}" for rid in range(1, len(semantics) + 1)}
                or not np.array_equal(mapped_owner, native_owner)
                or not np.array_equal(row_map, np.arange(len(owner)))):
            raise ValueError("Composed masks, native IDs, sidecars and source rows disagree")
        for pid, rows in observations.items():
            refs = {row.get("observation_id") for row in rows}
            if not set(semantics[pid].get("evidence_refs", [])) <= refs:
                raise ValueError("Final semantic evidence points outside its node observations")
            for modality in ("visual", "text"):
                feature = features[pid].get(modality, {})
                if (not feature.get("valid")
                        or not set(feature.get("source_observations", [])) <= refs):
                    raise ValueError("Final feature has missing or foreign observation references")


def remove_interrupted_tree(target):
    """Remove validated scratch; retry transient enumeration failures on DrvFS."""
    import errno
    def onerror(function, path, exc_info):
        error = exc_info[1]
        if not isinstance(error, OSError) or error.errno not in {errno.ENOTEMPTY, errno.EBUSY}:
            raise error
        if function is not os.rmdir:
            raise error
        # Never recursively remove new/unknown contents from an error handler.
        # A Windows empty-directory delete is safe even when Linux reports a
        # phantom entry: it refuses if any real entry still exists.
        from realsg.frontend_export import _drvfs_windows_path, _native_windows_directory_operation
        if _drvfs_windows_path(path):
            _native_windows_directory_operation("rmdir", path)
            return
        raise error
    for attempt in range(3):
        try:
            shutil.rmtree(target, onerror=onerror)
            return
        except OSError as error:
            if error.errno not in {errno.ENOTEMPTY, errno.EBUSY} or attempt == 2:
                raise
            time.sleep(.2 * (attempt + 1))


def ensure_segmentation_file_limit(frame_count):
    """MV3DIS keeps a mask mmap per frame plus scratch arrays and worker I/O."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    needed = frame_count + 256
    if soft == resource.RLIM_INFINITY or soft >= needed:
        return
    if hard != resource.RLIM_INFINITY and hard < needed:
        raise RuntimeError(f"MV3DIS needs an open-file limit of at least {needed} for "
                           f"{frame_count} frames. Raise the launcher's hard limit ({hard}) and resume.")
    resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
    print(json.dumps({"stage": "segmentation", "open_files_before": soft,
                      "open_files_after": needed, "frames": frame_count}), flush=True)


def recover_interrupted_segmentation(name, out, records, outputs, expected):
    """Discard only a bound, unfinished segmentation workspace under build lock.

    Other stages share output trees or paid caches; they must never be deleted
    by generic retry logic. Completed or unrecognized artifacts fail closed.
    """
    if name != "segmentation":
        return False
    out, records = Path(out).resolve(), Path(records)
    target = out / "segmentation"
    if not target.exists():
        return False
    if target.is_symlink() or not target.is_dir() or target.resolve().parent != out:
        raise ValueError("Unsafe segmentation recovery path")
    if not any(target.iterdir()):
        return False
    if (records / "segmentation.json").exists():
        raise ValueError("Cannot discard verified segmentation")
    preflight = records / "segmentation_preflight.json"
    if not preflight.is_file():
        raise ValueError("Nonempty segmentation has no bound preflight; preserving files")
    previous = json.loads(preflight.read_text(encoding="utf-8"))
    if previous.get("binding") != expected:
        # Segmentation is fully recomputable from frozen upstream data. Allow a
        # clean retry after a code-only update instead of stranding scratch
        # arrays and forcing manual restart preparation.
        print(json.dumps({"stage": name, "status": "rebuilding_after_code_change"}), flush=True)
    if any(Path(path).exists() for path in outputs) or (target / "run_receipt.json").exists():
        raise ValueError("Unreceipted segmentation has final artifacts; preserving files")
    allowed_files = {"geometry_input_manifest.json", "frozen_run_policy.json",
                     "color_superpoints.json", "refined_superpoints.npy"}
    entries = list(target.iterdir())
    for entry in entries:
        if entry.is_symlink():
            raise ValueError("Symlink in interrupted segmentation; preserving files")
        if entry.is_file() and entry.name in allowed_files:
            continue
        if entry.is_dir() and (entry.name == "trace" or entry.name.startswith(".mv3dis-working-")):
            continue
        raise ValueError("Unrecognized segmentation artifact; preserving files: " + str(entry))
    # Validate all entries BEFORE removing anything. Inputs and all verified
    # preceding stages stay byte-for-byte intact; only this scratch tree goes.
    remove_interrupted_tree(target)
    print(json.dumps({"stage": name, "status": "recovered_interrupted_workspace",
                      "removed_path": str(target)}), flush=True)
    return True

def recover_interrupted_plan(name, out, records, outputs, expected):
    """Remove only unpublished support scratch from the exact bound plan.

    Build flock is held by the caller. Published support, targets, query plans,
    unknown files, symlinks and any completed receipt must remain untouched.
    """
    if name != "plan":
        return False
    out, records = Path(out).resolve(), Path(records)
    target = out / "prepared"
    if not target.exists():
        return False
    if target.is_symlink() or not target.is_dir() or target.resolve().parent != out:
        raise ValueError("Unsafe plan recovery path")
    entries = list(target.iterdir())
    scratch = [p for p in entries if p.name.startswith(".support.")]
    if not scratch:
        return False
    preflight = records / "plan_preflight.json"
    binding_path = target / "input_binding.json"
    if ((records / "plan.json").exists() or any(Path(p).exists() for p in outputs)
            or (target / "completion.json").exists()):
        raise ValueError("Unfinished plan has final artifacts; preserving files")
    if (not preflight.is_file() or preflight.is_symlink()
            or json.loads(preflight.read_text(encoding="utf-8")).get("binding") != expected):
        raise ValueError("Interrupted plan inputs/code changed; preserving files")
    if not binding_path.is_file() or binding_path.is_symlink():
        raise ValueError("Interrupted plan has no input binding; preserving files")
    # The worker still verifies its internal binding in begin(); do not rewrite it.
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    from realsg.frontend_contract import json_sha
    if (not isinstance(binding.get("inputs"), dict)
            or binding.get("key") != json_sha(binding["inputs"])):
        raise ValueError("Invalid plan input binding; preserving files")
    for entry in entries:
        if entry == binding_path:
            continue
        if entry.is_symlink() or not entry.is_dir() or not entry.name.startswith(".support."):
            raise ValueError("Unrecognized plan artifact; preserving files: " + str(entry))
        for child in entry.iterdir():
            if (child.is_symlink() or not child.is_file()
                    or not (child.name == "regions.npz"
                            or (child.name.startswith("frame_") and child.suffix == ".npz"
                                and len(child.stem) == 12 and child.stem[6:].isdigit()))):
                raise ValueError("Unrecognized plan support scratch; preserving files: " + str(child))
    removed = [str(p) for p in scratch]
    for entry in scratch:
        shutil.rmtree(entry)
    print(json.dumps({"stage": name, "status": "recovered_interrupted_workspace",
                      "removed_paths": removed}), flush=True)
    return True


def recover_interrupted_dino(name, out, records, outputs, expected):
    """Rebuild only uncommitted DINO derivatives, preserving RGB patch cache.

    Caller holds the build lock. Worker, dependencies and internal binding must
    still match. This never touches source/AMG/GPT data or completed features.
    """
    if name != "dino_visual":
        return False
    out, records = Path(out).resolve(), Path(records)
    target = out / "visual_features"
    if not target.exists():
        return False
    if target.is_symlink() or not target.is_dir() or target.resolve().parent != out:
        raise ValueError("Unsafe DINO recovery path")
    if (records / "dino_visual.json").exists() or (target / "completion.json").exists():
        return False
    entries = list(target.iterdir())
    if not any(p.name != "input_binding.json" for p in entries):
        return False
    preflight = records / "dino_visual_preflight.json"
    binding_path = target / "input_binding.json"
    if (preflight.is_symlink() or not preflight.is_file()
            or json.loads(preflight.read_text()).get("binding") != expected):
        raise ValueError("Interrupted DINO inputs/code changed; preserving files")
    if binding_path.is_symlink() or not binding_path.is_file():
        raise ValueError("Interrupted DINO has no input binding; preserving files")
    binding = json.loads(binding_path.read_text())
    from realsg.frontend_contract import json_sha
    from realsg.stage_evidence import nested_assets
    inputs = binding.get("inputs")
    if not isinstance(inputs, dict) or binding.get("key") != json_sha(inputs):
        raise ValueError("Invalid DINO input binding; preserving files")
    nested_assets(inputs)
    # Compare the internal worker/source/owner/support with the outer preflight;
    # model files are also hash-checked by nested_assets and the worker's begin().
    candidates = [expected["worker"], *expected["inputs"]]
    for field in ("worker", "source_manifest", "owner", "support_manifest"):
        row = inputs.get(field, {})
        if not any(row.get("path") == item.get("path")
                   and row.get("sha256") == item.get("sha256") for item in candidates):
            raise ValueError("DINO internal/outer dependency mismatch; preserving files")
    source = json.loads(Path(inputs["source_manifest"]["path"]).read_text())
    frame_names = {str(row["frame_id"]) + ".npz" for row in source["frames"]}
    if any(Path(n).name != n for n in frame_names):
        raise ValueError("Unsafe DINO frame ID; preserving files")
    allowed = {"features.json", "observations.json", "visual_manifest.json"}
    removable = []
    for entry in entries:
        if entry == binding_path:
            continue
        if entry.is_symlink():
            raise ValueError("Symlink in interrupted DINO; preserving files")
        if entry.is_file() and entry.name in allowed:
            removable.append(entry)
        elif entry.is_dir() and entry.name == "projected_masks":
            for child in entry.iterdir():
                if child.is_symlink() or not child.is_file() or child.name not in frame_names:
                    raise ValueError("Unrecognized DINO mask scratch; preserving files: " + str(child))
            removable.append(entry)
        else:
            raise ValueError("Unrecognized DINO artifact; preserving files: " + str(entry))
    # Validate the WHOLE tree before changing anything. The internal binding and
    # lossless RGB patch cache remain in place and retain their worker hashes.
    for entry in removable:
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    print(json.dumps({"stage": name, "status": "recovered_interrupted_workspace",
                      "removed_paths": [str(p) for p in removable],
                      "patch_cache_preserved": True}), flush=True)
    return True


def recover_interrupted_normals(name, out, records, outputs, expected):
    """Remove only a bound normals directory containing its initial policy."""
    if name != 'normals':
        return False
    out, records = Path(out).resolve(), Path(records)
    target = out / 'source_oriented'
    if not target.exists():
        return False
    if target.is_symlink() or not target.is_dir() or target.resolve().parent != out:
        raise ValueError('Unsafe normals recovery path')
    if (records / 'normals.json').exists() or any(Path(p).exists() for p in outputs):
        raise ValueError('Normals has published artifacts; preserving files')
    preflight = records / 'normals_preflight.json'
    if (not preflight.is_file() or preflight.is_symlink()
            or json.loads(preflight.read_text()).get('binding') != expected):
        raise ValueError('Interrupted normals inputs/code changed; preserving files')
    for row in [expected['worker'], *expected['inputs']]:
        if asset(row['path']) != row:
            raise ValueError('Normals dependency changed; preserving files')
    entries = list(target.iterdir())
    if any(p.is_symlink() or not p.is_file() or p.name != 'frozen_normal_policy.json' for p in entries):
        raise ValueError('Unrecognized normals artifact; preserving files')
    from realsg.frontend_contract import json_sha
    evidence = {'binding': expected, 'removed_assets': [asset(p) for p in entries]}
    receipt = records / ('normals_recovery_' + json_sha(evidence)[:16] + '.json')
    save(receipt, evidence)
    shutil.rmtree(target)
    print(json.dumps({'stage': name, 'status': 'recovered_interrupted_workspace',
                      'receipt': str(receipt)}), flush=True)
    return True


def recover_interrupted_fine_export(name, out, records, outputs, expected):
    """Reset only uncommitted local export derivatives under the build lock."""
    if name != 'fine_export':
        return False
    if (Path(out)/'hierarchy/seeds_binding.json').exists():return False
    out, records = Path(out).resolve(), Path(records)
    target = out / 'hierarchy'
    candidates = [target / 'final_support', target / 'visual_features']
    if not any(p.exists() for p in candidates):
        return False
    if target.is_symlink() or target.resolve().parent != out:
        raise ValueError('Unsafe fine export recovery path')
    preflight = records / 'fine_export_preflight.json'
    if (not preflight.is_file() or preflight.is_symlink()
            or json.loads(preflight.read_text()).get('binding') != expected):
        raise ValueError('Interrupted fine export inputs/code changed; preserving files')
    if ((records / 'fine_export.json').exists()
            or any(Path(p).exists() for p in outputs if Path(p).name != 'fine_owner.npy')):
        raise ValueError('Fine export has published artifacts; preserving files')
    # Check frozen dependencies before resetting deterministic, unpaid derivatives.
    for row in [expected['worker'], *expected['inputs']]:
        if asset(row['path']) != row:
            raise ValueError('Fine export dependency changed; preserving files')
    import re
    from realsg.frontend_contract import json_sha
    files = []
    for directory in candidates:
        if not directory.exists():
            continue
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError('Unsafe fine export derivative path')
        for entry in directory.iterdir():
            if entry.is_symlink():
                raise ValueError('Symlink in fine export derivatives; preserving files')
            allowed = ({'support_manifest.json', 'regions.npz'} if directory.name == 'final_support'
                       else {'input_binding.json', 'features.json', 'observations.json', 'visual_manifest.json'})
            if entry.is_file() and (entry.name in allowed or
                    (directory.name == 'final_support' and re.fullmatch(r'frame_[0-9]{6}\.npz', entry.name))):
                files.append(entry)
            elif directory.name == 'visual_features' and entry.is_dir() and entry.name == 'projected_masks':
                for child in entry.iterdir():
                    if child.is_symlink() or not child.is_file() or child.suffix != '.npz':
                        raise ValueError('Unknown fine export mask artifact; preserving files')
                    files.append(child)
            else:
                raise ValueError('Unknown fine export derivative; preserving files: ' + str(entry))
    evidence = {'binding': expected, 'removed_assets': [asset(p) for p in files],
                'reason': 'uncommitted fine export restart; paid evidence preserved'}
    receipt = records / ('fine_export_recovery_' + json_sha(evidence)[:16] + '.json')
    save(receipt, evidence)
    for directory in candidates:
        if directory.exists():
            shutil.rmtree(directory)
    print(json.dumps({'stage': name, 'status': 'recovered_interrupted_workspace',
                      'receipt': str(receipt), 'paid_evidence_preserved': True}), flush=True)
    return True


def verify_run_binding(previous, current):
    """Accept code edits only within the same declared orchestration contract."""
    if previous == current:
        return None
    prior = previous.get('runner', {})
    if (prior.get('path') != current['runner']['path']
            or previous.get('runner_contract', 'realsg_stage_orchestration_v1') != current.get('runner_contract','realsg_stage_orchestration_v1')
            or {k: v for k, v in previous.items() if k != 'runner'}
               != {k: v for k, v in current.items() if k != 'runner'}):
        raise ValueError("Run inputs/code changed; use a new output directory")
    return {'reason': 'declared orchestration contract is unchanged; every completed stage binding remains mandatory',
            'previous_runner': prior, 'current_runner': current['runner']}


def reuse_completed_artifact(records,name,expected,outputs):
    """Keep completed results when only project source provenance changed."""
    from realsg.cache_contract import completed_reuse,verify_completed_outputs,verify_data_assets,source_changes
    path=Path(records)/(name+'.json')
    if not path.is_file():return False
    previous=json.loads(path.read_text())
    if not completed_reuse(previous.get('binding',{}),expected):return False
    if previous.get('exit_code')!=0:raise ValueError('Unsuccessful completed stage: '+name)
    verify_data_assets(expected);verify_completed_outputs(previous,outputs)
    changes=source_changes(previous['binding'],expected)
    if changes:
        from realsg.frontend_contract import json_sha
        target=Path(records)/('cache_reuse_'+name+'_'+json_sha(expected)[:16]+'.json')
        if not target.exists():save(target,{'stage':name,'source_changes':changes,
            'completed_receipt':asset(path),'requested_binding':expected,
            'policy':'reuse_frozen_completed_artifact; explicit restart applies new algorithm'})
    return True


from realsg.terminal_progress import TERMINAL


def run_logged_stage(command, *, name, cwd, env, stdout, stderr, display=None):
    # Detailed per-parent/per-job output stays in files; outer stages own terminal timing.
    display=TERMINAL if display is None else display
    progress_path=Path(stdout.name).with_suffix('.progress.jsonl')
    progress_path.write_text('');child_env={**env,'REALSG_PROGRESS_FILE':str(progress_path)}
    profile = env.get('REALSG_EXECUTION') == 'auto'
    worker = []
    def run_worker(**kwargs):
        actual_command = command
        if profile:
            kwargs['started'] = lambda pid: worker.append((pid,time.monotonic()))
        if name == 'final_object_refinement':
            actual_command = [sys.executable, '-m', 'realsg.export_recovery',
                '--record-directory', str(Path(stdout.name).parent),
                '--command-json', json.dumps(command)]
        return ACTIVE_PROCESSES.run(actual_command, cwd=cwd, env=child_env, stdout=stdout, stderr=stderr, **kwargs)
    stop=threading.Event()
    def monitor():
        offset=0;last=None;buffer=''
        sampled_at = 0.
        previous = None
        current = None
        sample_path = Path(stdout.name).with_suffix('.resources.jsonl')
        while True:
            finished=stop.wait(.5)
            with progress_path.open() as stream:
                stream.seek(offset);data=stream.read();offset=stream.tell()
            buffer+=data;lines=buffer.split('\n');buffer=lines.pop()
            for line in lines:
                try:value=json.loads(line)
                except ValueError:continue
                current = value
                key=(value['phase'],value['percent'],value['total'])
                if key==last:continue
                last=key
                display.update(name,value)
            if finished:break
            now = time.monotonic()
            if not worker or now < sampled_at:
                continue
            pid,started = worker[0]
            sampled_at = now+2.
            try:
                from realsg.execution_tuning import resource_sample
                row = resource_sample(pid, gpu=name in {'amg','segmentation','fine_match','fine_review',
                                      'fine_export','source','superpoints','dino_visual','attributes'})
                if 'rss_bytes' not in row:
                    continue
                row.update(stage=name,elapsed_s=round(now-started,3),utc=utc())
                if current:
                    row.update({k:current[k] for k in ('phase','completed','unit','total') if k in current})
                if previous:
                    delta = row['elapsed_s']-previous['elapsed_s']
                    if delta>0:
                        for key,metric in [('cpu_seconds','cpu_cores'),('read_bytes','read_Bps'),
                                           ('write_bytes','write_Bps'),('completed','units_per_s')]:
                            if key == 'completed' and any(row.get(k)!=previous.get(k) for k in ('phase','unit','total')):
                                continue
                            if key in row and key in previous and row[key]>=previous[key]:
                                row[metric]=round((row[key]-previous[key])/delta,3)
                with sample_path.open('a') as stream:
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
                previous = row
            except (OSError,ValueError,TypeError):
                # A diagnostic must not interrupt progress or worker execution.
                continue
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        if env.get('REALSG_RESOURCE_BROKER'):
            from realsg.resource_budget import REVIEW_STAGES, ResourceLease
            with ResourceLease(name,env['REALSG_RESOURCE_BROKER'],
                    int(env.get('REALSG_RESOURCE_FRAMES','300')),lambda:ACTIVE_PROCESSES.cancelled,
                    scene_order=int(env.get('REALSG_SCENE_ORDER','0'))) as lease:
                if name in REVIEW_STAGES:
                    fd = lease.conn.fileno()
                    child_env['REALSG_REVIEW_LEASE_FD'] = str(fd)
                    return run_worker(pass_fds=(fd,))
                return run_worker()
        from realsg.stage_scheduler import SharedComputeGate
        with SharedComputeGate(name,env.get('REALSG_SHARED_COMPUTE_LOCK'),lambda:ACTIVE_PROCESSES.cancelled) as gate:
            if gate.inherited_fds() and env.get('REALSG_MIN_FREE_MEMORY_GB'):
                from realsg.stage_scheduler import available_memory
                minimum=float(env['REALSG_MIN_FREE_MEMORY_GB'])*1024**3
                warned=False
                while available_memory()<minimum:
                    if ACTIVE_PROCESSES.cancelled:
                        raise RuntimeError('Cancelled while waiting for memory')
                    if not warned:
                        print(json.dumps({'stage':name,'status':'waiting_memory'}),flush=True)
                        warned=True
                    time.sleep(.5)
            return run_worker(pass_fds=gate.inherited_fds())
    finally:
        stop.set();thread.join()
        # The completion receipt supplies the final 100%; failure never does.


from realsg.stage_scheduler import StageProcesses, schedule
ACTIVE_PROCESSES=StageProcesses()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "policy", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument('--seed-max-mib', type=int, default=48,
        help='Total request budget in MiB for new fine_seeds (default and maximum 48). Keep native size; JPEG quality floor 80, then drop redundant views.')
    parser.add_argument("--stop-after", help="Stop after this stage; resume with the same inputs")
    parser.add_argument("--reuse-preprocessing-from",
                        help="Read-only verified source/normal/superpoint/AMG/segmentation cache or parent run")
    parser.add_argument('--preprocessing-reuse-mode',choices=['all','inputs'],default='all',
                        help='inputs: reuse source/normals/base superpoints/AMG, recompute segmentation')
    parser.add_argument('--reuse-coarse-product')
    parser.add_argument('--coarse-history')
    args = parser.parse_args()
    if args.seed_max_mib < 1:
        parser.error('--seed-max-mib must be a positive integer')
    stored_import=Path(args.output)/'coarse_product_reuse.json'
    if stored_import.is_file() and not args.reuse_coarse_product and not args.coarse_history:
        donors=json.loads(stored_import.read_text())['donors']
        args.reuse_coarse_product=donors['product'];args.coarse_history=donors['history']
        args.reuse_preprocessing_from=args.reuse_preprocessing_from or donors['measured_cache']
    if bool(args.reuse_coarse_product) != bool(args.coarse_history):
        parser.error('Coarse product and its history must be supplied together')
    if args.reuse_coarse_product and not args.reuse_preprocessing_from:
        parser.error('Coarse recovery requires a measured preprocessing cache')

    global BUILD_LOCK
    from realsg.run_lock import acquire_build_lock
    BUILD_LOCK=acquire_build_lock(Path(args.output).resolve())

    manifest, policy_path, out = (Path(x).resolve() for x in
                                  (args.manifest, args.policy, args.output))
    capture = json.loads(manifest.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if capture.get("GT_used", False) or policy.get("GT_used") is not False:
        raise ValueError("Generation must not use GT")
    if capture.get("frame_role") != "build":
        raise ValueError("Only the frozen build manifest may construct a scan")
    if len(capture["frames"]) != policy["named_frames"] or policy.get("source_voxel_m") != .01:
        raise ValueError("Frozen build-frame count / source voxel mismatch")
    mask_source.require_current(policy.get('mask_source'))
    growth_threshold = policy.get("mv3dis_region_growth_threshold", 0.2)
    if not isinstance(growth_threshold, (int, float)) or not 0.0 <= growth_threshold <= 1.0:
        raise ValueError("Invalid frozen MV3DIS region-growth threshold")
    for key in ("gpt_config", "target_prompt", "name_policy", "name_calibration"):
        if not policy.get(key) or not Path(policy[key]).is_file():
            raise FileNotFoundError("Required region semantic asset is missing: " + key)

    out.mkdir(parents=True, exist_ok=True)
    records = out / "execution"
    records.mkdir(exist_ok=True)
    binding = {
        "manifest": asset(manifest), "policy": asset(policy_path), "runner": asset(__file__),
        "runner_contract": "realsg_stage_orchestration_v1",
        "dataset": capture["dataset"], "scan_id": capture["scene_id"],
        "GT_used": False, "holdout_opened": False,
    }
    run_binding = out / "run_binding.json"
    if run_binding.exists():
        previous_binding = json.loads(run_binding.read_text(encoding="utf-8"))
        transition = verify_run_binding(previous_binding, binding)
        if transition:
            # Keep the original frozen run binding intact as execution history.
            upgrade_path = records / ('runner_stage_split_upgrade_' + binding['runner']['sha256'][:16] + '.json')
            upgrade = {'original_binding': asset(run_binding), **transition,
                       'phase_worker': asset(SCRIPT / 'realsg/stages/amg_derived_hierarchy.py')}
            if upgrade_path.exists() and json.loads(upgrade_path.read_text()) != upgrade:
                raise ValueError('Stage split runner upgrade changed')
            if not upgrade_path.exists():
                save(upgrade_path, upgrade)
    else:
        save(run_binding, binding)

    scheduler_binding={'schema':'realsg_parallel_scheduler_v1',
        'scheduler':asset(SCRIPT/'realsg/stage_scheduler.py'),
        'maximum_workers':2,'minimum_available_for_second_worker_bytes':4*1024**3,
        'early_fine':[] if policy.get('hierarchy',{}).get('route')=='fixed_identity_segmast3r' else ['fine_partition'],
        'final_parent_barrier':'fine_seeds' if policy.get('hierarchy',{}).get('route')=='fixed_identity_segmast3r' else 'fine_consensus'}
    scheduler_path=records/'scheduler_binding.json'
    if scheduler_path.exists():
        from realsg.cache_contract import completed_reuse
        if not completed_reuse(json.loads(scheduler_path.read_text()),scheduler_binding):
            raise ValueError('Frozen parallel scheduling policy changed')
    if not scheduler_path.exists():save(scheduler_path,scheduler_binding)

    imported = {}
    coarse_import = None
    if args.reuse_coarse_product:
        if policy.get('hierarchy',{}).get('route') != 'fixed_identity_segmast3r':
            raise ValueError('Published coarse recovery requires the final-parent fine route')
        from realsg.coarse_product_reuse import restore_boundary
        coarse_import = restore_boundary(args.reuse_coarse_product, args.coarse_history,
            args.reuse_preprocessing_from, out, capture, policy)
    if not args.reuse_preprocessing_from and (out / "preprocessing_reuse.json").is_file():
        args.reuse_preprocessing_from = json.loads((out / "preprocessing_reuse.json").read_text())["parent"]
    if (out/'preprocessing_reuse.json').is_file():
        args.preprocessing_reuse_mode=json.loads((out/'preprocessing_reuse.json').read_text()).get('reuse_mode','all')
    if args.reuse_preprocessing_from and coarse_import is None:
        parent = Path(args.reuse_preprocessing_from).resolve(strict=True)
        product_path = parent.parent.parent / "product.json"
        if not (parent / "run_binding.json").is_file() and product_path.is_file():
            if args.preprocessing_reuse_mode!='all':
                raise ValueError('inputs reuse requires a retained working cache with original receipts')
            product = json.loads(product_path.read_text(encoding="utf-8"))
            if not product.get("scene_file_closure_complete") or parent == out:
                raise ValueError("Preprocessing requires a completed, separate parent product")
            product_root = product_path.parent
            old_capture = json.loads((product_root / "construction/input/capture_manifest.json").read_text())
            if old_capture != capture:
                raise ValueError("Parent product capture differs from frozen build input")
            old_policy = json.loads((product_root / "construction/input/execution_policy.json").read_text())
            for key in ("source_voxel_m", "named_frames", "mask_source", "source_sor_neighbors",
                        "source_sor_std_ratio", "mv3dis_region_growth_threshold", "depth_reliability", "spatial_boundary"):
                if old_policy.get(key) != policy.get(key):
                    raise ValueError("Parent product preprocessing policy differs: " + key)
            by_name = {row["name"]: row for row in product["stages"]}
            for name in ("source", "normals", "superpoints", "amg", "segmentation"):
                row = by_name[name]
                if row["run"].get("status") != "complete":
                    raise ValueError("Parent product stage incomplete: " + name)
                # The worker digest describes creation; imported measured
                # outputs and their frozen policy below are the reuse boundary.
                outputs = []
                for item in row["outputs"]:
                    original = Path(item["original_path"])
                    retained = item["product"].get("path")
                    copied = product_root / retained if retained else (parent / original.relative_to(out))
                    if not copied.is_file() or asset(copied)["sha256"] != item["sha256"]:
                        raise ValueError("Parent stage output is not retained/verified: " + str(original))
                    if not original.is_relative_to(out):
                        raise ValueError("In-place cache import requires original build paths: " + str(original))
                    if not original.exists() or asset(original)["sha256"] != item["sha256"]:
                        raise ValueError("Restored stage output differs: " + str(original))
                    outputs.append(asset(original))
                imported[name] = {"product_index": asset(product_path), "outputs": outputs,
                                  "worker_sha256": row["worker_sha256"]}
            save(out / "preprocessing_reuse.json", {"parent": str(parent),
                 "verified_product_import": True, "stages": imported})
        else:
            from realsg.preprocessing_cache import import_stages
            from realsg.cache_progress import CacheProgress
            with CacheProgress("preprocessing_import", directory=records) as progress:
                imported = import_stages(parent, out, capture=capture, policy=policy, progress=progress,
                                         mode=args.preprocessing_reuse_mode)
    py = sys.executable
    geometric_source = (Path(args.reuse_preprocessing_from) if coarse_import else out) / "source_oriented/source_manifest.json"
    if coarse_import:
        from realsg.preprocessing_cache import build_path
        geometric_source = build_path(args.reuse_preprocessing_from) / 'source_oriented/source_manifest.json'
        amg_manifest = build_path(args.reuse_preprocessing_from) / 'amg/mask_manifest.json'
    else:
        amg_manifest = out / 'amg/mask_manifest.json' 
    geometric_owner = out / "segmentation/min200/instance_labels.npy"
    source = geometric_source
    owner = geometric_owner
    proposal = out / "segmentation/min200/proposal_manifest.json"
    superpoints = out / "superpoints.npy"
    prepared = out / "prepared"
    visual_root = out / "visual_features"
    refinement = out / "semantic_refinement"
    stages = []

    def stage(name, worker, command_args, outputs, inputs=(), python=None):
        worker_path = SCRIPT / worker
        inputs = [*inputs, SCRIPT / "realsg/graph_state.py"]
        stages.append((name, worker_path, list(map(str, command_args)),
                       [out / item for item in outputs], [Path(item) for item in inputs], python or py))

    boundary_policy=policy.get("spatial_boundary")
    boundary_inputs=[]
    if boundary_policy and boundary_policy.get("enabled"):
        from realsg.spatial_boundary import load_policy, verify_model
        verify_model(load_policy(boundary_policy))
        boundary_inputs=[SCRIPT/"realsg/spatial_boundary.py",SCRIPT/"realsg/spatial_layout.py",
            SCRIPT/"realsg/stages/spatial_layout_prediction.py",
            Path(boundary_policy["config"]["path"]),Path(boundary_policy["model_identity"]["path"])]
    mirror_policy=policy.get("mirror_detection")
    mirror_inputs=[]
    if mirror_policy and mirror_policy.get("enabled"):
        from realsg.mirror_detection import verify_policy
        verify_policy(mirror_policy)
        mirror_inputs=[SCRIPT/"realsg/mirror_detection.py",Path(mirror_policy["checkpoint"]["path"]),
            *[Path(a["path"]) for a in mirror_policy["source_assets"]]]
    stage("source", "realsg/frontends/mv3dis_prepare_source.py",
          ["--manifest", manifest, "--output", out / "source",
           "--frame-count", "0", "--voxel-m", ".01",
           "--sor-neighbors", policy.get("source_sor_neighbors", 0),
           "--sor-std-ratio", policy.get("source_sor_std_ratio", 2.0),
            "--depth-visibility-mode", policy.get("depth_reliability", {}).get("visibility_mode","occlusion-aware"),
            "--depth-absolute-m", policy.get("depth_reliability", {}).get("absolute_depth_m", .12),
            "--depth-relative-m", policy.get("depth_reliability", {}).get("relative_depth_m", .05),
            "--depth-min-support", policy.get("depth_reliability", {}).get("min_support", 2),
            "--depth-min-consistent-fraction", policy.get("depth_reliability", {}).get("min_consistent_fraction", .5)] + (["--boundary-policy",policy_path] if (boundary_inputs or mirror_inputs) else []),
          ["source/source_manifest.json", "source/source_rgb.ply",
           "source/source_visualization_config.json", "source/source_geometry.npz",
           "source/raw_measurements.npz"] +
          (["source/unfiltered_geometry.npz", "source/sor_selection.npz", "source/sor_filter.json"]
           if policy.get("source_sor_neighbors", 0) else []) + (["source/spatial_boundary/crop_receipt.json"] if boundary_inputs else []) + (["source/mirror_detection/receipt.json"] if mirror_inputs else []), [manifest,*boundary_inputs,*mirror_inputs])
    stage("normals", "realsg/frontends/mv3dis_orient_normals.py",
          ["--source-manifest", out / "source/source_manifest.json",
           "--output", out / "source_oriented"],
          ["source_oriented/source_manifest.json"],
          [out / "source/source_manifest.json"])
    stage("superpoints", "realsg/frontends/aq3d_source_superpoints.py",
          ["--source", out / "source_oriented/source_geometry.npz", "--output", superpoints,
           "--k", "12", "--radius", ".10", "--threshold", ".01", "--min-size", "20"],
          ["superpoints.npy", "superpoints.json"], [geometric_source])
    stage("amg", "realsg/frontends/" + mask_source.WORKER,
          ["--source-manifest", geometric_source, "--output", out / "amg", "--crop-n-layers", "0"] + (["--reuse-mask-pool",policy["amg_reuse_pool"]] if policy.get("amg_reuse_pool") else []),
          ["amg/mask_manifest.json"], [geometric_source])
    stage("segmentation", "realsg/frontends/mv3dis_run.py",
          ["--source-manifest", geometric_source, "--mask-manifest", out / "amg/mask_manifest.json",
           "--superpoints", superpoints, "--output", out / "segmentation",
           "--contract-version", "v5", "--region-growth-threshold", growth_threshold],
          ["segmentation/min200/instance_labels.npy",
           "segmentation/min200/proposal_manifest.json"],
          [geometric_source, out / "amg/mask_manifest.json", superpoints,
           SCRIPT/'realsg/color_superpoints.py',SCRIPT/'realsg/color_superpoints.cpp',
           SCRIPT/'realsg/frontends/region_growth_native.py',
           SCRIPT/'realsg/frontends/region_growth.cpp'])
    batched = policy.get('target_response_schema') == 'coarse_names_v2'
    plan_outputs = ['prepared/eligible_owner.npy'] if batched else []
    target_code = [SCRIPT/'realsg/coarse_names.py'] if batched else []
    stage("plan", "realsg/stages/target_plan.py",
          ["--source-manifest", source, "--owner", owner, "--policy", policy_path,
           "--amg-manifest",out / "amg/mask_manifest.json", "--output", prepared],
          ["prepared/query_plan.json", "prepared/selection_before_queries.json",
           "prepared/support/support_manifest.json", "prepared/completion.json"] + plan_outputs,
          [source, owner, policy_path,out / "amg/mask_manifest.json",SCRIPT / "realsg/amg_backtracking.py", SCRIPT / "realsg/multiview_targets.py"] + target_code)
    if batched:
        owner = prepared / "eligible_owner.npy"
    visual_outputs = ["visual_features/features.json", "visual_features/observations.json",
                      "visual_features/visual_manifest.json", "visual_features/completion.json"]
    visual_outputs.extend("visual_features/projected_masks/" + str(row["frame_id"]) + ".npz"
                          for row in capture["frames"])
    stage("dino_visual", "realsg/stages/dinov3_visual_embeddings.py",
          ["--source-manifest", source, "--owner", owner,
           "--support-manifest", prepared / "support/support_manifest.json",
           "--output", visual_root],
          visual_outputs,
          [source, owner, prepared / "support/support_manifest.json"])
    stage("targets", "realsg/stages/target_recognition.py",
          ["--plan", prepared / "query_plan.json", "--policy", policy_path,
           "--output", out / "targets"],
          ["targets/responses.json"], [prepared / "query_plan.json", policy_path, SCRIPT / "realsg/multiview_targets.py"] + target_code)
    stage("attributes", "realsg/stages/region_attributes.py",
          ["--source-manifest", source, "--owner", owner,
           "--proposal-manifest", proposal, "--policy", policy_path,
           "--prepared", prepared, "--responses", out / "targets/responses.json",
           "--visual-features", visual_root, "--visual-observations",
           visual_root / "observations.json", "--visual-manifest",
           visual_root / "visual_manifest.json", "--output", out / "finished"],
          ["finished/attributes.json", "finished/semantics.json", "finished/features.json",
           "finished/observations.json", "finished/semantic_manifest.json",
           "finished/state.json"],
          [source, owner, proposal, policy_path, prepared / "completion.json",
           out / "targets/responses.json", visual_root / "visual_manifest.json"])
    stage("export", "realsg/stages/native_export.py",
          ["--run", refinement, "--source-manifest", source, "--owner", owner,
           "--proposal-manifest", proposal, "--base", out / "finished"],
          ["semantic_refinement/state.json", "semantic_refinement/semantics.json",
           "semantic_refinement/features.json", "semantic_refinement/observations.json",
           "semantic_refinement/semantic_manifest.json", "semantic_refinement/result_summary.json"],
          [source, owner, proposal, out / "finished/semantics.json",
           out / "finished/features.json", out / "finished/observations.json"])

    stage("coarse_review" if batched else "semantic_growth", "realsg/stages/semantic_growth_finalize.py",
          ["--source-manifest", source,
           "--first-state", refinement,
           "--output", out / "semantic_growth", "--gpt-config", policy["gpt_config"],
           "--minimum-points", policy["minimum_object_points"],
           "--minimum-unknown-points", policy["minimum_unknown_points"]],
          ["semantic_growth/state.json", "semantic_growth/completion.json",
           "semantic_growth/features.json", "semantic_growth/semantics.json",
           "semantic_growth/observations.json", "semantic_growth/semantic_manifest.json",
           "semantic_growth/owner.npy", "semantic_growth/merge_plan.json",
           "semantic_growth/coarse_contamination_audit.json",
           "semantic_growth/proposal_indices.npz", "semantic_growth/proposal_manifest.json"],
          [source, refinement / "state.json", refinement / "semantics.json",
           refinement / "features.json",
           *([visual_root / "visual_manifest.json", SCRIPT / "realsg/stages/dinov3_visual_embeddings.py"] if batched else []),
           SCRIPT / "realsg/stages/semantic_growth_finalize.py",
           SCRIPT / "realsg/semantic_growth.py", SCRIPT / "realsg/coarse_assemblies.py",
           SCRIPT / "realsg/coarse_host_contamination.py",
            SCRIPT / "realsg/review_index.py", SCRIPT / "realsg/runtime_profile.py", SCRIPT / "realsg/review_images.py", SCRIPT / "realsg/coarse_batch.py", SCRIPT / "realsg/review_queue.py", SCRIPT / "realsg/local_partition_review.py", SCRIPT / "realsg/coarse_completion.py",
            SCRIPT / "realsg/stages/final_object_refinement.py",
            SCRIPT / 'realsg/observation_index.py', SCRIPT / 'realsg/review_coverage.py', SCRIPT / 'realsg/review_evidence.py',
           SCRIPT / "realsg/graph_state.py",
           SCRIPT / "realsg/entity_incidence.py", SCRIPT / "realsg/early_entity_semantics.py",
           SCRIPT / "realsg/frontend_export.py", SCRIPT / "realsg/frontend_contract.py",
           SCRIPT / "realsg/graph_contract.py", SCRIPT / "realsg/gpt_vision.py",
           policy["gpt_config"]])

    stage("final_object_refinement", "realsg/stages/final_object_refinement.py",
          ["--source-manifest", source,
           "--semantic-state", out / "semantic_growth",
           "--gpt-config", policy["gpt_config"],
           "--output", out / "final_object_refinement",
           "--minimum-object-points", policy["minimum_object_points"],
           "--minimum-unknown-points", policy["minimum_unknown_points"]],
          ["final_object_refinement/native/completion_receipt.json",
           "final_object_refinement/native/instance_cloud.ply",
           "final_object_refinement/native/source_rgb.ply",
           "final_object_refinement/native/topology_map.json",
           "final_object_refinement/native/ownership.npz",
           "final_object_refinement/native/features.json",
           "final_object_refinement/native/semantics.json",
           "final_object_refinement/native/observations.json",
           "final_object_refinement/native/semantic_manifest.json",
           "final_object_refinement/native/id_map.json",
           "final_object_refinement/native/visualization_config.json",
           "final_object_refinement/native/VISUALIZE.md",
           "final_object_refinement/completion.json",
           "final_object_refinement/coarse_lineage.json",
           "final_object_refinement/final_source_manifest.json",
           "final_object_refinement/final_source_geometry.npz",
           "final_object_refinement/final_raw_measurements.npz",
           "final_object_refinement/final_owner.npy",
           "final_object_refinement/removed_source_rows.npy",
           "final_object_refinement/final_to_input_source_rows.npy",
           "final_object_refinement/final_indices.npz",
           "final_object_refinement/final_proposals.json",
           "final_object_refinement/final_features.json",
           "final_object_refinement/final_observations.json",
           "final_object_refinement/final_semantics.json",
           "final_object_refinement/final_semantic_manifest.json"],
          [source, out / "semantic_growth/state.json",
           out / "semantic_growth/semantics.json",
           out / "semantic_growth/features.json",
           out / "semantic_growth/observations.json",
           out / "semantic_growth/semantic_manifest.json",
           out / "semantic_growth/merge_plan.json", SCRIPT / "realsg/coarse_assemblies.py",
           SCRIPT / "realsg/coarse_host_contamination.py",
           SCRIPT / "realsg/stages/final_object_refinement.py",
           SCRIPT / "realsg/stages/semantic_growth_finalize.py",
           SCRIPT / "realsg/semantic_growth.py",
           SCRIPT / "realsg/entity_incidence.py",
           SCRIPT / "realsg/early_entity_semantics.py",
           SCRIPT / "realsg/frontend_export.py",
           SCRIPT / "realsg/frontend_contract.py",
           SCRIPT / "realsg/graph_contract.py",
           SCRIPT / "realsg/semantic_native.py",
           SCRIPT / "realsg/visualization_bundle.py",
           SCRIPT / "realsg/stages/dinov3_visual_embeddings.py",
           SCRIPT / "realsg/stages/target_recognition.py",
           SCRIPT / "realsg/gpt_vision.py", SCRIPT / "realsg/text_features.py",
           policy["gpt_config"]])
    stage('coarse_objects', 'realsg/stages/coarse_objects.py',
          ['--native', out / 'final_object_refinement/native', '--output', out / 'coarse_objects'],
          ['coarse_objects/completion.json','coarse_objects/instance_cloud_coarse_objects.ply',
           'coarse_objects/topology_map_coarse_objects.json','coarse_objects/coarse_objects.npz','coarse_objects/domain.json'],
          [out / 'final_object_refinement/native/instance_cloud.ply',
           out / 'final_object_refinement/native/topology_map.json',
           out / 'final_object_refinement/native/semantics.json',
           SCRIPT / 'realsg/stages/coarse_objects.py', SCRIPT / 'realsg/object_domain.py',
           SCRIPT / 'realsg/product_bundle.py', SCRIPT / 'realsg/visualization_bundle.py'])
    if policy.get("hierarchy", {}).get("enabled") and policy["hierarchy"].get("route")=="fixed_identity_segmast3r":
        owner = geometric_owner
        final_parent_inputs=[out/'coarse_objects/domain.json',out/'final_object_refinement/final_owner.npy',
            out/'final_object_refinement/final_source_manifest.json',out/'final_object_refinement/final_to_input_source_rows.npy',
            out/'final_object_refinement/native/id_map.json']
        common=[*final_parent_inputs,*([source,owner] if coarse_import is None else []),amg_manifest,policy['gpt_config'],
            *[SCRIPT/('realsg/'+f) for f in ['fine_mask_inventory.py','fine_view_selection.py','fine_adaptive_review.py','runtime_profile.py','fine_mask_assignment.py','fine_mask_review.py','fine_point_growth.py','fine_point_review.py',
              'pair_feature_cache.py','segmast3r_adapter.py','config/segmast3r_model.json','fine_export.py','fine_outdoor.py',
              'entity_incidence.py','amg_backtracking.py','mask_entities.py','multiview_targets.py','gpt_vision.py','structure_reconciliation.py',
              'stage_evidence.py','stages/target_recognition.py','stages/dinov3_visual_embeddings.py','text_features.py']]]
        association_mode=policy['hierarchy'].get('association_mode','legacy')
        match_head=policy['hierarchy'].get('match_head','cosine')
        if match_head=='lgv2':
            from realsg.fine_match_evidence import reciprocal_matcher_binding
            head=reciprocal_matcher_binding()
            common.extend(Path(head[key]['path']) for key in ('checkpoint','implementation'))
        if association_mode=='joint_camera_metric':common += [SCRIPT/'realsg'/f for f in ['fine_joint_association.py','fine_match_evidence.py','fine_review_plan.py']]
        specs=[('seeds',['inventory.json','seed_tables.json'],[]),
               ('match',['assignment_drafts.json','matching_audit.json'],['inventory.json','seed_tables.json']),
               ('review',['assignments.json','review/reviews.json','review/plan.json','review/disposition_tables.json'],['inventory.json','seed_tables.json','assignment_drafts.json']),
               ('point_grow',['mask_assignment_receipt.json','point_growth_draft.npz','point_growth_audit.json'],
                            ['inventory.json','seed_tables.json','assignments.json','review/reviews.json','review/disposition_tables.json']),
               ('point_review',['completed_point_owner.npz','point_review/reviews.json','point_review/audit.json','point_review/plan.json','point_review/disposition_tables.json'],
                              ['inventory.json','seed_tables.json','mask_assignment_receipt.json','point_growth_draft.npz','point_grow_completion.json','review/plan.json','review/ledger.json','review/audit.json','review/disposition_tables.json']),
               ('export',['completion.json','hierarchy.json','hierarchy.npz','fine_owner.npy','instance_cloud_fine.ply',
                          'topology_map_fine.json','features.json','semantics.json','observations.json','semantic_manifest.json','structure_reconciliation.json'],
                         ['inventory.json','seed_tables.json','assignments.json','review/reviews.json','mask_assignment_receipt.json',
                          'completed_point_owner.npz','point_growth_audit.json','point_review/audit.json','point_review/reviews.json','review/disposition_tables.json','point_review/disposition_tables.json'])]
        for phase,outputs,inputs in specs:
            if phase=='review' and (out/'hierarchy/review/manual_identity_corrections.json').is_file():
                inputs=[*inputs,'review/manual_identity_corrections.json']
            if phase=='export' and (out/'hierarchy/point_review/identity_finalization.json').exists():
                inputs=[*inputs,'point_review/identity_finalization.json',*[
                    'reviewed/'+name for name in ('inventory.json','seed_tables.json',
                                                 'assignments.json','mask_assignment_receipt.json')]]
            if association_mode!='joint_camera_metric':inputs=[p for p in inputs if p not in {'review/ledger.json','review/audit.json'}]
            seed_options=[];seed_inputs=[]
            if phase=='seeds' and association_mode=='joint_camera_metric':
                # Previously started seeds retain their protocol, budget and exact argv.
                seed_path=out/'hierarchy/seeds_binding.json'
                budget=(json.loads(seed_path.read_text())['inputs'].get('seed_max_mib')
                        if seed_path.exists() else args.seed_max_mib)
                if budget is not None:
                    seed_options=['--seed-max-mib',budget]
                    seed_inputs=[SCRIPT/'realsg/fine_seed_pages.py']
            stage('fine_'+phase,'realsg/stages/fine_mask_hierarchy.py',
                ['--phase',phase,*seed_options,'--association-mode',association_mode,*(['--match-head',match_head] if match_head!='cosine' else []),'--coarse',out/'final_object_refinement','--gpt-config',policy['gpt_config'],
                 '--output',out/'hierarchy',*(['--original-owner',owner] if coarse_import is None else []),'--amg',amg_manifest],
                ['hierarchy/'+f for f in [*outputs,phase+'_completion.json']],
                [*common,*seed_inputs,*[out/'hierarchy'/f for f in inputs]],
                python=str(installed_path(
                    'segmast3r_python', ROOT/'realsg/.runtime/segmast3r/bin/python'))
                if phase=='match' or (phase=='review' and association_mode=='joint_camera_metric') else None)
    elif policy.get("hierarchy", {}).get("enabled"):
        final_parent_inputs=[out/'coarse_objects/domain.json',out/'final_object_refinement/final_owner.npy',
            out/'final_object_refinement/final_source_manifest.json',out/'final_object_refinement/final_semantics.json',
            out/'final_object_refinement/final_observations.json']
        common=[out/'targets/responses.json',
            source,owner,prepared/'support/support_manifest.json',out/'amg/mask_manifest.json',
            policy['name_policy'],policy['gpt_config'],
            *[SCRIPT/('realsg/'+f) for f in ['amg_backtracking.py','derived_partition.py','fine_remainder_review.py','fine_identity_repair.py','identity_discrepancy.py','fine_merge_review.py','fine_export.py',
              'amg_identity_association.py','fine_exclusive_assignment.py','runtime_profile.py','review_index.py','review_images.py','coarse_batch.py','local_partition_review.py','coarse_completion.py','multiview_targets.py','progress.py','review_queue.py','identity_partition.py',
              'stages/final_object_refinement.py',
              'instance_association.py','mask_consensus.py','surface_partition.py','observation_index.py','review_coverage.py','review_evidence.py',
              'object_domain.py','coarse_assemblies.py','name_consensus.py','entity_incidence.py','structure_reconciliation.py',
              'stages/target_recognition.py','stages/joint_recognition.py','stages/dinov3_visual_embeddings.py',
              'frontend_export.py','text_features.py','gpt_vision.py']]]
        specs=[
            ('partition',['initial_owner.npy','geometric_owner.npy','initial_metadata.json','retrieval_audit.json','remainder_review_audit.json','association_audit.json','initial_responses.json','identity_repair_claims.npz','partition_evidence.npz'],[]),
            ('consensus',['owner.npy','metadata.json','responses.json','identity_partition_audit.json','final_identity_claims.npz','semantic_identity_repairs.json','semantics_initial.json','name_consensus.json','joint_inputs.json'],['initial_owner.npy','initial_metadata.json','initial_responses.json','partition_evidence.npz','geometric_owner.npy','identity_repair_claims.npz']),
            ('joint',['joint_owner.npy','joint_metadata.json','joint_id_map.json','named_semantics.json','node_observations.json','joint/responses.json'],['semantics_initial.json','joint_inputs.json']),
            ('assembly',['assembled_owner.npy','assembled_metadata.json','assembled_semantics.json','assembled_observations.json','review/reviews.json','identity_repair_audit.json'],['owner.npy','metadata.json','joint_owner.npy','joint_metadata.json','joint_id_map.json','named_semantics.json','node_observations.json','final_identity_claims.npz','semantic_identity_repairs.json']),
            ('export',['completion.json','hierarchy.json','hierarchy.npz','fine_owner.npy','instance_cloud_fine.ply',
                       'topology_map_fine.json','features.json','semantics.json','observations.json','semantic_manifest.json','structure_reconciliation.json'],
                      ['assembled_owner.npy','assembled_metadata.json','assembled_semantics.json','assembled_observations.json'])]
        for phase,outputs,inputs in specs:
            if association_mode!='joint_camera_metric':inputs=[p for p in inputs if p not in {'review/ledger.json','review/audit.json'}]
            stage('fine_'+phase,'realsg/stages/amg_derived_hierarchy.py',
                ['--phase',phase,'--coarse',out/'final_object_refinement','--gpt-config',policy['gpt_config'],
                 '--output',out/'hierarchy','--source',source,'--owner',owner,
                 '--support',prepared/'support/support_manifest.json','--responses',out/'targets/responses.json',
                 '--amg',out/'amg/mask_manifest.json','--name-policy',policy['name_policy']],
                ['hierarchy/'+f for f in [*outputs,phase+'_completion.json']],
                [*common,*(final_parent_inputs if phase in {'consensus','joint','assembly','export'} else []),
                 *[out/'hierarchy'/f for f in inputs]])
    if policy.get('hierarchy',{}).get('enabled'):
        stage('scene_relations','realsg/stages/scene_relations.py',
              ['--build',out,'--gpt-config',policy['gpt_config']],
              ['relations/'+f for f in ('completion.json','scene_relations.json','summary.json',
                  'topology_map_coarse.json','topology_map_fine.json','topology_map_coarse_objects.json')],
              [out/'hierarchy/completion.json',out/'hierarchy/hierarchy.json',out/'hierarchy/hierarchy.npz',
               *[SCRIPT/'realsg'/f for f in ('scene_relations.py','relation_review.py','stages/scene_relations.py')],
               policy['gpt_config']])
    stage_names = [row[0] for row in stages]
    if args.stop_after=='semantic_growth' and batched:args.stop_after='coarse_review'
    if args.stop_after and args.stop_after not in stage_names:
        raise ValueError("Unknown stop stage")

    env = {
        **os.environ, "REALSG_EXECUTION":policy.get('execution_mode','fixed'),
        "REALSG_RESOURCE_FRAMES": str(len(capture["frames"])), "PYTHONPATH": str(SCRIPT), "PYTHONDONTWRITEBYTECODE": "1",
        "REALSG_DINO_PATCH_CACHE": str(out / "dino_patch_cache"),
        "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if args.stop_after and args.stop_after not in {row[0] for row in stages}:
        raise ValueError("Unknown/unconfigured stop stage: " + args.stop_after)
    by_name={row[0]:row for row in stages}
    def execute_stage(name):
        if coarse_import is not None and stage_names.index(name) <= stage_names.index('coarse_objects'):
            TERMINAL.event({'stage':name,'status':'reused_coarse_boundary','new_model_calls':0,
                            'coarse_import':str(out/'coarse_product_reuse.json')})
            return
        _,worker,command_args,outputs,inputs,worker_python=by_name[name]
        if name in imported:
            if imported[name]["outputs"] != [asset(path) for path in outputs]:
                raise ValueError("Imported preprocessing outputs changed: " + name)
            validate_stage_contract(name, capture=capture, policy=policy,
                                    source=source, out=out, refinement=refinement)
            TERMINAL.event({"stage": name, "status": "imported_verified",
                              "parent": args.reuse_preprocessing_from})
            receipt_path = records / (name + ".json")
            if "receipt" in imported[name]:
                reuse_record = {"binding": {
                    "worker": asset(worker), "preprocessing_import": imported[name]["receipt"],
                    "policy": binding["policy"]}, "exit_code": 0,
                    "elapsed_s": 0.0, "cache_reused": True,
                    "original_elapsed_s": imported[name].get("original_elapsed_s"),
                    "outputs": imported[name]["outputs"]}
                if receipt_path.exists():
                    from realsg.cache_contract import completed_reuse
                    if not completed_reuse(json.loads(receipt_path.read_text()),reuse_record):
                        raise ValueError("Imported stage receipt changed: " + name)
                if not receipt_path.exists():
                    save(receipt_path, reuse_record)
            return

        command = [worker_python, str(worker)] + command_args
        receipt_path = records / (name + ".json")
        expected = {
            "argv": command, "cwd": str(ROOT), "worker": asset(worker),
            "inputs": [asset(path) for path in inputs], "policy": binding["policy"],
            "progress_protocol": asset(SCRIPT / "realsg/progress.py"),
        }
        if reuse_completed_artifact(records,name,expected,outputs):
            validate_stage_contract(name,capture=capture,policy=policy,
                                    source=source,out=out,refinement=refinement)
            TERMINAL.event({'stage':name,'status':'reused_verified',
                            'cache_policy':'completed_artifact','source_is_provenance':True})
            return
        if receipt_path.exists():
            raise ValueError('Completed stage data/model/policy changed: '+name+
                '; prepare an explicit restart; never edit source SHA allowlists')
        else:
            recover_interrupted_normals(name, out, records, outputs, expected)
            if name == "segmentation":
                ensure_segmentation_file_limit(len(capture["frames"]))
            recover_interrupted_segmentation(name, out, records, outputs, expected)
            recover_interrupted_plan(name, out, records, outputs, expected)
            recover_interrupted_dino(name, out, records, outputs, expected)
            recover_interrupted_fine_export(name, out, records, outputs, expected)
            started = time.monotonic()
            from realsg.execution_tuning import stage_environment
            stage_env = stage_environment(name, env)
            save(records / (name + "_preflight.json"), {
                "binding": expected, "started_utc": utc(),
                "env_overrides": {key: stage_env[key] for key in
                                  ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                   "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "REALSG_EXECUTION",
                                   "MKL_NUM_THREADS", "REALSG_QUERY_WORKERS", "NUMPY_MADVISE_HUGEPAGE") if key in stage_env},
                "GT_used": False, "holdout_opened": False,
            })
            TERMINAL.event({"stage": name, "status": "running", "utc": utc()})
            with (records / (name + ".stdout.log")).open("a", encoding="utf-8") as stdout, \
                 (records / (name + ".stderr.log")).open("a", encoding="utf-8") as stderr:
                result = run_logged_stage(command, name=name, cwd=ROOT, env=stage_env, stdout=stdout, stderr=stderr)
            if result.returncode:
                TERMINAL.event({"stage": name, "status": "interrupted" if result.returncode < 0 else "failed",
                                  "elapsed_s": time.monotonic() - started})
                record_stage_failure(records, name, result.returncode, time.monotonic()-started)
                raise SystemExit(result.returncode)
            validate_stage_contract(name, capture=capture, policy=policy,
                                    source=source, out=out, refinement=refinement)
            if expected["inputs"] != [asset(path) for path in inputs]:
                raise ValueError("Stage mutated frozen inputs: " + name)
            save(receipt_path, {
                "binding": expected, "exit_code": 0, "finished_utc": utc(),
                "elapsed_s": time.monotonic() - started,
                "outputs": [asset(path) for path in outputs],
                "logs": [asset(records / (name + ".stdout.log")),
                         asset(records / (name + ".stderr.log"))],
            })
            TERMINAL.event({"stage": name, "status": "complete",
                              "elapsed_s": time.monotonic() - started})


    def interrupted(signum,frame):
        TERMINAL.close()
        raise KeyboardInterrupt('Pipeline interrupted')
    previous_signal=signal.signal(signal.SIGTERM,interrupted)
    try:
        schedule(stage_names,execute_stage,stop_after=args.stop_after,cancel=ACTIVE_PROCESSES.cancel)
    finally:
        signal.signal(signal.SIGTERM,previous_signal)
    if args.stop_after:return

    native = out / "final_object_refinement/native"
    derived_coarse = False
    if policy.get('hierarchy', {}).get('enabled'):
        from realsg.structure_reconciliation import final_coarse_roots
        coarse_root, _ = final_coarse_roots(out)
        derived_coarse = coarse_root != out / 'final_object_refinement'
        native = coarse_root / 'native'
    if coarse_import is not None:
        # A published coarse graph can truthfully retain invalidated visual
        # vectors after outdoor removal. Do not demand the pre-filter summary.
        from realsg.product_bundle import _validate_native
        graph,point_count,node_count=_validate_native(native)
        save(out/'completion.json',{
            'status':'complete','binding':binding,'finished_utc':utc(),
            'coarse_recovery':asset(out/'coarse_product_reuse.json'),
            'hierarchy':asset(out/'hierarchy/completion.json'),
            'relations':asset(out/'relations/completion.json'),
            'native':str(native),'source_rows':point_count,'coarse_nodes':node_count,
            'GT_used':False,'holdout_opened':False})
        print(json.dumps({'status':'complete','native':str(native),'coarse_reused':True}),flush=True)
        return
    result_summary = json.loads((refinement / "result_summary.json").read_text(encoding="utf-8"))
    profiles = result_summary.get("profiles", {})
    expected_regions = int(result_summary.get("regions", 0))
    if expected_regions <= 0 or not profiles:
        raise ValueError("Final ScanNet-SG graph has no validated modality summary")
    for profile_name, values in profiles.items():
        if (values.get("both_features") != expected_regions
                or values.get("visual_valid") != expected_regions
                or values.get("text_valid") != expected_regions):
            raise ValueError("Final ScanNet-SG graph lacks visual/text features in profile " + profile_name)
    final_summary = json.loads((out / "final_object_refinement/completion.json").read_text())
    final_features = json.loads((native / "features.json").read_text())
    expected_nodes = final_summary["final_node_count"]
    if derived_coarse:
        from realsg.product_bundle import _validate_native
        graph, _, expected_nodes = _validate_native(native)
        if set(final_features) != set(graph['object_nodes']['nodes']):
            raise ValueError('Reconciled graph and feature IDs differ')
    if (len(final_features) != expected_nodes
            or any(not row.get(modality, {}).get("valid")
                   for row in final_features.values() for modality in ("visual", "text"))):
        raise ValueError("Reviewed graph lacks final visual/text features")
    final_owner = __import__("numpy").load(
        native.parent / "final_owner.npy", allow_pickle=False)
    final_id_map = json.loads((native / "id_map.json").read_text(encoding="utf-8"))
    proposal_to_native = {str(pid): int(nid) for pid, nid in
                          final_id_map["proposal_to_native_id"].items()}
    mapped_owner = __import__("numpy").zeros(len(final_owner), dtype="int64")
    for proposal_id, native_id in proposal_to_native.items():
        mapped_owner[final_owner == int(proposal_id)] = native_id
    with __import__("numpy").load(native / "ownership.npz", allow_pickle=False) as exported:
        if (not __import__("numpy").array_equal(exported["owner"], mapped_owner)
                or not __import__("numpy").array_equal(
                    exported["export_to_source_row"],
                    __import__("numpy").arange(len(final_owner)))):
            raise ValueError("Final native owner/source-row mapping differs from final masks")
    assets = ["instance_cloud.ply", "source_rgb.ply", "topology_map.json",
              "visualization_config.json", "VISUALIZE.md"]
    save(out / "completion.json", {
        "schema": "realsg_complete_single_scan_v1", "binding": binding,
        "finished_utc": utc(), "mask_source": policy["mask_source"],
        "native": str(native), "all_stages_complete": True,
        "hierarchy": asset(out / "hierarchy/completion.json") if policy.get("hierarchy", {}).get("enabled") else None,
        "relations": asset(out/'relations/completion.json') if policy.get('hierarchy',{}).get('enabled') else None,
        "all_nodes_have_visual_and_text": True,
        "quality_independently_accepted": False,
        "denoising_used": policy.get("source_sor_neighbors", 0) > 0,
        "node_composition_applied": True,
         "node_isolation_applied": False,
         "source_depth_reliability_applied": True,
        "GT_used": False, "holdout_opened": False,
        "product_assets": [asset(native / name) for name in assets],
        "result_summary": asset(refinement / "result_summary.json"),
    })
    print(json.dumps({"status": "complete", "native": str(native)}), flush=True)


if __name__ == "__main__":
    try:main()
    finally:TERMINAL.close()
