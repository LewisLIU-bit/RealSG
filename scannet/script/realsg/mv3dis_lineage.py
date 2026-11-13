"""Scoped provenance hook around the unchanged MV3DIS update_masks helper.

Only the two actual helper outputs are recorded. The hook has a process-wide
nonreentrant lock because the official helper is module-global, not thread-local.
No GPU imports are needed to use or test this recording boundary.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import threading

import numpy as np

_LOCK = threading.Lock()


def _asset(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size}


def _save(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def _frame_mapping(masks, keep, weights, uids, frame_id):
    keep = np.asarray(keep)
    weights = np.asarray(weights)
    count = len(masks)
    if keep.dtype != np.bool_ or keep.shape != (count,):
        raise ValueError("MV keep must be a boolean vector matching mask count")
    if weights.shape != (count,) or not np.isfinite(weights).all():
        raise ValueError("MV weights must be finite and match mask count")
    indices = np.flatnonzero(keep)
    if len(indices) > 255:
        raise ValueError("MV3DIS uint8 accepts at most 255 selected masks per frame; refusing overflow")
    ordered = indices[np.lexsort((indices, -weights[indices]))]
    labels = range(len(indices), 0, -1)
    lookup = {"0": "0"}
    original = {"0": None}
    for index, label in zip(ordered, labels):
        lookup[str(label)] = uids[int(index)]
        original[str(label)] = int(index)
    return {"frame_id": str(frame_id), "mask_uids": list(uids),
            "keep": keep.tolist(), "weights": weights.tolist(),
            "label_to_original_index": original, "label_to_uid": lookup,
            "selected_mask_count": len(indices)}


@contextmanager
def capture_mask_updates(mask_list, mask_uids, output_dir, *, frame_ids=None, utils_module=None):
    """Record exactly coarse/refined update_masks calls and restore in finally.

    ``utils_module`` can supply the real helper or an isolated CPU fixture. In
    production it defaults to the already loaded official helper module. The
    output must not exist. A failed core run writes only a failure record and
    never a complete trace_manifest.json.
    """
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError("MV3DIS mask lineage recording is single-process nonreentrant")
    original = None
    module = None
    out = Path(output_dir).expanduser().resolve()
    stages = []
    state = {"schema": "realsg_mv3dis_lineage_v1", "status": "recording", "stages": stages,
             "numeric_core_unchanged": True,
             "trace_note": "Only provenance is added; original update_masks is called once per stage"}
    try:
        if not mask_list or len(mask_uids) != len(mask_list):
            raise ValueError("mask list and UID frame counts must match and be nonempty")
        frame_ids = list(frame_ids or map(str, range(len(mask_list))))
        if len(frame_ids) != len(mask_list) or len(set(frame_ids)) != len(frame_ids):
            raise ValueError("Trace frame IDs must be unique and match inputs")
        all_uids = []
        for masks, uids in zip(mask_list, mask_uids):
            if masks.ndim != 3 or len(uids) != len(masks):
                raise ValueError("Every mask array row must have exactly one UID")
            if any(not isinstance(uid, str) or not uid or uid == "0" for uid in uids):
                raise ValueError("Trace UIDs must be nonbackground strings")
            all_uids.extend(uids)
        if len(set(all_uids)) != len(all_uids):
            raise ValueError("Trace mask UIDs must be globally unique")
        out.mkdir(parents=True, exist_ok=False)
        state.update(frame_ids=frame_ids, mask_uids=mask_uids,
                     recorded_utc=datetime.now(timezone.utc).isoformat())
        module = utils_module or importlib.import_module("helpers.mv3dis_utils")
        original = module.update_masks

        thread_id = threading.get_ident()
        def recorded(masks, keeps, weights):
            if threading.get_ident() != thread_id:
                raise RuntimeError("MV3DIS hook cannot be called from another thread")
            if len(stages) >= 2:
                raise ValueError("Expected exactly two MV3DIS update_masks stages")
            if masks is not mask_list:
                if len(masks) != len(mask_list) or any(a is not b for a, b in zip(masks, mask_list)):
                    raise ValueError("update_masks input is not the bound original mask arrays")
            if len(keeps) != len(mask_list) or len(weights) != len(mask_list):
                raise ValueError("update_masks frame count differs from bound inputs")
            mappings = [_frame_mapping(m, k, w, u, fid) for m, k, w, u, fid in
                        zip(masks, keeps, weights, mask_uids, frame_ids)]
            labels = original(masks, keeps, weights)
            shape = (len(mask_list), *mask_list[0].shape[1:])
            if not isinstance(labels, np.ndarray) or labels.shape != shape or labels.dtype != np.uint8:
                raise ValueError("Official update_masks output contract changed")
            for layer, mapping in zip(labels, mappings):
                if set(map(int, np.unique(layer))) - set(map(int, mapping["label_to_uid"])):
                    raise ValueError("Official label has no UID mapping")
            stage = "coarse" if not stages else "refined"
            path = out / (stage + "_labels.npz")
            np.savez_compressed(path, labels=labels)
            stages.append({"stage": stage, "labels": _asset(path), "frames": mappings})
            return labels

        module.update_masks = recorded
        yield state
        if len(stages) != 2:
            raise ValueError("Complete MV3DIS trace requires both coarse and refined updates")
        state["status"] = "complete"
        _save(out / "trace_manifest.json", state)
    except Exception as error:
        if out.exists() and out.is_dir() and original is not None:
            failure = {**state, "status": "failed", "error_type": type(error).__name__, "error": str(error)}
            _save(out / "failure_trace.json", failure)
        raise
    finally:
        if module is not None and original is not None:
            module.update_masks = original
        _LOCK.release()


@contextmanager
def guard_mask_updates(*, utils_module=None):
    """Guard selected-mask width even when provenance recording is disabled."""
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError("MV3DIS mask hook is single-process nonreentrant")
    module = None
    original = None
    try:
        module = utils_module or importlib.import_module("helpers.mv3dis_utils")
        original = module.update_masks
        thread_id = threading.get_ident()
        def guarded(masks, keeps, weights):
            if threading.get_ident() != thread_id:
                raise RuntimeError("MV3DIS hook cannot be called from another thread")
            if len(masks) != len(keeps) or len(masks) != len(weights):
                raise ValueError("update_masks frame counts differ")
            for frame, keep, weight in zip(masks, keeps, weights):
                _frame_mapping(frame, keep, weight,
                    ["guard_" + str(index) for index in range(len(frame))], "guard")
            return original(masks, keeps, weights)
        module.update_masks = guarded
        yield
    finally:
        if module is not None and original is not None:
            module.update_masks = original
        _LOCK.release()
