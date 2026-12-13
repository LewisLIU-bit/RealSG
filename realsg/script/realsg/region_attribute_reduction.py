"""Pure v5 region attributes over immutable measured regions.

No model imports, geometry writes, file IO, or implicit feature fallback. Numeric
publication thresholds are the frozen development policy, not probabilities.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import unicodedata

import numpy as np

from .graph_contract import ContractError
from .stage_evidence import json_transport_text

SCHEMA = "realsg_region_attributes_v5"
EPSILON = 1e-12
ABSTAIN = "__abstain__"
TARGET_KEYS = {"canonical_name", "abstain", "reason", "target_reference",
               "extent_hypothesis", "level_hypothesis", "description"}
EXTENTS = {"whole_visible", "partial_visible", "mixed", "unresolved"}
LEVELS = {"object", "physical_part", "surface", "unresolved"}
DEFAULT_POLICY = {"schema": "realsg_region_attribute_policy_v5_initial",
                  "epsilon": EPSILON, "min_support_groups": 2,
                  "min_winner_share": 2 / 3, "min_margin": 1 / 3,
                  "min_winner_source_coverage": .10,
                  "feature_min_norm": 1e-8}


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _noun(value):
    if not isinstance(value, str):
        return None
    value = unicodedata.normalize("NFKC", value).casefold()
    value = " ".join(value.split())
    while value and unicodedata.category(value[0]).startswith("P"):
        value = value[1:].lstrip()
    while value and unicodedata.category(value[-1]).startswith("P"):
        value = value[:-1].rstrip()
    if not value or len(value) > 128 or any(unicodedata.category(c).startswith("C") for c in value):
        return None
    return value


def canonical_name(value, aliases=None):
    """NFKC/case/whitespace/edge punctuation only; aliases are explicit data."""
    result = _noun(value)
    if result is None or not aliases:
        return result
    if not isinstance(aliases, dict):
        raise ContractError("Aliases must be an explicit dictionary")
    table = {}
    for key, target in aliases.items():
        k, v = _noun(key), _noun(target)
        if k is None or v is None or (k in table and table[k] != v):
            raise ContractError("Invalid/conflicting canonical alias")
        table[k] = v
    seen = set()
    while result in table and table[result] != result:
        if result in seen:
            raise ContractError("Alias cycle")
        seen.add(result)
        result = table[result]
    return result


def _json_object(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def constant(_):
        raise ValueError("nonfinite JSON")
    if isinstance(raw, str):
        return json.loads(json_transport_text(raw), object_pairs_hook=pairs, parse_constant=constant)
    if isinstance(raw, dict):
        # This also rejects non-JSON Python data/nonfinite numbers.
        json.dumps(raw, allow_nan=False)
        return deepcopy(raw)
    raise ValueError("response must be JSON object or string")


def parse_target_response(raw, *, aliases=None):
    """Validate exact v5 response; malformed replies never become abstentions.

    Returns protocol_valid/response_state plus normalized fields, original reply
    and errors. Single scope hypotheses never veto a valid category answer.
    """
    invalid = {"protocol_valid": False, "response_state": "invalid_response",
               "canonical_name": None, "errors": []}
    try:
        obj = _json_object(raw)
        if not isinstance(obj, dict) or set(obj) != TARGET_KEYS:
            raise ValueError("exact seven target keys required")
        if not isinstance(obj["abstain"], bool):
            raise ValueError("abstain must be boolean")
        for field, maximum in (("reason", 512), ("description", 1024)):
            if not isinstance(obj[field], str) or len(obj[field]) > maximum:
                raise ValueError(field + " must be bounded string")
        if obj["target_reference"] not in {"identified", "unresolved"}:
            raise ValueError("invalid target_reference")
        if obj["extent_hypothesis"] not in EXTENTS or obj["level_hypothesis"] not in LEVELS:
            raise ValueError("invalid extent/level")
        if obj["canonical_name"] is not None and (
                not isinstance(obj["canonical_name"], str) or
                not 1 <= len(obj["canonical_name"]) <= 128):
            raise ValueError("canonical_name must be bounded string or null")
        name = canonical_name(obj["canonical_name"], aliases)
        if obj["abstain"]:
            if obj["canonical_name"] is not None:
                raise ValueError("abstention must have null name")
            state = "target_unresolved" if obj["target_reference"] == "unresolved" else "abstained"
        else:
            if obj["target_reference"] != "identified" or name is None:
                raise ValueError("named reply needs identified target and canonical name")
            state = "named"
        return {**obj, "canonical_name": name, "protocol_valid": True,
                "response_state": state, "errors": [], "original_response": obj,
                "response_warning": state == "named" and (
                    obj["extent_hypothesis"] == "mixed" or obj["level_hypothesis"] == "unresolved")}
    except (ValueError, TypeError, KeyError) as error:
        return {**invalid, "errors": [str(error)]}


def _rows(value):
    arr = np.asarray(value)
    if arr.ndim != 1 or (arr.size and arr.dtype.kind not in "iu"):
        raise ContractError("source_rows must be a one-dimensional integer list")
    if arr.size and (np.any(arr < 0) or len(np.unique(arr)) != len(arr)):
        raise ContractError("source_rows must be unique nonnegative row indices")
    return np.sort(arr.astype(np.int64, copy=False))


def _parsed(observation, aliases):
    if "response" in observation:
        return parse_target_response(observation["response"], aliases=aliases)
    if "raw_response" in observation:
        return parse_target_response(observation["raw_response"], aliases=aliases)
    parsed = observation.get("parsed_response")
    if isinstance(parsed, dict) and "original_response" in parsed:
        return parse_target_response(parsed["original_response"], aliases=aliases)
    return parse_target_response(None, aliases=aliases)


def _active_observations(observations, aliases):
    """Keep earliest valid retry; reject correction forks/cycles/identity changes."""
    prepared, request_rows, ids = [], defaultdict(list), set()
    for index, supplied in enumerate(observations):
        row = deepcopy(supplied)
        if not isinstance(row, dict):
            raise ContractError("Observation must be a dict")
        for field in ("region_id", "frame_id", "query_state"):
            if field not in row:
                raise ContractError("Observation missing " + field)
        row["region_id"], row["frame_id"] = str(row["region_id"]), str(row["frame_id"])
        if row["query_state"] not in {"not_requested", "completed", "failed"}:
            raise ContractError("Invalid query_state")
        row.setdefault("observation_id", row.get("request_sha", "unqueried:" + str(index)))
        if not isinstance(row["observation_id"], str) or not row["observation_id"]:
            raise ContractError("Observation needs stable string ID")
        # API retries may share the request, but successful observations are unique.
        if row["observation_id"] in ids:
            raise ContractError("Duplicate observation_id")
        ids.add(row["observation_id"])
        row["source_rows"] = _rows(row.get("source_rows", [])).tolist()
        row["parsed_response"] = _parsed(row, aliases) if row["query_state"] == "completed" else None
        row["_input_index"] = index
        row["_request_key"] = row.get("request_sha") or "observation:" + row["observation_id"]
        row["ledger_state"] = "active"
        prepared.append(row)
        request_rows[row["_request_key"]].append(row)
    active = {}
    for key, records in request_rows.items():
        if len({(x["region_id"], x["frame_id"]) for x in records}) != 1:
            raise ContractError("A request cannot change target region/frame")
        order = sorted(records, key=lambda x: (x.get("attempt_index", x["_input_index"]), x["_input_index"]))
        valid = [x for x in order if x["query_state"] == "completed" and x["parsed_response"]["protocol_valid"]]
        chosen = valid[0] if valid else order[0]
        active[key] = chosen
        for row in records:
            if row is not chosen:
                row["ledger_state"] = "duplicate_retry"
    superseded = {}
    for key, row in active.items():
        prior = row.get("supersedes_request_sha")
        if prior is None:
            continue
        if prior not in active or prior == key:
            raise ContractError("Missing/self superseded request")
        old = active[prior]
        if (row["region_id"], row["frame_id"]) != (old["region_id"], old["frame_id"]):
            raise ContractError("Supersedes changes region/frame")
        if int(row.get("request_version", 0)) <= int(old.get("request_version", 0)):
            raise ContractError("Supersedes must increase request version")
        if prior in superseded:
            raise ContractError("Correction fork")
        superseded[prior] = key
    for key in active:
        seen, current = set(), key
        while current in superseded:
            if current in seen:
                raise ContractError("Correction cycle")
            seen.add(current)
            current = superseded[current]
    applied_superseded = set()
    for key, candidate in active.items():
        successful = (candidate["query_state"] == "completed" and
                      candidate["parsed_response"]["protocol_valid"])
        prior = candidate.get("supersedes_request_sha")
        if prior is not None and not successful:
            candidate["ledger_state"] = "failed_correction"
        if successful:
            while prior is not None:
                applied_superseded.add(prior)
                active[prior]["ledger_state"] = "superseded"
                prior = active[prior].get("supersedes_request_sha")
    candidates = [row for key, row in active.items() if key not in applied_superseded]
    # Legacy duplicate masks with the same detection and exact target support
    # share one budget, independently of the returned names.
    families = {}
    for row in sorted(candidates, key=lambda x: x["_input_index"]):
        if (row["ledger_state"] != "active" or row["query_state"] != "completed" or
                not row["parsed_response"]["protocol_valid"] or row.get("name_eligible") is not True):
            continue
        detection = row.get("detection_uid")
        family = None if not detection else (row["region_id"], row["frame_id"], detection,
                 row.get("target_support_sha") or _digest(row["source_rows"]))
        if family is not None and family in families:
            row["ledger_state"] = "duplicate_target"
        elif family is not None:
            families[family] = row
    return prepared


def reduce_region_attributes(observations, region_sizes, frame_groups, *, aliases=None, policy=None, region_source_rows=None):
    """Aggregate list-of-dict observations using one budget per frame and group.

    Required for a contributing observation: region_id/frame_id/observation_id,
    query_state=completed, name_eligible=True, response=<exact target JSON>, and
    source_rows=<actual intersecting source row IDs>. frame_groups is a frozen
    frame_id -> group_id map. Other metadata and all noncontributing rows remain
    in evidence_ledger. Names never alter the supplied partition or geometry.
    """
    cfg = dict(DEFAULT_POLICY)
    if policy:
        cfg.update(policy)
    eps = float(cfg["epsilon"])
    if not 0 <= eps <= 1e-8:
        raise ContractError("Invalid semantic epsilon")
    sizes = {str(k): int(v) for k, v in region_sizes.items()}
    if any(n <= 0 for n in sizes.values()):
        raise ContractError("Every nonzero region must have positive source count")
    region_supports = None
    if region_source_rows is not None:
        region_supports = {str(k): set(_rows(v).tolist()) for k, v in region_source_rows.items()}
        if set(region_supports) != set(sizes) or any(len(region_supports[k]) != sizes[k] for k in sizes):
            raise ContractError("Region source supports differ from frozen region sizes")
        seen_support = set()
        for support in region_supports.values():
            if seen_support & support:
                raise ContractError("Frozen nonzero regions overlap")
            seen_support.update(support)
    groups = {str(k): str(v) for k, v in frame_groups.items()}
    rows = _active_observations(observations, aliases)
    by_region = defaultdict(list)
    for row in rows:
        if row["region_id"] not in sizes:
            raise ContractError("Unknown observation region")
        if row["frame_id"] not in groups:
            raise ContractError("Observation frame outside frozen view groups")
        if len(row["source_rows"]) > sizes[row["region_id"]]:
            raise ContractError("Observation support exceeds region size")
        if region_supports is not None and not set(row["source_rows"]) <= region_supports[row["region_id"]]:
            raise ContractError("Observation source rows belong to another frozen region")
        row["group_id"] = groups[row["frame_id"]]
        row["name_eligible"] = row.get("name_eligible") is True
        row["contributes"] = (row["ledger_state"] == "active" and row["query_state"] == "completed"
                              and row["name_eligible"] and row["parsed_response"]["protocol_valid"])
        by_region[row["region_id"]].append(row)
    results = {}
    for rid in sorted(sizes):
        ledger = by_region[rid]
        valid = [x for x in ledger if x["contributes"]]
        frames = defaultdict(list)
        for row in valid:
            frames[row["frame_id"]].append(row)
        frame_mass, frame_conflicts = {}, []
        for fid, entries in frames.items():
            counts = Counter(x["parsed_response"]["canonical_name"] if x["parsed_response"]["response_state"] == "named" else ABSTAIN for x in entries)
            frame_mass[fid] = {k: v / len(entries) for k, v in counts.items()}
            if len([k for k in counts if k != ABSTAIN]) > 1:
                frame_conflicts.append(fid)
        group_frames = defaultdict(list)
        for fid in frames:
            group_frames[groups[fid]].append(fid)
        group_mass = {}
        for gid, fids in group_frames.items():
            mass = defaultdict(float)
            for fid in fids:
                for name, value in frame_mass[fid].items():
                    mass[name] += value / len(fids)
            group_mass[gid] = dict(mass)
        mass = defaultdict(float)
        for distribution in group_mass.values():
            for name, value in distribution.items():
                mass[name] += value / len(group_mass)
        names = sorted((k for k in mass if k != ABSTAIN), key=lambda k: (-mass[k], k))
        winner = names[0] if names else None
        winner_share = mass.get(winner, 0.)
        second = mass[names[1]] if len(names) > 1 else 0.
        abstain = mass.get(ABSTAIN, 0.)
        tie = len(names) > 1 and abs(winner_share - second) <= eps
        support_groups = {name: sum(distribution.get(name, 0.) > .5 + eps for distribution in group_mass.values()) for name in names}
        supports = {name: set() for name in names}
        queried = set()
        for row in valid:
            queried.update(row["source_rows"])
            if row["parsed_response"]["response_state"] == "named":
                supports[row["parsed_response"]["canonical_name"]].update(row["source_rows"])
        coverage = {name: len(values) / sizes[rid] for name, values in supports.items()}
        if len(queried) > sizes[rid] or any(v > 1 + eps for v in coverage.values()):
            raise ContractError("Observation source union exceeds frozen region")
        if winner is None or winner_share <= abstain + eps:
            status = "unknown"
        elif tie or winner_share - second < float(cfg["min_margin"]) - eps:
            status = "ambiguous"
        else:
            status = "provisional"
            if (support_groups[winner] >= int(cfg["min_support_groups"])
                    and winner_share >= float(cfg["min_winner_share"]) - eps
                    and winner_share - second >= float(cfg["min_margin"]) - eps
                    and winner_share - abstain >= float(cfg["min_margin"]) - eps
                    and coverage[winner] >= float(cfg["min_winner_source_coverage"]) - eps):
                status = "supported_region_prediction"
        levels = defaultdict(set)
        for row in valid:
            level = row["parsed_response"]["level_hypothesis"]
            if level != "unresolved":
                levels[level].add(row["group_id"])
        consensus = ("conflicting" if len(levels) > 1 else
                     "consistent_" + next(iter(levels)) if len(levels) == 1 and len(next(iter(levels.values()))) >= 2 else "insufficient")
        semantic_conflict = len(names) > 1
        mixed = any(x["parsed_response"]["extent_hypothesis"] == "mixed" for x in valid)
        extent_flags = sorted({x["parsed_response"]["extent_hypothesis"] for x in valid})
        public_rows = [{k: v for k, v in row.items() if not k.startswith("_")} for row in ledger]
        results[rid] = {"region_id": rid, "source_point_count": sizes[rid],
            "name": winner if status in {"provisional", "supported_region_prediction"} else "unknown",
            "name_status": status, "winner_candidate": winner,
            "candidates": [{"name": name, "share": mass[name], "supporting_groups": support_groups[name],
                             "source_coverage": coverage[name]} for name in names],
            "S": dict(mass), "abstain_share": abstain, "winner_share": winner_share,
            "runner_up_share": second, "winner_source_coverage": coverage.get(winner, 0.),
            "query_coverage": len(queried) / sizes[rid], "frame_mass": frame_mass,
            "group_mass": group_mass, "effective_frame_count": len(frames),
            "effective_group_count": len(group_mass), "existing_over_budget": len(group_mass) > 3,
            "physical_level": "unresolved", "model_level_consensus": consensus,
            "extent_flags": extent_flags, "semantic_conflict": semantic_conflict,
            "frame_conflicts": frame_conflicts, "review_required": semantic_conflict or mixed or consensus == "conflicting",
            "evidence_refs": [x["observation_id"] for x in valid],
            "positive_evidence_refs": [x["observation_id"] for x in valid if x["parsed_response"]["response_state"] == "named" and x["parsed_response"]["canonical_name"] == winner],
            "conflict_evidence_refs": [x["observation_id"] for x in valid if x["parsed_response"]["response_state"] == "named" and x["parsed_response"]["canonical_name"] != winner],
            "counts": dict(Counter((x["parsed_response"]["response_state"] if x["query_state"] == "completed" else x["query_state"]) for x in ledger)),
            "evidence_ledger": public_rows}
    return {"schema": SCHEMA, "schema_version": 5, "policy": cfg,
            "policy_sha256": _digest(cfg), "alias_policy_sha256": _digest(aliases or {}),
            "frame_groups": groups, "regions": results,
            "source_support_membership_verified": region_supports is not None,
            "semantics": "region category predictions; not physical whole-object truth"}


def _vector(value, dimension):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (dimension,) or not np.isfinite(vector).all() or np.linalg.norm(vector) <= 1e-8:
        raise ContractError("Feature must be finite, dimension-matched and nonzero")
    return vector


def query_bbox_proxy(mask, box, valid_pixels, owner_pixels, region_id, feature, *,
                     association_state, provenance_matches, conflict_pixels=None):
    """Compute the frozen box proxy; owner -1 denotes a conflicting pixel.

    valid_pixels includes conflicts and residual owner0. The continuous box is
    retained and proxy B_raster is separate. This is not an attention guarantee.
    """
    mask, valid = np.asarray(mask, dtype=bool), np.asarray(valid_pixels, dtype=bool)
    owner = np.asarray(owner_pixels)
    if mask.ndim != 2 or valid.shape != mask.shape or owner.shape != mask.shape or owner.dtype.kind not in "iu":
        raise ContractError("Proxy mask/valid/owner shape differs")
    conflict = owner == -1 if conflict_pixels is None else np.asarray(conflict_pixels, dtype=bool)
    if conflict.shape != mask.shape:
        raise ContractError("Conflict shape differs")
    result = {"profile": "query_bbox_proxy_v5_initial", "status": "unresolved", "eligible": False,
              "box_original_xyxy": None, "box_raster_xyxy": None, "reasons": []}
    if feature is None or feature.get("valid") is not True:
        return {**result, "status": "missing", "reasons": ["No real query supplied"]}
    try:
        _vector(feature.get("values"), 256)
    except ContractError as error:
        return {**result, "reasons": [str(error)]}
    if not provenance_matches:
        result["reasons"].append("Image/detection/prompt provenance mismatch")
    if association_state != "region_view_aligned":
        result["reasons"].append("Entity incidence is not region_view_aligned")
    b = np.asarray(box, dtype=float)
    if b.shape != (4,) or not np.isfinite(b).all():
        return {**result, "status": "unavailable", "reasons": result["reasons"] + ["Invalid continuous box"]}
    result["box_original_xyxy"] = b.tolist()
    height, width = mask.shape
    x0, y0 = np.floor(b[:2]).astype(np.int64)
    x1, y1 = np.ceil(b[2:]).astype(np.int64)
    x0, x1 = int(np.clip(x0, 0, width)), int(np.clip(x1, 0, width))
    y0, y1 = int(np.clip(y0, 0, height)), int(np.clip(y1, 0, height))
    result["box_raster_xyxy"] = [x0, y0, x1, y1]
    if x1 <= x0 or y1 <= y0 or not mask.any():
        return {**result, "status": "unavailable", "reasons": result["reasons"] + ["Empty mask/box"]}
    rect = np.zeros(mask.shape, bool)
    rect[y0:y1, x0:x1] = True
    in_box = valid & rect
    B = int(in_box.sum())
    if not B:
        return {**result, "status": "unavailable", "reasons": result["reasons"] + ["No legal first surface in box"]}
    ys, xs = np.nonzero(mask)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]
    ix0, iy0, ix1, iy1 = max(x0,bbox[0]), max(y0,bbox[1]), min(x1,bbox[2]), min(y1,bbox[3])
    inter = max(0,ix1-ix0)*max(0,iy1-iy0)
    union = (x1-x0)*(y1-y0)+(bbox[2]-bbox[0])*(bbox[3]-bbox[1])-inter
    mask_in_box = int((mask & rect).sum()) / int(mask.sum())
    box_iou = inter/union
    region_share = int((in_box & ~conflict & (owner == int(region_id))).sum())/B
    other_ids, other_counts = np.unique(owner[in_box & ~conflict & (owner > 0) & (owner != int(region_id))], return_counts=True)
    other = {str(int(k)): int(v)/B for k,v in zip(other_ids,other_counts)}
    max_other = max(other.values(), default=0.)
    conflict_share = int((in_box & conflict).sum())/B
    result.update(mask_in_box=mask_in_box, bbox_iou=box_iou, legal_box_pixels=B,
                  region_share=region_share, other_region_shares=other, conflict_share=conflict_share)
    for condition, reason in [(mask_in_box>=.90,"mask outside detector support"),
                              (box_iou>=.50,"mask bbox differs from detector box"),
                              (B>=32,"fewer than32 legal box pixels"),
                              (region_share>=.65,"insufficient target-region box share"),
                              (max_other<=.20,"competing region in detector box"),
                              (conflict_share<=.10,"conflicting box support")]:
        if not condition:
            result["reasons"].append(reason)
    result["eligible"] = not result["reasons"]
    result["status"] = "valid" if result["eligible"] else "local_only"
    return result


def pool_query_features(contributions, frame_groups, space_spec):
    """One actual eligible query per frame/group, float64 sum, float32 result.

    Every contribution has feature_space_id, values, feature_eligible, frame_id,
    entity_uid, observation_id, I, a and mask_in_box. Mixed spaces are rejected.
    """
    required = {"feature_space_id", "dimension", "model", "weights_sha256",
                "preprocessing", "pooling"}
    required |= {"config_sha256", "code_sha256", "layer", "extraction",
                 "normalization", "prompt_conditioning_policy"}
    if not isinstance(space_spec, dict) or not required <= set(space_spec) or any(not space_spec[k] for k in required):
        raise ContractError("Full feature specification required")
    if space_spec["dimension"] != 256 or space_spec["pooling"] != "query256_l2_equal_view_v5":
        raise ContractError("Expected query256_l2_equal_view_v5 specification")
    sid = space_spec["feature_space_id"]
    groups = {str(k): str(v) for k,v in frame_groups.items()}
    accepted, ledger = [], []
    seen = set()
    for supplied in contributions:
        row = deepcopy(supplied)
        if row.get("feature_space_id") != sid:
            raise ContractError("FEATURE_SPACE_MISMATCH")
        uid = row.get("entity_uid")
        if not uid or not row.get("detection_uid"):
            raise ContractError("Query contribution requires real entity/detection UID")
        key = (uid, row.get("detection_uid"), row.get("frame_id"), row.get("vector_sha256") or _digest(row.get("values")))
        if key in seen:
            row["selection_state"]="duplicate_vector"
        elif row.get("feature_eligible") is not True:
            row["selection_state"]="ineligible"
        else:
            frame = str(row.get("frame_id"))
            if frame not in groups:
                raise ContractError("Feature frame outside frozen groups")
            vector = _vector(row.get("values"),256)
            if not row.get("observation_id"):
                raise ContractError("Feature contribution needs observation reference")
            for field in ("I","a","mask_in_box"):
                if not isinstance(row.get(field),(int,float)) or not math.isfinite(row[field]):
                    raise ContractError("Feature contribution lacks finite ranking statistic")
            row["frame_id"],row["group_id"]=frame,groups[frame]
            row["_vector"]=vector
            row["selection_state"]="candidate"
            accepted.append(row)
            seen.add(key)
        ledger.append(row)
    by_frame=defaultdict(list)
    for row in accepted:
        by_frame[row["frame_id"]].append(row)
    by_group=defaultdict(list)
    for frame,entries in by_frame.items():
        chosen=sorted(entries,key=lambda r:(-r["I"],-r["a"],-r["mask_in_box"],str(r["entity_uid"])))[0]
        by_group[chosen["group_id"]].append(chosen)
        for row in entries:
            row["selection_state"]="frame_selected" if row is chosen else "frame_not_selected"
    chosen_groups=[]
    for group,entries in sorted(by_group.items()):
        chosen=sorted(entries,key=lambda r:(-r["I"],-r["a"],str(r["frame_id"]),str(r["entity_uid"])))[0]
        chosen_groups.append(chosen)
        for row in entries:
            row["selection_state"]="group_selected" if row is chosen else "group_not_selected"
    public=[{k:v for k,v in row.items() if not k.startswith("_")} for row in ledger]
    provenance={k:deepcopy(space_spec[k]) for k in ("model","weights_sha256","preprocessing","pooling")}
    base={"valid":False,"values":[],"feature_space_id":sid,"dimensions":256,
          "source_observations":[],"provenance":provenance,"feature_space_specification":deepcopy(space_spec),"contributions":public}
    if not chosen_groups:
        return {**base,"reason":"No eligible query view groups"}
    vector=np.mean([r["_vector"]/np.linalg.norm(r["_vector"]) for r in chosen_groups],axis=0,dtype=np.float64)
    norm=np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm<=1e-8:
        return {**base,"reason":"Query mean is nonfinite or near zero"}
    output=(vector/norm).astype(np.float32)
    if not np.isfinite(output).all() or np.linalg.norm(output)<=1e-8:
        return {**base,"reason":"Float32 query output invalid"}
    return {**base,"valid":True,"values":output.tolist(),"reason":None,
            "source_observations":[r["observation_id"] for r in chosen_groups],
            "selected_entity_uids":[r["entity_uid"] for r in chosen_groups],
            "selected_group_ids":[r["group_id"] for r in chosen_groups]}


def project_native_attributes(bundle, visual_by_region, text_by_name, profile):
    """Pure projection to existing native visual/text modalities only.

    Text vectors must already be genuinely encoded by an explicit runner.
    Missing query never falls back to ROI. All regions are retained.
    """
    if profile.get("profile_id") != "native_query256_name384_v5":
        raise ContractError("Unexpected native profile")
    visual_space, text_space = profile.get("visual_space_id"), profile.get("text_space_id")
    if not visual_space or not text_space or visual_space == text_space:
        raise ContractError("Native profile must choose two explicit feature spaces")
    semantics,features={},{}
    for rid,region in bundle["regions"].items():
        status=region["name_status"]
        predicted=status=="supported_region_prediction"
        native_status="predicted" if predicted else "ambiguous" if status in {"provisional","ambiguous"} else "unknown"
        semantics[rid]={"name":region["name"] if predicted else "unknown","name_status":native_status,
                        "provider":"RealSG_v5_region_evidence","evidence_refs":region["evidence_refs"],
                        "positive_evidence_refs":region["positive_evidence_refs"],
                        "conflict_evidence_refs":region["conflict_evidence_refs"],
                        "reason":"v5 region category evidence; physical whole unresolved",
                        "v5_name_status":status,"tentative_name":region["name"] if status=="provisional" else None,
                        "review_required":region["review_required"]}
        visual=deepcopy(visual_by_region.get(rid) or {"valid":False,"values":[],"reason":"No eligible actual query"})
        visual.setdefault("feature_space_id",visual_space)
        if visual.get("feature_space_id")!=visual_space:
            raise ContractError("FEATURE_SPACE_MISMATCH: native visual")
        visual.setdefault("source_observations",[])
        if visual.get("valid"):
            _vector(visual.get("values"),256)
        elif visual.get("values",[])!=[]:
            raise ContractError("Invalid native feature must have empty values")
        text={"valid":False,"values":[],"reason":"Native text requires a supported region name",
              "feature_space_id":text_space,"source_observations":[]}
        if predicted:
            supplied=text_by_name.get(region["name"])
            if supplied is not None:
                text=deepcopy(supplied)
                if text.get("feature_space_id")!=text_space:
                    raise ContractError("FEATURE_SPACE_MISMATCH: native text")
                if text.get("valid"):
                    _vector(text.get("values"),384)
                    text["source_observations"]=region["positive_evidence_refs"]
                elif text.get("values",[])!=[]:
                    raise ContractError("Invalid native text must have empty values")
        features[rid]={"visual":visual,"text":text}
    return {"semantics":semantics,"features":features,"profile":deepcopy(profile),
            "feature_registry":deepcopy(profile.get("feature_registry",{}))}
