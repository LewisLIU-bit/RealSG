"""Interchange contract for new instance-segmentation frontends.

Source rows belong to an immutable, hashed geometry table. They are never
interpreted as raw pixels unless the source explicitly supplies that mapping.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import json
import math

import numpy as np

from .graph_contract import ContractError, load_json, sha256_file

FRONTEND_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class OwnershipPolicy:
    min_score: float = 0.0
    overlap_margin: float = 0.05
    min_points: int = 1
    tie_tolerance: float = 1e-12

    def validate(self):
        if (not math.isfinite(self.min_score)
                or not math.isfinite(self.overlap_margin) or self.overlap_margin <= 0
                or not math.isfinite(self.tie_tolerance) or self.tie_tolerance < 0
                or isinstance(self.min_points, bool) or not isinstance(self.min_points, int)
                or self.min_points < 1):
            raise ContractError("Invalid ownership policy")


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    point_indices: np.ndarray
    score: float
    provider: dict
    metadata: dict


@dataclass(frozen=True)
class FrontendResult:
    metadata: dict
    points: np.ndarray
    colors: np.ndarray
    source_arrays: dict
    proposals: tuple[Proposal, ...]
    assets: tuple[dict, ...]
    manifest: dict


def canonical_bytes(value):
    try:
        return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False) + "\n").encode()
    except (TypeError, ValueError) as error:
        raise ContractError(f"Noncanonical JSON input: {error}") from error


def json_sha(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _asset(record, base, role):
    if isinstance(record, str):
        record = {"path": record}
    if not isinstance(record, dict) or not isinstance(record.get("path"), str):
        raise ContractError(f"{role} needs a path")
    path = Path(record["path"]).expanduser()
    path = (base / path).resolve(strict=True) if not path.is_absolute() else path.resolve(strict=True)
    if not path.is_file():
        raise ContractError(f"Not a file: {path}")
    digest = sha256_file(path)
    if record.get("sha256") is not None and record["sha256"] != digest:
        raise ContractError(f"Source hash mismatch: {path}")
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size,
            "role": record.get("role", role)}


def verify_assets(assets):
    for record in assets:
        path = Path(record["path"])
        if not path.is_file() or sha256_file(path) != record["sha256"]:
            raise ContractError(f"Changed or missing input: {path}")


def load_frontend_result(manifest) -> FrontendResult:
    """Read a version-1 interchange manifest and verify every declared asset."""
    if isinstance(manifest, (str, Path)):
        path = Path(manifest).expanduser().resolve(strict=True)
        value = load_json(path)
        base = path.parent
        manifest_asset = _asset(str(path), base, "frontend_manifest")
    else:
        value = copy.deepcopy(manifest)
        base = Path.cwd()
        manifest_asset = None
    if not isinstance(value, dict) or value.get("schema_version") != FRONTEND_SCHEMA_VERSION:
        raise ContractError("Expected frontend manifest schema_version=1")
    meta = value.get("metadata")
    if not isinstance(meta, dict):
        raise ContractError("Missing frontend metadata")
    for field in ("dataset", "scan_id", "frontend", "run_id", "coordinate_frame"):
        if not isinstance(meta.get(field), str) or not meta[field].strip():
            raise ContractError(f"Explicit metadata.{field} required")
    if meta.get("length_unit") != "m":
        raise ContractError("Frontend interchange length_unit must be m")
    if meta.get("GT_used_for_generation") is not False:
        raise ContractError("Explicit GT_used_for_generation=false required")
    canonical_bytes(meta)
    asset = _asset(value.get("source_geometry"), base, "source_geometry")
    assets = [asset]
    if manifest_asset:
        assets.append(manifest_asset)
    source_assets = meta.get("source_assets", [])
    if not isinstance(source_assets, list):
        raise ContractError("source_assets must be a list")
    assets.extend(_asset(a, base, "source_input") for a in source_assets)
    try:
        with np.load(asset["path"], allow_pickle=False) as source:
            arrays = {key: np.array(source[key], copy=True) for key in source.files}
    except (OSError, ValueError, KeyError) as error:
        raise ContractError(f"Invalid source NPZ: {error}") from error
    if any(a.dtype.hasobject for a in arrays.values()):
        raise ContractError("Object arrays are forbidden")
    points = arrays.get("points")
    colors = arrays.get("colors")
    if (points is None or points.ndim != 2 or points.shape[1] != 3
            or len(points) == 0 or points.dtype.kind not in "fiu"
            or not np.isfinite(points).all()):
        raise ContractError("points must be finite nonempty numeric Nx3")
    if colors is None or colors.dtype != np.uint8 or colors.shape != points.shape:
        raise ContractError("colors must be uint8 Nx3 source RGB")
    n = len(points)
    if "source_row_id" in arrays:
        rows = arrays["source_row_id"]
        if rows.shape != (n,) or rows.dtype.kind not in "iu" or len(np.unique(rows)) != n:
            raise ContractError("source_row_id must contain N unique integer keys")
    else:
        arrays["source_row_id"] = np.arange(n, dtype=np.int64)
    index_arrays = {}
    if value.get("proposal_indices") is not None:
        index_asset = _asset(value["proposal_indices"], base, "proposal_indices")
        assets.append(index_asset)
        with np.load(index_asset["path"], allow_pickle=False) as index_file:
            index_arrays = {key: np.array(index_file[key], copy=True) for key in index_file.files}
    records = value.get("proposals")
    if not isinstance(records, list) or not records:
        raise ContractError("A nonempty proposals list is required")
    proposals = []
    seen = set()
    for record in records:
        pid = record.get("proposal_id")
        if not isinstance(pid, str) or not pid or pid in seen:
            raise ContractError("Proposal IDs must be unique nonempty strings")
        seen.add(pid)
        if "point_indices" in record:
            indices = np.asarray(record["point_indices"])
        else:
            key = record.get("indices_key")
            if key not in index_arrays:
                raise ContractError(f"Missing proposal indices: {pid}")
            indices = index_arrays[key]
        if (indices.ndim != 1 or indices.dtype.kind not in "iu"
                or len(indices) == 0 or np.any(indices < 0) or np.any(indices >= n)
                or len(np.unique(indices)) != len(indices)):
            raise ContractError(f"Invalid or duplicated source row indices: {pid}")
        score = record.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ContractError(f"Finite proposal score required: {pid}")
        provider = record.get("provider")
        if not isinstance(provider, dict) or not provider:
            raise ContractError(f"Proposal provider/provenance required: {pid}")
        canonical_bytes(provider)
        proposal_meta = record.get("metadata", {})
        if not isinstance(proposal_meta, dict):
            raise ContractError(f"Proposal metadata must be an object: {pid}")
        canonical_bytes(proposal_meta)
        proposals.append(Proposal(pid, np.sort(indices.astype(np.int64)), float(score),
                                  provider, proposal_meta))
    # Input ordering must not silently decide IDs or ownership.
    proposals.sort(key=lambda p: p.proposal_id)
    # Preserve the primary role when metadata repeats the geometry as input.
    unique_assets = {}
    for item in assets:
        unique_assets.setdefault(item["path"], item)
    return FrontendResult(copy.deepcopy(meta), np.asarray(points, dtype=np.float64),
                          np.array(colors, copy=True), arrays, tuple(proposals),
                          tuple(unique_assets[key] for key in sorted(unique_assets)), value)


def resolve_ownership(result: FrontendResult, policy=OwnershipPolicy()):
    """Preserve raw proposals; resolve only one explicitly declared object cut.

    An overlap needs a unique top score and positive frozen margin. Unresolved
    rows remain residual. Scores are provider scores, not calibrated probability.
    No depth evidence or semantic identity is invented by this generic policy.
    """
    policy.validate()
    n = len(result.points)
    first = np.full(n, -np.inf)
    second = np.full(n, -np.inf)
    winner = np.full(n, -1, dtype=np.int64)
    count = np.zeros(n, dtype=np.int32)
    eligible = []
    for j, proposal in enumerate(result.proposals):
        if proposal.score < policy.min_score or len(proposal.point_indices) < policy.min_points:
            eligible.append(False)
            continue
        eligible.append(True)
        idx = proposal.point_indices
        count[idx] += 1
        greater = proposal.score > first[idx]
        second[idx] = np.where(greater, first[idx], np.maximum(second[idx], proposal.score))
        winner[idx] = np.where(greater, j, winner[idx])
        first[idx] = np.maximum(first[idx], proposal.score)
    good = (count == 1)
    overlap = count > 1
    margin = np.zeros(n)
    margin[overlap] = first[overlap] - second[overlap]
    good[overlap] = ((margin[overlap] >= policy.overlap_margin)
                     & (margin[overlap] > policy.tie_tolerance))
    winner[~good] = -1
    # A proposal reduced below the frozen support floor is rejected without
    # reallocating its rows to a weaker competitor.
    rejected = []
    for j, proposal in enumerate(result.proposals):
        if np.count_nonzero(winner == j) < policy.min_points:
            winner[winner == j] = -1
            rejected.append(proposal.proposal_id)
    owner = np.zeros(n, dtype=np.int64)
    idmap = {}
    for j, proposal in enumerate(result.proposals):
        rows = winner == j
        if rows.any():
            local_id = len(idmap) + 1
            if local_id >= 255**3:
                raise ContractError("Too many native IDs")
            idmap[proposal.proposal_id] = str(local_id)
            owner[rows] = local_id
    audit = {"policy": {"name": "highest_score_unique_else_residual_v1",
                         **policy.__dict__},
             "source_count": n, "assigned_count": int(np.count_nonzero(owner)),
             "residual_count": int(np.count_nonzero(owner == 0)),
             "overlap_row_count": int(overlap.sum()),
             "unresolved_overlap_row_count": int(np.count_nonzero(overlap & (owner == 0))),
             "rejected_proposals": rejected,
             "limitations": ["Provider scores need not be calibrated across proposals.",
                             "This policy does not infer mask identity or depth consistency.",
                             "Physical parent/part cuts must be exported separately."]}
    return owner, idmap, audit
