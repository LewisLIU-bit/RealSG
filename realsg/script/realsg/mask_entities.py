"""Typed, CPU-only validation of AMG and named 2D mask assets.

Validation never loads a model. Original image coordinates are the common
boundary. AMG requires no external boxes or class prompts; named records cannot pass
as AMG and must carry one stable entity UID for every array row.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

LEGACY_SCHEMA = "realsg_2d_mask_observations_v1"
NAMED_SCHEMA = "realsg_mask_entities_v1"


PACKED_MASKS = "packed_masks_v1"


def _mask_width(value, shape, dtype):
    if value.ndim != 0 or value.dtype.kind not in 'iu':
        raise ValueError("Invalid packed mask width")
    width = int(value)
    if (len(shape) != 3 or dtype != np.uint8 or width <= 0 or shape[1] <= 0
            or shape[2] != (width + 7) // 8):
        raise ValueError("Invalid packed mask dimensions or dtype")
    return width


def unpack_masks(bits, width):
    """Each scanline ends with zero padding, most significant bit first."""
    if width % 8 and np.any(bits[..., -1] & ((1 << (8 - width % 8)) - 1)):
        raise ValueError("Nonzero packed mask padding")
    return np.unpackbits(bits, axis=-1, count=width, bitorder='big').view(bool)


def read_masks(data):
    """Decode new AMG archives and preserve legacy dense or named mask arrays."""
    if PACKED_MASKS not in data.files:
        return data['masks']
    if ('masks' in data.files or data.files.count(PACKED_MASKS) != 1
            or data.files.count('mask_width') != 1):
        raise ValueError("Ambiguous packed mask archive")
    bits = data[PACKED_MASKS]
    width = _mask_width(data['mask_width'], bits.shape, bits.dtype)
    if not bits.flags.c_contiguous:
        raise ValueError("Expected row-major packed masks")
    return unpack_masks(bits, width)


@contextmanager
def mask_stream(archive):
    """Open an NPZ mask member, reporting logical K,H,W and decoded dtype."""
    members = archive.namelist()
    packed = PACKED_MASKS + '.npy' in members
    name = PACKED_MASKS + '.npy' if packed else 'masks.npy'
    if members.count(name) != 1 or (packed and 'masks.npy' in members):
        raise ValueError("Missing or ambiguous mask array")
    with archive.open(name) as stream:
        version = np.lib.format.read_magic(stream)
        shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
        if len(shape) != 3 or dtype.hasobject or any(v < 0 for v in shape):
            raise ValueError("Invalid mask array header")
        n, h, w = shape
        if archive.getinfo(name).file_size - stream.tell() != n*h*w*dtype.itemsize:
            raise ValueError("Mask archive size mismatch")
        if packed:
            if fortran or members.count('mask_width.npy') != 1:
                raise ValueError("Invalid packed mask layout")
            with archive.open('mask_width.npy') as src:
                width = _mask_width(np.lib.format.read_array(src, allow_pickle=False), shape, dtype)
            shape, dtype = (n, h, width), np.dtype(bool)
        yield stream, shape, fortran, dtype, packed


def read_mask_block(stream, count, height, width, dtype, packed):
    """Read a bounded block of row-major planes from mask_stream."""
    columns = (width + 7) // 8 if packed else width
    storage = np.dtype(np.uint8) if packed else dtype
    size = count * height * columns * storage.itemsize
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError("Truncated mask block")
    block = np.frombuffer(raw, dtype=storage).reshape(count, height, columns)
    return unpack_masks(block, width) if packed else block


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(value):
    if isinstance(value, dict):
        return value, None
    path = Path(value).expanduser().resolve(strict=True)
    return json.loads(path.read_text()), path


def _asset(value):
    if not isinstance(value, dict) or not isinstance(value.get("path"), str):
        raise ValueError("An asset requires explicit path and sha256")
    path = Path(value["path"]).expanduser().resolve(strict=True)
    digest = value.get("sha256")
    if (not isinstance(digest, str) or len(digest) != 64 or _sha(path) != digest):
        raise ValueError("Asset SHA mismatch: " + str(path))
    return path


def _nested_assets(value):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            _asset(value)
        for item in value.values():
            _nested_assets(item)
    elif isinstance(value, list):
        for item in value:
            _nested_assets(item)


def make_mask_uid(run_id, frame_id, rgb_sha256, provider, original_index, mask):
    """Bind a UID to the exact binary row, frame RGB, provider and run."""
    values = np.ascontiguousarray(np.asarray(mask, dtype=bool))
    identity = {"run_id": str(run_id), "frame_id": str(frame_id),
                "rgb_sha256": str(rgb_sha256), "provider": provider,
                "original_index": int(original_index), "shape": list(values.shape),
                "binary_mask_sha256": hashlib.sha256(values.tobytes()).hexdigest()}
    raw = json.dumps(identity, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    return "mask_" + hashlib.sha256(raw).hexdigest()


def ensure_mask_uids(row, manifest):
    """Return named UIDs or deterministic UIDs for immutable legacy AMG rows."""
    entities = row.get("entities")
    if entities is not None:
        if not isinstance(entities, list):
            raise ValueError("entities must be a list")
        uids = [entity.get("mask_uid") for entity in entities]
        if any(not isinstance(uid, str) or not uid or uid == "0" for uid in uids):
            raise ValueError("Every mask entity needs a nonbackground mask_uid")
        if len(set(uids)) != len(uids):
            raise ValueError("Duplicate mask_uid")
        return uids
    if manifest.get("schema") != LEGACY_SCHEMA:
        raise ValueError("Named mask rows require entities")
    _asset({"path": row["mask_path"], "sha256": row["mask_sha256"]})
    with np.load(row["mask_path"], allow_pickle=False) as data:
        masks = read_masks(data)
        run = manifest.get("run_id", manifest.get("policy", {}).get("source_manifest_sha256", "legacy"))
        return [make_mask_uid(run, row["frame_id"], row["rgb_sha256"],
                              manifest["provider"], index, mask)
                for index, mask in enumerate(masks)]


def _frames(rows, kind):
    if not isinstance(rows, list) or not rows:
        raise ValueError(kind + " frames must be a nonempty list")
    ids = [row.get("frame_id") if isinstance(row, dict) else None for row in rows]
    if any(not isinstance(fid, str) or not fid for fid in ids) or len(set(ids)) != len(ids):
        raise ValueError(kind + " frame IDs must be unique nonempty strings")
    return dict(zip(ids, rows))


def validate_mask_manifest(path, source, *, allow_named=True):
    """Validate all source and mask assets, then return the original manifest.

    Legacy caches may reference a coarser source manifest: exact frame/RGB binding
    is checked against the supplied source; its geometry SHA is always validated.
    Named providers additionally bind the exact current source manifest SHA.
    """
    manifest, manifest_path = _load(path)
    source, source_path = _load(source)
    if (source.get("GT_used") is not False or source.get("v19_used") is not False):
        raise ValueError("Source must explicitly declare no GT and no v19")
    for rec in [source["source_geometry"], source["raw_measurements"], *source.get("source_assets", [])]:
        _asset(rec)
    if (manifest.get("GT_used") is not False or manifest.get("v19_used") is not False
            or manifest.get("complete_for_selected_source") is not True):
        raise ValueError("Masks must be complete, no GT and no v19")
    schema = manifest.get("schema")
    policy = manifest.get("policy", {})
    if schema == LEGACY_SCHEMA:
        if (manifest.get("text_prompt_used") is not False
                or policy.get("class_prompts", "missing") is not None
                or policy.get("box_prompts", "missing") is not None):
            raise ValueError("AMG masks must have no external class or box prompts")
    elif schema == NAMED_SCHEMA and allow_named:
        if manifest.get("text_prompt_used") is not True:
            raise ValueError("Named masks must explicitly declare text prompts")
        declared = policy.get("source_manifest_sha256", manifest.get("source_manifest_sha256"))
        reference = manifest.get("source_manifest")
        if isinstance(reference, dict):
            refpath = _asset(reference)
            declared = reference["sha256"]
        elif isinstance(reference, str):
            refpath = Path(reference).resolve(strict=True)
            if not isinstance(declared, str) or _sha(refpath) != declared:
                raise ValueError("Named source manifest SHA mismatch")
        else:
            raise ValueError("Named provider requires source_manifest binding")
        if source_path is not None and _sha(source_path) != declared:
            raise ValueError("Named provider bound to a different source manifest")
        if json.loads(refpath.read_text()) != source:
            raise ValueError("Named provider/source manifest content differs")
    else:
        raise ValueError("Unsupported mask provider schema: " + str(schema))
    if not isinstance(manifest.get("provider"), (str, dict)) or not manifest["provider"]:
        raise ValueError("Explicit mask provider required")
    expected = _frames(source.get("frames"), "Source")
    actual = _frames(manifest.get("frames"), "Mask")
    if set(actual) != set(expected):
        raise ValueError("Mask/source frame sets differ")
    source_assets = {str(Path(a["path"]).resolve()): a["sha256"] for a in source.get("source_assets", [])}
    all_uids = set()
    for fid, row in actual.items():
        frame = expected[fid]
        rgb = Path(frame["rgb"]).resolve(strict=True)
        if str(rgb) not in source_assets:
            raise ValueError("Source RGB is not asset-bound: " + str(rgb))
        if Path(row["rgb"]).resolve(strict=True) != rgb:
            raise ValueError("Mask/source RGB paths differ")
        _asset({"path": str(rgb), "sha256": row["rgb_sha256"]})
        if row["rgb_sha256"] != source_assets[str(rgb)]:
            raise ValueError("Mask/source RGB SHA differs")
        with Image.open(rgb) as image:
            width, height = image.size
        if frame.get("rgb_shape") not in ([height, width], [height, width, 3]):
            raise ValueError("Source RGB shape differs from real image")
        if row.get("width", width) != width or row.get("height", height) != height:
            raise ValueError("Mask manifest image dimensions differ")
        _asset({"path": row["mask_path"], "sha256": row["mask_sha256"]})
        with np.load(row["mask_path"], allow_pickle=False) as data:
            masks, scores = read_masks(data), data["scores"]
            if (masks.ndim != 3 or masks.shape[1:] != (height, width)
                    or masks.dtype.kind not in "biuf" or not np.isfinite(masks).all()
                    or not np.all((masks == 0) | (masks == 1))):
                raise ValueError("masks must be finite binary KxHxW in original RGB pixels")
            count = len(masks)
            # A complete legacy AMG manifest already declares one observation
            # per source frame. Its hashed KxHxW array is therefore sufficient
            # evidence for K=0. Named providers must explicitly mark the state,
            # since an empty entity list can otherwise mean missing metadata.
            allow_empty = (schema == LEGACY_SCHEMA
                           or (schema == NAMED_SCHEMA
                               and manifest.get("allow_empty_frame_observations") is True
                               and row.get("observation_state") == "no_mask_candidates"))
            if count == 0 and not allow_empty:
                raise ValueError("zero masks require explicit allow_empty_frame_observations=true")
            if count == 0 and schema == NAMED_SCHEMA and row.get("observation_state") != "no_mask_candidates":
                raise ValueError("empty mask frame requires observation_state=no_mask_candidates")
            if scores.shape != (count,) or scores.dtype.kind not in "fiu" or not np.isfinite(scores).all():
                raise ValueError("scores must be finite vector matching mask count")
            if row.get("mask_count", count) != count:
                raise ValueError("mask_count mismatch")
        uids = ensure_mask_uids(row, manifest)
        if len(uids) != count or all_uids.intersection(uids):
            raise ValueError("Mask UID count mismatch or duplicate UID across frames")
        all_uids.update(uids)
        if schema == NAMED_SCHEMA:
            entities = row.get("entities")
            if not isinstance(entities, list) or len(entities) != count:
                raise ValueError("Named row entities must match mask array rows")
            for index, entity in enumerate(entities):
                if entity.get("mask_index") != index or entity.get("original_index") != index:
                    raise ValueError("entity mask_index/original_index must equal array row")
                if entity.get("scope") not in (("whole", "surface", "unknown", "part", "mixed", "unresolved") if manifest.get("contract_version") == "v5" else ("whole", "surface", "unknown")):
                    raise ValueError("Part or mixed scope cannot enter object cut")
                if entity.get("status") not in ("candidate", "target_verified", "unknown"):
                    raise ValueError("Invalid entity naming status")
                if not isinstance(entity.get("name"), str) or not entity["name"].strip():
                    raise ValueError("Entity name must be nonempty; use explicit unknown")
                if not entity.get("provider") or not (isinstance(entity.get("detection_uid"), str) or (manifest.get("contract_version") == "v5" and entity.get("detection_uid") is None and entity.get("prompt_kind") == "grid")):
                    raise ValueError("Entity provider and detection_uid required")
                refs = entity.get("evidence_refs")
                if not isinstance(refs, list):
                    raise ValueError("Entity evidence_refs must be a list")
                if entity["status"] == "target_verified" and not refs:
                    raise ValueError("target_verified name requires object evidence")
                if any(not isinstance(ref, dict) or "path" not in ref or "sha256" not in ref for ref in refs):
                    raise ValueError("Entity evidence_refs must bind actual hashed assets")
                _nested_assets(refs)
    # Verify optional model, policy and evidence assets without interpreting text.
    _nested_assets(manifest.get("assets", []))
    return manifest
