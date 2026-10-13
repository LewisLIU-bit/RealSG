"""Pure v2 completed-original index consumer; pending inputs never become AP."""
import sys
from pathlib import Path

from continue_coherent_cycle import PendingIndependentInterface, read, record, verified


def completed_v2_frames(job, frame_ids):
    entry = job["independent"]
    frontend = verified(entry["v2_reader"]).parent
    sys.path.insert(0, str(frontend))
    import cache_fullshape_v2 as reader
    import entity_cache as base
    import entity_cache_v2 as cache
    if Path(reader.__file__).resolve() != verified(entry["v2_reader"]).resolve():
        raise ValueError("Loaded v2 index consumer escaped its signed source")
    capture = reader.read_capture(verified(entry["capture"]))
    expected = [frame["frame_id"] for frame in capture["frames"]]
    if expected != frame_ids or capture["manifest"] != job["core"]["manifest"]:
        raise ValueError("V2 scope differs from the exact ordered original core capture")
    candidates = list(entry["reusable_v2_rows"])
    candidates.extend(dict(receipt=record(path)) for path in sorted(
        Path(entry["cache_directory"]).glob("attempt_*/frame_*/entities.json")))
    originals = {frame["frame_id"]: frame for frame in capture["frames"]}
    found = {}
    for candidate in candidates:
        binding = candidate["receipt"]
        value = read(verified(binding))
        fid = value.get("frame_id")
        if (value.get("schema") != cache.SCHEMA or value.get("complete") is not True
                or value.get("cache_signature") != base.sha_json(
                    {key: child for key, child in value.items() if key != "cache_signature"})
                or value.get("v1_cache_relabelled") is not False
                or fid not in originals or value.get("original_rgb") != originals[fid]["rgb"]
                or value["model_record"]["model_signature"] != entry["model_signature"]
                or (fid in found and found[fid] != binding)):
            raise ValueError("Foreign, mixed, duplicate or changed v2 original receipt")
        verified(value["data"])
        found[fid] = binding
    index_path = Path(entry["cache_index_path"])
    if not index_path.is_file():
        error = PendingIndependentInterface(len(found), len(set(expected) - set(found)))
        error.args = ("Complete signed uniform v2 original index pending; no partial v2 frames consumed",)
        raise error
    reader.validate_index(index_path)
    index = read(index_path)
    if (index["capture"] != entry["capture"] or index["capture_scope"] != "all_original_frames"
            or index["model_record"]["model_signature"] != entry["model_signature"]
            or [row["frame_id"] for row in index["frames"]] != expected
            or {row["frame_id"]: row["receipt"] for row in index["frames"]} != found):
        raise ValueError("Uniform v2 index changed actual frame provenance or completeness")
    return found, dict(policy="signed_completed_original_frames_missing_unknown", capture=entry["capture"],
                       cache_index=record(index_path), unknown_frames=[], completed_originals=len(found),
                       source_schema="v2", v1_frames_consumed=False, mixed_v1_v2_frames=False)
