"""Bind legacy evaluation metadata to an ACTUAL completed coherent replay.

Creates no prediction, confidence, geometry, GT, AP or historical v19 record.
The unchanged 010 wrapper reads this JSON under a legacy field name only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(record):
    path = Path(record["path"])
    if not path.is_absolute() or sha(path) != record["sha256"]:
        raise ValueError("Completed construction artifact changed")
    return path


def publish(target, *, expected_algorithm):
    target = Path(target).resolve()
    completion_path = target / "research_completion.json"
    completion_record = dict(path=str(completion_path), sha256=sha(completion_path))
    completion = json.loads(completion_path.read_text())
    if (not isinstance(expected_algorithm, str) or not expected_algorithm
            or completion.get("complete") is not True or completion.get("algorithm") != expected_algorithm
            or completion.get("full_pipeline_from_cached_masks") is not True
            or completion.get("GT_in_construction") is not False or completion.get("new_API_calls") != 0
            or completion.get("training") is not False or completion.get("target") != str(target)):
        raise ValueError("Actual completed coherent point-cloud/graph replay required")
    spec_path = target / "bundle_publication_proof.json"
    proof = json.loads(spec_path.read_text())
    if proof.get("complete") is not True or proof.get("algorithm") != expected_algorithm:
        raise ValueError("Final publication algorithm differs from the signed completed policy")
    context_record = proof["context_spec"]
    verify(context_record)
    if context_record["sha256"] != completion["context_spec_sha256"]:
        raise ValueError("Final publication differs from the completed construction declaration")
    files = completion["files"]
    for record in files.values():
        verify(record)
    if (files["graph"]["sha256"] != completion["graph_sha256"]
            or files["tracks"]["sha256"] != completion["tracks_sha256"]
            or files["geometry"]["sha256"] != completion["geometry_sha256"]):
        raise ValueError("Effective score/graph/cloud sources differ from completion")
    for name in ["instance_cloud_cleaned.ply", "topology_map_observed.json"]:
        if name not in files:
            raise ValueError("Both original-protocol measured publication artifacts are required")
    data = dict(schema="eviscene.coherent_construction_publication.v1", complete=True,
                algorithm=completion["algorithm"], dataset=completion["dataset"], scene=completion["scene"],
                completion=completion_record, completion_sha256=completion_record["sha256"],
                context_spec=context_record, files=files,
                source=completion["source"], source_request_fingerprint=completion["source_request_fingerprint"],
                source_frontend_files_sha256=completion["source_frontend_files_sha256"],
                runtime_sources=completion["runtime_sources"],
                full_cached_point_cloud_and_scene_graph=True, GT_used=False, new_API_calls=0, training=False,
                AP_computed=False, formal_default="v19", candidate_promoted=False,
                legacy_wrapper_metadata_field="historical_construction",
                metadata_describes_current_coherent_replay=True, historical_v19_record_fabricated=False,
                publisher=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)))
    # Verify before serialization as well: a source mutation must never be
    # normalized into an apparently valid historical compatibility file.
    verify(completion_record)
    verify(context_record)
    for record in files.values():
        verify(record)
    path = target / "gpt_comparison.json"
    serialized = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != serialized:
        raise FileExistsError("Existing construction metadata differs; preserve it for audit")
    if not path.exists():
        with path.open("x") as stream:
            stream.write(serialized)
    return dict(path=str(path), sha256=sha(path), completion_sha256=completion_record["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--expected-algorithm", required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.target, expected_algorithm=args.expected_algorithm)))


if __name__ == "__main__":
    main()
