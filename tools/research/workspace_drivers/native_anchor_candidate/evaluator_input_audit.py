"""Audit score inputs before importing/calling the pinned independent evaluator.

This closes the completed-build score binding gap without rewriting any score
or changing the primary .50-.90 AP, 5 cm transfer, or segment protocol. It is
an additional input check, not a replacement for the existing completion,
geometry, code, manifest, official evaluator-source, and GT checks.

The pinned wrapper reads every validated track and updated-frame JSON before
selecting graph-node scores. Complete track coverage plus exact graph/track
confidence equality makes its updated-frame score fallback ineffective for
every published graph node. A missing graph confidence may instead be bound
to an unchanged native identity and full track row in an explicitly supplied,
completion-bound pre-arbitration reference. Only the graph's recomputed
position/shape fields are excluded from native identity equality. Updated
files are still signed and checked because the wrapper eagerly parses them.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


PINNED_EVALUATOR_WRAPPER_SHA256 = (
    "0ecbb4fde815af2973acd1f493fee7ab42d777c0c36a5174076dbae22594c64c"
)


class EvaluatorInputAuditError(ValueError):
    """An input is unsuitable for calling the pinned evaluator unchanged."""


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _read_bytes(path):
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise EvaluatorInputAuditError(f"Cannot read required input: {path}") from exc


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise EvaluatorInputAuditError(f"Duplicate JSON object key: {key}")
        value[key] = item
    return value


def _reject_constant(value):
    raise EvaluatorInputAuditError(f"Non-finite JSON constant: {value}")


def _read_signed_json(path):
    path = Path(path).resolve()
    data = _read_bytes(path)
    try:
        # The pinned Linux wrapper uses Path.read_text(), whose inputs are
        # UTF-8 here; accepting JSON's auto-detected UTF-16 byte format would
        # pass an audit for a file that the unchanged wrapper cannot read.
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluatorInputAuditError(f"Invalid JSON input: {path}") from exc
    return value, dict(path=str(path), sha256=_sha_bytes(data))


def _finite_confidence(value, location):
    # Booleans and numeric strings are not declared numeric model scores.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluatorInputAuditError(f"Finite numeric confidence required: {location}")
    try:
        score = float(value)
    except (ValueError, OverflowError) as exc:
        raise EvaluatorInputAuditError(f"Finite numeric confidence required: {location}") from exc
    if not math.isfinite(score):
        raise EvaluatorInputAuditError(f"Finite numeric confidence required: {location}")
    return score


def _fallback_paths(target):
    return sorted((target / "refined_instance").glob("*_updated_instance.json"))


def _semantic_bytes(value):
    """Match the builder's semantic signatures without importing the builder."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _native_node_identity(node):
    # Canonical geometry publication recomputes these two fields. The full
    # current node is still covered by completion.graph_sha256; no score,
    # name, provenance, part, or other identity field is excluded here.
    return {key: value for key, value in node.items() if key not in ("position", "shape")}


def _signed_reference_json(record, location):
    if (not isinstance(record, dict) or set(record) != {"path", "sha256"}
            or not isinstance(record["path"], str) or not record["path"]):
        raise EvaluatorInputAuditError(f"Complete signed score-reference file required: {location}")
    value, actual = _read_signed_json(record["path"])
    if actual["sha256"] != record["sha256"]:
        raise EvaluatorInputAuditError(f"Signed score-reference input changed: {location}")
    return value, actual


def _native_score_reference(path, completion):
    """Read only the receipt and its signed pre-arbitration score/identity files."""
    anchor, anchor_record = _read_signed_json(path)
    if anchor_record["sha256"] != completion.get("anchor_receipt_sha256"):
        raise EvaluatorInputAuditError("Score-reference anchor receipt differs from completed build")
    if (not isinstance(anchor, dict) or anchor.get("complete") is not True
            or anchor.get("independent_original_views") is not True
            or anchor.get("GT_in_construction") is not False):
        raise EvaluatorInputAuditError("Complete signed original-view score-reference receipt required")
    for field in ("dataset", "scene"):
        if field in completion and anchor.get(field) != completion[field]:
            raise EvaluatorInputAuditError(f"Score-reference {field} differs from completed build")
    files = anchor.get("files")
    if not isinstance(files, dict):
        raise EvaluatorInputAuditError("Signed score-reference graph and tracks required")
    graph, graph_record = _signed_reference_json(files.get("graph"), "pre-arbitration graph")
    tracks, tracks_record = _signed_reference_json(files.get("tracks"), "pre-arbitration tracks")
    if (not isinstance(graph, dict) or not isinstance(graph.get("object_nodes"), dict)
            or not isinstance(graph["object_nodes"].get("nodes"), dict)):
        raise EvaluatorInputAuditError("Signed score-reference native node dictionary required")
    nodes = graph["object_nodes"]["nodes"]
    native_keys = anchor.get("native_keys")
    if (not isinstance(native_keys, list)
            or any(not isinstance(key, str) for key in native_keys)
            or len(set(native_keys)) != len(native_keys)
            or native_keys != list(nodes)):
        raise EvaluatorInputAuditError("Signed score-reference native_keys differ from graph rows")
    identity = dict(ordered_native_keys=list(nodes), nodes=nodes,
                    part_nodes=graph.get("part_nodes", {}),
                    part_relations=graph.get("part_relations", []),
                    object_relations=graph.get("object_relations", []),
                    object_identity_aliases=graph.get("object_identity_aliases", {}))
    if _sha_bytes(_semantic_bytes(identity)) != anchor.get("pre_graph_identity_sha256"):
        raise EvaluatorInputAuditError("Signed score-reference graph identity mismatch")
    if (not isinstance(tracks, dict)
            or _sha_bytes(_semantic_bytes(tracks)) != anchor.get("pre_tracks_identity_sha256")):
        raise EvaluatorInputAuditError("Signed score-reference track identity mismatch")
    return dict(nodes=nodes, tracks=tracks, native_keys=set(native_keys),
                anchor=anchor_record, graph=graph_record, tracks_file=tracks_record)


def _all_signed_records(files):
    records = [files[name] for name in
               ("evaluator_wrapper", "completion", "graph", "validated_tracks")]
    return (records + files["updated_frame_confidence_inputs"]
            + files.get("signed_score_reference_inputs", []))


def _check_snapshot_unchanged(receipt, phase="during score audit"):
    """Reject changes to any signed input or the updated-frame inventory."""
    files = receipt["files"]
    for record in _all_signed_records(files):
        if _sha_bytes(_read_bytes(record["path"])) != record["sha256"]:
            raise EvaluatorInputAuditError(f"Input changed {phase}: {record['path']}")
    expected = [record["path"] for record in files["updated_frame_confidence_inputs"]]
    current = [str(path.resolve()) for path in _fallback_paths(Path(receipt["target"]))]
    if current != expected:
        raise EvaluatorInputAuditError(f"Updated-frame input inventory changed {phase}")


def audit_completed_evaluator_inputs(target, evaluator_wrapper, *, positive_anchor_receipt=None):
    """Return a signed-input receipt or fail closed; never import the evaluator.

    Every explicit graph score must be a finite JSON number, bound by the
    completion's graph hash, and exactly equal after float conversion to its
    validated track score. An absent graph score requires the optional signed
    reference: unchanged native graph identity (excluding only recomputed
    position/shape) and full track row, bound through the completed build's
    anchor receipt hash. There is no score repair or
    frame-score fallback; the unchanged wrapper uses current track scores.
    Extra validated tracks are allowed but must also have readable finite
    confidences because the pinned wrapper eagerly converts all track rows.
    """
    target = Path(target).resolve()
    wrapper = Path(evaluator_wrapper).resolve()
    wrapper_digest = _sha_bytes(_read_bytes(wrapper))
    if wrapper_digest != PINNED_EVALUATOR_WRAPPER_SHA256:
        raise EvaluatorInputAuditError("Pinned evaluator wrapper SHA256 mismatch")

    completion, completion_record = _read_signed_json(target / "research_completion.json")
    if not isinstance(completion, dict) or completion.get("complete") is not True:
        raise EvaluatorInputAuditError("Completed build receipt required before score audit")
    graph, graph_record = _read_signed_json(target / "topology_map.json")
    if graph_record["sha256"] != completion.get("graph_sha256"):
        raise EvaluatorInputAuditError("Graph changed after completed build")
    if not isinstance(graph, dict) or not isinstance(graph.get("object_nodes"), dict):
        raise EvaluatorInputAuditError("Graph object_nodes dictionary required")
    nodes = graph["object_nodes"].get("nodes")
    if not isinstance(nodes, dict):
        raise EvaluatorInputAuditError("Graph node dictionary required")

    tracks, tracks_record = _read_signed_json(target / "validated_object_tracks.json")
    if not isinstance(tracks, dict):
        raise EvaluatorInputAuditError("Validated track dictionary required; fallback is forbidden")
    track_scores = {}
    for key, track in tracks.items():
        if not isinstance(track, dict) or "confidence" not in track:
            raise EvaluatorInputAuditError(f"Validated track confidence required: {key}")
        track_scores[key] = _finite_confidence(track["confidence"], f"validated track {key}")

    reference = (_native_score_reference(positive_anchor_receipt, completion)
                 if positive_anchor_receipt is not None else None)
    node_origins = {}
    explicit_scores = 0
    for key, node in nodes.items():
        if not isinstance(node, dict):
            raise EvaluatorInputAuditError(f"Graph node confidence required: {key}")
        if key not in track_scores:
            raise EvaluatorInputAuditError(f"Validated track coverage missing graph node: {key}")
        if "confidence" in node:
            graph_score = _finite_confidence(node["confidence"], f"graph node {key}")
            if track_scores[key] != graph_score:
                raise EvaluatorInputAuditError(f"Graph/validated track confidence mismatch: {key}")
            explicit_scores += 1
            node_origins[key] = dict(origin="completed_graph_and_validated_track",
                                     effective_score=track_scores[key])
            continue
        if reference is None:
            raise EvaluatorInputAuditError(f"Graph node confidence required: {key}")
        if key not in reference["native_keys"]:
            raise EvaluatorInputAuditError(f"Missing-confidence node is not a signed native identity: {key}")
        signed_node = reference["nodes"][key]
        if (not isinstance(signed_node, dict)
                or _semantic_bytes(_native_node_identity(node))
                != _semantic_bytes(_native_node_identity(signed_node))):
            raise EvaluatorInputAuditError(f"Missing-confidence native graph identity changed: {key}")
        signed_track = reference["tracks"].get(key)
        if not isinstance(signed_track, dict) or "confidence" not in signed_track:
            raise EvaluatorInputAuditError(f"Signed native track confidence required: {key}")
        _finite_confidence(signed_track["confidence"], f"signed native track {key}")
        if _semantic_bytes(tracks[key]) != _semantic_bytes(signed_track):
            raise EvaluatorInputAuditError(f"Missing-confidence native full track row changed: {key}")
        node_origins[key] = dict(
            origin="signed_pre_arbitration_native_track", effective_score=track_scores[key],
            native_key=key, anchor_receipt_sha256=reference["anchor"]["sha256"],
            reference_graph_sha256=reference["graph"]["sha256"],
            reference_tracks_sha256=reference["tracks_file"]["sha256"],
            reference_graph_node_sha256=_sha_bytes(_semantic_bytes(signed_node)),
            current_graph_node_sha256=_sha_bytes(_semantic_bytes(node)),
            native_identity_sha256=_sha_bytes(_semantic_bytes(_native_node_identity(node))),
            native_graph_identity_excluded_fields=["position", "shape"],
            reference_track_row_sha256=_sha_bytes(_semantic_bytes(signed_track)))

    frame_records = []
    frame_rows = 0
    for path in _fallback_paths(target):
        rows, record = _read_signed_json(path)
        if not isinstance(rows, list):
            raise EvaluatorInputAuditError(f"Updated-frame record list required: {path}")
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or "instance_id" not in row:
                raise EvaluatorInputAuditError(f"Updated-frame instance_id required: {path}:{index}")
            _finite_confidence(row.get("confidence", 0), f"updated frame {path.name}:{index}")
        frame_rows += len(rows)
        frame_records.append(record)

    reference_records = ([reference[name] for name in ("anchor", "graph", "tracks_file")]
                         if reference else [])
    score_inputs = dict(graph_sha256=graph_record["sha256"],
                        validated_tracks_sha256=tracks_record["sha256"],
                        signed_score_reference_inputs=[r["sha256"] for r in reference_records],
                        node_score_origins=node_origins,
                        updated_frame_inputs=[dict(name=Path(r["path"]).name, sha256=r["sha256"])
                                              for r in frame_records])
    bundle = json.dumps(score_inputs, sort_keys=True, separators=(",", ":"),
                        allow_nan=False).encode("utf-8")
    receipt = dict(
        schema_version=2, complete=True,
        audit="completed_native_anchor_evaluator_score_inputs", target=str(target),
        evaluator_wrapper_expected_sha256=PINNED_EVALUATOR_WRAPPER_SHA256,
        score_inputs_sha256=_sha_bytes(bundle),
        validated_tracks_sha256=tracks_record["sha256"],
        files=dict(evaluator_wrapper=dict(path=str(wrapper), sha256=wrapper_digest),
                   completion=completion_record, graph=graph_record,
                   validated_tracks=tracks_record,
                   signed_score_reference_inputs=reference_records,
                   updated_frame_confidence_inputs=frame_records),
        score_contract=dict(
            graph_nodes=len(nodes), validated_tracks=len(tracks),
            extra_validated_tracks=len(set(tracks) - set(nodes)),
            updated_frame_rows=frame_rows, complete_graph_node_track_coverage=True,
            graph_nodes_with_explicit_confidence=explicit_scores,
            graph_nodes_with_signed_native_reference=len(nodes) - explicit_scores,
            explicit_graph_track_confidences_equal=True,
            graph_track_confidences_equal=explicit_scores == len(nodes),
            node_score_origins=node_origins,
            comparison="exact numeric equality after pinned-wrapper float conversion; no tolerance",
            signed_native_reference_enabled=reference is not None,
            native_reference_comparison="exact canonical JSON native identity excluding only graph position/shape, plus exact full track row",
            effective_score_source="validated_object_tracks.json",
            updated_frame_fallback_can_affect_graph_node_scores=False,
            scores_rewritten=False),
        GT_read=False, evaluator_called_by_audit=False, primary_protocol_changed=False,
        limitations=[
            "Additional score-input audit only; existing completion, geometry, code, manifest, official source and GT checks remain required.",
            "Explicit graph-score equality alone does not authenticate historical track contents; missing graph scores require signed native identity equality excluding only recomputed position/shape, and an unchanged full track row.",
            "audit_then_invoke rechecks signed files and frame inventory immediately before and after its callback; a standalone audit does not guard a later call.",
            "No filesystem lock is held: transient changes restored between checks, or changes after an input's last individual check, may escape detection.",
            "A passing audit is not an AP result or an algorithm improvement.",
        ])
    _check_snapshot_unchanged(receipt)
    return receipt


def audit_then_invoke(target, evaluator_wrapper, evaluator_call, *, positive_anchor_receipt=None):
    """Audit and guard a zero-argument callback; return (result, receipt).

    The callback is where the caller imports and runs the unchanged evaluator.
    Signed files and the updated-frame inventory are rechecked immediately
    before invocation and after normal callback completion. A changed input
    rejects the callback's result before it can be returned. Keep invocation
    immediate and retain the receipt beside the evaluation result. Publish
    the returned result only after this function succeeds; callback side
    effects cannot be rolled back by the audit.
    """
    receipt = audit_completed_evaluator_inputs(
        target, evaluator_wrapper, positive_anchor_receipt=positive_anchor_receipt)
    _check_snapshot_unchanged(receipt, "immediately before evaluator callback")
    result = evaluator_call()
    _check_snapshot_unchanged(receipt, "after evaluator callback")
    receipt["invocation_guard"] = dict(
        signed_inputs_rechecked_before_callback=True,
        signed_inputs_rechecked_after_callback=True,
        updated_frame_inventory_rechecked=True,
        result_released_only_after_checks=True)
    return result, receipt


def write_audit_receipt(receipt, path):
    """Persist a separate receipt without replacing any audited score input."""
    path = Path(path).resolve()
    files = receipt["files"]
    protected = {Path(record["path"]).resolve() for record in _all_signed_records(files)}
    if path in protected:
        raise EvaluatorInputAuditError("Audit receipt must not replace an audited input")
    serialized = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise EvaluatorInputAuditError("Existing audit receipt differs; preserve it for review")
        return
    path.write_text(serialized, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--evaluator-wrapper", required=True, type=Path)
    parser.add_argument("--positive-anchor-receipt", type=Path,
                        help="Optional completion-bound pre-arbitration native score reference")
    parser.add_argument("--receipt", type=Path,
                        help="Optional separate receipt file; existing differing receipt is preserved")
    args = parser.parse_args()
    receipt = audit_completed_evaluator_inputs(
        args.target, args.evaluator_wrapper, positive_anchor_receipt=args.positive_anchor_receipt)
    if args.receipt:
        write_audit_receipt(receipt, args.receipt)
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
