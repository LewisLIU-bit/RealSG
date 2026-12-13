"""Proposal-keyed intermediate state; full native geometry is exported only once."""
from pathlib import Path
import json
import numpy as np
from .stage_evidence import asset, save
from .frontend_contract import json_sha, verify_assets

_FIELDS = ("semantics", "features", "observations", "semantic_manifest")


def write_state(root, source_manifest, owner_path):
    root = Path(root)
    record = {"schema": "realsg_intermediate_graph_state_v1",
              "source_manifest": asset(source_manifest), "owner": asset(owner_path),
              **{name: asset(root / (name + ".json")) for name in _FIELDS}}
    save(root / "state.json", record)
    load_state(root)
    return root / "state.json"


def load_state(root):
    root = Path(root)
    path = root / "state.json" if root.is_dir() else root
    record = json.loads(path.read_text())
    if record.get("schema") != "realsg_intermediate_graph_state_v1":
        raise ValueError("Unknown intermediate graph state")
    verify_assets([record[key] for key in ("source_manifest", "owner", *_FIELDS)])
    source = json.loads(Path(record["source_manifest"]["path"]).read_text())
    verify_assets([source["source_geometry"]])
    owner = np.load(record["owner"]["path"], allow_pickle=False)
    with np.load(source["source_geometry"]["path"], allow_pickle=False) as geometry:
        count = len(geometry["points"])
    if owner.ndim != 1 or owner.dtype.kind not in "iu" or np.any(owner < 0) or len(owner) != count:
        raise ValueError("Intermediate owner/source rows differ")
    tables = {name: json.loads(Path(record[name]["path"]).read_text()) for name in _FIELDS}
    ids = {str(int(x)) for x in np.unique(owner) if x > 0}
    if not ids or any(set(tables[name]) != ids for name in _FIELDS[:3]):
        raise ValueError("Intermediate sidecars and owner IDs differ")
    if tables["semantic_manifest"]["owner_partition_sha256"] != json_sha(owner.astype(np.int64).tolist()):
        raise ValueError("Intermediate manifest belongs to another owner")
    observed = set()
    for rid in sorted(ids, key=int):
        rows = tables["observations"][rid]
        refs = {row["observation_id"] for row in rows}
        if len(refs) != len(rows) or refs & observed:
            raise ValueError("Intermediate observation IDs are duplicated")
        observed |= refs
        if any(str(row["proposal_id"]) != rid for row in rows):
            raise ValueError("Intermediate observation belongs to another proposal")
        if not set(tables["semantics"][rid].get("evidence_refs", [])) <= refs:
            raise ValueError("Intermediate semantic evidence is detached")
        for modality in ("visual", "text"):
            feature = tables["features"][rid][modality]
            values = feature.get("values", [])
            if (not feature.get("valid") or len(values) != 384 or not np.isfinite(values).all()
                    or not feature.get("source_observations")
                    or not set(feature["source_observations"]) <= refs):
                raise ValueError("Intermediate feature is missing or detached")
    return {"record": record, "source": source, "owner": owner, **tables}
