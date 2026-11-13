"""Versioned read-only single-scan contract; no identity or geometry inference."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import hashlib
import json

SCHEMA_VERSION = 1


class ContractError(ValueError):
    """A source or bundle cannot support its stated contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ContractError(f'Duplicate JSON key: {key!r}')
            result[key] = value
        return result
    def invalid(value):
        raise ContractError(f'Nonfinite JSON constant: {value}')
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream, object_pairs_hook=pairs, parse_constant=invalid)


def source_uid(dataset: str, scan_id: str, namespace: str, record_id: str) -> str:
    # node_type/name are intentionally excluded: they can be corrected later.
    key = json.dumps([dataset, scan_id, namespace, record_id],
                     ensure_ascii=False, separators=(',', ':'))
    return 'source:' + hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class AssetRef:
    path: str
    sha256: str
    bytes: int
    role: str

    @classmethod
    def capture(cls, path: Path, role: str) -> 'AssetRef':
        path = Path(path).resolve(strict=True)
        if not path.is_file():
            raise ContractError(f'Not a regular asset: {path}')
        return cls(str(path), sha256_file(path), path.stat().st_size, role)

    def verify(self) -> None:
        path = Path(self.path)
        if (not path.is_file() or path.stat().st_size != self.bytes
                or sha256_file(path) != self.sha256):
            raise ContractError(f'Changed or missing source asset: {self.path}')


@dataclass(frozen=True)
class ScanBundle:
    """Manifest sidecar over immutable source assets, never a new TopologyMap.

    node records are reference indices, not copies of source embeddings or
    geometry. environment_id=None explicitly means no group is established.
    """
    schema_version: int
    dataset: str
    scan_id: str
    source_namespace: str
    geometry_variant_id: str
    environment_id: str | None
    environment_grouping: dict
    source_graph: AssetRef
    source_assets: tuple[AssetRef, ...]
    capture_convention: dict
    nodes: tuple[dict, ...]
    relations: tuple[dict, ...]
    geometry: dict
    provenance: dict
    capabilities: dict
    limitations: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'ScanBundle':
        if data.get('schema_version') != SCHEMA_VERSION:
            raise ContractError('Unsupported ScanBundle schema version')
        record = dict(data)
        record['source_graph'] = AssetRef(**record['source_graph'])
        record['source_assets'] = tuple(AssetRef(**a) for a in record['source_assets'])
        for name in ('nodes', 'relations', 'limitations'):
            record[name] = tuple(record[name])
        try:
            result = cls(**record)
        except (TypeError, KeyError) as error:
            raise ContractError(f'Invalid ScanBundle fields: {error}') from error
        uids = [n['uid'] for n in result.nodes]
        if len(uids) != len(set(uids)):
            raise ContractError('Duplicate source node UID')
        for node in result.nodes:
            expected = source_uid(result.dataset, result.scan_id,
                                  node['source_namespace'], node['source_record_id'])
            if expected != node['uid']:
                raise ContractError('Node UID disagrees with its immutable source key')
            if node.get('entity_id') is not None or node.get('state_id') is not None:
                raise ContractError('Single-scan importer cannot assign persistent identity/state')
        relation_ids = [r['uid'] for r in result.relations]
        if len(relation_ids) != len(set(relation_ids)):
            raise ContractError('Duplicate source relation UID')
        for relation in result.relations:
            if relation['source_uid'] not in uids or relation['target_uid'] not in uids:
                raise ContractError('Dangling relation in ScanBundle')
        return result

    def read_source_graph(self) -> dict:
        self.source_graph.verify()
        return load_json(Path(self.source_graph.path))

    def read_node_record(self, uid: str) -> dict:
        """Read exact source values; no projection through the legacy reader."""
        matches = [node for node in self.nodes if node['uid'] == uid]
        if len(matches) != 1:
            raise KeyError(uid)
        value = self.read_source_graph()
        for key in matches[0]['source_pointer'].lstrip('/').split('/'):
            key = key.replace('~1', '/').replace('~0', '~')
            value = value[int(key)] if isinstance(value, list) else value[key]
        return value


def pointer(*parts: str) -> str:
    return '/' + '/'.join(str(p).replace('~', '~0').replace('/', '~1') for p in parts)
