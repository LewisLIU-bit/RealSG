"""Completed artifacts are frozen data; project source hashes are provenance.

This never declares old computation equivalent to a new algorithm. Rebuilding
an already completed stage requires an explicit restart. Input/configuration,
third-party source, model and output digests remain strict.
"""
from __future__ import annotations
import copy
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
CODE_ROOT=ROOT/'realsg/script/realsg'


def project_source(value):
    if not isinstance(value,dict) or not isinstance(value.get('path'),str):return False
    if not isinstance(value.get('sha256'),str):return False
    path=Path(value['path']).resolve()
    return (path.suffix=='.py' and path.is_relative_to(CODE_ROOT)
            and not {'thirdparty','vendor','vendors'}.intersection(path.relative_to(CODE_ROOT).parts))


def data_binding(value):
    """Ignore first-party source fingerprints; keep paths and all data bytes."""
    def walk(item):
        if project_source(item):
            return {k:copy.deepcopy(v) for k,v in item.items()
                    if k not in {'sha256','bytes','size','role'}}
        if isinstance(item,dict):
            return {key:walk(child) for key,child in item.items()}
        if isinstance(item,list):
            return [walk(child) for child in item]
        return copy.deepcopy(item)
    return walk(value)


def source_changes(previous,current):
    def collect(value,result):
        if project_source(value):result[value['path']]=value['sha256']
        elif isinstance(value,dict):
            for child in value.values():collect(child,result)
        elif isinstance(value,list):
            for child in value:collect(child,result)
    old={};new={};collect(previous,old);collect(current,new)
    return sorted(path for path in old.keys()|new.keys() if old.get(path)!=new.get(path))


def completed_reuse(previous,current):
    """Accept historical completed output, never a partially computed stage."""
    return data_binding(previous)==data_binding(current)


def verify_data_assets(value):
    from .stage_evidence import nested_assets
    return nested_assets(data_binding(value))


def verify_completed_outputs(record,paths=None):
    from .stage_evidence import nested_assets
    refs=record.get('outputs')
    if not isinstance(refs,list) or not refs:raise ValueError('Completed cache has no outputs')
    if paths is not None and [Path(r['path']) for r in refs]!=[Path(p) for p in paths]:
        raise ValueError('Completed cache output set changed')
    # Outputs are artifacts, never exempted just because their suffix is .py.
    nested_assets(refs)
