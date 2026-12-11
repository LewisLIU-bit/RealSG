"""Immutable component dependencies and local invalidation for coarse review."""
from .frontend_contract import json_sha


def contexts(batch):
    return sorted({i for e in batch['edges'] for i in e.get('context_ids',[])}-set(batch['members']))


def dependencies(batch,components):
    return {str(i):list(components[i]) for i in sorted(set(batch['members'])|set(contexts(batch)))}


def changed_dependencies(batch,touched):
    return bool((set(batch['members'])|set(contexts(batch))) & set(touched))


def remaining_edges(batch,touched):
    # Even unchanged edges in a stale batch must be queued again; no edge is lost.
    return [tuple(e['members']) for e in batch['edges'] if not set(e['members']) & set(touched)]


def task_signature(batch,components):
    return json_sha({'components':dependencies(batch,components),'edges':batch['edges']})


def validate_independent_groups(value,validate):
    """Only call after global exact-ID/disjoint partition validation succeeded."""
    valid=[];invalid=[]
    for group in value['groups']:
        try:valid.append(validate(group))
        except (ValueError,KeyError,TypeError) as exc:
            invalid.append({'members':group['members'],'error':str(exc)})
    return valid,invalid
