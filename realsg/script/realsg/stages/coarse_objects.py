#!/usr/bin/env python3
"""Export the frozen coarse object subset without envelope nodes or owner-zero rows."""
from __future__ import annotations
import argparse,copy,json,sys
from pathlib import Path
import numpy as np
S=Path(__file__).resolve().parents[2];sys.path.insert(0,str(S))
from realsg.stage_evidence import asset
from realsg.coarse_assemblies import write_json
from realsg.object_domain import structure_parent
from realsg.product_bundle import _decode_instance_ids
from realsg.visualization_bundle import _write_rgb
from realsg.graph_contract import ContractError

CLOUD='instance_cloud_coarse_objects.ply'
MAP='topology_map_coarse_objects.json'
ROWS='coarse_objects.npz'


def export_objects(native,out):
    from realsg.progress import report
    report(0,3,'operations','coarse_objects',force=True)
    native=Path(native);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Export can be retried after a worker interruption or a later-stage
    # failure. Reuse a complete verified subset, and remove only this stage's
    # known partial outputs before rebuilding an incomplete one.
    completion=out/'completion.json'
    if all((out/name).is_file() for name in (CLOUD,MAP,ROWS,'domain.json')):
        try:
            validate_objects(native,out)
        except (OSError,ValueError,ContractError,KeyError,IndexError):
            for name in (CLOUD,MAP,ROWS,'domain.json','completion.json'):
                (out/name).unlink(missing_ok=True)
        else:
            if completion.is_file():
                report(3,3,'operations','coarse_objects',force=True)
                return
    graph=json.loads((native/'topology_map.json').read_text())
    semantics=json.loads((native/'semantics.json').read_text())
    semantics={str(int(k)):v for k,v in semantics.items()}
    nodes=graph['object_nodes']['nodes']
    excluded={k for k,n in nodes.items() if structure_parent(semantics.get(k,n))}
    retained=set(nodes)-excluded
    xyz,owner=_decode_instance_ids(native/'instance_cloud.ply')
    if {str(int(i)) for i in np.unique(owner) if i>0}!=set(nodes):
        raise ContractError('Coarse subset input graph/PLY IDs differ')
    keep=np.isin(owner,[int(i) for i in retained]);rows=np.flatnonzero(keep)
    labels=owner[rows]
    subset=copy.deepcopy(graph)
    subset['object_nodes']['nodes']={k:v for k,v in subset['object_nodes']['nodes'].items() if k in retained}
    for hypothesis in subset.get('edge_hypotheses',{}).values():
        edges=hypothesis.get('edges',{})
        hypothesis['edges']={k:v for k,v in edges.items()
            if str(v['source_id']) in retained and str(v['target_id']) in retained}
    subset['geometry_provenance'].update(source=CLOUD,row_mapping='construction/final/coarse_objects.npz:export_to_source_row')
    subset.setdefault('pipeline_provenance',{})['coarse_objects_filter']={
        'schema':'coarse_objects_subset_v1','excludes_envelope':True,
        'excluded_node_ids':sorted(excluded,key=int),'retained_node_ids':sorted(retained,key=int),
        'unknown_and_mixed_preserved':True,'unassigned_rows_retained':False,
        'coordinate_and_node_ids_unchanged':True}
    report(1,3,'operations','coarse_objects')
    # The writer intentionally uses exclusive creation. Once an incomplete
    # export has been rejected above, clear only this stage's known outputs
    # before retrying so a resume cannot fail on stale files.
    for name in (CLOUD,MAP,ROWS,'domain.json','completion.json'):
        (out/name).unlink(missing_ok=True)
    _write_rgb(out/CLOUD,xyz[rows],np.column_stack((labels%255,labels//255%255,labels//255**2%255)).astype(np.uint8))
    np.savez_compressed(out/ROWS,export_to_source_row=rows)
    write_json(out/MAP,subset)
    idmap=json.loads((native/'id_map.json').read_text())['proposal_to_native_id']
    write_json(out/'domain.json',{'schema':'coarse_objects_domain_v1',
        'retained_native_ids':sorted(retained,key=int),'excluded_native_ids':sorted(excluded,key=int),
        'retained_proposal_ids':sorted([str(int(k)) for k,v in idmap.items() if str(v) in retained],key=int),
        'export_to_source_row':asset(out/ROWS),'point_count':len(rows)})
    report(2,3,'operations','coarse_objects')
    validate_objects(native,out)
    write_json(out/'completion.json',{'status':'complete','point_count':len(rows),'node_count':len(retained),
        'excluded_node_ids':sorted(excluded,key=int),'assets':[asset(out/f) for f in (CLOUD,MAP,ROWS,'domain.json')]})


def validate_objects(native,out):
    native=Path(native);out=Path(out)
    xyz,owner=_decode_instance_ids(native/'instance_cloud.ply')
    other,labels=_decode_instance_ids(out/CLOUD,allow_empty=True)
    with np.load(out/ROWS,allow_pickle=False) as z:rows=z['export_to_source_row']
    original=json.loads((native/'topology_map.json').read_text())
    graph=json.loads((out/MAP).read_text());nodes=graph['object_nodes']['nodes']
    semantics={str(int(k)):v for k,v in json.loads((native/'semantics.json').read_text()).items()}
    expected={k for k,n in original['object_nodes']['nodes'].items() if not structure_parent(semantics.get(k,n))}
    expected_rows=np.flatnonzero(np.isin(owner,[int(i) for i in expected]))
    if (rows.ndim!=1 or rows.dtype.kind not in 'iu' or not np.array_equal(rows,expected_rows)
            or not np.array_equal(other,xyz[rows]) or not np.array_equal(labels,owner[rows])
            or set(nodes)!=expected or {str(int(i)) for i in np.unique(labels)}!=expected):
        raise ContractError('Coarse object subset/source partition mismatch')
    for k,n in nodes.items():
        if n!=original['object_nodes']['nodes'][k] or int(np.count_nonzero(labels==int(k)))!=n['point_count']:
            raise ContractError('Coarse object node changed: '+k)
    for hypothesis in graph.get('edge_hypotheses',{}).values():
        if any(str(v['source_id']) not in expected or str(v['target_id']) not in expected for v in hypothesis.get('edges',{}).values()):
            raise ContractError('Coarse object edge references excluded node')
    return graph,len(rows),len(nodes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();export_objects(args.native,args.output)


if __name__=='__main__':main()
