"""Typed point/identity exclusions -> one physically retained final source domain.

All inputs and paid replies stay immutable. Source row compaction is materialized
in a derived directory; exclusions are never inferred from names or point counts.
"""
from __future__ import annotations
import copy,json
from pathlib import Path
import numpy as np
from .fine_mask_inventory import mask_key,write_npz,rows_of,validate_inventory
from .frontend_contract import json_sha
from .gpt_vision import atomic_json
from .stage_evidence import asset,nested_assets

POLICY={'schema':'typed_source_point_exclusion_v2',
        'identity_disposition':'exclude_outdoor','point_exclusion_kinds':['outdoor','mirror_reflection'],
        'geometry_boundary_veto':False,'raw_capture_immutable':True,
        'excluded_tracks_are_final_nodes':False}


def read(p):return json.loads(Path(p).read_text())


def final_path(out,name):
    """Only compact final-domain evidence is consumed by publication."""
    out=Path(out);candidate=out/'retained'/name
    if (out/'outdoor_exclusion.json').exists() and name in {'inventory.json','seed_tables.json','assignments.json','mask_assignment_receipt.json','completed_point_owner.npz'}:
        return candidate
    if (out/'point_review/identity_finalization.json').exists() and name in {
            'inventory.json','seed_tables.json','assignments.json','mask_assignment_receipt.json'}:
        return out/'reviewed'/name
    if name=='seed_tables.json':
        for path in (out/'point_review/disposition_tables.json',out/'review/disposition_tables.json'):
            if path.is_file():return path
    return out/name


def final_coarse(out,original):
    from .structure_reconciliation import final_coarse_roots
    return final_coarse_roots(Path(out).parent, original)[0]


def excluded_entity_ids(tables):
    return {e['entity_id'] for t in tables.values() for e in t['entities']
            if e.get('disposition')=='exclude_outdoor'}


def plan_exclusion(fine,coarse,metadata,tables):
    """Remove exactly the completed same-parent support of typed exclusion tracks."""
    fine=np.asarray(fine);coarse=np.asarray(coarse)
    if fine.shape!=coarse.shape:raise ValueError('Exclusion owner shape mismatch')
    excluded=excluded_entity_ids(tables)
    known={v['entity_id'] for v in metadata.values()}
    if not excluded<=known:raise ValueError('Exclusion identity absent from completed partition')
    for t in tables.values():
        for e in t['entities']:
            if e['entity_id'] not in excluded:continue
            frames=e.get('evidence_frame_ids',[])
            if not e.get('disposition_reason') or not frames or not set(frames)<=set(t['seed_frames']+t.get('outdoor_review_frames',[])):
                raise ValueError('Outdoor exclusion lacks displayed GPT evidence')
    ids={int(k) for k,v in metadata.items() if v['entity_id'] in excluded}
    for k in ids:
        if np.any(coarse[fine==k]!=metadata[str(k)]['parent_id']):raise ValueError('Cross-parent exclusion support')
    removed=np.isin(fine,list(ids));keep=~removed
    remap=np.full(len(fine),-1,np.int64);remap[keep]=np.arange(keep.sum())
    retained={k:copy.deepcopy(v) for k,v in metadata.items() if int(k) not in ids}
    return keep,remap,retained,excluded


def point_exclusion_plan(owner,inventory,tables):
    """Validate typed point exclusions and return their shared retained domain."""
    owner=np.asarray(owner);keep=np.ones(len(owner),bool);by_frame={};typed=[];seen_rows=set()
    for pid,table in tables.items():
        for kind,field in (('outdoor','outdoor_points'),('mirror_reflection','mirror_points')):
            for key,evidence in table.get(field,{}).items():
                row=evidence.get('source_row');frames=evidence.get('evidence_frame_ids',[])
                observed=evidence.get('observed_frame_ids',[])
                if (not isinstance(row,int) or isinstance(row,bool) or str(row)!=key or row<0 or row>=len(owner)
                    or owner[row]!=int(pid) or evidence.get('parent_id')!=int(pid)
                    or not isinstance(evidence.get('disposition_reason'),str) or not evidence['disposition_reason'].strip()
                    or not isinstance(frames,list) or not frames or not all(isinstance(f,str) for f in frames)
                    or not isinstance(observed,list) or not set(frames)<=set(observed)):
                    raise ValueError('Invalid typed source point exclusion evidence')
                if row in seen_rows:raise ValueError('Source point has multiple exclusion dispositions')
                seen_rows.add(row)
                if kind=='mirror_reflection':
                    surface=evidence.get('mirror_surface_frame_ids',[])
                    if (not isinstance(surface,list) or not surface or not all(isinstance(f,str) for f in surface)
                            or not set(surface)<=set(frames) or not set(surface)<=set(observed)):
                        raise ValueError('Mirror point lacks displayed mirror-surface evidence')
                for fid in frames:
                    if fid not in inventory['frames']:raise ValueError('Point exclusion cites unknown frame')
                    by_frame.setdefault(fid,[]).append(row)
                keep[row]=False;typed.append({'exclusion_type':kind,**evidence})
    for fid,rows in by_frame.items():
        with np.load(inventory['frames'][fid]['raw_index']['path'],allow_pickle=False) as data:
            if not np.isin(rows,data['source_rows']).all():raise ValueError('Excluded point lacks raw observation')
    return keep,typed


def _filter_graph(graph,owner,points):
    from .frontend_export import _fit_node_geometry
    graph=copy.deepcopy(graph);ids={str(int(i)) for i in np.unique(owner) if i>0}
    nodes=graph['object_nodes']['nodes'];graph['object_nodes']['nodes']={k:v for k,v in nodes.items() if k in ids}
    for k,n in graph['object_nodes']['nodes'].items():
        rows=np.flatnonzero(owner==int(k));center,shape,method=_fit_node_geometry(points[rows].astype(np.float64))
        n.update(position=center,box_center=(np.asarray(center)+shape['center_offset']).tolist(),shape=shape,box_method=method,point_count=len(rows))
    for hypothesis in graph.get('edge_hypotheses',{}).values():
        hypothesis['edges']={k:v for k,v in hypothesis.get('edges',{}).items()
            if str(v['source_id']) in ids and str(v['target_id']) in ids}
        for edge in hypothesis['edges'].values():
            a=graph['object_nodes']['nodes'][str(edge['source_id'])]['position']
            b=graph['object_nodes']['nodes'][str(edge['target_id'])]['position']
            delta=np.asarray(b)-a;dist=float(np.linalg.norm(delta));edge.update(distance=dist,direction=(delta/max(dist,1e-12)).tolist())
    graph.setdefault('pipeline_provenance',{})['typed_point_exclusion']=POLICY
    return graph


def _filtered_native(original,out,source,keep,remap,coarse_owner):
    from .frontend_export import _write_ply,validate_frontend_export
    from .stages.final_object_refinement import remap_source_observation_rows
    out.mkdir(parents=True,exist_ok=True)
    with np.load(source['source_geometry']['path']) as z:geometry={k:z[k].copy() for k in z.files}
    points=geometry['points'];idmap=read(original/'id_map.json')
    labels=np.zeros(len(coarse_owner),np.int32)
    for key,native in idmap['proposal_to_native_id'].items():labels[coarse_owner==int(key)]=int(native)
    ids={str(int(v)) for v in np.unique(labels) if v>0}
    _write_ply(out/'instance_cloud.ply',points,np.column_stack((labels%255,labels//255%255,labels//255**2%255)).astype(np.uint8))
    _write_ply(out/'source_rgb.ply',points,geometry['colors'])
    write_npz(out/'source_geometry.npz',**geometry)
    write_npz(out/'ownership.npz',owner=labels,export_to_source_row=np.arange(len(labels)))
    graph=_filter_graph(read(original/'topology_map.json'),labels,points);atomic_json(out/'topology_map.json',graph)
    with np.load(original/'ownership.npz') as z:original_owner=z['owner'].copy()
    for filename in ('semantics.json','features.json','observations.json'):
        data={k:v for k,v in read(original/filename).items() if k in ids}
        if filename=='observations.json':
            for observations in data.values():
                for o in observations:remap_source_observation_rows(o,remap)
        # A changed crop needs new visual extraction before its embedding is used.
        if filename=='features.json':
            for k,value in data.items():
                old=int(np.count_nonzero(original_owner==int(k)))
                if old!=int(np.count_nonzero(labels==int(k))):
                    value['visual']={'valid':False,'values':[],'feature_space_id':None,
                        'source_observations':[],'reason':'Excluded source-point support changed; old crop embedding invalidated'}
                    graph['object_nodes']['nodes'][k]['visual_embedding']=[]
        atomic_json(out/filename,data)
    atomic_json(out/'topology_map.json',graph)
    idmap['proposal_to_native_id']={k:v for k,v in idmap['proposal_to_native_id'].items() if v in ids}
    idmap['native_id_to_uid']={k:v for k,v in idmap['native_id_to_uid'].items() if k in ids}
    atomic_json(out/'id_map.json',idmap)
    provenance=read(original/'frontend_provenance.json');supports={};proposals=[]
    with np.load(original/'supports.npz') as z:
        for proposal in provenance['proposals']:
            if str(proposal['native_id']) not in ids:continue
            proposal=copy.deepcopy(proposal);raw=remap[z[proposal['indices_key']]];raw=raw[raw>=0]
            supports[proposal['indices_key']]=raw;proposal['raw_point_count']=len(raw);proposals.append(proposal)
    for k in ids:supports['native_'+k]=np.flatnonzero(labels==int(k))
    provenance.update(proposals=proposals,typed_point_exclusion=POLICY)
    write_npz(out/'supports.npz',**supports);atomic_json(out/'frontend_provenance.json',provenance)
    manifest=read(original/'semantic_manifest.json');manifest.update(source_row_count=len(labels),
        owner_partition_sha256=json_sha(coarse_owner.astype(np.int64).tolist()),source_manifest_sha256=asset(out.parent/'final_source_manifest.json')['sha256'])
    atomic_json(out/'semantic_manifest.json',manifest)
    checks=validate_frontend_export(out,verify_inputs=True)
    atomic_json(out/'validation.json',checks)
    return idmap


def prepare_exclusion_domain(out,coarse,inventory,tables,drafts):
    """Build independent compact source/coarse/mask artifacts before final export."""
    out=Path(out);coarse=Path(coarse)
    identity_root=out
    identity_marker=out/'point_review/identity_finalization.json'
    if identity_marker.exists():
        finalized=read(identity_marker)
        if finalized.get('status')!='complete':raise ValueError('Incomplete reviewed identity finalization')
        nested_assets(finalized['assets'])
        if finalized['binding']['points']!=asset(out/'completed_point_owner.npz'):
            raise ValueError('Finalized identity point owner changed')
        identity_root=out/'reviewed'
        inventory=read(identity_root/'inventory.json')
        tables=read(identity_root/'seed_tables.json');drafts=read(identity_root/'assignments.json')
    outdoor_masks={k:v for t in tables.values() for k,v in t.get('outdoor_masks',{}).items()}
    outdoor_points=[e for t in tables.values() for e in t.get('outdoor_points',{}).values()]
    mirror_points=[e for t in tables.values() for e in t.get('mirror_points',{}).values()]
    if not excluded_entity_ids(tables) and not outdoor_masks and not outdoor_points and not mirror_points:
        return coarse,inventory,tables,drafts
    receipt=read(identity_root/'mask_assignment_receipt.json')
    with np.load(out/'completed_point_owner.npz') as z:state={k:z[k].copy() for k in z.files}
    owner=np.load(coarse/'final_owner.npy');keep,remap,metadata,excluded=plan_exclusion(state['owner'],owner,receipt['metadata'],tables)
    # Typed identity and point exclusions apply across every derived layer,
    # including points temporarily owned by another Fine identity.
    withheld=set(receipt.get('withheld_point_masks',[]))
    for m in inventory['masks']:
        key=mask_key(m)
        if key not in withheld and receipt['labels'][key] in excluded:keep[rows_of(m)]=False
    # Supplemental GPT can reject an individual exterior mask even when no whole
    # fixed identity is exterior. Explicit source support only; never delete its parent.
    records_by_key={mask_key(m):m for m in inventory['masks']}
    for key,evidence in outdoor_masks.items():
        if key not in records_by_key or mask_key(evidence)!=key or not evidence.get('disposition_reason') or not evidence.get('evidence_frame_ids'):raise ValueError('Invalid exterior mask exclusion evidence')
        keep[rows_of(records_by_key[key])]=False
    point_keep,typed_point_evidence=point_exclusion_plan(owner,inventory,tables)
    keep &= point_keep
    remap[:]=-1;remap[keep]=np.arange(keep.sum())
    metadata={k:v for k,v in metadata.items() if np.any(state['owner'][keep]==int(k))}
    binding={'policy':POLICY,'coarse':asset(coarse/'final_owner.npy'),'points':asset(out/'completed_point_owner.npz'),
             'tables_sha':json_sha(tables),'drafts_sha':json_sha(drafts),'inventory_sha':inventory['inventory_sha'],'implementation':[asset(__file__)]+[asset(Path(__file__).parent/n) for n in ('stages/final_object_refinement.py','frontend_export.py','entity_incidence.py','stages/coarse_objects.py')]}
    marker=out/'outdoor_exclusion.json';derived=out/'retained';target=out/'retained_coarse'
    if marker.exists():
        saved=read(marker)
        if saved['binding']==binding:
            try:
                nested_assets(saved['assets'])
            except (OSError,ValueError,KeyError):
                # A previous interrupted replay may have rewritten a derived
                # asset after the marker was sealed. Treat this as stale
                # derived state and rebuild from immutable point ownership.
                history=out/'outdoor_exclusion_history';history.mkdir(exist_ok=True)
                archived=history/('outdoor_exclusion_'+json_sha(saved['binding'])+'_stale.json')
                if not archived.exists():atomic_json(archived,saved)
                import shutil
                for path in (derived,target):
                    if path.exists():shutil.rmtree(path)
                marker.unlink()
            else:
                return target,read(derived/'inventory.json'),read(derived/'seed_tables.json'),read(derived/'assignments.json')
        # The exclusion domain is a deterministic derived view of completed
        # point ownership and GPT tables. A retry can leave a stale derived
        # marker after an upstream stage is safely replayed. Preserve the old
        # marker for audit, then rebuild only the derived directories without
        # touching paid calls, raw inputs, or completed point ownership.
        history=out/'outdoor_exclusion_history';history.mkdir(exist_ok=True)
        archived=history/('outdoor_exclusion_'+json_sha(saved['binding'])+'.json')
        if not archived.exists():atomic_json(archived,saved)
        import shutil
        for path in (derived,target):
            if path.exists():shutil.rmtree(path)
        marker.unlink()
    # Interrupted unpublished work can be deterministically resumed without any GPT calls.
    derived.mkdir(exist_ok=True);target.mkdir(exist_ok=True)
    from .stages.final_object_refinement import filtered_source_manifest
    source,path,points,colors,raw=filtered_source_manifest(read(coarse/'final_source_manifest.json'),coarse/'final_source_manifest.json',keep,target)
    if raw:del raw
    compact_owner=owner[keep];np.save(target/'final_owner.npy',compact_owner)
    old_map=np.load(coarse/'final_to_input_source_rows.npy');np.save(target/'final_to_input_source_rows.npy',old_map[keep])
    prior=np.load(coarse/'removed_source_rows.npy') if (coarse/'removed_source_rows.npy').exists() else np.array([],np.int64)
    np.save(target/'removed_source_rows.npy',np.union1d(prior,old_map[~keep]))
    np.save(target/'retained_to_original_source_rows.npy',np.flatnonzero(keep))
    np.save(target/'original_to_retained_source_rows.npy',remap)
    compact={k:v[keep] if v.ndim and len(v)==len(keep) else v for k,v in state.items()}
    write_npz(derived/'completed_point_owner.npz',**compact)
    receipt=copy.deepcopy(receipt);receipt['metadata']=metadata
    retained_entities={v['entity_id'] for v in metadata.values()}
    receipt['labels']={k:v for k,v in receipt['labels'].items() if v in retained_entities and k not in outdoor_masks}
    pids=sorted({v['parent_id'] for v in metadata.values()});records=[]
    for m in inventory['masks']:
        k=mask_key(m)
        if k not in receipt['labels']:continue
        with np.load(m['support']['path']) as z:support={key:z[key].copy() for key in z.files}
        source_rows=support['source_rows'];source_good=keep[source_rows]
        sr=remap[source_rows[source_good]]
        if not len(sr):continue
        raw_good=keep[support['raw_source_rows']]
        for key in ('source_rows','source_row_ids'):
            if key in support:support[key]=remap[support[key][source_good]] if key=='source_rows' else support[key][source_good]
        for key in ('raw_row_ids','raw_source_rows','pixel_index'):
            if key in support:support[key]=remap[support[key][raw_good]] if key=='raw_source_rows' else support[key][raw_good]
        dest=derived/'mask_support'/(json_sha(k)+'.npz');write_npz(dest,**support)
        records.append({**m,'support':asset(dest),'source_count':len(sr)})
    keys={mask_key(m) for m in records};receipt['labels']={k:v for k,v in receipt['labels'].items() if k in keys}
    if 'withheld_point_masks' in receipt:
        receipt['withheld_point_masks']=[k for k in receipt['withheld_point_masks'] if k in receipt['labels']]
    inv=copy.deepcopy(inventory);inv.update(masks=records,parent_ids=pids,source_row_count=len(points),
        source=asset(path),source_geometry=source['source_geometry'],coarse_owner=asset(target/'final_owner.npy'),
        final_to_input_source_rows=asset(target/'final_to_input_source_rows.npy'))
    for fid,frame in inv['frames'].items():
        with np.load(frame['raw_index']['path']) as z:data={k:z[k].copy() for k in z.files}
        good=keep[data['source_rows']]
        data={k:(remap[v[good]] if k=='source_rows' else v[good]) for k,v in data.items()}
        dest=derived/'raw_index'/(fid+'.npz');write_npz(dest,**data);frame['raw_index']=asset(dest)
        frame['mask_keys']=[k for k in frame.get('mask_keys',[]) if k in keys]
    covered=np.zeros(len(points),bool)
    for m in records:covered[rows_of(m)]=True
    domain=np.isin(compact_owner,pids);gaps=np.flatnonzero(domain&~covered)
    cp=derived/'raw_coverage.npz';write_npz(cp,source_rows=np.flatnonzero(domain),mask_gap_rows=gaps)
    inv.update(raw_coverage=asset(cp),mask_gap_count=len(gaps),parent_frames={str(p):sorted({m['frame_id'] for m in records if m['parent_id']==p}) for p in pids})
    inv.pop('inventory_sha',None);inv['inventory_sha']=json_sha(inv);validate_inventory(inv,compact_owner)
    kept_tables={};kept_drafts={}
    for p in map(str,pids):
        t=copy.deepcopy(tables[p]);t.pop('outdoor_points',None);t.pop('mirror_points',None)
        t['entities']=[e for e in t['entities'] if e['entity_id'] in retained_entities]
        t['labels']={k:v for k,v in t['labels'].items() if k in keys and v not in excluded};kept_tables[p]=t
        d=copy.deepcopy(drafts[p]);d['labels']={k:v for k,v in d['labels'].items() if k in keys and v not in excluded}
        for field in ('seed_keys','review_keys','weak_keys','withheld_point_masks'):
            if field in d:d[field]=[k for k in d[field] if k in keys]
        for field in ('confidence','candidates','source_constraints'):
            if field in d:d[field]={k:v for k,v in d[field].items() if k in keys}
        allowed={e['entity_id'] for e in t['entities']}
        if 'candidates' in d:d['candidates']={k:[v for v in values if v in allowed] for k,values in d['candidates'].items()}
        if 'raw_equivalence_groups' in d:d['raw_equivalence_groups']=[[k for k in g if k in keys] for g in d['raw_equivalence_groups'] if any(k in keys for k in g)]
        kept_drafts[p]=d
    receipt.update(inventory_sha=inv['inventory_sha'],table_sha=json_sha(kept_tables),assignment_sha=json_sha(kept_drafts))
    receipt.pop('receipt_sha',None);receipt['receipt_sha']=json_sha(receipt)
    for name,data in [('inventory.json',inv),('seed_tables.json',kept_tables),('assignments.json',kept_drafts),('mask_assignment_receipt.json',receipt)]:atomic_json(derived/name,data)
    from .fine_point_growth import validate_completed_owner
    validate_completed_owner(compact['owner'],compact['locked_owner'],compact_owner,metadata)
    _filtered_native(coarse/'native',target/'native',source,keep,remap,compact_owner)
    from .entity_incidence import build_measurement_support
    from .stages.coarse_objects import export_objects
    if not (target/'final_support/support_manifest.json').exists():build_measurement_support(path,compact_owner,output_dir=target/'final_support')
    objects=target.parent/'retained_coarse_objects'
    # exporter intentionally uses exclusive create; only unpublished partial artifacts are removed.
    if objects.exists():
        for name in ('instance_cloud_coarse_objects.ply','coarse_objects.npz','topology_map_coarse_objects.json','domain.json','completion.json'):
            p=objects/name
            if p.is_symlink():raise ValueError('Unsafe unpublished coarse output')
            if p.exists():p.unlink()
    export_objects(target/'native',objects)
    assets=[asset(p) for folder in (derived,target,objects) for p in sorted(folder.rglob('*')) if p.is_file()]
    atomic_json(marker,{'status':'complete','binding':binding,'excluded_entity_ids':sorted(excluded),
        'excluded_masks':outdoor_masks,'excluded_points':outdoor_points,
        'outdoor_points':outdoor_points,'mirror_points':mirror_points,
        'removed_point_exclusions':typed_point_evidence,
        'excluded_entities':[copy.deepcopy(e) for t in tables.values() for e in t['entities'] if e['entity_id'] in excluded],
        'removed_source_points':int((~keep).sum()),'retained_source_points':int(keep.sum()),
        'removed_coarse_parent_ids':sorted(set(inventory['parent_ids'])-set(pids)),
        'coarse_root':str(target),'coarse_objects_root':str(objects),'assets':assets,
        'original_paid_evidence_unchanged':True,'all_final_layers_share_retained_domain':True})
    return target,inv,kept_tables,kept_drafts
