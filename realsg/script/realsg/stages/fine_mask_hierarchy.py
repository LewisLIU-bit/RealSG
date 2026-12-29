#!/usr/bin/env python3
"""Fine hierarchy: final-parent identities -> shared pairs -> bounded review -> export."""
from __future__ import annotations
import argparse,json,sys,time,os,re,shutil
from pathlib import Path
import numpy as np
SCRIPT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(SCRIPT))
from realsg.fine_mask_inventory import (ROUTE,POLICY,build_parent_inventory,mask_key,
    write_npz,rows_of,is_excluded_fine_identity)
from realsg.fine_mask_assignment import assign_parent,review_budget,reconcile_source_claims,validate_assignment_draft
from realsg.fine_mask_review import request_fixed_identities,build_review_batches,render_frames,request_json,REVIEW_PROMPT,validate_review,apply_review
from realsg.stage_evidence import asset,nested_assets
from realsg.frontend_contract import json_sha
from realsg.deployment import configuration
from realsg.gpt_vision import Settings,atomic_json
from realsg.fine_point_growth import (POLICY as POINT_POLICY,ORIGIN,freeze_mask_assignments,
    build_locked_support,build_parent_point_graph,grow_points_fixed_ids,validate_completed_owner,select_review_witnesses)
from realsg.fine_point_review import (RawIndex,update_image_boundaries,plan_point_review,
    build_point_batches,render_point_batch,POINT_PROMPT,validate_point_review,apply_point_review)


def read(path):return json.loads(Path(path).read_text())


def apply_manual_identity_corrections(out,inventory,tables,drafts):
    """Apply explicitly reviewed non-instance corrections without rewriting GPT evidence."""
    path=Path(out)/'review/manual_identity_corrections.json'
    if not path.is_file():return []
    correction=read(path)
    if set(correction)!={'schema','corrections'} or correction['schema']!='fine_identity_corrections_v1':
        raise ValueError('Invalid fine identity correction file')
    if not isinstance(correction['corrections'],list):raise ValueError('Invalid fine identity corrections')
    records={mask_key(m):m for m in inventory['masks']};applied=[];seen=set()
    for item in correction['corrections']:
        required={'action','parent_id','entity_id','mask_keys','evidence_frame_ids','reason'}
        if set(item)!=required or item['action']!='exclude_non_object':
            raise ValueError('Invalid manual non-object correction fields')
        pid=str(int(item['parent_id']));eid=item['entity_id'];token=(pid,eid)
        if token in seen or pid not in tables or pid not in drafts:
            raise ValueError('Duplicate or unknown manual identity correction')
        seen.add(token)
        table=tables[pid];draft=drafts[pid]
        entity=next((e for e in table['entities'] if e['entity_id']==eid),None)
        if entity is None or not isinstance(item['reason'],str) or not item['reason'].strip():
            raise ValueError('Manual correction lacks an existing identity or evidence')
        keys=item['mask_keys'];frames=item['evidence_frame_ids']
        if (not isinstance(keys,list) or not keys or len(keys)!=len(set(keys))
                or not isinstance(frames,list) or not frames or len(frames)!=len(set(frames))):
            raise ValueError('Manual correction requires unique mask and frame evidence')
        assigned={k for k,v in draft['labels'].items() if v==eid}
        if set(keys)!=assigned or any(k not in records or int(records[k]['parent_id'])!=int(pid) for k in keys):
            raise ValueError('Manual correction mask evidence does not cover the fixed identity')
        measured_frames={records[k]['frame_id'] for k in keys}
        if set(frames)!=measured_frames:
            raise ValueError('Manual correction frame evidence does not match its masks')
        if entity.get('disposition') not in {'indoor','exclude_non_object'}:
            raise ValueError('Manual non-object correction conflicts with another disposition')
        entity.update(disposition='exclude_non_object',disposition_reason=item['reason'],
                      evidence_frame_ids=sorted(frames))
        draft['withheld_point_masks']=sorted(set(draft.get('withheld_point_masks',[]))|set(keys))
        applied.append({'parent_id':int(pid),'entity_id':eid,'mask_keys':sorted(keys),
                        'evidence_frame_ids':sorted(frames),'action':'exclude_non_object'})
    return applied


SAFE_UNFINISHED_SOURCE_RESUME={
    str(SCRIPT/'realsg/fine_mask_review.py'),
    str(SCRIPT/'realsg/fine_seed_pages.py'),
    str(SCRIPT/'realsg/stages/fine_mask_hierarchy.py'),
}

def seed_attempt_path(out,binding,pid):
    """After an explicit restart, replay paid requests at their original paths.

    Never relocate a paid request: the absolute evidence paths are part of the
    prompt. request_fixed_identities checks the complete request and responses.
    """
    from realsg.cache_contract import completed_reuse
    root=out/'seeds'
    current=root/'attempts'/binding['key']/str(pid)
    previous=root/'prior_binding.json'
    if not previous.exists():
        return current
    old=read(previous)
    if old['key']!=json_sha(old['inputs']) or not completed_reuse(old['inputs'],binding['inputs']):
        raise ValueError('Prior seed task inputs differ from this restart')
    prior=root/'attempts'/old['key']/str(pid)
    if not (prior/'request.json').is_file():
        return current
    if not prior.resolve().is_relative_to(out.resolve()) or (prior!=current and current.exists()):
        raise ValueError('Ambiguous or unsafe seed replay directory')
    return prior

def phase_binding(out,phase,inputs):
    """Completed data is reusable; unfinished changed algorithms need a restart."""
    from realsg.cache_contract import completed_reuse,verify_completed_outputs,verify_data_assets,source_changes
    path=out/(phase+'_binding.json');binding={'inputs':inputs,'key':json_sha(inputs)}
    completion=out/(phase+'_completion.json')
    if path.exists():
        previous=read(path)
        if previous.get('key')!=json_sha(previous.get('inputs')):
            raise ValueError('Invalid fine phase binding: '+phase)
        if completion.exists():
            record=read(completion)
            if record.get('status')!='complete' or record.get('binding')!=previous:
                raise ValueError('Invalid completed fine phase receipt: '+phase)
            if not completed_reuse(previous['inputs'],inputs):
                raise ValueError('Completed fine phase data/model/policy changed: '+phase+
                    '; prepare an explicit restart')
            verify_data_assets(inputs);verify_completed_outputs(record)
            if previous!=binding:
                history=out/'cache_reuse';history.mkdir(exist_ok=True)
                atomic_json(history/(phase+'_'+binding['key']+'.json'),{
                    'phase':phase,'completed_binding':previous,'requested_binding':binding,
                    'source_changes':source_changes(previous['inputs'],inputs),
                    'policy':'reuse_frozen_completed_artifact; explicit restart applies new algorithm'})
            return previous,True
        if previous!=binding:
            changed=set(source_changes(previous['inputs'],binding['inputs']))
            if (phase in {'seeds','match'} and changed
                    and changed<=SAFE_UNFINISHED_SOURCE_RESUME
                    and completed_reuse(previous['inputs'],binding['inputs'])):
                # These source-only changes add bounded request retries and
                # resume handling. They do not alter seed identity or matching
                # data. Preserve the old binding for seed request replay, then
                # seal the current implementation binding.
                verify_data_assets(inputs)
                if phase=='seeds':
                    prior=out/'seeds'/'prior_binding.json'
                    if not prior.exists():atomic_json(prior,previous)
                atomic_json(path,binding)
                return binding,False
            raise ValueError('Fine phase dependencies changed (unfinished): '+phase+
                '; preserve paid evidence and prepare an explicit restart with realsg/script/prepare_fine_restart.py; never edit SHA allowlists')
    else:
        if completion.exists():raise ValueError('Fine completion has no binding: '+phase)
        atomic_json(path,binding)
    verify_data_assets(inputs)
    return binding,False

def finish(out,phase,binding,started,paths):
    extras=[]
    if phase=='seeds':extras=[*out.joinpath('mask_support').glob('*.npz'),*out.joinpath('raw_index').glob('*.npz'),out/'raw_coverage.npz',*out.joinpath('seeds').rglob('*.json')]
    elif phase=='match':extras=[*out.joinpath('joint_evidence').rglob('*'),*out.joinpath('parent_assignments').glob('*.json'),*out.joinpath('pair_features').glob('*.json'),*out.joinpath('pair_features').glob('*.npz')]
    elif phase=='review':extras=list(out.joinpath('review').rglob('*.json'))
    elif phase=='point_grow':extras=list(out.joinpath('point_growth').rglob('*'))
    elif phase=='point_review':extras=list(out.joinpath('point_review').rglob('*'))
    elif phase=='export':
        extras=[*out.joinpath('final_support').rglob('*'),*out.joinpath('visual_features').rglob('*'),
                *out.joinpath('retained').rglob('*'),*out.joinpath('retained_coarse').rglob('*'),
                *out.joinpath('retained_coarse_objects').rglob('*'),*out.glob('outdoor_exclusion.json')]
        summary=read(out/'completion.json')
        if 'reconciled_coarse' in summary:extras.append(out/'reconciled/completion.json')
        extras += [Path(a['path']) for a in summary['assets']]
    paths=sorted(set(paths+[p for p in extras if p.is_file()]))
    atomic_json(out/(phase+'_completion.json'),{'status':'complete','binding':binding,
          'seconds':time.perf_counter()-started,'outputs':[asset(p) for p in paths]})

def parent_checkpoint(path,binding,inventory,parent_id,table,compute):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink():raise ValueError('Unsafe parent checkpoint')
    if path.exists():
        saved=read(path)
        if saved.get('binding')!=binding or saved.get('draft_sha')!=json_sha(saved.get('draft')):
            raise ValueError('Parent checkpoint integrity/binding mismatch')
        return validate_assignment_draft(inventory,parent_id,table,saved['draft'])
    draft=validate_assignment_draft(inventory,parent_id,table,compute())
    atomic_json(path,{'binding':binding,'draft_sha':json_sha(draft),'draft':draft})
    return draft


def match_parents(out,inventory,tables,binding,backend,cache):
    """Persist each completed parent, then enforce its unchanged review budget."""
    out=Path(out);drafts={};budgets={}
    for n,pid in enumerate(inventory['parent_ids']):
        from realsg.progress import report
        report(n,len(inventory['parent_ids']),'parents','fine_pair_matching')
        checkpoint=out/'parent_assignments'/(str(pid)+'.json')
        checkpoint_binding={'phase_key':binding['key'],'parent_id':pid,
            'inventory_sha':inventory['inventory_sha'],'table_sha':json_sha(tables[str(pid)]),'model':backend.binding}
        draft=parent_checkpoint(checkpoint,checkpoint_binding,inventory,pid,tables[str(pid)],
            lambda:assign_parent(inventory,pid,tables[str(pid)],cache))
        drafts[str(pid)]=draft;budgets[str(pid)]=review_budget(inventory,pid,draft)
        accepted=budgets[str(pid)]['accepted']
        audit={'status':'running' if accepted else 'budget_failed','completed_parents':len(drafts),
            'total_parents':len(inventory['parent_ids']),'budgets':budgets,
            'cache_new_pairs':cache.computes,'cache_hits':cache.hits,
            'load_seconds':backend.load_seconds,'pair_timings':backend.timings,'policy_calibrated':False}
        # Partial aggregates remain explicitly incomplete and have no completion
        # receipt. The complete per-parent checkpoint is always reusable.
        atomic_json(out/'assignment_drafts.json',drafts)
        atomic_json(out/'matching_audit.json',audit)
        if not accepted:
            b=budgets[str(pid)]
            raise ValueError('AUTO_REVIEW_BUDGET_FAILED parent '+str(pid)+': '+str(b['review_frames'])+'/'+
                str(b['total_frames'])+' frames; maximum '+str(b['maximum_review_frames'])+
                '; parent checkpoint preserved; later parents not started')
    audit['status']='complete';atomic_json(out/'matching_audit.json',audit)
    return drafts


def recover_local_export(out):
    """Archive only known unpaid derivative trees after a verified phase binding."""
    out=Path(out)
    if out.is_symlink():raise ValueError('Unsafe export workspace')
    history=out/'export_recovery'
    if history.is_symlink():raise ValueError('Unsafe export recovery directory')
    plans=[]
    for folder in [*out.glob('.final_support.*'),out/'visual_features']:
        if not folder.exists() and not folder.is_symlink():continue
        if folder.is_symlink() or not folder.is_dir():raise ValueError('Unsafe export derivative')
        files=[]
        for p in folder.rglob('*'):
            if p.is_symlink():raise ValueError('Unsafe export derivative')
            rel=p.relative_to(folder).as_posix()
            if folder.name=='visual_features':
                ok=(rel in {'input_binding.json','completion.json','features.json','observations.json','visual_manifest.json','projected_masks'}
                    or bool(re.fullmatch(r'projected_masks/[A-Za-z0-9_.-]+\.npz',rel)))
            else:
                ok=bool(re.fullmatch(r'frame_[0-9]{6}\.npz|regions\.npz|support_manifest\.json',rel))
            if not ok or (not p.is_file() and not (p.is_dir() and rel=='projected_masks')):
                raise ValueError('Unknown export derivative; preserving workspace: '+str(p))
            if p.is_file():files.append(p)
        if folder.name=='visual_features' and (folder/'completion.json').exists():
            record=read(folder/'completion.json')
            if record.get('status')!='complete':raise ValueError('Invalid visual completion')
            nested_assets(record);continue
        assets=[asset(p) for p in sorted(files)]
        target=history/(folder.name.strip('.')+'_'+json_sha(assets)[:16])
        if target.exists():raise ValueError('Recovery archive already exists; preserving workspace')
        plans.append((folder,target,assets))
    # Validate every candidate before moving the first directory.
    for folder,target,assets in plans:
        history.mkdir(exist_ok=True);folder.rename(target)
        atomic_json(history/(target.name+'.json'),{'original':str(folder),'archived':str(target),'assets':assets,'paid_evidence_untouched':True})


def export_partition(out,coarse,inventory,tables,drafts):
    from realsg.fine_outdoor import prepare_exclusion_domain,final_path
    from realsg.fine_review_receipts import iter_review_observations
    coarse,inventory,tables,drafts=prepare_exclusion_domain(out,coarse,inventory,tables,drafts)
    from realsg.entity_incidence import build_measurement_support,load_measurement_support
    from realsg.fine_export import export_fine_level
    owner=np.load(coarse/'final_owner.npy',allow_pickle=False)
    frozen=read(final_path(out,'mask_assignment_receipt.json'));metadata=frozen['metadata']
    with np.load(final_path(out,'completed_point_owner.npz'),allow_pickle=False) as z:
        fine=z['owner'].copy();locked=z['locked_owner'];origin=z['assignment_origin'].copy()
    validate_completed_owner(fine,locked,owner,metadata)
    source_path=coarse/'final_source_manifest.json';source=read(source_path)
    support=out/'final_support'
    review_obs=read(out/'review/reviews.json')
    point_obs=read(out/'point_review/reviews.json')
    parent_evidence={}
    mapping=(np.load(coarse/'original_to_retained_source_rows.npy')
             if (out/'outdoor_exclusion.json').exists() else None)
    for pid in {str(m['parent_id']) for m in metadata.values()}:
        observations=list(tables[pid]['observations'])
        observations += [o for _,o in iter_review_observations(review_obs,pid)]
        observations += [o for _,o in iter_review_observations(point_obs,pid)]
        observations=list({o['observation_id']:o for o in observations}.values())
        if mapping is not None:
            from realsg.stages.final_object_refinement import remap_source_observation_rows
            # The remapper replaces only source_rows; all other nested evidence
            # stays immutable and can be shared across sibling identities.
            observations=[remap_source_observation_rows(dict(o),mapping) for o in observations]
        parent_evidence[pid]=observations
    for key,m in metadata.items():
        pid=str(m['parent_id']);selected=np.flatnonzero(fine==int(key))
        observations=parent_evidence[pid]
        metadata[key].update(node_role='fixed_identity_object',semantic_provider='GPT_complementary_view_fixed_identity',
            parent_point_fraction=len(selected)/int(np.count_nonzero(owner==int(pid))),
            support_groups=sorted({o['group_id'] for o in observations}),observations=observations)
    # Fine GPT may still identify a continuous architectural surface inside a
    # misclassified coarse parent. Route those points back to the nearest same-
    # class coarse surface before writing the fixed-identity hierarchy.
    from realsg.structure_reconciliation import (
        reconcile_structure_nodes, materialize_reconciliation, update_structure_audit,
    )
    coarse_graph=read(coarse/'native/topology_map.json')
    with np.load(source['source_geometry']['path'],allow_pickle=False) as geometry:
        points=geometry['points'].copy()
    fine_semantics={str(k):{'name':m.get('name','')} for k,m in metadata.items()}
    fine,owner,metadata,fine_semantics,removed,audit=reconcile_structure_nodes(
        fine,owner,metadata,fine_semantics,points,coarse_graph,read(coarse/'native/id_map.json')['proposal_to_native_id'])
    audit_path=out/'structure_reconciliation.json'
    update_structure_audit(audit_path,audit=audit,removed=removed,implementation=__file__)
    # Outdoor-only compaction also changes the projected DINO support. Keep
    # retained_coarse immutable and seal the final graph through the same path.
    derive_coarse = bool(audit) or (out/'outdoor_exclusion.json').is_file()
    if derive_coarse:
        idmap=read(coarse/'native/id_map.json')['proposal_to_native_id']
        coarse=materialize_reconciliation(out,coarse,owner,points,idmap)
    # Project once, after the final structural assignment, also on resume.
    np.save(out/'fine_owner.npy',fine)
    if support.exists():
        current=load_measurement_support(support/'support_manifest.json',lazy=True)
        if (current['owner_partition_sha256']!=json_sha(fine.astype(np.int64).tolist())
                or current['source_manifest_sha256']!=asset(source_path)['sha256']):
            raise ValueError('Fine export support differs from reconciled partition or source')
    else:
        build_measurement_support(source_path,fine,output_dir=support)
    rows=export_fine_level(source_path,source,fine,metadata,{},support/'support_manifest.json',out,{})
    structure=(owner>0)&~np.isin(owner,inventory['parent_ids'])
    write_npz(out/'hierarchy.npz',fine_owner=fine,coarse_owner=owner,structure=structure,
              fine_export_to_source_row=rows,assignment_origin=origin)
    idmap=read(coarse/'native/id_map.json')['proposal_to_native_id']
    parents={k:int(idmap[f"{m['parent_id']:08d}"]) for k,m in metadata.items()}
    graph=read(out/'topology_map_fine.json')
    for k,node in graph['object_nodes']['nodes'].items():node['parent_id']=str(parents[k])
    graph['pipeline_provenance']={'frontend':ROUTE,'GT_used_for_generation':False,'fixed_identity_count':len(metadata)}
    atomic_json(out/'topology_map_fine.json',graph)
    from collections import Counter
    counts=dict(Counter(str(m['parent_id']) for m in metadata.values()))
    atomic_json(out/'hierarchy.json',{'schema':'realsg_hierarchy_v2','child_to_parent':parents,
        'parent_proposal_to_native':idmap,'arrays':asset(out/'hierarchy.npz'),
        'policy':{'route':ROUTE,'text_growth':False,'v19_used':False},
        'parent_partition_policy':'fixed_identity_complete_coarse_objects_v1',
        'coarse_nodes':len(counts),'fine_nodes':len(metadata),'structure_points':int(structure.sum()),
        'fixed_identity_counts':counts,
        'fine_status':'complete','quality_independently_accepted':False,
        'original_mask_evidence':asset(final_path(out,'assignments.json')),'inventory':asset(final_path(out,'inventory.json')),
        'point_growth_audit':asset(out/'point_growth_audit.json'),
        'point_review_audit':asset(out/'point_review/audit.json'),
        'point_owner_provenance':asset(final_path(out,'completed_point_owner.npz')),
        'mask_assignment_receipt':asset(final_path(out,'mask_assignment_receipt.json'))})
    if (out/'outdoor_exclusion.json').exists():
        graph=read(out/'hierarchy.json')
        graph['outdoor_exclusion']=asset(out/'outdoor_exclusion.json')
        graph['typed_point_exclusion']=asset(out/'outdoor_exclusion.json')
        atomic_json(out/'hierarchy.json',graph)
    atomic_json(out/'completion.json',{'status':'complete','fine_nodes':len(metadata),'route':ROUTE,
        **({'reconciled_coarse':asset(out/'reconciled/completion.json')} if derive_coarse else {}),
        'assets':[asset(out/n) for n in ('hierarchy.json','hierarchy.npz','fine_owner.npy','instance_cloud_fine.ply',
             'topology_map_fine.json','features.json','semantics.json','observations.json','semantic_manifest.json','structure_reconciliation.json','assignments.json',
             'point_growth_audit.json','point_review/audit.json','completed_point_owner.npz','mask_assignment_receipt.json')]})


def run_point_growth(out,coarse,inventory,tables,drafts,binding):
    started=time.perf_counter();owner=np.load(coarse/'final_owner.npy',allow_pickle=False)
    receipt=freeze_mask_assignments(inventory,tables,drafts)
    atomic_json(out/'mask_assignment_receipt.json',receipt)
    groups=inventory.get('view_groups',{}).get('frame_to_group',{})
    seeds=build_locked_support(receipt,inventory['masks'],owner,groups)
    with np.load(inventory['source_geometry']['path'],allow_pickle=False) as z:
        points=z['points'].copy();colors=z['colors'].copy();normals=z['normals'].copy() if 'normals' in z.files else None
    result=seeds.owner.copy();origin=seeds.origin.copy();pending=[];audit={}
    index=RawIndex(inventory);folder=out/'point_growth';folder.mkdir(exist_ok=True)
    for n,pid in enumerate(inventory['parent_ids']):
        from realsg.progress import report
        report(n,len(inventory['parent_ids']),'parents','fine_point_grow')
        rows=np.flatnonzero(owner==pid);fixed=[int(k) for k,v in receipt['metadata'].items() if v['parent_id']==pid]
        path=folder/(str(pid)+'.npz');cp=folder/(str(pid)+'.json')
        key={'phase_key':binding['key'],'parent_id':pid,'receipt_sha':receipt['receipt_sha'],
             'locked_sha':__import__('hashlib').sha256(seeds.owner[rows].tobytes()).hexdigest(),'policy':POINT_POLICY}
        if cp.exists():
            saved=read(cp)
            if saved['binding']!=key:raise ValueError('Point parent checkpoint changed')
            nested_assets(saved['arrays'])
            with np.load(path,allow_pickle=False) as z:draft={k:z[k].copy() for k in z.files}
            detail=saved['audit']
        else:
            t=time.perf_counter()
            if len(fixed)==1:
                # No graph/normal test is needed for a sole permitted identity.
                draft={'owner':np.full(len(rows),fixed[0],np.int32),'locked_owner':seeds.owner[rows].copy(),
                    'best_cost':np.zeros(len(rows)),'second_cost':np.full(len(rows),np.inf),
                    'runner_id':np.zeros(len(rows),np.int32),'review_reason':np.zeros(len(rows),np.uint8),
                    'review_rows':np.array([],np.int64),'source_rows':rows}
                boundary={'single_identity':True};edge_count=0
            else:
                graph=build_parent_point_graph(points,normals,colors,rows);edge_count=graph.matrix.nnz
                draft=grow_points_fixed_ids(graph,seeds.owner[rows],fixed,seeds.conflict_rows)
                boundary=update_image_boundaries(graph,draft,inventory,pid,index)
                if boundary.get('updated_edges',0):
                    old=draft['owner'].copy();draft=grow_points_fixed_ids(graph,seeds.owner[rows],fixed,seeds.conflict_rows)
                    changed=(old!=draft['owner'])&(seeds.owner[rows]==0)
                    draft['review_reason'][changed]|=64;draft['review_rows']=rows[draft['review_reason']>0]
            write_npz(path,**draft)
            detail={'points':len(rows),'locked':int(np.count_nonzero(seeds.owner[rows])),
                    'pending_points':len(draft['review_rows']),'K':len(fixed),'edges':edge_count,
                    'boundary':boundary,'seconds':time.perf_counter()-t}
            atomic_json(cp,{'binding':key,'arrays':asset(path),'audit':detail})
        if not np.array_equal(draft['source_rows'],rows) or np.any(draft['owner'][seeds.owner[rows]>0]!=seeds.owner[rows][seeds.owner[rows]>0]):
            raise ValueError('Point parent checkpoint source/locks differ')
        result[rows]=draft['owner'];origin[rows[seeds.owner[rows]==0]]=ORIGIN['geometry']
        pending.extend(map(int,draft['review_rows']));audit[str(pid)]=detail
    write_npz(out/'point_growth_draft.npz',owner=result,locked_owner=seeds.owner,
              assignment_origin=origin,review_rows=np.asarray(sorted(pending),np.int64))
    atomic_json(out/'point_growth_audit.json',{'policy':POINT_POLICY,'parents':audit,'seed_audit':seeds.audit,
        'origin_codes':ORIGIN,'seconds':time.perf_counter()-started,'quality_accepted':False})


def run_point_review(out,coarse,inventory,tables,settings,binding):
    from realsg.fine_point_review import joint_budget
    coarse_owner=np.load(coarse/'final_owner.npy',allow_pickle=False)
    receipt=read(out/'mask_assignment_receipt.json');metadata=receipt['metadata']
    with np.load(out/'point_growth_draft.npz',allow_pickle=False) as z:
        owner=z['owner'].copy();locked=z['locked_owner'].copy();origin=z['assignment_origin'].copy()
        initial_pending=set(map(int,z['review_rows']))
    mask_frames={p:set() for p in tables}
    for batch in read(out/'review/plan.json'):
        for m in batch['masks']:mask_frames[str(m['parent_id'])].add(m['frame_id'])
    with np.load(inventory['source_geometry']['path'],allow_pickle=False) as z:
        points=z['points'].copy();colors=z['colors'].copy();normals=z['normals'].copy() if 'normals' in z.files else None
    folder=out/'point_review';folder.mkdir(exist_ok=True);index=RawIndex(inventory)
    reviews={};history={};audits={};reviewed_lock=locked.copy();all_reviewed_rows=set();merge_groups=[]
    root_review=read(out/'point_growth_audit.json').get('missing_identity_root_review_rows',{})
    # Parent-local transactions: a later parent's failure does not invalidate
    # completed point owners or cause successful paid decisions to be reissued.
    for parent_index,(pid,table) in enumerate(sorted(tables.items(),key=lambda x:int(x[0]))):
        from realsg.progress import report
        report(parent_index,len(tables),'parents','fine_point_review')
        rows=np.flatnonzero(coarse_owner==int(pid));fixed=[int(k) for k,v in metadata.items() if v['parent_id']==int(pid)]
        cp=folder/pid/'completion.json';arrays=folder/pid/'completed.npz'
        key={'phase_key':binding['key'],'parent_id':pid,'table_sha':json_sha(table),
             'draft':asset(out/'point_growth'/(pid+'.npz')),'policy':POINT_POLICY}
        if cp.exists():
            saved=read(cp)
            if saved.get('binding')!=key or saved.get('status')!='complete':raise ValueError('Point review parent checkpoint changed')
            nested_assets(saved['arrays']);nested_assets(saved['reviews'])
            with np.load(arrays,allow_pickle=False) as z:
                if not np.array_equal(z['source_rows'],rows):raise ValueError('Point review source rows changed')
                owner[rows]=z['owner'];reviewed_lock[rows]=z['locked_owner'];origin[rows]=z['assignment_origin']
            if np.any(owner[rows][locked[rows]>0]!=locked[rows][locked[rows]>0]):raise ValueError('Original mask lock changed')
            if saved.get('outdoor_points'):table['outdoor_points']=saved['outdoor_points']
            else:table.pop('outdoor_points',None)
            for saved_plan in saved['plans'].values():
                all_reviewed_rows.update(int(point['source_row']) for point in saved_plan['points'])
            merge_groups+=saved.get('identity_merges',[])
            reviews.update(saved['reviews']);history[pid]=saved['plans'];audits[pid]=saved['audit'];continue
        pending={r for r in initial_pending if coarse_owner[r]==int(pid)}
        used_frames=set();parent_reviews={};plans={};round_audits=[];parent_merges=[]
        required_roots={int(row) for identity,rs in root_review.items()
                        if int(metadata[str(identity)]['parent_id'])==int(pid) for row in rs}
        for round_index in range(POINT_POLICY['maximum_review_rounds']):
            targets=np.asarray(sorted(pending|required_roots),np.int64)
            if round_index==0 and len(targets) and not required_roots:
                graph=build_parent_point_graph(points,normals,colors,rows)
                with np.load(out/'point_growth'/(pid+'.npz'),allow_pickle=False) as z:
                    draft={k:z[k].copy() for k in z.files}
                targets=select_review_witnesses(graph,draft)
            root_identity_by_row={row:[e['entity_id'] for e in table['entities']]
                                  for row in required_roots}
            plan=plan_point_review(inventory,pid,{'review_rows':targets},table,
                mask_frames[pid]|used_frames,index,root_identity_by_row)
            plans[str(round_index)]=plan;atomic_json(folder/pid/('plan_round_'+str(round_index)+'.json'),plan)
            history[pid]=plans;atomic_json(folder/'plan.json',history)
            if not plan['budget']['accepted']:
                atomic_json(folder/pid/'budget_failure.json',{'round':round_index,'plan':plan,'pending_points':len(pending),
                    'paid_responses_preserved':True,'quality_target_met':False})
                raise ValueError('JOINT_REVIEW_BUDGET_FAILED parent '+pid+': cumulative mask/point frames need >=1/5; pending points preserved')
            used_frames.update(plan['frames']);reviewed_rows=[]
            for original_batch in build_point_batches(inventory,plan):
                original_batch['point_review_round']=round_index
                original_batch['batch_sha']=json_sha({k:v for k,v in original_batch.items() if k!='batch_sha'})
                transport_queue=[original_batch]
                while transport_queue:
                    batch=transport_queue.pop(0)
                    target=folder/pid/batch['batch_sha']
                    images,views=render_point_batch(inventory,batch,target/'images')
                    try:
                        req,res,obs=request_json(settings,batch,POINT_PROMPT,images,views,target,validate_point_review)
                    except Exception as exc:
                        from realsg.multiview_targets import TransportTooLarge
                        if not isinstance(exc,TransportTooLarge):raise
                        from realsg.fine_point_review import split_point_batch_for_transport
                        if ((target/'request.json').exists()
                                or any((target/'calls').glob('*.json'))):
                            raise RuntimeError('Oversized point task has a frozen request or call receipt. '
                                'Preserving its address and paid-dispatch state. '+str(target)) from exc
                        children=split_point_batch_for_transport(batch)
                        transport_queue=children+transport_queue
                        continue
                    reviewed=apply_point_review(owner,reviewed_lock,origin,req,res,metadata)
                    all_reviewed_rows.update(reviewed)
                    from realsg.fine_point_review import apply_point_outdoor_review
                    from realsg.fine_mask_review import validate_identity_merges
                    apply_point_outdoor_review(tables,req,res)
                    parent_merges+=validate_identity_merges(req,res)
                    reviewed_rows+=reviewed;reviewed_lock[reviewed]=owner[reviewed]
                    parent_reviews[batch['batch_sha']]={'parent_ids':[int(pid)],'observations':obs,'reviewed_points':len(reviewed),'round':round_index}
            if round_index==0 and reviewed_rows:
                graph=build_parent_point_graph(points,normals,colors,rows)
                draft=grow_points_fixed_ids(graph,reviewed_lock[rows],fixed)
                boundary=update_image_boundaries(graph,draft,inventory,pid,index) if len(fixed)>1 else {}
                if boundary.get('updated_edges'):
                    old=draft['owner'].copy();draft=grow_points_fixed_ids(graph,reviewed_lock[rows],fixed)
                    changed=(old!=draft['owner'])&(reviewed_lock[rows]==0)
                    draft['review_reason'][changed]|=64;draft['review_rows']=rows[draft['review_reason']>0]
                with np.load(out/'point_growth'/(pid+'.npz'),allow_pickle=False) as z:
                    conflicts=z['source_rows'][(z['review_reason']&32)>0]
                conflict=conflicts[reviewed_lock[conflicts]==0]
                pending=set(map(int,draft['review_rows']))|set(map(int,conflict))
                owner[rows]=draft['owner'];origin[rows[reviewed_lock[rows]==0]]=ORIGIN['geometry']
            else:pending-=set(reviewed_rows)
            required_roots-=set(reviewed_rows)
            round_audits.append({'round':round_index,'requested_points':plan['pending_points'],
                'missing_identity_roots_reviewed':len(set(reviewed_rows)&set(root_review.get(pid,[]))),
                'remaining_points':len(pending),'actual_batches':sum(r['round']==round_index for r in parent_reviews.values())})
            if not pending:break
        if required_roots:raise ValueError('Missing identity roots were not reviewed: '+pid+':'+str(sorted(required_roots)))
        if pending:raise ValueError('Point review queue is not empty after bounded review')
        # Only completed review can authorize an empty hypothesis to disappear.
        # Full evidence is checked once more during final identity materialization.
        local_metadata={k:v for k,v in metadata.items() if v['parent_id']==int(pid)
                        and (np.any(owner[rows]==int(k)) or is_excluded_fine_identity(v))}
        validate_completed_owner(owner[rows],reviewed_lock[rows],coarse_owner[rows],local_metadata)
        audit={'budget':joint_budget(inventory,pid,mask_frames[pid],used_frames),'rounds':round_audits,
               'reviewed_points':sum(v['reviewed_points'] for v in parent_reviews.values()),'remaining_points':0}
        write_npz(arrays,source_rows=rows,owner=owner[rows],locked_owner=reviewed_lock[rows],assignment_origin=origin[rows])
        atomic_json(cp,{'status':'complete','binding':key,'arrays':asset(arrays),
            'reviews':parent_reviews,'plans':plans,'audit':audit,'outdoor_points':table.get('outdoor_points',{}),
            'identity_merges':parent_merges})
        merge_groups+=parent_merges
        reviews.update(parent_reviews);audits[pid]=audit
    from realsg.fine_point_review import retire_reviewed_empty_identities,materialize_reviewed_identities,merge_point_identities
    final_tables=tables;final_receipt=receipt;final_drafts=read(out/'assignments.json');merge_context=None
    if merge_groups:
        final_receipt,final_tables,final_drafts,owner,reviewed_lock,mapping,accepted=merge_point_identities(
            receipt,tables,final_drafts,merge_groups,owner,reviewed_lock,coarse_owner)
        if accepted:merge_context={'groups':accepted,'numeric_aliases':{str(k):v for k,v in mapping.items()},
                                  'original_identity_count':len(metadata)}
    _,identity_audit=retire_reviewed_empty_identities(final_receipt,final_tables,inventory['masks'],
        owner,reviewed_lock,coarse_owner,all_reviewed_rows,root_review)
    if merge_context:identity_audit['identity_merges']=merge_context
    completed={'owner':owner,'locked_owner':reviewed_lock,
               'original_mask_locked_owner':locked,'assignment_origin':origin}
    if (folder/'identity_finalization.json').exists():
        with np.load(out/'completed_point_owner.npz',allow_pickle=False) as saved:
            if set(saved.files)!=set(completed) or any(
                    not np.array_equal(saved[k],v) for k,v in completed.items()):
                raise ValueError('Finalized point ownership changed during replay')
    else:write_npz(out/'completed_point_owner.npz',**completed)
    if identity_audit['retired'] or merge_context:
        materialize_reviewed_identities(out,inventory,final_tables,final_drafts,
            final_receipt,owner,reviewed_lock,coarse_owner,all_reviewed_rows,root_review,merge_context)
    atomic_json(folder/'disposition_tables.json',final_tables)
    atomic_json(folder/'reviews.json',reviews);atomic_json(folder/'plan.json',history)
    atomic_json(folder/'audit.json',{'budgets':{p:v['budget'] for p,v in audits.items()},'parents':audits,
        'point_batches':len(reviews),'initial_pending_points':len(initial_pending),
        'reviewed_points':sum(x['reviewed_points'] for x in reviews.values()),
        'reference_frames':{p:t['seed_frames'] for p,t in tables.items()},
        'reference_image_tokens_counted_in_calls':True,'remaining_points':0,'fixed_K_verified':True,
        'identity_finalization':identity_audit})


def _seed_slots(limit, info):
    from realsg.execution_tuning import GIB
    # Reserve 4 GiB for rendering and allow 1 GiB per additional request
    # for base64, client buffers and response processing.
    extra = max(0, (info['available_bytes'] - 4 * GIB) // GIB)
    return min(limit, info['cpu_slots'], 1 + extra)


def _parallel_seed_tables(inventory, settings, out, binding, workers):
    """One local producer, bounded independent requests, ordered output."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from realsg.execution_tuning import hardware
    from realsg.fine_mask_review import prepare_joint_seed
    from realsg.progress import report

    parents = inventory['parent_ids']
    if len({int(p) for p in parents}) != len(parents):
        raise ValueError('Duplicate fine seed parent')
    budget = binding['inputs']['seed_max_mib']
    tables, active = {}, {}

    def store(pid, table):
        if table['parent_id'] != int(pid):
            raise ValueError('Fine seed result belongs to a different parent')
        tables[str(pid)] = table
        report(len(tables), len(parents), 'parents', 'fine_seeds')

    def drain(until):
        while active:
            done = [job for job in active if job.done()]
            if not done:
                if len(active) <= until:
                    return
                done, _ = wait(active, return_when=FIRST_COMPLETED)
            for job in done:
                store(active.pop(job), job.result())

    report(0, len(parents), 'parents', 'fine_seeds')
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='seed-parent') as pool:
        for pid in parents:
            folder = seed_attempt_path(out, binding, pid)
            # Inspect existing attempts in sequence. A dispatched call without
            # a response must stop recovery before any later parent is sent.
            if folder.exists() or int(pid) in inventory.get('maskless_parent_ids', []):
                drain(0)
                store(pid, request_fixed_identities(inventory, pid, settings, folder,
                                                     seed_max_mib=budget, adaptive=True))
                continue
            # Keep one rendered parent ready when the network slots are full,
            # but avoid this extra work on a constrained host.
            slots = _seed_slots(workers, hardware())
            drain(slots if slots > 1 else 0)
            prepared = prepare_joint_seed(inventory, pid, folder, budget)
            # Recheck failures and memory after rendering. No backlog of
            # queued paid calls. On failure the context joins in-flight work.
            drain(_seed_slots(workers, hardware()) - 1)
            job = pool.submit(request_fixed_identities, inventory, pid, settings, folder,
                              seed_max_mib=budget, adaptive=True, prepared=prepared)
            active[job] = pid
        drain(0)
    return {str(pid): tables[str(pid)] for pid in parents}


def build_seed_tables(inventory, settings, out, binding):
    """Keep serial replay and legacy requests, optionally overlap new parents."""
    from concurrent.futures import ThreadPoolExecutor
    from realsg.fine_mask_review import prepare_joint_seed
    from realsg.execution_tuning import automatic, hardware, GIB
    from realsg.progress import report
    inputs = binding['inputs']
    budget = inputs.get('seed_max_mib')
    adaptive = 'seed_selection' in inputs
    parents = inventory['parent_ids']
    lookahead = adaptive and budget is not None and automatic() and not (out/'seeds/prior_binding.json').exists()
    workers = int(os.environ.get('REALSG_SEED_WORKERS', '1'))
    if workers not in (1, 2, 3):
        raise ValueError('REALSG_SEED_WORKERS must be 1, 2 or 3')
    if lookahead and workers > 1 and len(parents) > 1:
        return _parallel_seed_tables(inventory, settings, out, binding, workers)
    tables, pending = {}, None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='seed-prepare') as pool:
        for n, pid in enumerate(parents):
            report(n, len(parents), 'parents', 'fine_seeds')
            folder = seed_attempt_path(out, binding, pid)
            prepared = pending.result() if pending is not None else None
            pending = None
            if lookahead and n+1 < len(parents) and not (folder/'request.json').exists():
                info = hardware()
                if info['cpu_slots'] > 1 and info['available_bytes'] >= 4*GIB:
                    if prepared is None:
                        prepared = prepare_joint_seed(inventory, pid, folder, budget)
                    next_id = parents[n+1]
                    next_folder = seed_attempt_path(out, binding, next_id)
                    if prepared is not None and not next_folder.exists():
                        pending = pool.submit(prepare_joint_seed, inventory, next_id, next_folder, budget)
            tables[str(pid)] = request_fixed_identities(
                inventory, pid, settings, folder, seed_max_mib=budget, adaptive=adaptive, prepared=prepared)
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-max-mib',type=int,default=48)
    parser.add_argument('--phase',required=True,choices=['seeds','match','review','point_grow','point_review','export'])
    for key in ('coarse','amg','output','gpt-config'):parser.add_argument('--'+key,required=True)
    parser.add_argument('--original-owner', help='Optional original region provenance; never an identity boundary')
    parser.add_argument('--match-head',choices=['cosine','lgv2'],default='cosine')
    parser.add_argument('--association-mode',choices=['legacy','joint_camera_metric'],default='legacy')
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True);coarse=Path(args.coarse)
    joint=getattr(args,'association_mode','legacy')=='joint_camera_metric'
    phase=args.phase;started=time.perf_counter()
    from realsg.runtime_profile import PROFILE
    PROFILE.configure(out/('runtime_'+phase))
    common=[coarse/'final_source_manifest.json',coarse/'final_owner.npy',coarse/'final_to_input_source_rows.npy',
            coarse.parent/'coarse_objects/domain.json',Path(args.amg),*([Path(args.original_owner)] if args.original_owner else [])]
    if not args.original_owner and not (coarse.parent/'coarse_product_reuse.json').is_file():
        raise ValueError('Missing original region provenance without a verified coarse import')
    # Full current implementation binding, independent of legacy fine code.
    modules=['fine_mask_inventory.py','fine_view_selection.py','fine_adaptive_review.py','runtime_profile.py','fine_mask_assignment.py','fine_mask_review.py','pair_feature_cache.py',
             'segmast3r_adapter.py','fine_export.py','fine_outdoor.py','fine_point_growth.py','fine_point_review.py','stages/fine_mask_hierarchy.py']
    inputs={'route':ROUTE,'policy':POLICY,'point_policy':POINT_POLICY,'files':[asset(p) for p in common],
            'implementation':[asset(SCRIPT/'realsg'/p) for p in modules+['entity_incidence.py','amg_backtracking.py','mask_entities.py','multiview_targets.py','gpt_vision.py','stage_evidence.py','stages/target_recognition.py','stages/dinov3_visual_embeddings.py','text_features.py']],
            'model_config':asset(configuration('segmast3r_model'))}
    if phase=='export':
        inputs['implementation'].extend(asset(SCRIPT/'realsg'/p) for p in (
            'structure_reconciliation.py','stages/coarse_objects.py','frontend_export.py','visualization_bundle.py'))
    if joint and phase=='seeds':
        if args.seed_max_mib < 1:parser.error('--seed-max-mib must be positive')
        frozen=out/'seeds_binding.json'
        prior_inputs=read(frozen)['inputs'] if frozen.exists() else None
        if prior_inputs is None or 'seed_max_mib' in prior_inputs:
            inputs['seed_max_mib']=args.seed_max_mib
            if prior_inputs is None or 'seed_selection' in prior_inputs:
                from realsg.fine_view_selection import ADAPTIVE_POLICY
                # Completed tables keep their recorded policy. Unfinished stages
                # still require an exact binding before any paid call.
                inputs['seed_selection']=(prior_inputs['seed_selection']
                    if prior_inputs is not None and (out/'seeds_completion.json').exists()
                    else ADAPTIVE_POLICY)
            inputs['implementation'].append(asset(SCRIPT/'realsg/fine_seed_pages.py'))
    if joint and phase in {'seeds','review'}:
        from realsg.fine_seed_pages import PROTOCOL
        inputs['parent_ownership_protocol']=PROTOCOL
        if phase=='review':inputs['implementation'].append(asset(SCRIPT/'realsg/fine_seed_pages.py'))
    if args.match_head=='lgv2':
        if not joint:raise ValueError('LGv2 requires joint camera metric association')
        from realsg.fine_match_evidence import reciprocal_matcher_binding
        inputs['match_head']=reciprocal_matcher_binding()
    if joint:
        from realsg.fine_joint_association import POLICY as JOINT_POLICY
        inputs['association_mode']='joint_camera_metric';inputs['joint_policy']=JOINT_POLICY
        inputs['joint_implementation']=[asset(SCRIPT/'realsg'/p) for p in ['fine_joint_association.py','fine_match_evidence.py','fine_review_plan.py']]
    if phase in {'seeds','review','point_review'}:inputs['gpt_model']=Settings.load(args.gpt_config).public()
    previous={'match':['inventory.json','seed_tables.json'],'review':['inventory.json','seed_tables.json','assignment_drafts.json'],
              'point_grow':['inventory.json','seed_tables.json','assignments.json','review/reviews.json','review/disposition_tables.json'],
              'point_review':['inventory.json','seed_tables.json','mask_assignment_receipt.json','point_growth_draft.npz','point_grow_completion.json','review/plan.json','review/ledger.json','review/audit.json','review/disposition_tables.json'],
              'export':['inventory.json','seed_tables.json','assignments.json','review/reviews.json',
                        'mask_assignment_receipt.json','completed_point_owner.npz','point_growth_audit.json','point_review/audit.json','point_review/reviews.json','review/disposition_tables.json','point_review/disposition_tables.json']}.get(phase,[])
    if phase=='review' and (out/'review/manual_identity_corrections.json').is_file():
        previous.append('review/manual_identity_corrections.json')
    if phase=='export' and (out/'point_review/identity_finalization.json').exists():
        previous+=['point_review/identity_finalization.json']+[
            'reviewed/'+name for name in ('inventory.json','seed_tables.json',
                                         'assignments.json','mask_assignment_receipt.json')]
    if not joint:previous=[p for p in previous if p not in {'review/ledger.json','review/audit.json'}]
    inputs['upstream']=[asset(out/p) for p in previous]
    # Resume and review must reopen exactly the same descriptor namespace.
    pool_batch, pair_batch, reuse_tokens = 16, 1, False
    descriptor_path = None
    cache = None
    prior = None
    if phase in ('match', 'review'):
        from realsg.execution_tuning import automatic, cuda_plan, POOL_WIDTHS
        from realsg.segmast3r_adapter import SegMASt3RAdapter
        from realsg.pair_feature_cache import PairFeatureCache
        match_record = out/'match_binding.json'
        restart_record = out/'match_restart.json'
        if restart_record.exists():
            prior = read(restart_record)
            from realsg.cache_contract import completed_reuse
            if prior.get('key') != json_sha(prior['inputs']) or not joint:
                raise ValueError('Invalid explicit match restart')
            from realsg.segmast3r_adapter import scalar_restart_options
            options = scalar_restart_options(prior['inputs'])
            if phase == 'match' and not completed_reuse(prior['inputs'], {**inputs, **options}):
                raise ValueError('Restart changed model, inputs or policy')
            if phase == 'review' and read(match_record)['inputs'].get('prior_match') != asset(restart_record):
                raise ValueError('Review restart source mismatch')
            inputs['prior_match'] = asset(restart_record)
        if match_record.exists():
            record = read(match_record)
            if record.get('key') != json_sha(record['inputs']):
                raise ValueError('Invalid match binding')
            frozen = record['inputs']
            pool_batch = frozen.get('pool_batch', 16)
            pair_batch = frozen.get('pair_batch', 1)
            reuse_tokens = frozen.get('reuse_tokens', False)
            descriptor_path = frozen.get('descriptor_path')
            if type(pool_batch) is not int or pool_batch not in POOL_WIDTHS:
                raise ValueError('Unsupported frozen mask pooling batch')
        elif phase == 'match' and prior:
            # Explicit scalar restart: keep the old pooling/decoder shape and use
            # per-image caching only after checking prior outputs on this device.
            inventory, tables = read(out/'inventory.json'), read(out/'seed_tables.json')
            nested_assets(inventory); nested_assets(tables)
            pool_batch = options.get('pool_batch', 16)
            reuse_tokens = options.get('reuse_tokens', False)
            descriptor_path = options.get('descriptor_path')
            backend = SegMASt3RAdapter(pool_batch, 1, reuse_tokens, descriptor_path)
            cache = PairFeatureCache(out/'pair_features', inventory, backend)
            cache.import_completed_pairs(prior)
            probes = cache.probes(tables, 4)
            if probes:
                previous_pairs = [(a['frame_id'],b['frame_id']) for a,b,_,_ in probes]
                available = all(cache.has_receipt(*p) for p in previous_pairs)
                if options and not available:
                    raise ValueError('Calibrated restart requires all scalar probe receipts')
                if available:
                    expected = cache.get_many(previous_pairs)
                    reuse_tokens = reuse_tokens if options else True
                    backend.configure_pairs(1, reuse_tokens, descriptor_path)
                    for req, old in zip(probes, expected):
                        actual = backend.infer_mask_features(*req)
                        if not all(np.array_equal(x, old[k], equal_nan=True) for x,k in zip(actual, ('desc_a','desc_b'))):
                            raise ValueError('Scalar restart probe disagrees with completed pair')
                    print(json.dumps(dict(event='verified_match_restart', probes=len(probes))), flush=True)
        elif phase == 'match' and automatic():
            import torch
            plan = cuda_plan(torch, 'fine_match')
            pool_batch = 16 if joint else min(64,16*plan['max_pairs'])
            if joint and not (out/'match_completion.json').exists():
                inventory, tables = read(out/'inventory.json'), read(out/'seed_tables.json')
                nested_assets(inventory); nested_assets(tables)
                backend = SegMASt3RAdapter(pool_batch)
                cache = PairFeatureCache(out/'pair_features', inventory, backend)
                probes = cache.probes(tables, max(4, min(8, plan['max_pairs'])))
                if probes:
                    pair_batch, reuse_tokens = backend.calibrate(probes, plan['max_pairs'], plan['pool_masks'])
                    pool_batch = backend.pool_batch
                    descriptor_path = backend.binding.get('descriptor_path')
        if descriptor_path is not None:
            inputs['descriptor_path'] = descriptor_path
        if pool_batch != 16:
            inputs['pool_batch'] = pool_batch
        if reuse_tokens or pair_batch != 1:
            inputs.update(pair_batch=pair_batch, reuse_tokens=reuse_tokens)
    binding,reused=phase_binding(out,phase,inputs)
    if reused:return
    paths=[]
    if args.match_head=='lgv2' and phase in {'match','review'}:
        from realsg.fine_match_evidence import ReciprocalMatcher
        matcher=ReciprocalMatcher()
    else:
        matcher=None
    if phase=='seeds':
        from realsg.segmast3r_adapter import model_binding
        model_binding() # Fail before any paid request if model setup is incomplete.
        inventory=read(out/'inventory.json') if (out/'inventory.json').exists() else build_parent_inventory(coarse,args.amg,out,args.original_owner)
        nested_assets(inventory)
        tables=build_seed_tables(inventory,Settings.load(args.gpt_config),out,binding)
        atomic_json(out/'seed_tables.json',tables)
        paths=[out/'inventory.json',out/'seed_tables.json']
    else:
        if cache is None:
            inventory=read(out/'inventory.json');tables=read(out/'seed_tables.json');nested_assets(inventory);nested_assets(tables)
            if phase == 'match' or (phase == 'review' and joint):
                backend = SegMASt3RAdapter(pool_batch, pair_batch, reuse_tokens, descriptor_path)
                cache = PairFeatureCache(out/'pair_features', inventory, backend)
        if prior and cache is not None:
            cache.import_completed_pairs(prior)
        if phase=='match':
            if joint:
                from realsg.fine_joint_association import match_joint_parents
                cache.matcher=matcher
                match_joint_parents(out,inventory,tables,binding,backend,cache)
            else:match_parents(out,inventory,tables,binding,backend,cache)
            paths=[out/'assignment_drafts.json',out/'matching_audit.json']
        elif phase=='review':
            drafts=read(out/'assignment_drafts.json')
            if joint:
                from realsg.fine_joint_association import review_joint_parents
                cache.matcher=matcher
                reviews=review_joint_parents(out,inventory,tables,drafts,Settings.load(args.gpt_config),backend,cache)
            else:
                for pid,draft in drafts.items():
                    validate_assignment_draft(inventory,pid,tables[pid],draft)
                    if not review_budget(inventory,pid,draft)['accepted']:raise ValueError('AUTO_REVIEW_BUDGET_FAILED before paid review')
                batches=build_review_batches(inventory,tables,drafts,POLICY['review_batch_frames'])
                settings=Settings.load(args.gpt_config);reviews={};out.joinpath('review').mkdir(exist_ok=True);merge_groups=[]
                atomic_json(out/'review/plan.json',batches)
                for n,batch in enumerate(batches):
                    pids=sorted(map(int,batch['parents']));folder=out/'review'/str(n)
                    images,views=render_frames(inventory,batch['review_frames']+batch['reference_frames'],pids,folder/'images')
                    req,res,obs=request_json(settings,batch,REVIEW_PROMPT,images,views,folder,validate_review)
                    from realsg.fine_mask_review import apply_outdoor_review,validate_identity_merges
                    apply_outdoor_review(tables,req,res)
                    merge_groups+=validate_identity_merges(req,res)
                    apply_review(drafts,req,res);reviews[str(n)]={'parent_ids':pids,'observations':obs}
                if merge_groups:
                    from realsg.fine_mask_review import apply_identity_merges,resolve_merge_decisions
                    accepted=resolve_merge_decisions(merge_groups)
                    tables,drafts,_=apply_identity_merges(tables,drafts,accepted)
                    atomic_json(out/'review/identity_merges.json',{'proposed':merge_groups,'accepted':accepted})
                for pid,draft in drafts.items():
                    records=[m for m in inventory['masks'] if int(m['parent_id'])==int(pid)]
                    reconcile_source_claims(records,draft)
            manual_corrections=apply_manual_identity_corrections(out,inventory,tables,drafts)
            if manual_corrections:reviews['manual_identity_corrections']=manual_corrections
            freeze_mask_assignments(inventory,tables,drafts)
            atomic_json(out/'review/disposition_tables.json',tables)
            atomic_json(out/'assignments.json',drafts);atomic_json(out/'review/reviews.json',reviews)
            paths=[out/'assignments.json',out/'review/reviews.json',out/'review/plan.json',out/'review/disposition_tables.json']
        elif phase=='point_grow':
            if (out/'review/disposition_tables.json').exists():tables=read(out/'review/disposition_tables.json')
            if joint:
                from realsg.fine_joint_association import grow_joint_points
                grow_joint_points(out,coarse,inventory,tables,read(out/'assignments.json'),binding)
            else:run_point_growth(out,coarse,inventory,tables,read(out/'assignments.json'),binding)
            paths=[out/'mask_assignment_receipt.json',out/'point_growth_draft.npz',out/'point_growth_audit.json']
        elif phase=='point_review':
            tables=read(out/'review/disposition_tables.json')
            nested_assets(read(out/'point_grow_completion.json')['outputs'])
            if joint:
                from realsg.fine_adaptive_review import review_joint_points
                review_joint_points(out,coarse,inventory,tables,Settings.load(args.gpt_config))
            else:run_point_review(out,coarse,inventory,tables,Settings.load(args.gpt_config),binding)
            paths=[out/'completed_point_owner.npz',out/'point_review/reviews.json',out/'point_review/audit.json',out/'point_review/plan.json',out/'point_review/disposition_tables.json']
            if (out/'point_review/identity_finalization.json').exists():
                paths+=[out/'point_review/identity_finalization.json']+[
                    p for p in sorted((out/'reviewed').rglob('*')) if p.is_file()]
        elif phase=='export':
            tables=read(out/'point_review/disposition_tables.json')
            recover_local_export(out)
            export_partition(out,coarse,inventory,tables,read(out/'assignments.json'))
            paths=[out/'completion.json',out/'hierarchy.json',out/'hierarchy.npz']
    finish(out,phase,binding,started,paths)

if __name__=='__main__':main()
