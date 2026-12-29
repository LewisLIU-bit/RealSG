"""Conditional fine review: shared scene allowance, never a quota to fill."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .gpt_vision import atomic_json
from .fine_review_plan import check_joint_review_budget,record_dispatch
from .runtime_profile import timed
from .fine_mask_inventory import is_excluded_fine_identity

POLICY={'round_frame_limits':[12,8],'maximum_requests':16,'minimum_region_points':24,
        'minimum_region_fraction':.002,'point_region_size_m':.08,
        'maximum_point_witnesses':48,'maximum_point_batches':4,
        'second_round_correction_fraction':.1}


def point_review_identity_context(table):
    """Return the current parent's reviewable entities and seed labels."""
    entities=[e for e in table['entities'] if not is_excluded_fine_identity(e)]
    eligible={e['entity_id'] for e in entities}
    labels={key:entity for key,entity in table['labels'].items() if entity in eligible}
    return entities,labels


def point_review_plan_matches_parent(plan,pid):
    """Reject a persisted plan whose identities belong to another parent."""
    pid=int(pid); prefix=f'p{pid}:'
    if int(plan.get('parent_id',-1))!=pid:
        return False
    if any(not str(entity.get('entity_id','')).startswith(prefix)
           for entity in plan.get('entities',[])):
        return False
    if any(not str(entity).startswith(prefix)
           for entity in plan.get('seed_labels',{}).values()):
        return False
    for point in plan.get('points',[]):
        if int(point.get('parent_id',-1))!=pid:
            return False
        if any(not str(entity).startswith(prefix) for entity in point.get('candidates',[])):
            return False
    return True

def allowance(inventory,tables,ledger,request):
    seeds={f for t in tables.values() for f in t['seed_frames']}
    budget=check_joint_review_budget(inventory['frames'],ledger,request.get('review_frames',[]),request.get('reference_frames',[]),seeds)
    round_id=int(request.get('adaptive_round',1))
    if round_id not in (1,2):raise ValueError('Invalid adaptive review round')
    rounds=ledger.get('round_frames',{})
    earlier=set(rounds.get('1',[]))
    used=set(rounds.get(str(round_id),[]))|set(request.get('review_frames',[]))
    if round_id==2:used-=earlier
    mandatory=bool(request.get('mandatory_root_review'))
    accepted=budget['accepted'] and (mandatory or len(used)<=POLICY['round_frame_limits'][round_id-1])
    all_tasks=set(ledger.get('task_frames',[]))|set(request.get('review_frames',[]))
    # Round limits guide optional reviews. The hard scene cap is the user's
    # global strict <20% rule, so required identity roots are not blocked by an
    # unrelated fixed 12+8 frame ceiling.
    maximum_scene_frames=max(0,(len(inventory['frames'])-1)//5)
    accepted &= len(all_tasks)<=maximum_scene_frames
    accepted &= 5*len(all_tasks)<len(inventory['frames'])
    # Same-frame reuse does not permit an unbounded number of paid batches.
    from .frontend_contract import json_sha
    existing=json_sha(request) in ledger.get('requests',{})
    accepted &= (existing or mandatory
                 or len(ledger.get('requests',{}))<POLICY['maximum_requests'])
    # Mandatory fixed-identity roots may have been persisted in a prior
    # failed attempt under the old round/cap policy. Revalidate them against
    # the shared scene <20% budget, then permit their exact pending request.
    if request.get('mandatory_root_review') and budget['accepted']:
        accepted=bool(5*len(all_tasks)<len(inventory['frames'])
                      and len(all_tasks)<=maximum_scene_frames)
    return {**budget,'accepted':bool(accepted),'adaptive_round':round_id,
            'round_frames':sorted(used),'task_union_count':len(all_tasks)}

def dispatch(ledger,request,inventory,tables):
    budget=allowance(inventory,tables,ledger,request)
    if not budget['accepted']:raise ValueError('ADAPTIVE_REVIEW_BUDGET_FAILED before dispatch')
    seeds={f for t in tables.values() for f in t['seed_frames']}
    updated=record_dispatch(ledger,request,inventory['frames'],seeds)
    updated.setdefault('round_frames',{})[str(budget['adaptive_round'])]=budget['round_frames']
    updated['task_frames']=sorted(set(updated.get('task_frames',[]))|set(request.get('review_frames',[])))
    updated['adaptive_policy']=POLICY
    return updated

def second_round_useful(corrections,requested,conflicting_masks):
    return bool(requested and (corrections/max(1,requested)>=POLICY['second_round_correction_fraction'] or conflicting_masks))

@timed('local.fine_point_review_selection')
def point_witnesses(points,rows,reason,owner,runner,locked):
    """Bound competing regions spatially. A witness never labels a whole region."""
    rows=np.asarray(rows);reason=np.asarray(reason);owner=np.asarray(owner);runner=np.asarray(runner)
    # Isolated missing normals/long paths alone are insufficient to spend GPT.
    eligible=(reason.astype(int)&(2|8|32))>0
    eligible &= (runner>0)&(runner!=owner)
    # Joint growth flags long disconnected fallback with bits 1 and 64.
    # It has no runner, but deserves a visible witness if budget permits.
    eligible |= (reason.astype(int)&65)==65
    eligible &= np.asarray(locked)==0
    idx=np.flatnonzero(eligible)
    if not len(idx):return np.array([],np.int64),{'eligible_points':0,'regions':0}
    cells=np.floor(points[rows[idx]]/POLICY['point_region_size_m']).astype(np.int64)
    signatures=np.column_stack((cells,owner[idx],runner[idx]))
    _,groups=np.unique(signatures,axis=0,return_inverse=True)
    counts=np.bincount(groups);threshold=max(POLICY['minimum_region_points'],int(np.ceil(len(idx)*POLICY['minimum_region_fraction'])))
    candidates=[]
    ordered=np.argsort(groups,kind='stable');starts=np.r_[0,np.cumsum(counts)]
    for group in np.flatnonzero(counts>=threshold):
        local=idx[ordered[starts[group]:starts[group+1]]];center=np.mean(points[rows[local]],axis=0)
        order=np.argsort(np.sum((points[rows[local]]-center)**2,axis=1),kind='stable')
        # Three distributed real samples per region, all remain individual tasks.
        chosen=local[order[np.unique(np.linspace(0,len(order)-1,min(3,len(order))).astype(int))]]
        candidates.append((len(local),int(rows[chosen[0]]),rows[chosen]))
    candidates.sort(key=lambda v:(-v[0],v[1]));selected=[]
    for count,_,sample in candidates:
        selected.extend(map(int,sample))
        if len(selected)>=POLICY['maximum_point_witnesses']:break
    return np.array(selected[:POLICY['maximum_point_witnesses']],np.int64),{
        'eligible_points':len(idx),'regions':len(candidates),'minimum_region_points':threshold,'region_fraction_denominator':'eligible_competing_points'}


def review_joint_points(out,coarse,inventory,tables,settings):
    from .fine_mask_inventory import write_npz,parent_frames
    from .fine_point_review import (RawIndex,build_point_batches,render_point_batch,POINT_PROMPT,
        validate_point_review,apply_point_review,apply_point_outdoor_review,apply_point_mirror_review,
        completed_point_review)
    from .fine_mask_review import request_json
    from .fine_joint_association import complete_parent_points
    from .fine_point_growth import missing_identity_seed_rows
    from .fine_point_growth import validate_completed_owner,ORIGIN
    from .runtime_profile import PROFILE
    out=Path(out);folder=out/'point_review';folder.mkdir(exist_ok=True)
    with np.load(out/'point_growth_draft.npz') as z:state={k:z[k].copy() for k in z.files}
    vetoes={int(k[5:]):v for k,v in state.items() if k.startswith('veto_')}
    owner=state['owner'].copy();original_lock=state['locked_owner'].copy();locked=original_lock.copy();origin=state['assignment_origin'].copy()
    coarse_owner=np.load(Path(coarse)/'final_owner.npy')
    metadata=json.loads((out/'mask_assignment_receipt.json').read_text())['metadata']
    # Some fixed identities have no surviving 1 cm voxel lock. Recover only
    # uniquely GPT-labeled raw RGB-D candidates and mandate their point review.
    assignment_tables=json.loads((out/'review/disposition_tables.json').read_text()) if (out/'review/disposition_tables.json').is_file() else tables
    receipt=json.loads((out/'mask_assignment_receipt.json').read_text())
    coarse_owner=np.load(Path(coarse)/'final_owner.npy',allow_pickle=False)
    # The completed growth draft includes restored nested-mask seed locks.
    # Rebuilding only raw mask locks here would falsely reopen recovered roots.
    protected={k:e for table in assignment_tables.values() for k,e in table['labels'].items()}
    for batch in (json.loads((out/'review/plan.json').read_text()) if (out/'review/plan.json').is_file() else []):
        for mask in batch['masks']:
            from .fine_mask_inventory import mask_key
            key=mask_key(mask);protected[key]=receipt['labels'][key]
    withheld=set(receipt.get('withheld_point_masks',[]))
    seed_labels={k:v for k,v in receipt.get('labels',{}).items() if k in protected and k not in withheld}
    mandatory_roots=(missing_identity_seed_rows(receipt,inventory['masks'],coarse_owner,original_lock,seed_labels)
                     if receipt.get('labels') else {})
    # Merge with point-growth's gated roots if it already recorded them.
    if (out/'point_growth_audit.json').is_file():
        saved_roots=json.loads((out/'point_growth_audit.json').read_text()).get('missing_identity_root_review_rows',{})
        for identity,rows in saved_roots.items():
            mandatory_roots[identity]=np.unique(np.r_[mandatory_roots.get(identity,[]),rows])
    ledger_path=folder/'ledger.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else json.loads((out/'review/ledger.json').read_text())
    with np.load(inventory['source_geometry']['path']) as z:
        points=z['points'].copy();colors=z['colors'].copy();normals=z['normals'].copy() if 'normals' in z.files else None
    index=RawIndex(inventory);reviews={};plans=[];audits={};affected=set();batch_count=0;reviewed_count=0;merge_groups=[]
    audit_path=out/'point_growth_audit.json'
    root_review=json.loads(audit_path.read_text()).get('missing_identity_root_review_rows',{}) if audit_path.exists() else {}
    # Missing-root rows are keyed by fixed identity ID, while this scheduler
    # iterates coarse parent IDs. Resolve through metadata before grouping; the
    # namespaces overlap numerically (e.g. identity 97 belongs to parent 47).
    identity_parent={int(identity):int(value['parent_id'])
                     for identity,value in metadata.items()}
    required_by_parent={int(pid):set() for pid in tables}
    for identity,rows in mandatory_roots.items():
        identity=int(identity)
        if identity not in identity_parent:
            raise ValueError('Missing-root audit names unknown fixed identity: '+str(identity))
        required_by_parent[identity_parent[identity]].update(map(int,rows))
    candidates=[]
    for pid in inventory['parent_ids']:
        p=str(pid);table=tables[p];rows=np.flatnonzero(coarse_owner==pid)
        required=required_by_parent.get(int(pid),set())
        targets,detail=point_witnesses(points,rows,state['review_reason'][rows],owner[rows],state['runner_id'][rows],original_lock[rows]) if len(table['entities'])>1 else (np.array([],np.int64),{'eligible_points':0,'regions':0})
        if required:
            # Mandatory root review is a separate first-pass question. Mixing
            # optional boundary witnesses into it can consume the dispatch cap
            # before a lock is established for the vanished fixed identity.
            targets=np.asarray(sorted(required),np.int64)
        else:
            targets=np.asarray(sorted(set(map(int,targets))),np.int64)
        audits[p]={**detail,'mandatory_missing_identity_roots':len(required)}
        if len(targets):candidates.append((len(required)+detail['eligible_points'],int(pid),targets))
    # Mandatory missing-identity roots precede optional low-confidence witnesses.
    for _,pid,targets in sorted(candidates,key=lambda v:(-int(bool(required_by_parent.get(v[1]))),-v[0],v[1])):
        mandatory_parent=bool(required_by_parent.get(int(pid)))
        if ((batch_count>=POLICY['maximum_point_batches'] and not mandatory_parent)
                or (reviewed_count>=POLICY['maximum_point_witnesses'] and not mandatory_parent)):break
        continue_points=True;p=str(pid);table=tables[p]
        # The selection loop above visits every parent before any candidate is
        # dispatched. Rebuild this context here so a candidate never inherits
        # the last parent's entity table or seed labels.
        eligible_entities,eligible_seed_labels=point_review_identity_context(table)
        if not len(targets):continue
        with PROFILE.span('local.fine_point_raw_evidence',parent_id=pid):evidence=index.candidates(targets,parent_frames(inventory,pid))
        # RGB-frontmost raw witnesses only; hidden pixels never authorize a guess.
        choices={}
        for fid,data in evidence.items():
            visible=data.get('visible',np.ones(len(data['source_rows']),bool))
            for i in np.flatnonzero(visible):
                row=int(data['source_rows'][i])
                choices.setdefault(row,[]).append({'frame_id':fid,'raw_row_id':int(data['raw_row_ids'][i]),
                    'pixel_index':int(data['pixel_index'][i]),'depth_m':float(data['depth_m'][i]),
                    'depth_pixel_index':int(data.get('depth_pixel_index',data['pixel_index'])[i]),'rgb_frontmost':True})
        required=required_by_parent.get(int(pid),set())
        # Occluded optional witnesses keep their existing assignment. Mandatory
        # roots are checked against the full required set below, even on replay.
        pending=set(map(int,targets)).intersection(choices)
        audits[p]['without_visible_evidence']=len(targets)-len(pending)
        def allowed_ids(row):
            result=[]
            for key,entity in metadata.items():
                if int(entity['parent_id']) != pid or is_excluded_fine_identity(entity):
                    continue
                denied=vetoes.get(int(key))
                if denied is not None:
                    pos=np.searchsorted(denied,row)
                    if pos<len(denied) and denied[pos]==row:
                        continue
                result.append(entity['entity_id'])
            return result
        parent_plans=[]
        # Bounded local cover. Persist the exact plan before any dispatch for resume.
        saved_plan=folder/('parent_'+p+'_plan.json');reserved=ledger
        if saved_plan.exists():
            parent_plans=json.loads(saved_plan.read_text())
            if any(not point_review_plan_matches_parent(batch,pid) for batch in parent_plans):
                bound=any((folder/p).rglob('request.json'))
                if bound:
                    raise ValueError('Persisted point review plan has identities from another parent; prepare an explicit point_review restart')
                parent_plans=[]
        else:
            while pending and (mandatory_parent or batch_count+len(parent_plans)<POLICY['maximum_point_batches']):
                candidates=sorted({o['frame_id'] for row in pending for o in choices[row]})
                if mandatory_parent and not parent_plans:
                    seed_views=set(table['seed_frames'])
                    seed_candidates=[f for f in candidates if f in seed_views]
                    if seed_candidates:candidates=seed_candidates
                if not candidates:break
                fid=max(candidates,key=lambda f:(sum(any(o['frame_id']==f for o in choices[r]) for r in pending),f in ledger.get('task_frames',[]),f))
                remaining_count=POLICY['maximum_point_witnesses']-reviewed_count-sum(len(b['points']) for b in parent_plans)
                if remaining_count<=0:break
                roots=required
                eligible=[r for r in pending if any(o['frame_id']==fid for o in choices[r])]
                # Keep complementary seed context, but bound the enumerated
                # task count. Remaining required roots are appended below.
                point_cap=min(24,remaining_count)
                selected=sorted(eligible,key=lambda r:(r not in roots,r))[:point_cap]
                pts=[]
                for r in selected:
                    point={'point_id':'p'+p+'s'+str(r),'parent_id':int(pid),'source_row':r,'frame_id':fid,
                        'candidates':allowed_ids(r),
                        'observations':[next(o for o in choices[r] if o['frame_id']==fid)]}
                    if r in roots:
                        point['root_candidate']=True
                        point['root_identity_candidates']=list(point['candidates'])
                    pts.append(point)
                plan={'points':pts,'parent_id':int(pid),'reference_frames':table['seed_frames'],
                    'entities':eligible_entities,'seed_labels':eligible_seed_labels}
                if table.get('separate_pairs'):plan['separate_pairs']=table['separate_pairs']
                batch=build_point_batches(inventory,plan,maximum_points=24)[0]
                batch['adaptive_round']=2 if (mandatory_parent and ledger.get('round_frames',{}).get('2')) else 1
                batch['mandatory_root_review']=bool(set(selected)&required)
                if not allowance(inventory,tables,reserved,batch)['accepted']:batch['adaptive_round']=2
                if not allowance(inventory,tables,reserved,batch)['accepted']:
                    if batch.get('mandatory_root_review'):
                        batch['adaptive_round']=1
                        if not allowance(inventory,tables,reserved,batch)['accepted']:break
                    else:break
                # Reserve locally while planning; the persisted dispatch ledger is written only at send.
                reserved=dispatch(reserved,batch,inventory,tables);parent_plans.append(batch);pending-=set(selected)
                if mandatory_parent:break
            atomic_json(saved_plan,parent_plans)
        # Earlier failed attempts could persist an empty plan after exhausting
        # optional review caps. Mandatory erased-identity roots use the shared
        # scene <20% budget, so rebuild only that empty, unpaid plan.
        if required and parent_plans and not any(batch.get('mandatory_root_review') for batch in parent_plans):
            parent_plans=[]
        if required and not parent_plans:
            if saved_plan.is_symlink():raise ValueError('Unsafe empty root review plan')
            candidates=sorted({o['frame_id'] for row in pending for o in choices[row]})
            reserved=ledger;rebuilt=[]
            while pending and (mandatory_parent or batch_count+len(rebuilt)<POLICY['maximum_point_batches']):
                candidates=[f for f in candidates if any(o['frame_id']==f for r in pending for o in choices[r])]
                if not candidates:break
                fid=max(candidates,key=lambda f:(sum(any(o['frame_id']==f for o in choices[r]) for r in pending),f in ledger.get('task_frames',[]),f))
                eligible=[r for r in pending if any(o['frame_id']==fid for o in choices[r])]
                point_cap=24
                selected=sorted(eligible,key=lambda r:(r not in required,r))[:point_cap]
                if not selected:break
                pts=[]
                for r in selected:
                    point={'point_id':'p'+p+'s'+str(r),'parent_id':int(pid),'source_row':r,'frame_id':fid,
                        'candidates':allowed_ids(r),
                        'observations':[next(o for o in choices[r] if o['frame_id']==fid)]}
                    if r in required:
                        point['root_candidate']=True;point['root_identity_candidates']=list(point['candidates'])
                    pts.append(point)
                batch=build_point_batches(inventory,{'points':pts,'parent_id':int(pid),
                    'reference_frames':table['seed_frames'],'entities':eligible_entities,'seed_labels':eligible_seed_labels,
                    **({'separate_pairs':table['separate_pairs']} if table.get('separate_pairs') else {})},maximum_points=24)[0]
                batch['adaptive_round']=2;batch['mandatory_root_review']=bool(set(selected)&required)
                if not allowance(inventory,tables,reserved,batch)['accepted']:
                    batch['adaptive_round']=1
                    if not allowance(inventory,tables,reserved,batch)['accepted']:
                        candidates.remove(fid);continue
                reserved=dispatch(reserved,batch,inventory,tables);rebuilt.append(batch);pending-=set(selected)
            parent_plans=rebuilt;atomic_json(saved_plan,parent_plans)
        if mandatory_parent:
            # Keep already dispatched batches byte-exact; append only uncovered
            # root tasks. Optional witness caps must not truncate required review.
            covered={int(point['source_row']) for batch in parent_plans for point in batch['points']}
            pending=set(required)-covered
            reserved=ledger
            for batch in parent_plans:reserved=dispatch(reserved,batch,inventory,tables)
            while pending:
                candidates=sorted({o['frame_id'] for row in pending for o in choices.get(row,[])})
                if not candidates:raise ValueError('Mandatory root lacks visible raw RGB-D evidence')
                fid=max(candidates,key=lambda f:(sum(any(o['frame_id']==f for o in choices.get(r,[])) for r in pending),f in reserved.get('task_frames',[]),f))
                selected=sorted(r for r in pending if any(o['frame_id']==fid for o in choices.get(r,[])))[:24]
                pts=[{'point_id':'p'+p+'s'+str(r),'parent_id':int(pid),'source_row':r,'frame_id':fid,
                      'candidates':allowed_ids(r),
                      'observations':[next(o for o in choices[r] if o['frame_id']==fid)],
                      'root_candidate':True,'root_identity_candidates':allowed_ids(r)}
                     for r in selected]
                plan={'points':pts,'parent_id':int(pid),'reference_frames':table['seed_frames'],
                      'entities':eligible_entities,'seed_labels':eligible_seed_labels}
                if table.get('separate_pairs'):plan['separate_pairs']=table['separate_pairs']
                batch=build_point_batches(inventory,plan,maximum_points=24)[0]
                batch.update(adaptive_round=1,mandatory_root_review=True)
                if not allowance(inventory,tables,reserved,batch)['accepted']:
                    raise ValueError('Mandatory root review exceeds shared scene frame budget')
                reserved=dispatch(reserved,batch,inventory,tables)
                parent_plans.append(batch);pending-=set(selected)
            atomic_json(saved_plan,parent_plans)
        from .fine_point_review import split_unpaid_point_batches
        bounded=split_unpaid_point_batches(parent_plans,folder/p)
        if bounded!=parent_plans:
            parent_plans=bounded;atomic_json(saved_plan,parent_plans)
        for n,batch in enumerate(parent_plans):
            is_mandatory=bool(batch.get('mandatory_root_review'))
            if batch_count>=POLICY['maximum_point_batches'] and not is_mandatory:
                continue
            if ((reviewed_count>=POLICY['maximum_point_witnesses'] and not is_mandatory)
                    or (not continue_points and not is_mandatory)):
                continue
            if not allowance(inventory,tables,ledger,batch)['accepted']:raise ValueError('Saved point plan exceeds shared allowance')
            if any(not set(pt['candidates']) <= set(allowed_ids(pt['source_row'])) for pt in batch['points']):
                raise ValueError('Stale point review candidates violate spatial veto')
            target=folder/p/str(n)
            cached=completed_point_review(target,batch)
            if cached is None:
                with PROFILE.span('local.fine_point_review_render',parent_id=pid):images,views=render_point_batch(inventory,batch,target/'images')
                ledger=dispatch(ledger,batch,inventory,tables);atomic_json(ledger_path,ledger)
                req,res,obs=request_json(settings,batch,POINT_PROMPT,images,views,target,validate_point_review)
            else:
                ledger=dispatch(ledger,batch,inventory,tables);atomic_json(ledger_path,ledger)
                req,res,obs=cached
            before={point['source_row']:int(owner[point['source_row']]) for point in req['points']}
            applied=apply_point_review(owner,original_lock,origin,req,res,metadata)
            changed=int(np.count_nonzero(owner[applied]!=np.array([before[r] for r in applied])))
            continue_points=second_round_useful(changed,len(applied),
                bool(res.get('outdoor_points') or res.get('mirror_points')))
            locked[applied]=owner[applied];reviewed_count+=len(applied);affected.add(pid)
            apply_point_outdoor_review(tables,req,res)
            apply_point_mirror_review(tables,req,res)
            from .fine_mask_review import validate_identity_merges
            merge_groups+=validate_identity_merges(req,res)
            reviews[p+'_'+str(n)]={'parent_ids':[int(pid)],'observations':obs};plans.append(batch);batch_count+=1
    for pid in sorted(affected):
        rows=np.flatnonzero(coarse_owner==pid);ids=[int(k) for k,v in metadata.items()
            if v['parent_id']==pid and not is_excluded_fine_identity(v)]
        with PROFILE.span('local.fine_point_review_regrowth',parent_id=pid):
            owner[rows],detail=complete_parent_points(points,normals,colors,rows,locked[rows],ids,vetoes=vetoes)
        audits[str(pid)]['regrowth']=detail
        origin[rows[locked[rows]==0]]=ORIGIN['geometry']
    if any(np.any(owner[idx]==eid) for eid,idx in vetoes.items()):
        raise ValueError('Point review reintroduced a spatially vetoed identity')
    # Each required root's accepted GPT assignment above becomes its actual
    # reviewed lock. If any such task lacks a response, fail before completion.
    reviewed_rows={int(point['source_row']) for batch in plans for point in batch['points']}
    required_rows={int(r) for rows in required_by_parent.values() for r in rows}
    if not required_rows<=reviewed_rows:raise ValueError('Mandatory missing-identity roots were not reviewed')
    from .fine_point_review import retire_reviewed_empty_identities,materialize_reviewed_identities,merge_point_identities
    final_tables=tables;final_receipt=receipt;final_drafts=None;merge_context=None
    if merge_groups:
        final_receipt,final_tables,final_drafts,owner,locked,mapping,accepted=merge_point_identities(
            receipt,tables,json.loads((out/'assignments.json').read_text()),merge_groups,owner,locked,coarse_owner)
        if accepted:merge_context={'groups':accepted,'numeric_aliases':{str(k):v for k,v in mapping.items()},
                                  'original_identity_count':len(metadata)}
    active_metadata,identity_audit=retire_reviewed_empty_identities(
        final_receipt,final_tables,inventory.get('masks',[]),owner,locked,coarse_owner,
        reviewed_rows,mandatory_roots)
    if merge_context:identity_audit['identity_merges']=merge_context
    completed={'owner':owner,'locked_owner':locked,'assignment_origin':origin,
               'original_mask_locked_owner':original_lock}
    if (folder/'identity_finalization.json').exists():
        with np.load(out/'completed_point_owner.npz',allow_pickle=False) as saved:
            if set(saved.files)!=set(completed) or any(
                    not np.array_equal(saved[k],v) for k,v in completed.items()):
                raise ValueError('Completed reviewed point owner changed on replay')
    else:write_npz(out/'completed_point_owner.npz',**completed)
    if identity_audit['retired'] or merge_context:
        materialize_reviewed_identities(out,inventory,final_tables,
            final_drafts if final_drafts is not None else json.loads((out/'assignments.json').read_text()),
            final_receipt,owner,locked,coarse_owner,reviewed_rows,mandatory_roots,merge_context)
    atomic_json(folder/'disposition_tables.json',final_tables);atomic_json(folder/'reviews.json',reviews)
    atomic_json(folder/'plan.json',{'mode':'conditional_same_parent_point_review','batches':plans,'paid_point_review':bool(plans)})
    atomic_json(ledger_path,ledger)
    atomic_json(folder/'audit.json',{'mode':'conditional_same_parent_point_review','point_tasks_reviewed':reviewed_count,
        'parents':audits,'complete_review_coverage':False,'quality_accepted':False,
        'identity_finalization':identity_audit,
        'followup_budget':check_joint_review_budget(inventory['frames'],ledger),'adaptive_policy':POLICY,
        'unreviewed_points_keep_existing_assignment':True})
