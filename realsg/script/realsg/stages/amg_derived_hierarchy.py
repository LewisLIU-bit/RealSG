#!/usr/bin/env python3
"""Derive fixed fine regions from shared AMG/first-round GPT, without v19 inference."""
import argparse,copy,json,sys,subprocess,time
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
S=Path(__file__).resolve().parents[2];sys.path.insert(0,str(S))
from realsg.coarse_assemblies import write_json
from realsg.stage_evidence import asset
from realsg.frontend_contract import json_sha
from realsg.entity_incidence import load_measurement_support,build_measurement_support
from realsg.derived_partition import resolve_partition
from realsg.region_attribute_reduction import parse_target_response
from realsg.name_consensus import reduce_region,canonical_name
from realsg.object_domain import user_granularity_kind
from realsg.gpt_vision import Settings


def fine_assembly_prompt(proposal,semantics,chosen):
    colors=[[0,255,255],[255,0,255],[255,255,0],[0,128,255],[128,255,0],[255,128,0]]
    members=[{'id':i,'name':semantics[str(i)]['name'],'description':semantics[str(i)].get('description'),
        'member_color_rgb':colors[k%6]} for k,i in enumerate(proposal['members'])]
    return ("Review ONE proposed fine same-instance union, never a coarse functional group. "
        "Each view has natural, cyan-union and individually colored member pictures. "
        "Merge ONLY complementary fragments or fixed attached components of ONE physical instance. "
        "Reject nearby separate objects, even with identical names/material. Sofa and loose throw pillow, "
        "shelf and its contents, table and its contents, different door leaves, cabinet doors/drawers, "
        "monitor/keyboard/mouse must stay separate. Fitted seat/back cushions, chair legs/arms, "
        "door-leaf hardware/inset glazing and laptop screen/base may belong to their same object. "
        "A sofa may stay split into complete left/right seat modules, each with its own seat and back; "
        "do not keep fitted back cushions, seat cushions or arms as standalone objects. "
        "For every category, fixed structural surfaces and complementary fragments belong to their physical body; freely placed contents and accessories remain independent. A whole-object name on a partial region does not prove a separate complete instance. "
        "A residual region can merge only if the ACTUAL marked samples all fit the SAME object, "
        "not just because its old name matches. Unknown points are not automatic fragments. "
        "Do not draw new boundaries or split masks. Require clear whole-union evidence in at least "
        "two independent groups. Uncertainty means unclear, keep current partition. "
        "Return exactly {\"decision\":\"accept|reject|unclear\",\"relation\":\"same_object_fragments\" or null,"
        "\"name\":string or null,\"description\":string,\"support_views\":[frame IDs],"
        "\"conflict_views\":[frame IDs],\"reason\":string}. "
        +" This is FIRST-ROUND IDENTITY REPAIR, not a spatial-neighbor merge search. "
        +"Existing first-round instances stay separate unless the supplied repair evidence and pictures clearly establish the SAME instance. "
        +"Explicit multiview-uncertainty candidates are UNRESOLVED first-round observations: decide the same physical instance from the actual combined marked views, not from names or distance. "
        "Weak rescue candidates have NOT passed the strong overlap/shared-mask association gate. "
        +"Contact and matching names are fallible proposal clues, never proof of identity; reject distinct instances even if touching. "
        +"All fine repairs are conservative regardless of member point count or batch label. "
        +"Repair evidence: "+json.dumps(proposal.get("identity_repair_evidence",{}))
        +" Members: "+json.dumps(members)+" View order: "+json.dumps(chosen))


def fine_assembly_plan(points,owner,sem,parent,metadata=None,claims=None,frame_groups=None):
    from realsg.fine_identity_repair import repair_plan
    plans,_=repair_plan(points,owner,sem,parent,metadata or {},claims or {},frame_groups or {})
    return plans


def consensus(out,source,policy,coarse=None,support=None):
    if coarse is not None:
        from realsg.instance_association import finalize_instances
        finalize_instances(out,np.load(Path(coarse)/'final_owner.npy'),source,support)
    from sentence_transformers import SentenceTransformer
    from realsg.text_features import TEXT_DIR
    owner=np.load(out/'owner.npy');meta=json.loads((out/'metadata.json').read_text());responses=json.loads((out/'responses.json').read_text())
    rows=responses['observations'];names=set()
    for o in rows:
        o['parsed_response']=parse_target_response(o['response'])
        name=canonical_name(o['parsed_response'].get('canonical_name'),policy)
        if name:names.add(name)
    names=sorted(names);vectors={}
    if names:
        model=SentenceTransformer(str(TEXT_DIR),device='cpu');values=model.encode(names,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)
        vectors=dict(zip(names,values))
    order={str(f['frame_id']):i for i,f in enumerate(source['frames'])};sem={};audit=[]
    from realsg.progress import report
    for node_index,(cid,m) in enumerate(meta.items()):
        report(node_index,len(meta),'nodes','fine_name_evidence')
        obs=[o for o in rows if o['region_id']==cid];members=set(np.flatnonzero(owner==int(cid)).tolist())
        result=reduce_region(obs,members,order,policy,vectors);audit.append({'region_id':cid,**result})
        # A stable combined-view identity is one estimator, not several votes.
        if m.get('stable_identity') and not m.get('requires_joint'):
            name=m.get('initial_name') or 'unknown'
        elif m.get('requires_joint'):name='unknown'
        else:name=result['reliable_name'] or 'unknown'
        sem[cid]={'name':name,'description':m['description'],'name_status':'unknown' if name=='unknown' else 'predicted',
            'provider':'first_round_AMG_mask_binding_consensus','reliable_name':result['reliable_name'],'entity_role':m['entity_role']}
    write_json(out/'semantics_initial.json',sem);write_json(out/'name_consensus.json',{'regions':audit,'policy':policy})
    # Joint inputs use actual fixed partition pictures. Original paid inputs remain separately preserved.
    joint=[]
    for o in rows:
        fixed=o.get('derived_joint_view')
        if fixed and (meta[o['region_id']].get('requires_joint') or sem[o['region_id']]['name']=='unknown'):
            q=copy.deepcopy(o);q.update(fixed);joint.append(q)
    write_json(out/'joint_inputs.json',{'observations':joint,'GT_used':False,'holdout_opened':False})
    return sem


def apply_joint(out):
    sem=json.loads((out/'semantics_initial.json').read_text());result=json.loads((out/'joint/responses.json').read_text())
    obs=json.loads((out/'responses.json').read_text())['observations'];by=defaultdict(list)
    for o in obs:by[o['region_id']].append(o)
    plan=json.loads((out/'joint/plan.json').read_text());requests={r['region_id']:r for r in plan['requests']}
    for row in result['regions']:
        if row['state']!='completed':raise ValueError('Fine fixed-region joint naming failed')
        cid=row['region_id'];response=row['response'];sem[cid]['name']=response['name'] or 'unknown';sem[cid]['name_status']='unknown' if response['name'] is None else 'predicted';sem[cid]['description']=response['description'];sem[cid]['provider']='fixed_fine_joint_GPT'
        req=requests[cid]
        for v in req['views']:
            i=v['view']-1
            by[cid].append({'observation_id':row['observation_id']+'_'+str(i),'frame_id':v['frame_id'],'group_id':v['group_id'],
                'proposal_id':cid,'rgb':v['rgb']['path'] if isinstance(v['rgb'],dict) else v['rgb'],
                'bbox_xyxy':next(o['derived_joint_view']['bbox_xyxy'] for o in obs if o['region_id']==cid and o['frame_id']==v['frame_id']),
                'images':req['images'][2*i:2*i+2],'call':row['attempts'][-1]['call'],'kind':'fine_joint_naming',
                'source_rows':next(o['source_rows'] for o in obs if o['region_id']==cid and o['frame_id']==v['frame_id'])})
    # Normalize exported evidence, preserve original first-round image pages and API calls.
    for cid,items in by.items():
        seen=set();clean=[]
        for o in items:
            o=copy.deepcopy(o)
            if o['observation_id'] in seen:continue
            seen.add(o['observation_id']);o['rgb']=o['rgb']['path'] if isinstance(o['rgb'],dict) else o['rgb'];o['proposal_id']=cid
            for key in ['internal_candidate_rows','amg_source','derived_joint_view','internal_candidates','target_support','mask','aligned_evidence']:
                o.pop(key,None)
            clean.append(o)
        by[cid]=clean
    write_json(out/'named_semantics.json',sem);write_json(out/'node_observations.json',dict(by))


def joint_review(out,coarse,source,settings):
    from realsg.fine_merge_review import plan_fine_reviews,review_fine_tasks,apply_fine_merges
    from realsg.review_index import VisibilityIndex
    owner=np.load(out/'owner.npy');co=np.load(coarse/'final_owner.npy')
    sem=json.loads((out/'semantics_initial.json').read_text());meta=json.loads((out/'metadata.json').read_text())
    obs=defaultdict(list)
    for o in json.loads((out/'responses.json').read_text())['observations']:
        q=copy.deepcopy(o);q['rgb']=q['rgb']['path'] if isinstance(q['rgb'],dict) else q['rgb'];q['proposal_id']=q['region_id']
        for key in ['internal_candidate_rows','amg_source','derived_joint_view','internal_candidates','target_support','mask','aligned_evidence']:q.pop(key,None)
        obs[q['region_id']].append(q)
    allowed=set(json.loads((coarse.parent/'coarse_objects/domain.json').read_text())['retained_proposal_ids'])
    parent={}
    for cid in meta:
        values=np.unique(co[owner==int(cid)]);values=values[values>0]
        if len(values)>1:raise ValueError('Fine joint needs exactly one coarse parent')
        if not len(values):continue
        if int(values[0]) in set(map(int,allowed)):parent[cid]=int(values[0])
    support=load_measurement_support(coarse/'final_support/support_manifest.json')
    fs={**support,'frames':{},'owner_partition_sha256':json_sha(owner.astype(np.int64).tolist())}
    for fid,f in support['frames'].items():
        ff=dict(f);ff['owner']=owner[np.asarray(f['source_index'])].copy();ff['owner'][np.asarray(f['owner'])<0]=-1;fs['frames'][fid]=ff
    fs['review_counts']=VisibilityIndex(fs).counts
    with np.load(source['source_geometry']['path']) as z:points=z['points']
    # Only replace slots the previous fixed-region naming plan would spend.
    naming_inputs=json.loads((out/'joint_inputs.json').read_text())['observations']
    slots=len({str(o['region_id']) for o in naming_inputs if sem[str(o['region_id'])]['name']=='unknown'})
    tasks,audit=plan_fine_reviews(owner,parent,sem,meta,meta,fs,slots,points=points,include_singletons=True)
    review=out/'joint';review.mkdir(exist_ok=True)
    write_json(review/'review_plan.json',{'tasks':tasks,'audit':audit,'replaced_naming_slots':slots})
    decisions,results=review_fine_tasks(tasks,source,settings,support=fs,owner=owner,points=points,semantics=sem,out=review) if tasks else ([],[])
    for result in results:
        for pair in result.get('separations',[]):
            a,b=map(str,pair['members'])
            for cid in (a,b):meta[cid]['prior_member_ids']=sorted({int(cid),*meta[cid].get('prior_member_ids',[])})
            meta[a].setdefault('review_separate_ids',[]).append(int(b));meta[b].setdefault('review_separate_ids',[]).append(int(a))
        for cid in result['task_members']:
            obs[str(cid)].extend(copy.deepcopy(result['observations']))
        for row in result.get('node_names',[]):
            cid=str(row['id'])
            if row['name'] and cid in sem:
                sem[cid].update(name=row['name'],description=row['description'],name_status='predicted',provider='fine_whole_node_joint_GPT')
    final,sem,meta,obs,mapping=apply_fine_merges(owner,parent,sem,meta,dict(obs),decisions)
    for cid,items in obs.items():obs[cid]=list({o['observation_id']:o for o in items}.values())
    np.save(out/'joint_owner.npy',final);write_json(out/'joint_metadata.json',meta)
    write_json(out/'joint_id_map.json',mapping);write_json(out/'named_semantics.json',sem);write_json(out/'node_observations.json',obs)
    write_json(review/'responses.json',{'regions':[],'whole_node_reviews':results,'audit':audit})
    write_json(review/'reviews.json',{str(i):{'observations':v['observations']} for i,v in enumerate(results)})


def assemble(out,coarse,source,settings,*,first_round=None,amg=None):
    from realsg.coarse_assemblies import plan_coarse_assemblies,review_coarse_assemblies,surface_distance
    owner=np.load(out/('joint_owner.npy' if (out/'joint_owner.npy').exists() else 'owner.npy'));co=np.load(coarse/'final_owner.npy');sem=json.loads((out/'named_semantics.json').read_text());meta=json.loads((out/('joint_metadata.json' if (out/'joint_metadata.json').exists() else 'metadata.json')).read_text())
    observations=json.loads((out/'node_observations.json').read_text());domain=json.loads((coarse.parent/'coarse_objects/domain.json').read_text());allowed=set(map(int,domain['retained_proposal_ids']))
    with np.load(source['source_geometry']['path']) as z:points=z['points']
    # Gate by frozen final coarse owner. Initial geometric regions are never cut across parents.
    parent={}
    for cid in meta:
        values=np.unique(co[owner==int(cid)]);values=values[values>0]
        if len(values)>1:raise ValueError('Initial fine region crosses final coarse parents')
        if len(values):parent[cid]=int(values[0])
    support=load_measurement_support(coarse/'final_support/support_manifest.json')
    # Remap existing projections to fixed fine identities; no new raw-table projection pass.
    fsupport={**support,'owner_partition_sha256':json_sha(owner.astype(np.int64).tolist()),'frames':{}}
    for fid,f in support['frames'].items():
        ff=dict(f);ff['owner']=owner[np.asarray(f['source_index'])].copy();ff['owner'][np.asarray(f['owner'])<0]=-1;fsupport['frames'][fid]=ff
    active_owner=owner.copy()
    for cid in meta:
        if parent.get(cid) not in allowed:active_owner[owner==int(cid)]=0
    from realsg.fine_identity_repair import repair_plan
    from realsg.identity_discrepancy import (collect_entity_bindings,plan_identity_discrepancies,
        review_identity_discrepancies,explicit_separation)
    from realsg.review_index import VisibilityIndex
    claim_path=out/'final_identity_claims.npz' if (out/'final_identity_claims.npz').exists() else out/'identity_repair_claims.npz'
    with np.load(claim_path,allow_pickle=False) as z:claims={k:z[k] for k in z.files}
    if (out/'joint_id_map.json').exists():
        remap=json.loads((out/'joint_id_map.json').read_text());merged=defaultdict(list)
        for k,rows in claims.items():merged[remap.get(k,k)].append(rows)
        claims={k:np.unique(np.concatenate(v)) for k,v in merged.items()}
    plans,repair_audit=repair_plan(points,active_owner,sem,parent,meta,claims,support['view_groups']['frame_to_group'],frame_support=fsupport['frames'])
    semantic_path=out/'semantic_identity_repairs.json'
    semantic_edges=json.loads(semantic_path.read_text()) if semantic_path.exists() else []
    if (out/'joint_id_map.json').exists():
        remap=json.loads((out/'joint_id_map.json').read_text())
        semantic_edges=[{**e,'members':sorted({int(remap.get(str(i),str(i))) for i in e['members']})} for e in semantic_edges]
        semantic_edges=[e for e in semantic_edges if len(e['members'])==2]
    planned={tuple(p['members']) for p in plans}
    for edge in semantic_edges:
        a,b=edge['members']
        if tuple([a,b]) in planned or a not in np.unique(active_owner) or b not in np.unique(active_owner):continue
        if parent.get(str(a))!=parent.get(str(b)):continue
        if explicit_separation(meta.get(str(a),{}),meta.get(str(b),{})):continue
        measured_distance=surface_distance(points[owner==a],points[owner==b])
        counts={str(i):int((owner==i).sum()) for i in [a,b]};small=[i for i in [a,b] if counts[str(i)]<2000]
        plans.append({'members':[a,b],'sources':['view_consensus_identity_conflict'],'source':'view_consensus_identity_conflict',
            'member_point_counts':counts,'small_member_ids':small,'large_member_ids':[i for i in [a,b] if i not in small],
            'review_batch':'large_object_similarity' if not small else 'small_object_merge','generic_complete_link':True,
            'allowed_relations':['same_object_fragments'],'distance_m':measured_distance,'pair_evidence':[],
            'identity_repair_evidence':{'kind':'spatial_consensus_semantic_conflict','view_consensus':edge}})
    fsupport['review_counts']=VisibilityIndex(fsupport).counts
    if (first_round is None)!=(amg is None):raise ValueError('First-round responses and AMG pool must be supplied together')
    bindings=collect_entity_bindings(first_round,fsupport,amg,index_dir=out/'mask_index') if first_round is not None else ()
    tasks,discrepancy_audit=plan_identity_discrepancies(bindings,active_owner,parent,fsupport,meta,plans)
    from realsg.fine_merge_review import plan_fine_reviews,review_fine_tasks
    from itertools import combinations
    reviewed_pairs=set();joint_file=out/'joint/responses.json'
    remap=json.loads((out/'joint_id_map.json').read_text()) if (out/'joint_id_map.json').exists() else {}
    if joint_file.exists():
        for result in json.loads(joint_file.read_text()).get('whole_node_reviews',[]):
            members=sorted({int(remap.get(str(i),str(i))) for i in result['task_members']})
            reviewed_pairs.update(combinations(members,2))
    priority_candidates=[c for t in tasks for c in t['identity_candidates']]
    terminal,local_audit=plan_fine_reviews(active_owner,parent,sem,meta,meta,fsupport,None,points=points,
        reviewed_pairs=reviewed_pairs,priority_candidates=priority_candidates)
    budget=local_audit['request_budget']
    discrepancy_audit['local_review']=local_audit;discrepancy_audit['actual_request_budget']=budget
    repair_audit['identity_discrepancy']=discrepancy_audit
    repair_audit['legacy_planned_pairs']=len(plans)
    repair_audit['planned_pairs']=len(terminal)
    repair_audit['semantic_consensus_pairs']=len(semantic_edges)
    repair_audit['candidates']=[{'members':p['members'],'distance_m':p['distance_m'],
        'evidence':p['identity_repair_evidence']} for p in plans]
    write_json(out/'identity_repair_audit.json',repair_audit)
    review=out/'review';review.mkdir(exist_ok=True)
    write_json(review/'terminal_plan.json',{'tasks':terminal,'audit':local_audit,'first_round_tasks':tasks})
    decisions,results=review_fine_tasks(terminal,source,settings,support=fsupport,owner=active_owner,points=points,semantics=sem,out=review) if terminal else ([],[])
    repair_audit['planned_pairs']=len(terminal)
    repair_audit['identity_discrepancy']['results']=[{'members':r['task_members'],'unresolved':r['unresolved'],
        'unchanged':r['unchanged'],'mixed_nodes':r.get('mixed_nodes',[]),'separations':r.get('separations',[]),'events':r['events']} for r in results]
    repair_audit['decisions']=[{'members':r['members'],'decision':r['decision'],
        'active_for_partition':r.get('active_for_partition',False)} for r in decisions]
    repair_audit['requests_with_images']=len({o['call']['sha256'] for r in results for o in r['observations'] if o.get('call')})
    write_json(out/'identity_repair_audit.json',repair_audit)
    accepted=[r for r in decisions if r.get('active_for_partition')]
    final=owner.copy();newmeta=copy.deepcopy(meta);newsem=copy.deepcopy(sem);newobs=copy.deepcopy(observations);used=set()
    for group in accepted:
        members=list(map(str,group['members']));keep=min(members,key=int);decision=group['decision']
        if decision['relation']!='same_object_fragments':raise ValueError('Fine cannot use coarse functional grouping')
        if used.intersection(members):raise ValueError('Fine accepted identity groups overlap')
        used.update(members)
        if len({parent[m] for m in members})!=1:raise ValueError('Fine assembly crosses coarse parents')
        final[np.isin(owner,list(map(int,members)))]=int(keep)
        newsem[keep].update(name=decision['name'],description=decision['description'],provider='fine_same_instance_assembly_GPT')
        newobs[keep]=[o for m in members for o in observations.get(m,[])]+group['observations']
        lineage=sorted({int(v) for m in members for v in [m,*meta[m].get('prior_member_ids',[])]})
        newmeta[keep].update(entity_role='object',identity_unresolved=False,node_role='reviewed_object',
            requires_joint=False,stable_identity=True,prior_member_ids=lineage)
        for m in members:
            if m!=keep:newmeta.pop(m,None);newsem.pop(m,None);newobs.pop(m,None)
    for cid,items in newobs.items():
        seen=set();clean=[]
        for o in items:
            identity=o['observation_id']
            if identity in seen:continue
            seen.add(identity);clean.append(o)
        newobs[cid]=clean
    if not np.array_equal(final>0,owner>0):raise ValueError('Fine assembly changed the assigned point domain')
    np.save(out/'assembled_owner.npy',final);write_json(out/'assembled_metadata.json',newmeta);write_json(out/'assembled_semantics.json',newsem);write_json(out/'assembled_observations.json',newobs)
    # All actual review pictures are retained even when decisions reject/defer candidates.
    write_json(review/'reviews.json',{str(i):{'observations':r['observations']} for i,r in enumerate(decisions)} | {'result_'+str(i):{'observations':r['observations']} for i,r in enumerate(results)})


def export(out,coarse,source_path,source):
    from realsg.fine_export import export_fine_level
    from realsg.structure_reconciliation import (
        reconcile_structure_nodes, reconcile_observations,
        update_coarse_native, update_structure_audit,
    )
    owner=np.load(out/'assembled_owner.npy');co=np.load(coarse/'final_owner.npy');
    meta=json.loads((out/'assembled_metadata.json').read_text())
    rowmap=np.load(coarse/'final_to_input_source_rows.npy')
    if not np.array_equal(rowmap,np.arange(len(owner))):raise ValueError('Shared source row contract changed')
    sem=json.loads((out/'assembled_semantics.json').read_text());obs=json.loads((out/'assembled_observations.json').read_text())
    domain=json.loads((coarse.parent/'coarse_objects/domain.json').read_text());keep=np.isin(co,list(map(int,domain['retained_proposal_ids'])))
    owner[~keep]=0
    from realsg.fine_export import split_unresolved_owner
    owner,unresolved=split_unresolved_owner(owner,meta)
    meta={k:v for k,v in meta.items() if v.get('node_role')!='unresolved_collection'}
    mapping={str(i):str(j+1) for j,i in enumerate(sorted(int(v) for v in np.unique(owner) if v>0))}
    final=np.zeros(len(owner),np.int32);metadata={};reviews={};coobs={str(int(k)):v for k,v in json.loads((coarse/'final_observations.json').read_text()).items()}
    assembly_to_export={}
    for key,m in meta.items():
        for prior in [int(key),*m.get('prior_member_ids',[])]:assembly_to_export[str(prior)]=mapping.get(key)
    for old,new in mapping.items():
        rows=np.flatnonzero(owner==int(old));pid=np.unique(co[rows])
        if len(pid)!=1:raise ValueError('Child has multiple coarse parents')
        final[rows]=int(new);m=meta[old];s=sem[old];nodeobs=obs.get(old,[])
        metadata[new]={'name':s['name'],'description':s['description'],'parent_id':int(pid[0]),'candidate_id':'derived_'+old,
            'node_role':m['node_role'],'parent_point_fraction':len(rows)/int((co==pid[0]).sum()),
            'support_frames':sorted({o['frame_id'] for o in nodeobs}), 'support_groups':sorted({o.get('group_id','') for o in nodeobs}),
            'prior_member_ids':m.get('prior_member_ids',[]),
            'semantic_provider':s['provider'],'entity_type':'unresolved_region' if m.get('identity_unresolved') else 'unresolved_region' if m['node_role'] in {'unresolved_collection','inherited_remainder'} else 'object_collection' if 'many ' in s['name'] or ' and ' in s['name'] else 'independent_object',
            'observations':nodeobs}
    if not np.array_equal((final>0)|unresolved,keep):raise ValueError('Final fine/coarse object+unresolved domains differ')
    original_final=final.copy()
    idmap=json.loads((coarse/'native/id_map.json').read_text())['proposal_to_native_id']
    coarse_graph=json.loads((coarse/'native/topology_map.json').read_text())
    with np.load(source['source_geometry']['path'],allow_pickle=False) as geometry:
        points=geometry['points'].copy()
    final,co,metadata,sem,removed,audit=reconcile_structure_nodes(
        final,co,metadata,sem,points,coarse_graph,idmap)
    obs=reconcile_observations(obs,removed)
    audit_path=out/'structure_reconciliation.json'
    update_structure_audit(audit_path,audit=audit,removed=removed,implementation=__file__)
    if audit:
        update_coarse_native(coarse,co,points,idmap,audit_path=audit_path)
        idmap=json.loads((coarse/'native/id_map.json').read_text())['proposal_to_native_id']
        try:
            from .coarse_objects import export_objects
            export_objects(coarse/'native',coarse.parent/'coarse_objects')
        except Exception as exc:
            raise RuntimeError('Failed to refresh coarse object subset after structure reconciliation') from exc
    np.save(out/'fine_owner.npy',final);structure=(co>0)&~keep
    structure |= (original_final>0) & (final==0)
    fs=out/'final_support';build_measurement_support(source_path,final,output_dir=fs)
    rows=export_fine_level(source_path,source,final,metadata,reviews,fs/'support_manifest.json',out,coobs)
    np.savez_compressed(out/'hierarchy.npz',fine_owner=final,coarse_owner=co,structure=structure,unresolved=unresolved,fine_export_to_source_row=rows)
    idmap=json.loads((coarse/'native/id_map.json').read_text())['proposal_to_native_id'];parents={k:int(idmap[f"{m['parent_id']:08d}"]) for k,m in metadata.items()}
    graph=json.loads((out/'topology_map_fine.json').read_text())
    for k,v in graph['object_nodes']['nodes'].items():v['parent_id']=str(parents[k])
    write_json(out/'topology_map_fine.json',graph)
    write_json(out/'hierarchy.json',{'schema':'realsg_hierarchy_v1','child_to_parent':parents,'parent_proposal_to_native':idmap,
        'assembly_node_to_export_node':assembly_to_export,
        'arrays':asset(out/'hierarchy.npz'),'policy':{'route':'first_round_AMG_backtracking','text_growth':False,'v19_used':False},
        'parent_partition_policy':'coarse_objects_evidence_preserving_partition_v3','coarse_nodes':len(idmap),'fine_nodes':len(metadata),'structure_points':int(structure.sum()),'unresolved_points':int(unresolved.sum()),
        'fine_status':'complete','quality_independently_accepted':False,
        'quality_summary':{'derived_nodes':sum(m['node_role']=='derived_object' for m in metadata.values()),'unsplit_or_unresolved_nodes':sum(m['node_role']!='derived_object' for m in metadata.values())}})
    write_json(out/'completion.json',{'status':'complete','fine_nodes':len(metadata),'assets':[asset(out/n) for n in ['hierarchy.json','hierarchy.npz','instance_cloud_fine.ply','topology_map_fine.json','features.json','semantics.json','observations.json','semantic_manifest.json','structure_reconciliation.json']]})


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['partition','consensus','joint','assembly','export'],required=True)
    for k in ['coarse','gpt-config','output','source','owner','support','responses','amg','name-policy']:p.add_argument('--'+k,required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);source_path=Path(a.source);source=json.loads(source_path.read_text());coarse=Path(a.coarse);started=time.monotonic()
    if a.phase=='partition':
        resolve_partition(np.load(a.owner),load_measurement_support(a.support,lazy=True),json.loads(Path(a.responses).read_text()),source,json.loads(Path(a.amg).read_text()),out,Settings.load(a.gpt_config))
        # Preliminary outputs are immutable once their stage receipt is written.
        for name in ['owner.npy','metadata.json','responses.json']:(out/name).replace(out/('initial_'+name))
    elif a.phase=='consensus':consensus(out,source,json.loads(Path(a.name_policy).read_text()),coarse,load_measurement_support(a.support,lazy=True))
    elif a.phase=='joint':joint_review(out,coarse,source,Settings.load(a.gpt_config))
    elif a.phase=='assembly':assemble(out,coarse,source,Settings.load(a.gpt_config),
        first_round=json.loads(Path(a.responses).read_text()),amg=json.loads(Path(a.amg).read_text()))
    elif a.phase=='export':
        # Final source retains shared source rows; use its authoritative manifest for export.
        source_path=coarse/'final_source_manifest.json';source=json.loads(source_path.read_text());export(out,coarse,source_path,source)
    write_json(out/(a.phase+'_completion.json'),{'status':'complete','seconds':time.monotonic()-started})

if __name__=='__main__':main()
