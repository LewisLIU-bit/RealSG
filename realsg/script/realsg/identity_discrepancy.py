"""First-round entity/mask evidence versus final fine partition. No neighbour search."""
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
import copy,json
import numpy as np
from .frontend_contract import json_sha
from .object_domain import user_granularity_kind
from .stage_evidence import asset

POLICY={'schema':'first_round_partition_discrepancy_v1','minimum_points':16,
        'minimum_visible_fraction':.60,'maximum_competitor_fraction':.10,
        'maximum_members':12,'maximum_views':4,'maximum_requests':10,
        'maximum_attempts':1,'maximum_context':3}


def _rows(parts):
    return np.unique(np.concatenate(parts)) if parts else np.empty(0,np.int64)


def _intersection(a,b):
    return np.intersect1d(a,b,assume_unique=True)


def _entity_key(req,obj):
    binding=req.get('multiview_entities',{}).get(obj['local_id'],{})
    if binding.get('uncertain'):return None
    # Never equate o1 in unrelated paid requests; legacy IDs stay frame-local.
    if req.get('region_request_uid') and binding.get('entity_id'):
        return req['region_request_uid']+':'+binding['entity_id']
    return str(req['target_uid'])+':'+obj['local_id']


def collect_entity_bindings(responses,support,amg,*,index_dir=None):
    """Yield one relevant frame at a time, reusing the existing sparse AMG index.

    Rows are clipped to the actual GPT crop, not the old geometric owner. No
    source or pixel is inferred from a name, bounding box, or historical ID.
    """
    from .amg_backtracking import mapped_masks
    byframe=defaultdict(list);entries={str(f['frame_id']):f for f in amg['frames']}
    for req in responses['observations']:
        if req.get('query_state')=='completed' and req.get('internal_objects'):
            byframe[str(req['frame_id'])].append(req)
    for fid,requests in sorted(byframe.items()):
        fs=support['frames'][fid];src=np.asarray(fs['source_index']);pix=np.asarray(fs['pixel_index'])
        visible=np.asarray(fs['owner'])>0;src,pix=src[visible],pix[visible]
        needed={int(c['amg_index']) for req in requests for c in req.get('internal_candidates',[])
                if any(m['candidate_id']==c['candidate_id'] and m['extent'] in {'whole','fragment'}
                       for obj in req['internal_objects'] for m in obj['mask_matches'])}
        if not needed:continue
        cache={};path=Path(index_dir)/(fid+'.npz') if index_dir is not None else None
        if path is not None and path.exists():
            with np.load(path,allow_pickle=False) as z:
                groups=defaultdict(list)
                for rid,k,key in json.loads(str(z['metadata'])):
                    if int(k) in needed:groups[int(k)].append(z[key])
                cache={k:_rows(parts) for k,parts in groups.items()}
            # An absent entry has fewer than 16 points, below the proposal gate.
            for k in needed:cache.setdefault(k,np.empty(0,np.int64))
            width=None
        else:
            with mapped_masks(entries[fid]['mask_path']) as masks:
                width=int(masks.shape[-1]);yy,xx=np.divmod(pix,width)
                for k in needed:
                    if not 0<=k<len(masks):raise ValueError('First-round AMG index outside frozen pool')
                    cache[k]=np.unique(src[np.asarray(masks[k])[yy,xx]])
        for req in requests:
            candidates={c['candidate_id']:c for c in req.get('internal_candidates',[])}
            # RGB width is exact from the frozen frame's AMG shape. Sparse
            # frame support may cover only a subset of the image.
            frame_width=width or req.get('_rgb_width')
            if frame_width is None:
                from PIL import Image
                ref=entries[fid].get('rgb') or req.get('rgb')
                ref=ref['path'] if isinstance(ref,dict) else ref
                if ref:
                    with Image.open(ref) as image:frame_width=image.width
                else:raise ValueError('Missing frozen RGB width for mask/crop correspondence')
            x,y,X,Y=req['bbox_xyxy'];yy,xx=np.divmod(pix,int(frame_width))
            crop=np.unique(src[(xx>=x)&(xx<X)&(yy>=y)&(yy<Y)])
            entities=[];objects=req['internal_objects']
            for obj in objects:
                attached=[p for p in objects if p.get('relation_to_region')=='fixed_component'
                    and p.get('possible_host_id')==obj['local_id']
                    and user_granularity_kind(p['name'],p['entity_role'])=='part']
                pieces=[];parts=[]
                for member in [obj,*attached]:
                    for match in member['mask_matches']:
                        if match['extent'] not in {'whole','fragment'}:continue
                        c=candidates.get(match['candidate_id'])
                        if c is None:raise ValueError('First-round binding cites unknown AMG candidate')
                        rows=_intersection(cache[int(c['amg_index'])],crop)
                        if len(rows)<POLICY['minimum_points']:continue
                        parts.append(rows);pieces.append({'candidate_id':match['candidate_id'],
                            'amg_index':int(c['amg_index']),'extent':match['extent'],
                            'reason':match['reason'],'source_points':len(rows)})
                if parts:
                    entities.append({'key':_entity_key(req,obj),'local_id':obj['local_id'],
                        'name':obj['name'],'description':obj['description'],
                        'relation':obj.get('relation_to_region','uncertain'),
                        'role':user_granularity_kind(obj['name'],obj['entity_role']),
                        'rows':_rows(parts),'pieces':pieces})
            for entity in entities:
                if entity['key'] is None or entity['role'] not in {'object','part'}:continue
                if entity['relation'] not in {'main_body','independent'}:continue
                others=[e for e in entities if e['local_id']!=entity['local_id'] and e['relation']=='independent'
                        and e['role']=='object']
                yield {**entity,'frame_id':fid,'group_id':str(req.get('group_id',fid)),
                    'request_id':req.get('region_request_uid',req['target_uid']),
                    'request_sha':req['request_sha'],'call_sha':req.get('call',{}).get('sha256'),
                    'visible':np.unique(src),'competitor_rows':_rows([e['rows'] for e in others]),
                    'competitors':[{'name':e['name'],'local_id':e['local_id'],'rows':e['rows']} for e in others]}


def explicit_separation(a,b):
    if set(a.get('review_separate_ids',[]))&set(b.get('same_instance_members',[]) + b.get('prior_member_ids',[])):return True
    if set(b.get('review_separate_ids',[]))&set(a.get('same_instance_members',[]) + a.get('prior_member_ids',[])):return True
    for x in a.get('identity_evidence',[]):
        for y in b.get('identity_evidence',[]):
            if not x.get('multiview_request') or x.get('multiview_request')!=y.get('multiview_request'):continue
            refs={(e.get('multiview_identity') or {}).get('observation_key') for e in (x,y)}
            if len(refs)!=2 or None in refs:continue
            if any(r.get('status')=='separate' and set(r.get('observations',[]))==refs
                   for e in (x,y) for r in e.get('multiview_relations',[])):return True
    return False


def plan_identity_discrepancies(bindings,owner,parent,support,metadata,legacy_pairs=()):
    """Only explicit entity->mask->multiple-node discrepancies become candidates."""
    from .local_partition_review import select_evidence
    entities={};conflicts=[];node_counts=dict(zip(*np.unique(owner[owner>0],return_counts=True)))
    for evidence in bindings:
        visible=evidence['visible'];labels=owner[visible]
        ids,n=np.unique(labels,return_counts=True);denom=dict(zip(map(int,ids),map(int,n)))
        match_labels=owner[evidence['rows']];ids,n=np.unique(match_labels,return_counts=True)
        supported=[];competitors=[]
        for cid,count in zip(map(int,ids),map(int,n)):
            if cid<=0 or parent.get(str(cid)) is None or count<POLICY['minimum_points']:continue
            fraction=count/max(1,denom.get(cid,0))
            if fraction<POLICY['minimum_visible_fraction']:continue
            assigned=visible[labels==cid]
            competition=len(_intersection(assigned,evidence['competitor_rows']))/max(1,len(assigned))
            if competition>POLICY['maximum_competitor_fraction']:
                conflicts.append({'entity':evidence['key'],'frame':evidence['frame_id'],'node':cid,
                    'reason':'independent_entity_competition','fraction':competition});continue
            supported.append({'node':cid,'points':count,'visible_fraction':fraction})
        for competitor in evidence['competitors']:
            ci,cn=np.unique(owner[competitor['rows']],return_counts=True)
            competitors.extend({'node':int(i),'points':int(n),'name':competitor['name']}
                for i,n in zip(ci,cn) if i>0 and n>=POLICY['minimum_points'])
        byparent=defaultdict(list)
        for s in supported:byparent[parent[str(s['node'])]].append(s)
        for pid,stats in byparent.items():
            key=(evidence['key'],pid)
            item=entities.setdefault(key,{'members':set(),'evidence':[],'context':Counter()})
            item['members'].update(s['node'] for s in stats)
            item['evidence'].append({'frame_id':evidence['frame_id'],'group_id':evidence['group_id'],
                'request_id':evidence['request_id'],'request_sha':evidence['request_sha'],
                'call_sha':evidence['call_sha'],'entity_key':evidence['key'],'name':evidence['name'],
                'description':evidence['description'],'pieces':evidence['pieces'],'node_support':stats,
                'independent_competitors':competitors})
            for c in competitors:
                if parent.get(str(c['node']))==pid:item['context'][c['node']]+=c['points']
    candidates=[];settled=[];deferred=[]
    for (key,pid),item in entities.items():
        members=sorted(item['members'])
        if len(members)<2:
            settled.append({'entity':key,'members':members});continue
        if len(members)>POLICY['maximum_members']:
            deferred.append({'members':members,'reason':'member_budget','entity':key});continue
        candidates.append({'members':members,'parent_id':pid,'evidence':item['evidence'],
            'context_weights':dict(item['context']),'origin':'first_round_entity_partition_discrepancy'})
    # Keep strong old ambiguity/semantic evidence, but remove the broad same-name
    # contact rescue. All share ONE bounded executor and one request budget.
    for p in legacy_pairs:
        if p.get('identity_repair_evidence',{}).get('strength')=='weak_requires_GPT':continue
        members=sorted(p['members']);pid=parent.get(str(members[0]))
        if len(members)<2 or pid is None or any(parent.get(str(i))!=pid for i in members):continue
        candidates.append({'members':members,'parent_id':pid,'evidence':[{
            'legacy_identity_evidence':p.get('identity_repair_evidence',{}),'node_support':[]}],
            'context_weights':{},'origin':'existing_strong_identity_repair'})
    unique={}
    for c in candidates:
        key=tuple(c['members'])
        if key not in unique:unique[key]=c
        else:
            unique[key]['evidence']+=c['evidence']
            for i,n in c['context_weights'].items():unique[key]['context_weights'][i]=unique[key]['context_weights'].get(i,0)+n
    candidates=sorted(unique.values(),key=lambda c:(c['origin']!='first_round_entity_partition_discrepancy',
        -len({e.get('group_id') for e in c['evidence'] if e.get('group_id')}),-len(c['members']),c['members']))
    # One bounded task per parent when possible.  Pair proposals are only
    # evidence edges inside the task; they are never accepted transitively.
    # This prevents N pair candidates in one coarse parent from becoming N
    # GPT calls while preserving the validator's explicit-subset rule.
    by_parent=defaultdict(list)
    for c in candidates:
        by_parent[c['parent_id']].append(c)
    tasks=[]
    for pid,items in sorted(by_parent.items(), key=lambda x:x[0]):
        items=sorted(items, key=lambda c:(-len({e.get('group_id') for e in c['evidence'] if e.get('group_id')}), c['members']))
        bucket=[];members=set()
        for c in items:
            proposed=set(c['members'])
            if bucket and len(members|proposed)>POLICY['maximum_members']:
                tasks.append({'members':sorted(members),'parent_id':pid,'identity_candidates':bucket})
                bucket=[];members=set()
            bucket.append(c);members.update(proposed)
        if bucket:
            tasks.append({'members':sorted(members),'parent_id':pid,'identity_candidates':bucket})
    used=set();ready=[]
    for task in tasks:
        if used&set(task['members']):
            deferred.append({'members':task['members'],'reason':'overlapping_frozen_task'});continue
        members=task['members']
        separate=[[a,b] for a,b in combinations(members,2)
                  if explicit_separation(metadata.get(str(a),{}),metadata.get(str(b),{}))]
        chosen,audit=select_evidence(members,support,extra_limit=POLICY['maximum_views'])
        if audit['unobservable_members'] or len({support['view_groups']['frame_to_group'][f] for f in chosen})<2:
            deferred.append({'members':members,'reason':'insufficient_bounded_views','evidence':audit});continue
        if len(ready)>=POLICY['maximum_requests']:
            deferred.append({'members':members,'reason':'request_budget'});continue
        weights=Counter()
        for c in task['identity_candidates']:
            for i,n in c['context_weights'].items():weights[i]+=n
        contexts=[i for i in sorted(weights,key=lambda i:(-weights[i],i)) if i not in members][:POLICY['maximum_context']]
        edges={tuple(pair) for c in task['identity_candidates'] for pair in combinations(c['members'],2)}
        ready.append({**task,'chosen':chosen,'evidence_audit':audit,'separate_pairs':separate,
            'edges':[{'members':list(pair),'context_ids':contexts} for pair in sorted(edges)]})
        used.update(members)
    return ready,{'policy':POLICY,'candidate_groups':len(candidates),'tasks':[t['members'] for t in ready],
        'already_single_node':settled,'competition_conflicts':conflicts,'deferred':deferred}


def discrepancy_prompt(task,semantics,components,chosen,active,errors=(),needs=()):
    from .review_images import MEMBER_PALETTE
    rows=[{'id':i,'name':semantics[str(i)].get('name'),'description':semantics[str(i)].get('description'),
           'color_rgb':MEMBER_PALETTE[n]} for n,i in enumerate(task['members'])]
    history=[]
    for c in task['identity_candidates']:
        ev=[e for e in c['evidence'] if e.get('frame_id') in chosen]
        # Unshown first-round descriptions are provenance clues, never cited as
        # current visual support. At most four source observations per candidate.
        history.append({'proposed_members':c['members'],'origin':c['origin'],
            'first_round_evidence':(ev or c['evidence'])[:4],
            'unshown_history_is_not_current_visual_proof':True})
    return ('Review a FINE INSTANCE partition discrepancy. Each view is natural RGB followed by colored complete-node support; final image is 3D context only. '
        'Earlier GPT bound numbered whole/fragment AMG masks to ONE entity, but their measured source support now falls into multiple final fine nodes. '
        'Historical entity IDs are scoped to their original request; matching names/proximity alone never prove identity. '
        'Judge the ACTUAL complete colored point sets together. Merge only complementary fragments or fixed components of ONE physical instance. '
        'Keep independent loose contents/accessories, complete independently usable modules, cabinet doors/drawers and different door leaves separate. '
        'Fixed supports, integral body surfaces and attached hardware should not remain independent just because a geometric block or close-up has its own name. '
        'A possible_host_id for a supported loose object does NOT mean fixed attachment. A mixed mask cannot prove same identity. '
        'If a node contains a mixture, do not swallow it into a host. Do not split masks or move boundaries; leave unresolved. '
        'Return multiple disjoint groups if needed; never force all displayed nodes into one union. A group must be a subset of ONE explicitly supplied proposed_members set; do not infer A+B+C from separate A+B and B+C proposals. '
        'Each accepted member needs clear evidence in the supplied images, with two independent camera groups overall, using complementary views rather than requiring co-occurrence. '
        'Explicit separate pairs cannot share a group. All context IDs remain independent context, never absorb them. '
        'Every ACTIVE ID must appear exactly once in groups/unchanged/unresolved. Only same_object_fragments is allowed. No singleton groups. '
        'This is one bounded decision: if evidence is insufficient, return unresolved; no additional-image requests. '
        'Return exactly {"groups":[{"members":[IDs],"relation":"same_object_fragments","name":"whole-instance English name","description":"brief","support_views":[provided frame IDs],"conflict_views":[],"reason":"explain same physical instance and independent contents"}],"unchanged":[IDs],"unresolved":[IDs],"needs_evidence":[]}.\n'
        +'Members: '+json.dumps(rows)+'\nACTIVE IDs: '+json.dumps(active)
        +'\nHistory mapped to FINAL node IDs: '+json.dumps(history)
        +'\nExplicit separate pairs: '+json.dumps(task['separate_pairs'])
        +'\nCONTEXT ONLY: '+json.dumps([{'id':i,'name':semantics[str(i)].get('name'),
            'color_rgb':[[255,64,64],[64,255,64],[255,200,0]][j]} for j,i in enumerate(task.get('context_ids',[]))])
        +'\nFrame order: '+json.dumps(chosen))


def validate_discrepancy(group,task,chosen,support,semantics,components,node_counts):
    from .local_partition_review import validate_group,readable_members
    members=set(group['members'])
    if not any(members<=set(c['members']) for c in task['identity_candidates']):raise ValueError('Unsupported transitive identity union')
    if any(set(pair)<=members for pair in task['separate_pairs']):raise ValueError('Explicit first-round separation')
    result=validate_group(group,task,chosen,support,semantics,components,node_counts,identity_only=True)
    cited=[f for f in group['support_views'] if readable_members(f,list(members),support['review_counts'])]
    if len({support['view_groups']['frame_to_group'][f] for f in cited})<2:raise ValueError('Insufficient independent camera groups')
    result['sources']=['first_round_partition_discrepancy'];return result


def review_identity_discrepancies(tasks,source,support,semantics,owner,points,settings,out):
    from .local_partition_review import review_fixed_tasks
    from .stage_evidence import source_dependency_assets
    if len(tasks)>POLICY['maximum_requests']:raise ValueError('Fine request budget exceeded before dispatch')
    ids,n=np.unique(owner[owner>0],return_counts=True)
    components={int(i):[int(i)] for i in ids};counts=dict(zip(map(int,ids),map(int,n)))
    binding=json_sha({'policy':POLICY,'implementation':[asset(Path(__file__)),
        asset(Path(__file__).with_name('local_partition_review.py'))],
        'source':source_dependency_assets(source),'owner':support['owner_partition_sha256'],
        'model':settings.public(),'counts':support['review_counts'],'view_groups':support['view_groups']})
    results=review_fixed_tasks(tasks,source,support,semantics,components,counts,points,owner,out,settings,
        'fine_identity_discrepancy',binding,prompt_builder=discrepancy_prompt,
        group_validator=validate_discrepancy,maximum_attempts=1,retry_transport=False)
    decisions=[]
    for r in results:
        decisions.append({'members':r['task_members'],'observations':r['observations'],
            'decision':{'decision':'unclear','reason':'Bounded identity evidence container'},'active_for_partition':False})
        decisions.extend(r['groups'])
    return decisions,results
