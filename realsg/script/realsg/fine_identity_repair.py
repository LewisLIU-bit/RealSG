"""Evidence-gated repair of first-round identities, never generic nearby regrouping."""
from collections import Counter
from itertools import combinations
import re
import numpy as np

POLICY={'version':'first_round_identity_repair_v2_budgeted_fragment_rescue','distance_m':.20,
        'minimum_claim_overlap':16,'minimum_overlap_fraction':.20,
        'bbox_iou':.50,'minimum_shared_amg_groups':2,'pairs_only':True,
        'rescue_contact_m':.03,'rescue_minimum_contact_points':16,'rescue_minimum_contact_fraction':.05,
        'rescue_minimum_joint_groups':2,'rescue_maximum_per_node':2,
        'rescue_maximum_per_parent':4,'rescue_maximum_scene':24}

def identity_record(entity, request):
    obj=entity['object'];x,y,X,Y=request['bbox_xyxy'];b=obj['bbox_norm']
    candidates={c['candidate_id']:c for c in request.get('internal_candidates',[])}
    masks=[{'amg_index':int(candidates[m['candidate_id']]['amg_index']),'extent':m['extent']}
           for m in obj['mask_matches'] if m['extent'] in {'whole','fragment'} and m['candidate_id'] in candidates]
    return {'request_id':request['target_uid'],'local_id':entity['local_id'],
            'multiview_request':request.get('region_request_uid'),'multiview_identity':request.get('multiview_entities',{}).get(entity['local_id']),
            'multiview_relations':request.get('multiview_relations',[]),
            'frame_id':entity['frame_id'],'name':obj['name'],'role':entity['role'],
            'requires_joint':entity['requires_joint'], 'relation_to_region':obj.get('relation_to_region'), 'masks':masks,
            'bbox_frame':[x+b[0]*(X-x),y+b[1]*(Y-y),x+b[2]*(X-x),y+b[3]*(Y-y)]}


def _name(value):
    value=re.sub(r'\s+',' ',str(value or '').strip().lower())
    return None if value in {'','unknown','unresolved','object','objects'} or ' and ' in value or value.startswith('many ') else value


def _iou(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    area=float(np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod())
    return area/max(1e-12,float((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod())-area)



def contact_statistics(a,b):
    """Exact bounded-memory nearest-surface support in BOTH directions."""
    from scipy.spatial import cKDTree
    counts=[];minimum=float('inf')
    for query,target in ((a,b),(b,a)):
        tree=cKDTree(target);count=0
        for start in range(0,len(query),16384):
            distances,_=tree.query(query[start:start+16384],k=1,workers=1)
            count+=int(np.count_nonzero(distances<=POLICY['rescue_contact_m']+1e-9))
            if len(distances):minimum=min(minimum,float(distances.min()))
        counts.append(count)
    return {'contact_distance_m':POLICY['rescue_contact_m'],'point_counts':counts,
            'fractions':[counts[0]/len(a),counts[1]/len(b)],'minimum_surface_distance_m':minimum}


def select_budgeted_rescues(candidates):
    selected=[];deferred=[];nodes=Counter();parents=Counter()
    for candidate in sorted(candidates,key=lambda p:(-min(p['identity_repair_evidence']['contact']['fractions']),
            -min(p['identity_repair_evidence']['contact']['point_counts']),p['distance_m'],p['members'])):
        parent=candidate['repair_parent_id'];members=candidate['members']
        reason=('scene_budget' if len(selected)>=POLICY['rescue_maximum_scene'] else
                'parent_budget' if parents[parent]>=POLICY['rescue_maximum_per_parent'] else
                'node_budget' if any(nodes[i]>=POLICY['rescue_maximum_per_node'] for i in members) else None)
        if reason:
            deferred.append({'members':members,'parent_id':parent,'reason':reason});continue
        selected.append(candidate);parents[parent]+=1;nodes.update(members)
    return selected,deferred

def repair_plan(points,owner,semantics,parent,metadata,claims,frame_groups,frame_support=None):
    from .coarse_assemblies import surface_distance
    ids=sorted(int(i) for i in np.unique(owner) if i>0);reasons=Counter();plans=[];weak=[]
    joint_visibility={}
    for fid,fs in (frame_support or {}).items():
        values,n=np.unique(fs['owner'],return_counts=True)
        joint_visibility[fid]=set(int(i) for i,c in zip(values,n) if i>0 and c>=32)
    rows={i:np.flatnonzero(owner==i) for i in ids}
    bounds={i:(points[rows[i]].min(0),points[rows[i]].max(0)) for i in ids}
    for a,b in combinations(ids,2):
        if parent.get(str(a)) is None or parent.get(str(a))!=parent.get(str(b)):continue
        A,B=metadata.get(str(a),{}),metadata.get(str(b),{})
        # Explicit unresolved same-request associations bypass the old same-name /
        # fragment proposal gate, but NEVER merge without actual whole-union review.
        ea,eb=A.get('identity_evidence',[]),B.get('identity_evidence',[])
        uncertain=[];separate=False
        for x in ea:
            for y in eb:
                if not x.get('multiview_request') or x.get('multiview_request')!=y.get('multiview_request'):continue
                xi=x.get('multiview_identity') or {};yi=y.get('multiview_identity') or {}
                keys={xi.get('observation_key'),yi.get('observation_key')}
                for rel in x.get('multiview_relations',[]):
                    if set(rel['observations'])==keys:
                        if rel['status']=='uncertain':uncertain.append(rel)
                        if rel['status']=='separate':separate=True
        if separate:
            reasons['explicit_multiview_separation']+=1;continue
        if uncertain and all(m.get('node_role')=='derived_object' for m in [A,B]):
            distance=surface_distance(points[rows[a]],points[rows[b]])
            counts={str(i):len(rows[i]) for i in [a,b]};small=[i for i in [a,b] if counts[str(i)]<2000]
            plans.append({'members':[a,b],'source':'explicit_multiview_uncertainty','sources':['explicit_multiview_uncertainty'],
                'member_point_counts':counts,'small_member_ids':small,'large_member_ids':[i for i in [a,b] if i not in small],
                'review_batch':'large_object_similarity' if not small else 'small_object_merge',
                'generic_complete_link':True,'allowed_relations':['same_object_fragments'],'distance_m':distance,'pair_evidence':[],
                'repair_parent_id':parent[str(a)],'identity_repair_evidence':{'kind':'explicit_multiview_uncertainty','relations':uncertain}})
            continue

        if any(m.get('node_role')!='derived_object' or m.get('requires_joint') for m in (A,B)):
            reasons['not_confirmed_derived_identity']+=1;continue
        ea,eb=A.get('identity_evidence',[]),B.get('identity_evidence',[])
        if not ea or not eb:reasons['missing_first_round_evidence']+=1;continue
        if any(x['request_id']==y['request_id'] and x['local_id']!=y['local_id'] for x in ea for y in eb):
            reasons['explicit_first_round_separation']+=1;continue
        namesa={_name(x['name']) for x in ea};namesb={_name(x['name']) for x in eb}
        if not ((namesa & namesb)-{None}):reasons['no_compatible_first_round_identity']+=1;continue
        lower=np.maximum(bounds[a][0]-bounds[b][1],bounds[b][0]-bounds[a][1])
        if np.linalg.norm(np.maximum(lower,0))>POLICY['distance_m']:continue
        evidence=None
        if A['origin_region_id']==B['origin_region_id']:
            fragment=lambda es:any(m['extent']=='fragment' for x in es for m in x['masks'])
            ca,cb=claims.get(str(a)),claims.get(str(b))
            if fragment(ea) and fragment(eb) and ca is not None and cb is not None:
                n=len(np.intersect1d(ca,cb,assume_unique=True))
                if n>=POLICY['minimum_claim_overlap'] and min(n/max(1,len(ca)),n/max(1,len(cb)))>=POLICY['minimum_overlap_fraction']:
                    evidence={'kind':'unassociated_cross_view_fragments','claim_overlap':n,
                              'claim_overlap_fractions':[n/len(ca),n/len(cb)]}
        else:
            matches=[];groups=set()
            for x in ea:
                for y in eb:
                    if x['frame_id']!=y['frame_id'] or _name(x['name'])!=_name(y['name']):continue
                    if x['role'] in {'collection','structure','part'} or y['role'] in {'collection','structure','part'}:continue
                    if _iou(x['bbox_frame'],y['bbox_frame'])<POLICY['bbox_iou']:continue
                    shared={m['amg_index'] for m in x['masks']} & {m['amg_index'] for m in y['masks']}
                    fragment=any(m['amg_index'] in shared and m['extent']=='fragment' for e in (x,y) for m in e['masks'])
                    group=frame_groups.get(x['frame_id'])
                    if shared and fragment and group is not None:
                        groups.add(group);matches.append({'frame_id':x['frame_id'],'group_id':group,'amg_indices':sorted(shared)})
            if len(groups)>=POLICY['minimum_shared_amg_groups']:
                evidence={'kind':'cross_geometric_region_same_mask_fragments','shared_mask_observations':matches,'independent_groups':len(groups)}
        weak_evidence=False
        if evidence is None:
            fragment=lambda es:any(x.get('role')=='object' and m['extent']=='fragment' for x in es for m in x['masks'])
            groups={frame_groups[fid] for fid,visible in joint_visibility.items()
                    if fid in frame_groups and a in visible and b in visible}
            if not(fragment(ea) and fragment(eb)):
                reasons['no_fragment_rescue_clues']+=1
            elif len(groups)<POLICY['rescue_minimum_joint_groups']:
                reasons['insufficient_joint_rescue_views']+=1
            else:
                contact=contact_statistics(points[rows[a]],points[rows[b]])
                if (min(contact['point_counts'])>=POLICY['rescue_minimum_contact_points'] and
                        min(contact['fractions'])>=POLICY['rescue_minimum_contact_fraction']):
                    weak_evidence=True
                    evidence={'kind':'budgeted_suspected_complementary_fragments','strength':'weak_requires_GPT',
                              'contact':contact,'joint_view_groups':sorted(groups),
                              'first_round_names':sorted((namesa & namesb)-{None}),
                              'first_round_observations':{str(a):ea,str(b):eb}}
                else:reasons['insufficient_bidirectional_contact']+=1
            if evidence is None:reasons['no_identity_repair_evidence']+=1;continue
        distance=surface_distance(points[rows[a]],points[rows[b]])
        if distance>POLICY['distance_m']:continue
        counts={str(i):len(rows[i]) for i in (a,b)};small=[i for i in (a,b) if counts[str(i)]<2000];large=[i for i in (a,b) if i not in small]
        proposal={'members':[a,b],'sources':['first_round_identity_repair'],'source':'first_round_identity_repair',
            'member_point_counts':counts,'small_member_ids':small,'large_member_ids':large,
            'review_batch':'large_object_similarity' if len(large)>=2 else 'small_object_merge',
            'generic_complete_link':True,'allowed_relations':['same_object_fragments'],'distance_m':distance,
            'identity_repair_evidence':evidence,
            'pair_evidence':[{'members':[a,b],'distance_m':distance,'visual_similarity':None,'visual_candidate':False}],
            'repair_parent_id':parent[str(a)]}
        (weak if weak_evidence else plans).append(proposal)
    selected,deferred=select_budgeted_rescues(weak)
    strong=sorted(plans,key=lambda p:(p['distance_m'],p['members']))
    return strong+selected,{'policy':POLICY,'planned_pairs':len(strong)+len(selected),
        'strong_pairs':len(strong),'rescue_eligible_pairs':len(weak),'rescue_selected_pairs':len(selected),
        'rescue_deferred':deferred,'blocked_reasons':dict(reasons)}
