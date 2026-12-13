"""Bounded same-parent whole-node review. Geometry proposes; GPT decides unions."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import copy,json,math
import numpy as np
from .frontend_contract import json_sha
from .stage_evidence import asset,source_dependency_assets
from .identity_discrepancy import explicit_separation,discrepancy_prompt,validate_discrepancy
from .local_partition_review import select_evidence,review_fixed_tasks

POLICY={'schema':'fine_whole_node_merge_review_v1','maximum_members':12,'maximum_views':4,
        'maximum_context':3,'small_points':2000,'local_gap_m':.12,'maximum_requests':30}

def plan_fine_reviews(owner,parent,semantics,metadata,first_round_evidence,support,budget,*,points,include_singletons=False,reviewed_pairs=(),priority_candidates=()):
    ids=sorted(int(i) for i in np.unique(owner) if i>0 and str(int(i)) in parent)
    rows={i:np.flatnonzero(owner==i) for i in ids}
    bounds={i:(points[rows[i]].min(0),points[rows[i]].max(0)) for i in ids}
    reviewed={tuple(sorted(map(int,p))) for p in reviewed_pairs};priority={tuple(sorted(map(int,p))) for c in priority_candidates for p in combinations(c['members'],2)}
    adj=defaultdict(set);reasons={}
    for a,b in combinations(ids,2):
        if parent[str(a)]!=parent[str(b)] or explicit_separation(metadata.get(str(a),{}),metadata.get(str(b),{})):continue
        A,B=bounds[a],bounds[b];gap=float(np.linalg.norm(np.maximum(np.maximum(A[0]-B[1],B[0]-A[1]),0)))
        na,nb=[semantics[str(i)].get('name','unknown') for i in (a,b)]
        small=min(len(rows[a]),len(rows[b]))<POLICY['small_points']
        unsure=any(metadata.get(str(i),{}).get('requires_joint') or semantics[str(i)].get('name')=='unknown' for i in (a,b))
        overlaps=bool(np.all(np.minimum(A[1],B[1])>=np.maximum(A[0],B[0])))
        same=na==nb and na!='unknown'
        key=(a,b)
        if key in priority or (gap<=POLICY['local_gap_m'] and (small or unsure or overlaps or same)):
            adj[a].add(b);adj[b].add(a);reasons[(a,b)]={'gap_m':gap,'small':small,'unknown_or_joint':unsure,'bounds_overlap':overlaps,'same_name':same,'reviewed_together':key in reviewed,'first_round_candidate':key in priority}
    def weight(a,b):
        cue=reasons.get(tuple(sorted((a,b))),{})
        return 8*bool(cue.get('first_round_candidate'))+4*bool(cue and not cue.get('reviewed_together'))+2*bool(cue.get('same_name'))+bool(cue.get('bounds_overlap'))+bool(cue.get('small'))
    remaining=set(adj);tasks=[];deferred=[]
    while remaining:
        eligible=[pair for pair in reasons if pair[0] in remaining and pair[1] in remaining]
        if not eligible:break
        # Reserve the strongest overlooked edge before filling a bounded batch.
        # Summed degree alone can spend all slots on already-reviewed neighbors.
        seed_pair=max(eligible,key=lambda pair:(reasons[pair]['first_round_candidate'],not reasons[pair]['reviewed_together'],weight(*pair),-pair[0],-pair[1]))
        seed=seed_pair[0];members=list(seed_pair);remaining.difference_update(members)
        while len(members)<POLICY['maximum_members']:
            choices=[i for i in remaining if any(i in adj[j] for j in members)]
            if not choices:break
            node=max(choices,key=lambda i:(sum(weight(i,j) for j in members if i in adj[j]),sum(i in adj[j] for j in members),-i));remaining.remove(node);members.append(node)
        if len(members)<2:continue
        tasks.append({'members':sorted(members),'parent_id':parent[str(seed)]})
    batch={i:n for n,t in enumerate(tasks) for i in t['members']}
    cross=[{'members':list(pair),'proposal_cues':cue,'reason':'cross_batch'} for pair,cue in reasons.items() if batch.get(pair[0])!=batch.get(pair[1])]
    deferred.extend(cross)
    used={i for t in tasks for i in t['members']}
    if include_singletons:
        tasks += [{'members':[i],'parent_id':parent[str(i)]} for i in ids if i not in used and semantics[str(i)].get('name')=='unknown']
    ready=[]
    for task in tasks:
        members=task['members'];chosen,audit=select_evidence(members,support,extra_limit=POLICY['maximum_views'])
        if audit['unobservable_members'] or len({support['view_groups']['frame_to_group'][f] for f in chosen})<(2 if len(members)>1 else 1) or not chosen:
            deferred.append({**task,'reason':'insufficient_evidence'});continue
        contexts=sorted((i for i in ids if i not in members and parent[str(i)]==task['parent_id']),key=lambda i:min(float(np.linalg.norm((bounds[i][0]+bounds[i][1])/2-(bounds[j][0]+bounds[j][1])/2)) for j in members))[:3]
        edges=[{'members':[a,b],'context_ids':contexts,'proposal_cues':reasons.get((a,b),{})} for a,b in combinations(members,2)]
        task.update(chosen=chosen,evidence_audit=audit,edges=edges,novel_pairs=sum((a,b) not in reviewed for a,b in combinations(members,2) if (a,b) in reasons),priority_pairs=sum((a,b) in priority for a,b in combinations(members,2)),separate_pairs=[[a,b] for a,b in combinations(members,2) if explicit_separation(metadata.get(str(a),{}),metadata.get(str(b),{}))],
          identity_candidates=[{'members':members,'origin':'bounded_local_whole_node_review','evidence':[e for i in members for e in first_round_evidence.get(str(i),{}).get('identity_evidence',[])[:2]],'context_weights':{},'first_round_candidates':[c for c in priority_candidates if set(c['members'])&set(members)]}])
        ready.append(task)
    small={i for t in ready for i in t['members'] if len(rows[i])<POLICY['small_points']}
    limit=min(len(ready),30,max(10,math.ceil(len(small)/8))) if budget is None else min(len(ready),budget)
    ready.sort(key=lambda t:(-t.get('priority_pairs',0),-t.get('novel_pairs',0),not any(semantics[str(i)].get('name')=='unknown' for i in t['members']),-len(t['members']),t['members']))
    deferred += [{**t,'reason':'request_budget'} for t in ready[limit:]]
    return ready[:limit],{'policy':POLICY,'candidate_small_nodes':len(small),'request_budget':limit,'candidate_tasks':len(ready),'reviewed_pair_count':len(reviewed),'priority_pair_count':len(priority),'cross_batch_candidates':len(cross),'deferred':deferred}

def prompt(task,semantics,components,chosen,active,errors=(),needs=()):
    text=discrepancy_prompt(task,semantics,components,chosen,active,errors,needs).replace(
      'Earlier GPT bound numbered whole/fragment AMG masks to ONE entity, but their measured source support now falls into multiple final fine nodes.',
      'This bounded local set may contain duplicate fragments, genuinely independent small objects, or already mixed nodes. Locality, old names and overlap are only scheduling cues; inspect all complete colored nodes in the actual RGB views.').replace(
      'Return exactly {',
      'Also return mixed_nodes as a list of active IDs whose complete support mixes different physical objects; each must also be unresolved. You may include separations with members, reason and support_views for explicit independent pairs. Also return node_names as a list of {"id": active ID, "name": defensible English category or null, "description": brief} for every unchanged or unresolved ID. A single-member task is naming only. Return {')
    readable=task.get('member_readable_frames',{})
    return text+'\nWHOLE-NODE DECISION CHECK: two fragments of the SAME cabinet door may merge, including its attached handle; DIFFERENT independently openable doors/drawers stay separate. Integral seat/back surfaces of one furniture body may merge; loose accessories remain independent. Do not mistake one texture patch for one object. For each returned group, support_views must collectively include at least one listed readable frame for EVERY member and two camera groups overall. Cite all necessary supplied frames, not just the most attractive close-up. A partial or occluded view of a member is not evidence that it is a different object. Put a retained ID in unchanged OR unresolved, never both. Give node_names for every unmerged ID, including already named IDs if its old name is wrong.\nPer-member readable frame IDs (only the supplied images): '+json.dumps(readable)


def review_fine_tasks(tasks,source,settings,*,support,owner,points,semantics,out):
    counts={int(i):int(n) for i,n in zip(*np.unique(owner[owner>0],return_counts=True))};components={i:[i] for i in counts}
    binding=json_sha({'implementation':asset(__file__),'executor':asset(Path(__file__).with_name('local_partition_review.py')),'source':source_dependency_assets(source),'owner':support['owner_partition_sha256'],'model':settings.public()})
    from .local_partition_review import readable_members
    prepared=[]
    for task in tasks:
        task=copy.deepcopy(task)
        task['member_readable_frames']={str(i):[f for f in task['chosen'] if i in readable_members(f,task['members'],support['review_counts'])] for i in task['members']}
        prepared.append(task)
    results=review_fixed_tasks(prepared,source,support,semantics,components,counts,points,owner,out,settings,'fine_whole_node',binding,prompt_builder=prompt,group_validator=validate_discrepancy,maximum_attempts=1,retry_transport=False)
    return [g for r in results for g in r['groups']],results

def apply_fine_merges(owner,parent,semantics,metadata,observations,decisions):
    final=owner.copy();sem=copy.deepcopy(semantics);meta=copy.deepcopy(metadata);obs=copy.deepcopy(observations);mapping={str(int(i)):str(int(i)) for i in np.unique(owner) if i>0};used=set()
    for group in decisions:
        if not group.get('active_for_partition'):continue
        members=list(map(str,group['members']));decision=group['decision']
        if len(members)<2 or len(set(members))!=len(members) or used.intersection(members):raise ValueError('Overlapping or invalid fine merge')
        if any(m not in mapping for m in members) or len({parent[m] for m in members})!=1:raise ValueError('Fine merge crosses parent or unknown node')
        if decision['relation']!='same_object_fragments':raise ValueError('Fine merge requires one physical instance')
        used.update(members);keep=min(members,key=int);final[np.isin(owner,list(map(int,members)))]=int(keep)
        sem[keep].update(name=decision['name'],description=decision['description'],provider='fine_whole_node_GPT')
        lineage=sorted({int(v) for m in members for v in [m,*meta[m].get('prior_member_ids',[])]})
        evidence=[e for m in members for e in meta[m].get('identity_evidence',[])]
        separate_ids=sorted({i for m in members for i in meta[m].get('review_separate_ids',[])})
        meta[keep].update(prior_member_ids=lineage,review_separate_ids=separate_ids,identity_evidence=evidence,node_role='reviewed_object',identity_unresolved=False,requires_joint=False,stable_identity=True)
        obs[keep]=[o for m in members for o in observations.get(m,[])]+group.get('observations',[])
        for m in members:
            mapping[m]=keep
            if m!=keep:sem.pop(m);meta.pop(m);obs.pop(m,None)
    if not np.array_equal(final>0,owner>0):raise ValueError('Fine union changed source domain')
    return final,sem,meta,obs,mapping
