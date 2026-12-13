"""Scene-wide conditional review cover and immutable sent-frame accounting.

A plan is not a semantic assignment. Each propagated target needs a direct
measured witness and a post-answer identity check before it leaves the queue.
"""
from __future__ import annotations
import json
from .frontend_contract import json_sha

REVIEW_FRAME_DENOMINATOR=4

def check_joint_review_budget(scene_frames,ledger=None,task_frames=(),reference_frames=(),initial_seed_frames=()):
    domain=set(map(str,scene_frames));ledger=ledger or {}
    previous=set(ledger.get('frames',[]));task=set(map(str,task_frames));refs=set(map(str,reference_frames));seeds=set(map(str,initial_seed_frames))
    used=previous|task|(refs-seeds)
    if not used<=domain:raise ValueError('Review frame outside frozen scene domain')
    return {'scope':'scene_followup','total_frames':len(domain),'frames':sorted(used),'union_count':len(used),
            'maximum_review_frames':max(0,(len(domain)-1)//REVIEW_FRAME_DENOMINATOR),
            'frame_fraction':len(used)/max(1,len(domain)),
            'accepted':REVIEW_FRAME_DENOMINATOR*len(used)<len(domain),'new_frames':sorted(used-previous),
            'initial_seed_frames_separate':sorted(seeds),'per_parent_limit':False}

def record_dispatch(ledger,request,scene_frames,initial_seed_frames):
    """Call before transport. Retrying the same request is ledger-idempotent."""
    ledger=json.loads(json.dumps(ledger or {'frames':[],'requests':{}}))
    key=request.get('request_sha') or json_sha(request)
    tasks=sorted(set(request.get('review_frames',[])))
    refs=sorted(set(request.get('reference_frames',[])))
    entry={'task_frames':tasks,'reference_frames':refs,'request_sha':key}
    prior=ledger.setdefault('requests',{}).get(key)
    if prior is not None:
        if prior!=entry:raise ValueError('Dispatch record changed')
        return ledger
    budget=check_joint_review_budget(scene_frames,ledger,tasks,refs,initial_seed_frames)
    if not budget['accepted']:raise ValueError('GLOBAL_REVIEW_BUDGET_FAILED before dispatch')
    ledger['frames']=budget['frames'];ledger['requests'][key]=entry;ledger['budget']=budget
    return ledger

def plan_representative_review(inventory,tables,drafts,graphs,point_demand=None,ledger=None):
    """Cover every work item, share real frames across parents; never truncate."""
    bykey={k:(str(pid),i) for pid,g in graphs.items() for i,k in enumerate(g.keys)}
    pending={k for d in drafts.values() for k in d['review_keys']}
    if not pending<=set(bykey):raise ValueError('Pending mask missing geometry graph')
    covers={};witness={};direct={}
    for key in sorted(pending):
        pid,i=bykey[key];g=graphs[pid];fid=g.frame_ids[i]
        covers.setdefault(fid,set()).add(key);direct.setdefault(fid,set()).add(key)
        witness[(fid,key)]=[key]
        # A known reference would already have been used by the decoder. New
        # roots must be reviewed, not quietly promoted from predicted labels.
        for j in g.candidate_references(i):
            ref=g.keys[j]
            if ref not in pending:continue
            f=g.frame_ids[j];covers.setdefault(f,set()).add(key)
            witness.setdefault((f,key),[]).append(ref)
    demand=point_demand or {'tasks':{},'complete':False}
    point_keys=set()
    for k,task in demand.get('tasks',{}).items():
        pk='point:'+str(k);point_keys.add(pk)
        for fid in task['frames']:covers.setdefault(str(fid),set()).add(pk)
    universe=pending|point_keys;remaining=set(universe);selected=[];trace=[]
    already=set((ledger or {}).get('frames',[]));available=set(covers)
    while remaining:
        choices=[f for f in available if covers[f]&remaining]
        if not choices:break
        # Previously sent frames have zero new-frame cost. Among equal costs,
        # maximize unique tasks across all parents, never parent totals.
        reuse=[f for f in choices if f in already]
        fid=max(reuse or choices,key=lambda f:(len(covers[f]&remaining),len(direct.get(f,set())&remaining),f))
        gain=covers[fid]&remaining;selected.append(fid);available.remove(fid);remaining-=gain
        trace.append({'frame_id':fid,'gain':len(gain),'remaining':len(remaining)})
    for fid in list(selected):
        others=set().union(*(covers[f] for f in selected if f!=fid)) if len(selected)>1 else set()
        if universe<=others:selected.remove(fid)
    selected_set=set(selected);representation={};target_masks={};point_frames={}
    for k in sorted(pending):
        opts=[f for f in selected if k in covers[f]]
        if not opts:continue
        pid,i=bykey[k];g=graphs[pid]
        # Prefer showing the target itself when its frame is already selected.
        fid=next((f for f in opts if g.frame_ids[i]==f),opts[0])
        refs=sorted(set(witness[(fid,k)]));representation[k]={'frame_id':fid,'reference_mask_keys':refs,'direct':k in refs}
        target_masks.setdefault(fid,set()).update(refs)
    for k in sorted(point_keys):point_frames[k]=next((f for f in selected if k in covers[f]),None)
    # Every requested witness is itself a real task, even if not the chosen
    # representative of its own pending item.
    for f,ks in target_masks.items():
        for k in ks:
            if k not in pending:raise ValueError('Representative is not an explicit pending task')
            pid,i=bykey[k]
            if graphs[pid].frame_ids[i]!=f:raise ValueError('Representative frame mismatch')
    seeds={f for t in tables.values() for f in t['seed_frames']}
    budget=check_joint_review_budget(inventory['frames'],ledger,selected,(),seeds)
    per_parent={}
    for pid,d in drafts.items():
        taskframes=sorted({graphs[pid].frame_ids[graphs[pid].index[k]] for ks in target_masks.values() for k in ks if k in graphs[pid].index}) if pid in graphs else []
        per_parent[pid]={'pending_masks':len(d['review_keys']),'representative_task_frames':taskframes,
                         'parent_hard_limit_enforced':False}
    return {'schema':'fine_global_representative_plan_v1','inventory_sha':inventory['inventory_sha'],
            'review_frames':selected,'tasks_by_frame':{f:sorted(ks) for f,ks in target_masks.items()},
            'representation':representation,'uncovered':sorted(remaining),'trace':trace,'budget':budget,
            'pending_masks':len(pending),'point_demand_complete':bool(demand.get('complete',False)),
            'point_tasks':point_frames,'per_parent':per_parent,'conditional_coverage_only':True,
            'ready_for_paid_review':False,'reason':'Post-answer propagation and point-demand completion required'}

def build_global_batches(inventory,tables,plan,maximum_frames=5,maximum_masks=64):
    """Same-frame multi-parent tasks and complementary frames; no frame loss."""
    from .fine_mask_inventory import mask_key
    bykey={mask_key(m):m for m in inventory['masks']}
    frames=list(plan['review_frames']);remaining=set(frames);groups=[]
    perframe={f:list(plan['tasks_by_frame'].get(f,[])) for f in frames}
    related={f:set() for f in frames}
    for target,rep in plan['representation'].items():
        target_frame=bykey[target]['frame_id'];f=rep['frame_id']
        if target_frame in remaining and f in remaining:related[f].add(target_frame);related[target_frame].add(f)
    while remaining:
        f=max(remaining,key=lambda x:(len(perframe[x]),x));chosen=[f];remaining.remove(f);count=len(perframe[f])
        while remaining and len(chosen)<maximum_frames:
            options=[f for f in remaining if count+len(perframe[f])<=maximum_masks]
            if not options:break
            union=set().union(*(related[f] for f in chosen))
            f=max(options,key=lambda x:(x in union,len(perframe[x]),x));chosen.append(f);remaining.remove(f);count+=len(perframe[f])
        groups.append(chosen)
    batches=[]
    for fs in groups:
        keys=sorted({k for f in fs for k in perframe[f]});pids=sorted({str(bykey[k]['parent_id']) for k in keys},key=int)
        if not keys:continue
        items=[]
        for k in keys:
            m=bykey[k];pid=str(m['parent_id'])
            items.append({k:m[k] for k in ('parent_id','frame_id','mask_uid') }|{'candidates':[e['entity_id'] for e in tables[pid]['entities']]})
        # Two complementary seed views initially; all IDs must have pictured
        # references, so add further seed views as needed. Never omit a rival.
        refs=[]
        for pid in pids:
            table=tables[pid];todo={e['entity_id'] for e in table['entities']};available=set(table['seed_frames']);n=0
            while available and (todo or n<min(2,len(table['seed_frames']))):
                def visible(fid):return {eid for k,eid in table['labels'].items() if json.loads(k)[1]==fid}
                f=max(available,key=lambda f:(len(visible(f)&todo),f));refs.append(f);available.remove(f);todo-=visible(f);n+=1
            if todo:raise ValueError('Identity lacks a seed reference')
        refs=sorted(set(refs)-set(fs));shown=set(fs+refs)
        batch={'kind':'fine_mask_review','inventory_sha':inventory['inventory_sha'],'review_frames':fs,'reference_frames':refs,'masks':items,
               'parents':{p:{'entities':tables[p]['entities'],'seed_labels':tables[p]['labels'],
                    **({'separate_pairs':tables[p]['separate_pairs']} if tables[p].get('separate_pairs') else {})} for p in pids},
               'context_labels':{k:e for p in pids for k,e in tables[p]['labels'].items() if json.loads(k)[1] in shown},
               'source_constraints':{},'global_review_plan_sha':json_sha(plan)}
        from .fine_mask_review import IDENTITY_MERGE_PROTOCOL
        batch['identity_merge_protocol']=IDENTITY_MERGE_PROTOCOL
        batches.append(batch)
    if {f for b in batches for f in b['review_frames']}!={f for f in frames if perframe[f]}:raise ValueError('Batching lost task frames')
    return batches
