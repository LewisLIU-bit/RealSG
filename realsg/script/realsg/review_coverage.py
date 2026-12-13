"""Cumulative UNION coverage, independent of relation-view counting."""
import numpy as np

POLICY={'version':'source_union_coverage_v1','component_fraction':.80,
        'member_fraction':.60,'major_member_points':2000,'minimum_relation_samples':32}


def select_coverage_views(proposal,index,relation_frames=()):
    components=proposal.get('component_members') or {str(m):[m] for m in proposal['members']}
    members=sorted({int(m) for group in components.values() for m in group})
    evidence={m:index.member(m) for m in members}
    covered={m:np.zeros(len(index.rows[m]),bool) for m in members}
    historical=set(map(int,proposal.get('identity_member_ids',[])))
    # Protect every nontrivial member, including historical individually recognized small objects.
    major=[m for m in members if len(covered[m])>=POLICY['major_member_points'] or m in historical]
    constraints=[(str(k),list(map(int,v)),POLICY['component_fraction']) for k,v in components.items()]
    constraints += [('member_'+str(m),[m],POLICY['member_fraction']) for m in major]
    sizes={key:sum(len(covered[m]) for m in group) for key,group,t in constraints}
    attained={key:0 for key,_,_ in constraints};selected=[]
    def add(fid):
        if fid in selected:return
        selected.append(fid)
        for m in members:
            positions=evidence[m].get(fid)
            if positions is not None:covered[m][positions]=True
        for key,group,t in constraints:attained[key]=sum(int(covered[m].sum()) for m in group)
    def complete():return all(attained[key]+1e-9>=t*sizes[key] for key,_,t in constraints)
    # Existing relation views do not replace coverage; all added views are transported to GPT.
    for fid in relation_frames:add(fid)
    candidates=sorted({fid for m in members for fid in evidence[m]})
    possible={m:np.zeros(len(covered[m]),bool) for m in members}
    for m in members:
        for positions in evidence[m].values():possible[m][positions]=True
    attainable={key:sum(int(possible[m].sum()) for m in group)/max(1,sizes[key]) for key,group,t in constraints}
    reachable=all(attainable[key]+1e-9>=t for key,_,t in constraints)
    while reachable and not complete():
        best=None;best_gain=0.
        for fid in candidates:
            if fid in selected:continue
            added={m:int(np.count_nonzero(~covered[m][positions])) for m in members
                   if (positions:=evidence[m].get(fid)) is not None}
            gain=sum(min(max(0,t*sizes[key]-attained[key]),sum(added.get(m,0) for m in group))/max(1,sizes[key])
                     for key,group,t in constraints)
            if gain>best_gain+1e-12:best,best_gain=fid,gain
        if best is None:break
        add(best)
    fractions={key:attained[key]/max(1,sizes[key]) for key,_,_ in constraints}
    return selected,{'policy':POLICY,'component_coverage':{k:fractions[str(k)] for k in components},
        'member_coverage':{str(m):fractions['member_'+str(m)] for m in major},
        'attainable_coverage':attainable,'selected_frames':selected,'sufficient':complete(),
        'uncovered_points':{str(m):int((~covered[m]).sum()) for m in members},
        'reason':'covered' if complete() else 'insufficient_measured_union_coverage'}
