"""Local signed instance partition with transitivity; no name/distance-only unions."""
from itertools import combinations
import numpy as np


def partition_identities(ids,graph):
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import lil_matrix
    ids=sorted(ids);edges={tuple(sorted(e['members'])):e for e in graph['edges']}
    separated={tuple(sorted(p)) for p in graph['explicit_separations']}
    adj={i:set() for i in ids}
    for (a,b),e in edges.items():
        if e['approved']:adj[a].add(b);adj[b].add(a)
    components=[];left=set(ids)
    while left:
        stack=[min(left)];block=set()
        while stack:
            i=stack.pop()
            if i in block:continue
            block.add(i);stack.extend(adj[i]-block)
        left-=block;components.append(sorted(block))
    groups=[];audit=[]
    for block in components:
        if len(block)==1:groups.append(block);continue
        if len(block)>24:
            groups.extend([[i] for i in block]);audit.append({'members':block,'status':'unresolved_large_conflict_block'});continue
        pairs=list(combinations(block,2));index={p:i for i,p in enumerate(pairs)}
        cost=np.full(len(pairs),.1);lower=np.zeros(len(pairs));upper=np.ones(len(pairs))
        for pair,k in index.items():
            if pair in separated:upper[k]=0.;cost[k]=100.
            elif pair in edges and edges[pair]['approved']:
                e=edges[pair];cost[k]=-float(len(e['support_groups']))*e['consensus']
            elif pair in edges and edges[pair].get('separation_groups'):cost[k]=float(len(edges[pair]['separation_groups']))
        triples=list(combinations(block,3));mat=lil_matrix((3*len(triples),len(pairs)))
        for j,(a,b,c) in enumerate(triples):
            ab,ac,bc=[index[p] for p in [(a,b),(a,c),(b,c)]]
            for row,(x,y,z) in enumerate([(ab,bc,ac),(ab,ac,bc),(ac,bc,ab)]):mat[3*j+row,x]=1;mat[3*j+row,y]=1;mat[3*j+row,z]=-1
        result=milp(cost,integrality=np.ones(len(pairs)),bounds=Bounds(lower,upper),
            constraints=LinearConstraint(mat.tocsr(),np.full(mat.shape[0],-np.inf),np.ones(mat.shape[0])),options={'time_limit':2.})
        if not result.success:
            groups.extend([[i] for i in block]);audit.append({'members':block,'status':'unresolved_solver','message':result.message});continue
        # A second near-optimal distinct partition means evidence does not select a unique identity.
        bits=result.x>.5;cut=np.where(bits,-1.,1.)
        alternate=milp(cost,integrality=np.ones(len(pairs)),bounds=Bounds(lower,upper),
            constraints=[LinearConstraint(mat.tocsr(),np.full(mat.shape[0],-np.inf),np.ones(mat.shape[0])),
                LinearConstraint(cut[None,:],np.array([1-int(bits.sum())]),np.array([np.inf]))],options={'time_limit':2.})
        ambiguous=(alternate.success and alternate.fun<=result.fun+.05) or (not alternate.success and alternate.status!=2)
        if ambiguous:
            groups.extend([[i] for i in block]);audit.append({'members':block,'status':'unresolved_competing_partitions'});continue
        remaining=set(block);proposed=[]
        while remaining:
            i=min(remaining);group={i}|{j for j in remaining if j!=i and result.x[index[tuple(sorted((i,j)))]]>.5}
            remaining-=group;proposed.append(sorted(group))
        for group in proposed:
            if len(group)<3:groups.append(group);continue
            # A single pair bridge may never join two complete multi-member objects.
            bridged=False
            for a,b in combinations(group,2):
                if b not in adj[a]:continue
                seen=set();stack=[group[0]]
                while stack:
                    i=stack.pop()
                    if i in seen:continue
                    seen.add(i);stack.extend(j for j in adj[i]&set(group) if {i,j}!={a,b} and j not in seen)
                if seen!=set(group):bridged=True;break
            if bridged:
                groups.extend([[i] for i in group]);audit.append({'members':group,'status':'unresolved_pair_bridge'})
            else:groups.append(group)
        audit.append({'members':block,'status':'solved','objective':float(result.fun)})
    return sorted(groups,key=min),audit
