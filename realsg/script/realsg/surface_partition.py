"""Sparse candidate-supported Potts refinement with conservative local rollback.

Block coordinate ICM monotonically decreases the discrete energy; it is not a
claim of global optimality. Candidate support gates prevent nearest-neighbour
label filling outside masks. No synthetic points are introduced.
"""
import numpy as np
from scipy.spatial import cKDTree

POLICY={'version':'measured_surface_partition_v1','minimum_groups':2,'support_fraction':.65,
        'radius_m':.025,'neighbours':6,'normal_cosine':.90,'smoothness':.20,
        'maximum_sweeps':6,'block_points':16384,'interleaved_fraction':.45}


def make_surface_edges(points,normals=None):
    points=np.asarray(points);n=len(points);tree=cKDTree(points)
    for start in range(0,n,POLICY['block_points']):
        stop=min(n,start+POLICY['block_points']);query=points[start:stop]
        distances,indices=tree.query(query,k=min(n,POLICY['neighbours']+1),distance_upper_bound=POLICY['radius_m'],workers=1)
        if distances.ndim==1:distances=distances[:,None];indices=indices[:,None]
        src=np.repeat(np.arange(start,stop),indices.shape[1]);dst=indices.reshape(-1);distance=distances.reshape(-1)
        valid=(dst<n)&(src<dst)&np.isfinite(distance);src,dst,distance=src[valid],dst[valid],distance[valid]
        weight=np.exp(-np.square(distance/max(POLICY['radius_m']/2,1e-6)))
        if normals is not None:
            normal=np.asarray(normals);a=normal[src];b=normal[dst]
            denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
            cosine=np.zeros(len(src));ok=denom>1e-8;cosine[ok]=np.abs(np.sum(a[ok]*b[ok],axis=1)/denom[ok])
            weight*=np.where(cosine>=POLICY['normal_cosine'],cosine,0.)
        keep=weight>1e-8
        yield src[keep],dst[keep],weight[keep]


def solve_partition(points,initial,candidates,*,normals=None):
    """Sparse label expansion, accepting only strictly decreasing energy steps.

    A proposal moves an independent set of graph vertices, so simultaneous
    updates have exactly additive deltas. Candidate-supported labels only.
    """
    from scipy.sparse import coo_matrix,csr_matrix
    initial=np.asarray(initial,np.int32);labels=initial.copy();n=len(labels)
    options={};probabilities={}
    for label,entry in sorted(candidates.items()):
        pos=np.asarray(entry['positions'],np.int64);q=np.asarray(entry['probability'],float);groups=np.asarray(entry['groups'])
        eligible=(groups>=POLICY['minimum_groups'])&(q>=POLICY['support_fraction'])
        if eligible.any():
            options[int(label)]=pos[eligible];probabilities[int(label)]=np.clip(q[eligible],1e-6,1.)
    if not options:return labels,{'active_points':0,'changed_points':0,'energy':[],'local_optimum':True}
    active=np.unique(np.concatenate(list(options.values())))
    current_cost=np.full(n,-np.log(.55));anchor=np.zeros(n,np.int32)
    # Only uniquely >=.95 supported labels are anchors; resolve competing anchors by abstaining.
    anchor_count=np.zeros(n,np.uint8)
    for k,pos in options.items():
        q=probabilities[k];same=initial[pos]==k;current_cost[pos[same]]=-np.log(q[same])
        sure=pos[q>=.95];anchor[sure]=k;anchor_count[sure]+=1
    anchor[anchor_count!=1]=0
    src=[];dst=[];weights=[]
    for a,b,w in make_surface_edges(points,normals):
        # Independent, multi-group high-confidence mask interiors provide a
        # measured discontinuity; smoothness must not glue them merely because
        # their surfaces are close and have similar normals.
        boundary=(anchor[a]>0)&(anchor[b]>0)&(anchor[a]!=anchor[b])
        w=w*np.where(boundary,.05,1.)
        src.append(a);dst.append(b);weights.append(w)
    if src:
        a=np.concatenate(src);b=np.concatenate(dst);w=np.concatenate(weights)
        adjacency=coo_matrix((np.r_[w,w],(np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
    else:a=b=np.empty(0,np.int64);w=np.empty(0);adjacency=csr_matrix((n,n))
    def energy():return float(current_cost[active].sum()+POLICY['smoothness']*np.sum(w*(labels[a]!=labels[b])))
    history=[energy()];changes=0
    for sweep in range(POLICY['maximum_sweeps']):
        changes=0
        for k,pos in options.items():
            unary=-np.log(probabilities[k]);allowed=(labels[pos]!=k)&((anchor[pos]==0)|(anchor[pos]==k))
            if not allowed.any():continue
            same_current=np.zeros(n,float)
            for current in np.unique(labels[pos[allowed]]):
                relevant=pos[allowed&(labels[pos]==current)]
                same_current[relevant]=np.asarray(adjacency[relevant]@(labels==current).astype(float)).ravel()
            same_new=np.asarray(adjacency[pos]@(labels==k).astype(float)).ravel()
            delta=unary-current_cost[pos]+POLICY['smoothness']*(same_current[pos]-same_new)
            proposal=pos[allowed&(delta < -1e-10)]
            if not len(proposal):continue
            # Deterministic local-ID minima form an independent set: no two
            # simultaneously moved vertices share a Potts edge.
            proposed=np.zeros(n,bool);proposed[proposal]=True
            blocked=np.zeros(n,bool)
            pair=proposed[a]&proposed[b];blocked[np.maximum(a[pair],b[pair])]=True
            chosen=proposal[~blocked[proposal]]
            ix=np.searchsorted(pos,chosen);labels[chosen]=k;current_cost[chosen]=unary[ix];changes+=len(chosen)
        history.append(energy())
        if history[-1]>history[-2]+1e-7:raise AssertionError('Surface coordinate descent increased energy')
        if not changes:break
    return labels,{'active_points':len(active),'changed_points':int(np.count_nonzero(labels!=initial)),
                   'energy':history,'sweeps':len(history)-1,'local_optimum':not bool(changes)}


def inspect_interleaving(points,owner,metadata,normals=None):
    """Diagnostic, not automatic same-object merging; close distinct objects are valid."""
    owner=np.asarray(owner);ids,counts=np.unique(owner,return_counts=True)
    incident=np.zeros(len(owner),bool);cross=np.zeros(len(owner),bool)
    for a,b,w in make_surface_edges(points,normals):
        incident[a]=True;incident[b]=True;different=owner[a]!=owner[b]
        cross[a[different]]=True;cross[b[different]]=True
    result=[]
    totals=dict(zip(*np.unique(owner[incident],return_counts=True)))
    numerators=dict(zip(*np.unique(owner[cross],return_counts=True)))
    for k in ids:
        fraction=int(numerators.get(k,0))/max(1,int(totals.get(k,0)))
        if fraction>=POLICY['interleaved_fraction']:
            result.append({'node_id':int(k),'surface_cross_fraction':fraction,
                'action':'inspect_evidence_not_distance_merge','role':metadata.get(str(k),{}).get('node_role')})
    return result
