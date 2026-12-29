"""Fixed identities compete for source POINTS inside one immutable coarse parent.

No superpoint, region union, centroid assignment, point filtering, or model call.
Zeros are work queues only; validate_completed_owner forbids exporting them.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
from scipy.sparse.csgraph import dijkstra
from .frontend_contract import json_sha
from realsg.execution_tuning import query_workers
from .fine_mask_inventory import mask_key, rows_of, is_excluded_fine_identity, is_non_object_identity
from .fine_mask_assignment import validate_assignment_draft, reconcile_source_claims, boundary_conflict_rows

POLICY={'schema':'fixed_instance_point_growth_v1','neighbors':12,'radius_m':.03,
        'spacing_m':.01,'normal_weight':2.,'tangent_weight':2.,'color_weight':.5,
        'color_scale':.3,'boundary_weight':4.,'margin_min':.08,
        'maximum_cost':30.,'stability_scale':.20,
        'maximum_single_edge_cost':8.,
        'source_vote_fraction':.8,'source_vote_groups':2,
        'bootstrap_witnesses_per_component':12,'maximum_review_rounds':2,
        'review_points_per_image':96,'review_batch_frames':5,
        'quality_calibrated':False}
ORIGIN={'mask':1,'source_vote':2,'geometry':3,'point_review':4}


def freeze_mask_assignments(inventory,tables,drafts):
    if set(tables)!=set(map(str,inventory['parent_ids'])) or set(drafts)!=set(tables):
        raise ValueError('Missing parent identity tables')
    metadata={};labels={};count=0;preserved={};withheld=set()
    for pid in sorted(tables,key=int):
        table=tables[pid];draft=drafts[pid]
        validate_assignment_draft(inventory,pid,table,draft)
        if draft['review_keys']:raise ValueError('Mask review queue is not empty before point growth')
        records=[m for m in inventory['masks'] if int(m['parent_id'])==int(pid)]
        if table.get('parent_preservation'):
            if (int(pid) not in inventory.get('maskless_parent_ids',[]) or records
                    or len(table['entities'])!=1 or table['labels'] or table['seed_frames']
                    or table['parent_preservation'].get('coarse_semantics')!=inventory.get('coarse_semantics')):
                raise ValueError('Invalid maskless parent preservation')
            preserved[pid]=table['entities'][0]['entity_id']
        checked=reconcile_source_claims(records,{**draft,'review_keys':[]})
        if checked['review_keys'] or checked['raw_equivalent_conflict_pairs']:
            raise ValueError('RAW_IDENTITY_CONFLICT before freezing masks')
        for e in sorted(table['entities'],key=lambda x:x['entity_id']):
            count+=1;metadata[str(count)]={**e,'parent_id':int(pid)}
        excluded=set(draft.get('withheld_point_masks',[]))
        non_object_ids={e['entity_id'] for e in table['entities']
                        if e.get('disposition')=='exclude_non_object'}
        excluded.update(k for k,eid in draft['labels'].items() if eid in non_object_ids)
        draft['withheld_point_masks']=sorted(excluded)
        if not set(draft.get('spatial_rejections',{})) <= excluded:
            raise ValueError('Spatial rejection missing from withheld masks')
        allowed_withheld=(set(draft['labels'])-set(table['labels']))|{
            k for k,eid in draft['labels'].items() if eid in non_object_ids}
        if not excluded<=allowed_withheld:
            raise ValueError('Invalid withheld point mask')
        withheld.update(excluded)
        labels.update(draft['labels'])
    receipt={'schema':'frozen_fine_masks_v1','inventory_sha':inventory['inventory_sha'],
             'table_sha':json_sha(tables),'assignment_sha':json_sha(drafts),
             'labels':labels,'metadata':metadata}
    if preserved:receipt['preserved_parents']=preserved
    if withheld:receipt['withheld_point_masks']=sorted(withheld)
    receipt['receipt_sha']=json_sha(receipt)
    return receipt


@dataclass
class SeedState:
    owner: np.ndarray
    origin: np.ndarray
    conflict_rows: np.ndarray
    audit: dict


def build_locked_support(receipt,records,coarse_owner,frame_groups=None,*,original_seed_keys=(),vetoes=None):
    """Independent view-group votes for voxel collisions; raw labels stay intact."""
    coarse=np.asarray(coarse_owner);n=len(coarse);groups=frame_groups or {}
    metadata=receipt['metadata'];numeric={v['entity_id']:int(k) for k,v in metadata.items()}
    seed_keys=set(original_seed_keys)
    excluded_eids={v['entity_id'] for v in metadata.values() if is_excluded_fine_identity(v)}
    seed_keys={k for k in seed_keys if receipt['labels'].get(k) not in excluded_eids}
    seed_owner=None
    if seed_keys:
        low=np.full(n,len(metadata)+1,np.int32);high=np.zeros(n,np.int32)
        for m in records:
            key=mask_key(m)
            if key not in seed_keys:continue
            rows=rows_of(m);value=numeric[receipt['labels'][key]]
            low[rows]=np.minimum(low[rows],value);high[rows]=np.maximum(high[rows],value)
        seed_owner=np.where(low==high,high,0)
    vetoes=vetoes or {}
    denied_count=0
    excluded_values={int(k) for k,v in metadata.items() if is_excluded_fine_identity(v)}
    grouped={};withheld=set(receipt.get('withheld_point_masks',[]));deferred=[];usable=[];blocked=0
    for m in records:
        key=mask_key(m);eid=receipt['labels'][key];value=numeric[eid]
        sr=rows_of(m)
        if np.any(sr<0) or np.any(sr>=n) or np.any(coarse[sr]!=int(m['parent_id'])):
            raise ValueError('Cross-parent or invalid mask point support')
        # The expensive raw equality pass has already run at freeze; retain
        # provenance in the original immutable support files.
        if key in withheld:
            deferred.append(sr);continue
        if eid in excluded_eids:
            continue
        usable.append(m)
        if seed_owner is not None and key not in seed_keys:
            anchors=seed_owner[sr];allowed=(anchors==0)|(anchors==value)
            blocked+=int(np.count_nonzero(~allowed));sr=sr[allowed]
        grouped.setdefault((value,str(groups.get(m['frame_id'],m['frame_id']))),[]).append(sr)
    preserved=receipt.get('preserved_parents',{})
    for pid,eid in preserved.items():
        values=[(int(k),v) for k,v in metadata.items() if int(v['parent_id'])==int(pid)]
        if (len(values)!=1 or values[0][1]['entity_id']!=eid
                or any(int(m['parent_id'])==int(pid) for m in records)
                or not np.any(coarse==int(pid))):
            raise ValueError('Invalid inherited parent point domain')
        grouped[(values[0][0],'coarse_parent_preserved')]=[np.flatnonzero(coarse==int(pid))]
    lower=np.full(n,len(metadata)+1,np.int32);upper=np.zeros(n,np.int32)
    best=np.zeros(n,np.uint16);second=np.zeros(n,np.uint16);total=np.zeros(n,np.uint32)
    winner=np.zeros(n,np.int32)
    for value in sorted(map(int,metadata)):
        counts=np.zeros(n,np.uint16)
        for (v,group),parts in grouped.items():
            if v!=value:
                continue
            sr=np.unique(np.concatenate(parts))
            if value in vetoes:
                allowed = np.setdiff1d(sr,vetoes[value],assume_unique=True)
                denied_count += len(sr)-len(allowed)
                sr = allowed
            counts[sr]+=1
        hit=counts>0;lower[hit]=np.minimum(lower[hit],value);upper[hit]=np.maximum(upper[hit],value)
        total+=counts;better=counts>best
        second=np.where(better,best,np.maximum(second,counts))
        winner[better]=value;best=np.maximum(best,counts)
    conflict=(upper>0)&(lower!=upper)
    chosen=conflict&(best>=POLICY['source_vote_groups'])&(best>second)&(best/np.maximum(total,1)>=POLICY['source_vote_fraction'])
    raw_boundary=boundary_conflict_rows(usable,receipt['labels'])
    # Use the same eligible claims for locking and boundary checks. A rejected
    # non-seed claim must not reopen a point held by one exclusive seed ID.
    if seed_owner is not None:
        raw_boundary=raw_boundary[seed_owner[raw_boundary]==0]
    unresolved=conflict&~chosen
    # Repeated views must not silently vote away an actual contradictory raw
    # boundary observation. Keep its source point for explicit point review.
    unresolved[raw_boundary]=True;chosen[raw_boundary]=False
    owner=winner.copy();owner[unresolved]=0
    # A majority cannot erase the sole measured support of another fixed ID.
    # Reopen those collided source rows for explicit point decisions.
    for value in sorted(map(int,metadata)):
        if value in excluded_values:continue
        if np.any(owner==value):continue
        parts=[r for (v,g),values in grouped.items() if v==value for r in values]
        if not parts:raise ValueError('Fixed identity has no actual mask support')
        sr=np.unique(np.concatenate(parts));sr=sr[conflict[sr]]
        owner[sr]=0;unresolved[sr]=True;chosen[sr]=False
    origin=np.zeros(n,np.uint8);origin[owner>0]=ORIGIN['mask'];origin[chosen]=ORIGIN['source_vote']
    audit={'spatial_veto_group_votes':denied_count,'mask_supported_points':int((upper>0).sum()),'voxel_collisions':int(conflict.sum()),
           'raw_boundary_review_points':len(raw_boundary),
           'voted_collision_points':int(chosen.sum()),'collision_review_points':int(unresolved.sum()),
           'independent_group_counts':{str(v):len({g for k,g in grouped if k==v}) for v in sorted(map(int,metadata))},
           'missing_locked_identity_ids':[v for v in sorted(map(int,metadata))
                                          if v not in excluded_values and not np.any(owner==v)],
           'excluded_fine_identity_ids':sorted(excluded_values),
           'raw_mask_labels_preserved':True}
    if seed_owner is not None:audit['blocked_seed_conflict_votes']=blocked
    if deferred:
        rows=np.unique(np.concatenate(deferred));unresolved[rows[owner[rows]==0]]=True
        audit.update(withheld_point_masks=len(deferred),withheld_unlocked_points=int(np.count_nonzero(owner[rows]==0)))
    return SeedState(owner,origin,np.flatnonzero(unresolved),audit)


def missing_identity_seed_rows(receipt,records,coarse_owner,owner,seed_labels,*,
                               allow_contested=False):
    """Find measured seed roots for fixed IDs erased by voxel fusion.

    The default returns only raw measurements exclusively claimed by an
    identity. ``allow_contested`` also returns source rows from that identity's
    GPT-labeled seed mask when another mask claims the same raw measurement.
    Those rows are candidates only. Callers must route them through mandatory
    point-level review before any identity receives a lock.
    """
    coarse=np.asarray(coarse_owner);owner=np.asarray(owner);metadata=receipt['metadata']
    numeric={v['entity_id']:int(k) for k,v in metadata.items()}
    raw_claims={};pairs_by_identity={}
    for m in records:
        key=mask_key(m)
        if key not in seed_labels:continue
        eid=seed_labels[key];value=numeric[eid]
        with np.load(m['support']['path'],allow_pickle=False) as z:
            if 'raw_source_rows' not in z.files:continue
            raw=np.asarray(z['raw_row_ids'],np.int64);mapped=np.asarray(z['raw_source_rows'],np.int64)
        if raw.shape!=mapped.shape or len(np.unique(raw))!=len(raw):
            raise ValueError('Invalid pure-mask raw/source roots')
        if (np.any(mapped<0) or np.any(mapped>=len(coarse))
                or np.any(coarse[mapped]!=int(m['parent_id']))):
            raise ValueError('Pure-mask root crosses coarse parent')
        frame_key=(str(m['parent_id']),str(m['frame_id']))
        for raw_id,row in zip(raw,mapped):
            token=(frame_key,int(raw_id));raw_claims.setdefault(token,set()).add(eid)
            pairs_by_identity.setdefault(value,[]).append((token,int(row)))
    proposals={}
    for key,meta in metadata.items():
        value=int(key);eid=meta['entity_id']
        if is_excluded_fine_identity(meta) or np.any(owner==value):continue
        rows=[row for token,row in pairs_by_identity.get(value,[])
              if int(token[0][0])==int(meta['parent_id'])
              and (eid in raw_claims[token] if allow_contested else raw_claims[token]=={eid})]
        rows=np.unique(np.asarray(rows,np.int64)) if rows else np.array([],np.int64)
        rows=rows[(rows>=0)&(rows<len(owner))&(coarse[rows]==int(meta['parent_id']))&(owner[rows]==0)]
        if len(rows):proposals[str(value)]=rows
    hits={}
    for rows in proposals.values():
        for row in rows:hits[int(row)]=hits.get(int(row),0)+1
    return {key:rows[np.asarray([hits[int(row)]==1 for row in rows],bool)]
            for key,rows in proposals.items() if np.any(hits and np.asarray([hits[int(row)]==1 for row in rows],bool))}


def restore_nested_mask_roots(state,receipt,records,protected_labels,coarse_owner,*,
                              allow_contested_roots=False):
    """Recover only uncontested measured leaf roots inside explicit body masks."""
    from .fine_mask_inventory import raw_rows_of
    coarse=np.asarray(coarse_owner);metadata=receipt['metadata']
    numeric={v['entity_id']:int(k) for k,v in metadata.items()}
    missing=[v for v in sorted(map(int,metadata)) if not np.any(state.owner==v)
             and not is_excluded_fine_identity(metadata[str(v)])]
    if not missing:return state
    withheld=set(receipt.get('withheld_point_masks',[]))
    protected_labels={k:v for k,v in protected_labels.items() if k not in withheld}
    protected=[m for m in records if mask_key(m) in protected_labels]
    cached={}
    def support(m):
        k=mask_key(m)
        if k not in cached:
            raw=np.unique(raw_rows_of(m));sr=rows_of(m);mapped=None
            with np.load(m['support']['path'],allow_pickle=False) as z:
                if 'raw_source_rows' in z.files:
                    ids=z['raw_row_ids'];mapped=z['raw_source_rows']
                    if len(ids)!=len(mapped):raise ValueError('Invalid measured raw/source support')
                    order=np.argsort(ids);ids=ids[order];mapped=mapped[order]
                    if len(np.unique(ids))!=len(ids):raise ValueError('Duplicate measured raw root')
                    if not np.array_equal(ids,raw) or not np.isin(mapped,sr).all():
                        raise ValueError('Invalid measured raw/source root mapping')
            cached[k]=(raw,sr,mapped)
        return cached[k]
    proposals={};witnesses={}
    for value in missing:
        eid=metadata[str(value)]['entity_id'];pid=int(metadata[str(value)]['parent_id'])
        candidates=[];proof=[]
        leaves=[m for m in protected if protected_labels[mask_key(m)]==eid]
        for leaf in leaves:
            key=mask_key(leaf);raw,sr,mapped=support(leaf)
            if not len(raw) or not len(sr):continue
            if np.any(sr<0) or np.any(sr>=len(coarse)) or np.any(coarse[sr]!=pid):
                raise ValueError('Invalid measured leaf root support')
            enclosing=[];enclosing_ids=set();block=[]
            for other in protected:
                otherkey=mask_key(other)
                if int(other['parent_id'])!=pid or protected_labels[otherkey]==eid:continue
                otherraw,othersr,_=support(other)
                common=np.isin(raw,otherraw)
                # The same measured source cell can have many pixels. A few
                # unmatched boundary pixels do not remove an otherwise complete
                # shared raw-to-source witness for the leaf's entire point set.
                source_contained=(mapped is not None and len(othersr)>len(sr)
                    and np.isin(sr,othersr).all()
                    and np.array_equal(np.unique(mapped[common]),np.sort(sr)))
                contained=(other['frame_id']==leaf['frame_id'] and len(otherraw)>len(raw)
                           and (common.all() or source_contained))
                if contained:
                    enclosing.append(otherkey);enclosing_ids.add(protected_labels[otherkey])
            if not enclosing:continue
            # A proven enclosing identity is still the same host in another
            # view. Independent identities continue to veto their shared rows.
            for other in protected:
                otherkey=mask_key(other)
                if (int(other['parent_id'])==pid
                        and protected_labels[otherkey] not in enclosing_ids|{eid}):
                    block.append(support(other)[1])
            candidate=sr[state.owner[sr]==0]
            if block:candidate=np.setdiff1d(candidate,np.unique(np.concatenate(block)),assume_unique=True)
            if len(candidate):
                candidates.append(candidate);proof.append({'leaf_mask_key':key,'enclosing_mask_keys':sorted(enclosing)})
        if candidates:
            proposals[value]=np.unique(np.concatenate(candidates));witnesses[value]=proof
    hits={}
    for value,rows in proposals.items():
        for row in rows:hits[int(row)]=hits.get(int(row),0)+1
    owner=state.owner.copy();origin=state.origin.copy();recovered={}
    for value,rows in proposals.items():
        rows=rows[np.array([hits[int(r)]==1 for r in rows])]
        if not len(rows):continue
        owner[rows]=value;origin[rows]=ORIGIN['mask']
        recovered[str(value)]={'source_points':len(rows),'witnesses':witnesses[value]}
    missing_after=[v for v in missing if not np.any(owner==v)]
    if np.any(owner[state.owner>0]!=state.owner[state.owner>0]):raise ValueError('Existing point lock changed')
    # Preserve exact measured source rows for identities whose seed masks all
    # collide after 1cm fusion. The point-review phase adjudicates these rows
    # from their original RGB-D observations before they can seed growth.
    seed_labels={key:value for key,value in receipt['labels'].items() if key in protected_labels}
    root_review_rows=missing_identity_seed_rows(receipt,records,coarse,owner,seed_labels,
        allow_contested=allow_contested_roots)
    # A fixed ID whose measured support vanished in 1 cm fusion can still be
    # recovered from its original, uniquely claimed RGB-D samples. Keep those
    # source rows ownerless here and require point-level review before growth.
    unresolved=[v for v in missing_after if str(v) not in root_review_rows]
    if unresolved:raise ValueError('Fixed identities have no uncontested measured roots or pure point-review roots: '+str(unresolved))
    audit={**state.audit,'nested_explicit_mask_root_recovery':recovered,
           'contested_root_candidates_require_point_review':bool(allow_contested_roots),
           'missing_identity_root_review_rows':{k:v.tolist() for k,v in root_review_rows.items()},
           'missing_locked_identity_ids':[v for v in sorted(map(int,metadata)) if not np.any(owner==v)]}
    return SeedState(owner,origin,state.conflict_rows[owner[state.conflict_rows]==0],audit)


@dataclass
class PointGraph:
    rows: np.ndarray
    matrix: csr_matrix
    geometric: csr_matrix
    normal_valid: np.ndarray
    policy: dict


def build_parent_point_graph(points,normals,colors,parent_rows,policy=None):
    p={**POLICY,**(policy or {})};rows=np.asarray(parent_rows,np.int64)
    if rows.ndim!=1 or len(np.unique(rows))!=len(rows) or np.any(rows<0) or np.any(rows>=len(points)):
        raise ValueError('Invalid parent source rows')
    xyz=np.asarray(points)[rows].astype(np.float64)
    if not np.isfinite(xyz).all():raise ValueError('Nonfinite source geometry')
    n=len(rows);normal=np.zeros((n,3)) if normals is None else np.asarray(normals)[rows].astype(np.float64)
    lengths=np.linalg.norm(normal,axis=1);valid=np.isfinite(normal).all(axis=1)&(lengths>1e-6)
    normal[~valid]=0;normal/=np.maximum(np.where(valid,lengths,1)[:,None],1e-6)
    if colors is None:raise ValueError('Source colors required')
    rgb=np.asarray(colors)[rows].astype(float)
    if np.asarray(colors).dtype.kind in 'ui':rgb/=255.
    if not np.isfinite(rgb).all():raise ValueError('Nonfinite source colors')
    if not n:return PointGraph(rows,csr_matrix((0,0)),csr_matrix((0,0)),valid,p)
    tree = cKDTree(xyz)
    k, upper = min(p['neighbors']+1,n), p['radius_m']+1e-9
    count = query_workers(tree,xyz,k,'fine_point_grow',upper=upper,default=1)
    distance,neighbor=tree.query(xyz,k=k,distance_upper_bound=upper,workers=count)
    del tree
    if distance.ndim==1:distance=distance[:,None];neighbor=neighbor[:,None]
    good=np.isfinite(distance)&(neighbor<n)&(neighbor!=np.arange(n)[:,None])
    i,c=np.nonzero(good);j=neighbor[i,c];d=distance[i,c]
    delta=(xyz[j]-xyz[i])/np.maximum(d[:,None],1e-9);nv=valid[i]&valid[j]
    change=np.where(nv,1-np.clip(np.abs(np.einsum('ij,ij->i',normal[i],normal[j])),0,1),0)
    tangent=np.where(nv,.5*(np.abs(np.einsum('ij,ij->i',normal[i],delta))+np.abs(np.einsum('ij,ij->i',normal[j],delta))),0)
    color=np.minimum(np.linalg.norm(rgb[i]-rgb[j],axis=1)/p['color_scale'],1)
    base=np.maximum(d/p['spacing_m'],1e-6)
    cost=base*(1+p['normal_weight']*change+p['tangent_weight']*tangent+p['color_weight']*color)
    matrix=coo_matrix((cost,(i,j)),shape=(n,n)).tocsr();matrix=matrix.maximum(matrix.T)
    geometric=coo_matrix((base,(i,j)),shape=(n,n)).tocsr();geometric=geometric.maximum(geometric.T)
    return PointGraph(rows,matrix,geometric,valid,p)


def _compete(matrix,locked,fixed_ids,*,vetoes=None):
    unknown=np.flatnonzero(locked==0);anchors=np.flatnonzero(locked>0);n=len(unknown)
    uu=matrix[unknown][:,unknown].tocsr();edge=matrix[unknown][:,anchors].tocoo()
    best=np.full(n,np.inf);second=best.copy();winner=np.zeros(n,np.int32);runner=winner.copy();weakest=np.full(n,np.inf)
    for identity in sorted(fixed_ids):
        allowed = None
        if vetoes and identity in vetoes:
            allowed = ~np.isin(unknown, vetoes[identity], assume_unique=True)
        selected=locked[anchors[edge.col]]==identity;initial=np.full(n,np.inf)
        if allowed is not None:
            selected &= allowed[edge.row]
        np.minimum.at(initial,edge.row[selected],edge.data[selected]);b=np.flatnonzero(np.isfinite(initial))
        if not len(b):continue
        root=coo_matrix((initial[b],(np.zeros(len(b),int),b)),shape=(1,n)).tocsr()
        # Remove forbidden destinations before Dijkstra: they cannot relay
        # the identity to other points, not even as intermediate hops.
        edges = uu if allowed is None else uu.multiply(allowed[None,:]).tocsr()
        if allowed is not None:
            edges.eliminate_zeros()
        extended=vstack([hstack([edges,csr_matrix((n,1))]),hstack([root,csr_matrix((1,1))])],format='csr')
        all_dist,pred=dijkstra(extended,directed=True,indices=n,return_predecessors=True)
        dist=all_dist[:n];parent=pred[:n];reachable=np.isfinite(dist)
        # Pointer doubling computes the maximum edge cost along each winning
        # path in O(N log path_length), without a Python loop over source points.
        jump=np.where(reachable,parent,n).astype(np.int64)
        edge_cost=np.zeros(n+1);r=np.flatnonzero(reachable)
        if len(r):edge_cost[r]=extended[jump[r],r].A1
        jump=np.r_[jump,n]
        for _ in range(max(1,int(np.ceil(np.log2(n+1))))):
            next_jump=jump[jump]
            edge_cost=np.maximum(edge_cost,edge_cost[jump]);jump=next_jump
            if np.all(jump==n):break
        better=dist<best;nextbest=(~better)&(dist<second)
        runner[better]=winner[better];second[better]=best[better]
        runner[nextbest]=identity;second[nextbest]=dist[nextbest]
        best[better]=dist[better];winner[better]=identity
        weakest[better]=edge_cost[:n][better]
    return unknown,winner,runner,best,second,weakest


def grow_points_fixed_ids(graph,locked_owner,fixed_ids,conflict_rows=(),*,vetoes=None):
    """Return local parent arrays. Locks are excluded from every writable path."""
    locked=np.asarray(locked_owner,np.int32)
    if locked.shape!=(len(graph.rows),) or not set(locked[locked>0])<=set(fixed_ids) or not fixed_ids:
        raise ValueError('Invalid locked support or fixed identity table')
    owner=locked.copy();best=np.zeros(len(owner));second=np.full(len(owner),np.inf)
    runner=np.zeros(len(owner),np.int32);reason=np.zeros(len(owner),np.uint8)
    u=np.flatnonzero(locked==0)
    if len(fixed_ids)==1:
        owner[u]=fixed_ids[0]
    elif len(u):
        u,win,r,d1,d2,weakest=_compete(graph.matrix,locked,fixed_ids,vetoes=vetoes)
        owner[u]=win;best[u]=d1;second[u]=d2;runner[u]=r
        finite=np.isfinite(d1);both=finite&np.isfinite(d2);margin=np.ones(len(u))
        margin[both]=(d2[both]-d1[both])/np.maximum(d1[both]+d2[both],1e-12)
        reason[u[~finite]]|=1
        reason[u[both&(margin<graph.policy['margin_min'])]]|=2
        reason[u[finite&(d1>graph.policy['maximum_cost'])]]|=4
        # One bounded perturbation checks sensitivity to evidence coefficients.
        altered=graph.geometric+(graph.matrix-graph.geometric)*(1-graph.policy['stability_scale'])
        _,other,_,_,_,_=_compete(altered.tocsr(),locked,fixed_ids,vetoes=vetoes)
        reason[u[finite&(other!=win)]]|=8
        reason[u[~graph.normal_valid[u]]]|=16
        reason[u[finite&(weakest>graph.policy['maximum_single_edge_cost'])]]|=128
    conflict=np.isin(graph.rows,np.asarray(conflict_rows,np.int64))&(locked==0)
    reason[conflict]|=32
    return {'owner':owner,'locked_owner':locked.copy(),'best_cost':best,'second_cost':second,
            'runner_id':runner,'review_reason':reason,'review_rows':graph.rows[reason>0],
            'source_rows':graph.rows.copy()}


def validate_completed_owner(owner,locked_owner,coarse_owner,metadata,review_rows=()):
    owner=np.asarray(owner);locked=np.asarray(locked_owner);coarse=np.asarray(coarse_owner)
    if owner.shape!=coarse.shape or owner.dtype.kind not in 'iu' or locked.shape!=owner.shape:
        raise ValueError('Invalid completed point owner')
    if len(review_rows):raise ValueError('Point review queue is not empty')
    ids=set(map(int,metadata));parents={int(v['parent_id']) for v in metadata.values()}
    if not np.array_equal(owner>0,np.isin(coarse,list(parents))) or np.any(owner<0):
        raise ValueError('Fine/coarse_objects source domains differ')
    # Explicit outdoor tracks are deletion evidence, never required output nodes.
    # Their measured mask support is removed during final domain compaction even
    # if voxel collisions leave no exclusive source point for the track.
    optional={int(k) for k,v in metadata.items() if is_excluded_fine_identity(v)
              and v.get('disposition_reason') and v.get('evidence_frame_ids')}
    present=set(map(int,np.unique(owner[owner>0])))
    if any(v.get('disposition')=='exclude_non_object' and int(k) in present
           for k,v in metadata.items()):
        raise ValueError('Excluded non-object received Fine point ownership')
    if not ids-optional<=present or not present<=ids:raise ValueError('Empty or additional fixed identity')
    supported=set(map(int,np.unique(locked[locked>0])))
    if not ids-optional<=supported or not supported<=ids:
        raise ValueError('Fixed identity lacks trustworthy actual seed support')
    if np.any(owner[locked>0]!=locked[locked>0]):raise ValueError('Locked instance seed changed')
    for i,v in metadata.items():
        if np.any(coarse[owner==int(i)]!=int(v['parent_id'])):raise ValueError('Cross-parent point assignment')
    return True


def select_review_witnesses(graph,draft,maximum_per_component=None):
    """Pick raw-point questions, never assign an entire region one identity.

    Connected review regions only group display/evidence. Several spatially
    spread witnesses become new locks, followed by a bounded full competition.
    Source voxel conflicts are all explicit questions and cannot be sampled away.
    """
    from scipy.sparse.csgraph import connected_components
    maximum=maximum_per_component or graph.policy['bootstrap_witnesses_per_component']
    pending=np.flatnonzero(draft['review_reason']>0)
    if not len(pending):return graph.rows[pending]
    _,components=connected_components(graph.matrix[pending][:,pending],directed=False)
    selected=set(map(int,pending[(draft['review_reason'][pending]&32)>0]))
    for component in np.unique(components):
        local=pending[components==component]
        # Preserve separate winner/runner combinations in one contact region.
        pairs=np.column_stack((draft['owner'][local],draft['runner_id'][local]))
        for pair in np.unique(pairs,axis=0):
            subset=local[np.all(pairs==pair,axis=1)]
            # Stable row spread is complemented by graph-distance landmarks.
            count=min(maximum,len(subset));chosen=[int(subset[0])]
            if count>1:
                restricted=graph.matrix[subset][:,subset]
                distance=np.full(len(subset),np.inf);lookup={int(v):k for k,v in enumerate(subset)}
                for _ in range(count-1):
                    d=dijkstra(restricted,directed=False,indices=lookup[chosen[-1]])
                    distance=np.minimum(distance,d);distance[[lookup[v] for v in chosen]]=-1
                    chosen.append(int(subset[int(np.argmax(distance))]))
            selected.update(chosen)
    return graph.rows[np.asarray(sorted(selected),np.int64)]


