"""Fixed-K candidate inference from pair-conditioned features and metric position.

This module always returns a complete *proposal*. Confidence flags are not a
certificate that all proposed masks have been reviewed. No input geometry moves.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax
from scipy.sparse import diags
from .fine_mask_inventory import mask_key,rows_of,raw_rows_of,write_npz
from .fine_match_evidence import score_identity_views,measure_mask_links
from .frontend_contract import json_sha
from .stage_evidence import asset,nested_assets
from .gpt_vision import atomic_json
from .runtime_profile import timed,PROFILE

POLICY={'schema':'joint_fixed_k_candidate_v1','appearance_temperature':.05,
        'spatial_scale_m':.05,'spatial_weight':.5,'samples_per_mask':128,
        'alternative_graph_alpha':.8,'graph_iterations':100,
        'graph_overlap_fraction':.15,'review_gap':.15,'review_maximum_frames':20,
        'anchor_min_points':16,'anchor_min_fraction':.5,'anchor_dominance':.85,
        'same_frame_surface':.90,'same_frame_raw':.80,
        'surface_radius_m':.015,'surface_offset_m':.009,'surface_normal_cos':.60,
        'surface_samples':192,'surface_shared_floor':.12,'surface_coverage':.60,
        'group_min_points':24,'group_overlap':.70,'group_pair_floor':.40,
        'group_anchor_fraction':.25,'disputed_core_fraction':.15,
        'mixed_min_points':12,'mixed_min_fraction':.15,'quality_calibrated':False}

def pool_camera_views(tensor,frame_ids,groups):
    """Missing identities stay missing; repeated nearby cameras do not add votes."""
    bygroup={}
    for j,f in enumerate(frame_ids):
        g=str(groups.get(f,f));v=tensor[:,j,:]
        bygroup[g]=v.copy() if g not in bygroup else np.fmax(bygroup[g],v)
    values=np.stack(list(bygroup.values()),axis=1)
    values=np.sort(np.where(np.isfinite(values),values,-np.inf),axis=1)[:,::-1,:][:,:2,:]
    valid=np.isfinite(values);weights=np.array([1.,.5])[:values.shape[1]][None,:,None]
    scores=np.sum(np.where(valid,values,0)*weights,axis=1)/np.maximum(np.sum(valid*weights,axis=1),1e-12)
    return np.where(valid.any(axis=1),scores,np.nan)

def joint_distribution(appearance,distances,policy=None):
    p={**POLICY,**(policy or {})};a=np.asarray(appearance,float);d=np.asarray(distances,float)
    if a.shape!=d.shape or a.ndim!=2 or np.any(d<0):raise ValueError('Invalid joint evidence')
    finite=np.isfinite(a)
    # No appearance in a view is NOT negative identity evidence. In the absence
    # of descriptors, position still proposes a same-parent identity explicitly.
    baseline=np.min(np.where(finite,a,np.inf),axis=1,keepdims=True)
    baseline=np.where(np.isfinite(baseline),baseline,0.)
    a=np.where(finite,a,baseline)
    geo=-np.log1p(d/p['spatial_scale_m']);geo=np.where(np.isfinite(geo),geo,-20.)
    geo-=geo.max(axis=1,keepdims=True)
    return softmax(a/p['appearance_temperature']+p['spatial_weight']*geo,axis=1)


def direct_anchor_evidence(supports, indices, labels, entities, point_count, policy):
    """Vote only with exact fused source rows claimed by one seed identity."""
    low=np.full(point_count,len(entities),np.int32);high=np.full(point_count,-1,np.int32)
    codes={eid:i for i,eid in enumerate(entities)}
    for key,eid in labels.items():
        rows=supports[indices[key]];code=codes[eid]
        low[rows]=np.minimum(low[rows],code);high[rows]=np.maximum(high[rows],code)
    anchors=np.where(low==high,high,-1)
    results=[]
    for rows in supports:
        values=anchors[rows];counts=np.bincount(values[values>=0],minlength=len(entities));n=len(rows)
        mixed=np.count_nonzero((counts>=policy['mixed_min_points']) & (counts>=n*policy['mixed_min_fraction']))>=2
        best=int(counts.argmax());hits=int(counts[best])
        strong=(not mixed and hits>=policy['anchor_min_points'] and hits>=n*policy['anchor_min_fraction']
                and hits>=counts.sum()*policy['anchor_dominance'])
        results.append((entities[best] if strong else None,bool(mixed)))
    return results

def _nearby_coverage(incidence, points, normals, policy):
    """Fraction of each mask on a compatible surface of another mask.

    Sample queries only. Reference masks retain every measured point. The
    neighborhood is one hop, always inside the compact parent domain.
    """
    from scipy.sparse import csr_matrix, vstack
    xyz = np.asarray(points, dtype=np.float64)
    tree = cKDTree(xyz)
    normal = None
    if normals is not None:
        normal = np.asarray(normals, dtype=np.float64)
        normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    target = incidence.T.tocsr()
    queries = []
    for i in range(incidence.shape[0]):
        a, b = incidence.indptr[i:i+2]
        sample = np.linspace(a, b-1, min(b-a, policy['surface_samples']), dtype=int)
        queries.append(incidence.indices[sample])
    sizes = np.array(list(map(len, queries)))
    blocks = []
    for start in range(0, len(queries), 64):
        rows = np.concatenate(queries[start:start+64])
        distance, indices = tree.query(xyz[rows], k=12, distance_upper_bound=policy['surface_radius_m'])
        q, col = np.nonzero(np.isfinite(distance))
        src, dst = rows[q], indices[q, col]
        if normal is not None:
            u, v = normal[src], normal[dst]
            delta = xyz[src] - xyz[dst]
            aligned = np.abs(np.einsum('ij,ij->i', u, v)) >= policy['surface_normal_cos']
            offset = np.maximum(np.abs(np.einsum('ij,ij->i', u, delta)),
                                np.abs(np.einsum('ij,ij->i', v, delta)))
            keep = (src == dst) | (aligned & (offset <= policy['surface_offset_m']))
            q, dst = q[keep], dst[keep]
        neighbors = csr_matrix((np.ones(len(q), np.int32), (q, dst)), shape=(len(rows), len(xyz)))
        hits = neighbors @ target
        hits.data.fill(1)  # A dense patch cannot count more than once per query.
        lengths = sizes[start:start+64]
        pool = csr_matrix((np.ones(len(rows), np.int32), np.arange(len(rows)),
                           np.r_[0, lengths.cumsum()]), shape=(len(lengths), len(rows)))
        blocks.append(pool @ hits)
    coverage = diags(1 / np.maximum(sizes, 1)) @ vstack(blocks, format='csr')
    return coverage.minimum(coverage.T).tocsr()


def _surface_groups(supports, frames, policy, points=None, normals=None):
    """Require a strong pair or three mutually overlapping frames."""
    from scipy.sparse import csr_matrix
    sizes = np.array([len(r) for r in supports], dtype=np.int64)
    if len(sizes) < 2 or not sizes.any():
        return []
    rows = np.concatenate(supports)
    domain, local = np.unique(rows, return_inverse=True)
    incidence = csr_matrix((np.ones(len(rows), np.int32), local.ravel(), np.r_[0, sizes.cumsum()]),
                           shape=(len(sizes), len(domain)))
    incidence.sort_indices()
    near = None
    if points is not None and normals is not None:
        near = _nearby_coverage(incidence, points[domain], normals[domain], policy)
    transpose = incidence.T.tocsr()
    neighbors = [set() for _ in supports]
    edges = []
    for start in range(0, len(sizes), 256):
        shared = (incidence[start:start + 256] @ transpose).tocoo()
        a, b = shared.row + start, shared.col
        fraction = shared.data / np.maximum(sizes[a], sizes[b])
        # Nearby points supplement, never replace, an exact overlap witness.
        valid = (a < b) & (shared.data >= policy['group_min_points'])
        if near is not None:
            probe = valid & (fraction >= policy['surface_shared_floor']) & (fraction < policy['group_overlap'])
            if probe.any():
                coverage = np.asarray(near[a[probe], b[probe]]).ravel()
                fraction[probe] = np.where(coverage >= policy['surface_coverage'], coverage, fraction[probe])
        keep = valid & (fraction >= policy['group_pair_floor'])
        for i, j, overlap in zip(a[keep].tolist(), b[keep].tolist(), fraction[keep].tolist()):
            if frames[i] == frames[j]:
                continue
            neighbors[i].add(j)
            neighbors[j].add(i)
            edges.append((-overlap, i, j))
    # Intersect neighborhoods on every join: a large bridging mask cannot
    # make two disjoint surfaces members of the same group by transitivity.
    owner = list(range(len(sizes)))
    members = {i: {i} for i in owner}
    for overlap, i, j in sorted(edges):
        a, b = owner[i], owner[j]
        if a == b or not members[b] <= neighbors[a]:
            continue
        # A moderate pair needs a common third frame, never a chain.
        if -overlap < policy['group_overlap'] and len(members[a]) + len(members[b]) == 2:
            if not neighbors[a].intersection(neighbors[b]):
                continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        for k in members[b]:
            owner[k] = a
        members[a].update(members.pop(b))
        neighbors[a].intersection_update(neighbors[b])
    strong_pairs = {(i, j) for neg, i, j in edges if -neg >= policy['group_overlap']}
    return [sorted(group) for group in members.values() if len(group) >= 3 or
            (len(group) == 2 and tuple(sorted(group)) in strong_pairs)]


def _disputed_surface_vote(group, rows, frames, camera_groups, seed_owner, entities, proposed, policy):
    """Check a disputed core once per camera group, using exclusive seed rows only."""
    by_view = {}
    for i in group:
        by_view.setdefault(camera_groups.get(frames[i], frames[i]), []).append(rows[i])
    if len(by_view) < 2:
        return None
    observations = [np.unique(np.concatenate(parts)) if len(parts) > 1 else parts[0]
                    for parts in by_view.values()]
    surface, visits = np.unique(np.concatenate(observations), return_counts=True)
    core = surface[visits * 2 > len(observations)]
    if len(core) < policy['group_anchor_fraction'] * np.median(list(map(len, observations))):
        return None
    anchors = seed_owner[core]
    counts = np.bincount(anchors[anchors >= 0], minlength=len(entities))
    top = int(counts.argmax())
    if (entities[top] in proposed and counts[top] >= policy['group_min_points'] and
            counts[top] >= len(core) * policy['disputed_core_fraction'] and
            counts[top] >= counts.sum() * policy['anchor_dominance']):
        return entities[top]
    return None


def group_cross_frame_masks(records, supports, predictions, confidence, protected, entities,
                            raw_groups, withheld, camera_groups, policy, *, points=None, normals=None, seed_labels=None):
    """Reconcile proposals, never entity IDs. Work within one coarse parent."""
    if len({int(m['parent_id']) for m in records}) > 1:
        raise ValueError('Cross-parent mask grouping is forbidden')
    keys = [mask_key(m) for m in records]
    index = {k: i for i, k in enumerate(keys)}
    codes = {e: i for i, e in enumerate(entities)}
    # Treat same-frame raw duplicates as one unit even after reassociation.
    units = list(raw_groups)
    duplicated = {k for unit in units for k in unit}
    units.extend([k] for k in keys if k not in duplicated)
    units = [unit for unit in units if not withheld.intersection(unit)]
    reps = [max(unit, key=lambda k: (len(supports[index[k]]), k)) for unit in units]
    rows = [supports[index[k]] for k in reps]
    frames = [records[index[k]]['frame_id'] for k in reps]
    groups = _surface_groups(rows, frames, policy, points, normals)
    audit = {'groups': len(groups), 'resolved': 0, 'conflicts': 0, 'core_resolved': 0,
             'changed_masks': 0, 'anchor_conflicts': [], 'consensus_resolved': 0, 'abstained_masks': 0}
    if not groups:
        return audit
    # Count each measured source point once; contradictory anchors abstain.
    n = max((int(r.max()) + 1 for r in supports if len(r)), default=0)
    owner = np.full(n, -1, np.int32)
    for k, eid in protected.items():
        if k in withheld:
            continue
        sr = supports[index[k]]
        code = codes[eid]
        owner[sr] = np.where((owner[sr] == -1) | (owner[sr] == code), code, -2)
    seed_owner = np.full(n, -1, np.int32)
    for k, eid in (seed_labels or {}).items():
        sr = supports[index[k]]
        code = codes[eid]
        seed_owner[sr] = np.where((seed_owner[sr] == -1) | (seed_owner[sr] == code), code, -2)
    for gid, group in enumerate(groups):
        members = [k for i in group for k in units[i]]
        fixed = {protected[k] for k in members if k in protected}
        direct = {confidence[k]['direct_anchor_entity'] for k in members
                  if confidence.get(k, {}).get('direct_anchor_entity') is not None}
        votes = {}
        for i in group:
            view = camera_groups.get(frames[i], frames[i])
            # Archived scores are usable only in the current identity space.
            scores = confidence.get(reps[i], {}).get('identity_scores', [])
            if len(scores) == len(entities):
                votes.setdefault(view, []).append(scores)
        surface, frequency = np.unique(np.concatenate([rows[i] for i in group]), return_counts=True)
        hits = owner[surface]
        count = np.bincount(hits[hits >= 0], minlength=len(entities))
        best = int(count.argmax())
        mixed = np.count_nonzero((count >= policy['mixed_min_points']) &
                                 (count >= len(surface) * policy['mixed_min_fraction'])) > 1
        physical = set()
        if (count[best] >= policy['group_min_points'] and
                count[best] >= len(surface) * policy['group_anchor_fraction'] and
                count[best] >= count.sum() * policy['anchor_dominance']):
            physical.add(entities[best])
        choices = fixed | direct | physical
        conflict = mixed or len(choices) > 1
        winner = next(iter(choices)) if not conflict and choices else None
        # The union includes different border slivers in each view. Prefer
        # seed evidence on the repeatedly observed interior when the union
        # is inconclusive. Never reverse a protected or direct assignment.
        fixed_keys = [k for k in members if k in protected]
        single_review = (bool(seed_labels) and len(fixed) == 1 and not direct and not physical
                         and not any(k in seed_labels for k in fixed_keys)
                         and len({records[index[k]]['frame_id'] for k in fixed_keys}) == 1)
        if (not choices or single_review) and seed_labels and len(group) >= 3:
            core = surface[frequency * 2 > len(group)]
            evidence = seed_owner[core]
            counts = np.bincount(evidence[evidence >= 0], minlength=len(entities))
            top = int(counts.argmax())
            if (len(core) >= policy['group_anchor_fraction'] * np.median([len(rows[i]) for i in group])
                    and counts[top] >= max(policy['group_min_points'], len(core) * policy['group_anchor_fraction'])
                    and counts[top] >= counts.sum() * policy['anchor_dominance']):
                if single_review and entities[top] not in fixed:
                    # A single disputed review view is evidence for re-review,
                    # not a license to propagate through the entire group.
                    seed_ref = max((k for k,e in seed_labels.items() if e == entities[top]),
                                   key=lambda k: (len(np.intersect1d(core, supports[index[k]], assume_unique=True)), k))
                    reference = max(fixed_keys, key=lambda k: (len(supports[index[k]]), k))
                    withheld.update(k for k in members if records[index[k]]['frame_id'] == records[index[reference]]['frame_id'])
                    audit['anchor_conflicts'].append({'references': [seed_ref, reference],
                        'targets': sorted(k for k in members if k not in withheld)})
                if not single_review or entities[top] not in fixed:
                    winner = entities[top]
                    conflict = single_review
                    audit['core_resolved'] += 1
        if winner is None and not choices and not conflict and len(votes) >= 2:
            scores = np.mean([np.mean(v, axis=0) for v in votes.values()], axis=0)
            gap = np.sort(scores)[-1] - np.sort(scores)[-2]
            candidate = entities[int(scores.argmax())]
            if gap >= policy['review_gap'] and candidate in {predictions[k] for k in members}:
                winner = candidate
        proposed = {predictions[k] for k in members}
        if winner is None and len(proposed) > 1:
            if not choices and not conflict:
                winner = _disputed_surface_vote(group, rows, frames, camera_groups, seed_owner,
                                                 entities, proposed, policy)
                audit['consensus_resolved'] += int(winner is not None)
            if winner is None:
                conflict = True
                # Retain provisional labels for review, but do not let disputed
                # predictions lock contradictory votes into the same surface.
                pending = set(members).difference(protected)
                withheld.update(pending)
                audit['abstained_masks'] += len(pending)
        audit['conflicts'] += int(conflict)
        audit['resolved'] += int(winner is not None and not conflict)
        if len(fixed) > 1:
            refs = [max((k for k in members if protected.get(k) == e),
                        key=lambda k: (len(supports[index[k]]), k)) for e in sorted(fixed)]
            audit['anchor_conflicts'].append({'references': refs,
                'targets': sorted(k for k in members if k not in protected)})
        for k in members:
            if k in protected or k not in confidence:
                continue
            c = confidence[k]
            c['surface_group'] = gid
            if conflict:
                c['flags'].append('surface_group_conflict')
            if winner is not None and k not in withheld and predictions[k] != winner:
                predictions[k] = c['entity_id'] = winner
                c['flags'].append('surface_group_reassigned')
                audit['changed_masks'] += 1
    return audit


class ParentEvidence:
    def __init__(self,inventory,parent_id,table,pair_cache,out,points,policy=None,*,normals=None):
        self.normals=normals
        self.inventory=inventory;self.pid=int(parent_id);self.table=table;self.policy={**POLICY,**(policy or {})}
        self.records=[m for m in inventory['masks'] if int(m['parent_id'])==self.pid]
        self.keys=[mask_key(m) for m in self.records];self.index={k:i for i,k in enumerate(self.keys)}
        self.entities=[e['entity_id'] for e in table['entities']];self.points=points
        self.supports=[rows_of(m) for m in self.records];self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.samples=[r[np.unique(np.linspace(0,len(r)-1,min(self.policy['samples_per_mask'],len(r))).astype(int))] for r in self.supports]
        self.groups=inventory.get('view_groups',{}).get('frame_to_group',{})
        if len(self.entities)==1:self.appearance=np.ones((len(self.records),1));self.graph=None;return
        binding={'inventory':inventory['inventory_sha'],'table':json_sha(table),'module':asset(__file__),
                 'cache_code':asset(Path(__file__).with_name('pair_feature_cache.py')),'model':pair_cache.backend.binding}
        matcher=getattr(pair_cache,'matcher',None)
        if matcher is not None:binding['match_head']=matcher.binding
        receipt=self.out/'appearance.json';path=self.out/'appearance.npz'
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            from .cache_contract import completed_reuse
            if not completed_reuse(saved['binding'],binding):raise ValueError('Joint appearance data/model dependencies changed')
            nested_assets(saved['arrays'])
            with np.load(path,allow_pickle=False) as z:
                if list(z['keys'])!=self.keys:raise ValueError('Joint mask order changed')
                self.appearance=z['appearance'].copy()
        else:
            seeds=table['seed_frames'];tensor=np.full((len(self.records),len(seeds),len(self.entities)),np.nan)
            frames=sorted({m['frame_id'] for m in self.records});total=len(seeds)*(len(frames)-1);done=0
            from .progress import report
            for fid in frames:
                for j,sf in enumerate(seeds):
                    if fid==sf:continue
                    pair=pair_cache.get_or_compute(sf,fid)
                    for k,v in score_identity_views(pair,self.pid,table['labels'],self.entities,matcher).items():
                        tensor[self.index[k],j]=[np.nan if x is None else x for x in v]
                    done+=1;report(done,total,'pairs','joint_parent_'+str(self.pid))
            self.appearance=pool_camera_views(tensor,seeds,self.groups)
            write_npz(path,keys=np.array(self.keys),appearance=self.appearance)
            atomic_json(receipt,{'binding':binding,'arrays':asset(path)})
        self.graph=measure_mask_links(inventory,self.pid,table,self.out/'raw_links')

    def infer_reviewed(self,extra_labels,groups):
        """Reuse pair descriptors after a semantic alias; never recompute pairs."""
        import copy
        from .fine_mask_review import apply_identity_merges
        groups=[g for g in groups if int(g['parent_id'])==self.pid]
        if not groups:return self.infer(extra_labels)
        p=str(self.pid);dummy={p:{'labels':dict(self.table['labels'])}}
        tables,_,aliases=apply_identity_merges({p:self.table},dummy,groups)
        model=copy.copy(self);model.table=tables[p]
        model.entities=[e['entity_id'] for e in model.table['entities']]
        columns=[]
        for eid in model.entities:
            values=self.appearance[:,[i for i,e in enumerate(self.entities) if aliases.get(e,e)==eid]]
            columns.append(np.fmax.reduce(values,axis=1))
        model.appearance=np.column_stack(columns)
        return model.infer({k:aliases.get(e,e) for k,e in extra_labels.items()})

    @timed("local.fine_identity_inference")
    def infer(self,extra_labels=None):
        labels={**self.table['labels']};extra_labels=extra_labels or {}
        for k,e in extra_labels.items():
            if k not in self.index or e not in self.entities or (k in labels and labels[k]!=e):raise ValueError('Invalid supplemental anchor')
        labels.update(extra_labels);K=len(self.entities);n=len(self.records)
        if K==1:
            return {'labels':{k:self.entities[0] for k in self.keys},'confidence':{},'weak_keys':[],
                    'seed_keys':sorted(self.table['labels']),'review_keys':[],'candidates':{},'audit':{'single_identity':True},'proposal_only':True}
        direct=direct_anchor_evidence(self.supports,self.index,self.table['labels'],self.entities,len(self.points),self.policy)
        withheld={k for k,(winner,mixed) in zip(self.keys,direct)
                  if k not in self.table['labels'] and (mixed or
                      (k in extra_labels and winner is not None and extra_labels[k]!=winner))}
        # A disputed supplemental mask keeps its recorded label but cannot
        # seed distance estimates or spread its label through the graph.
        graph_labels={k:e for k,e in labels.items() if k not in withheld}
        low=np.full(len(self.points),K,np.int32);high=np.full(len(self.points),-1,np.int32)
        for k,e in graph_labels.items():
            r=self.supports[self.index[k]];value=self.entities.index(e)
            np.minimum.at(low,r,value);np.maximum.at(high,r,value)
        known=(low==high)&(high>=0)
        trees={e:cKDTree(self.points[np.flatnonzero(known&(high==e))]) for e in range(K) if np.any(known&(high==e))}
        distance=np.full((n,K),np.inf)
        for i,r in enumerate(self.samples):
            for e,tr in trees.items():distance[i,e]=np.median(tr.query(self.points[r],workers=1)[0])
        q=joint_distribution(self.appearance,distance,self.policy)
        graph=self.graph;w=diags(1/np.maximum(graph.sizes,1))@graph.counts;w=w.maximum(w.T).tocsr()
        w.data=np.minimum(w.data,1);w.data[w.data<self.policy['graph_overlap_fraction']]=0;w.eliminate_zeros()
        degree=np.asarray(w.sum(1)).ravel();P=diags(1/np.maximum(degree,1e-12))@w
        alpha=self.policy['alternative_graph_alpha'];alternative=q.copy()
        for _ in range(self.policy['graph_iterations']):
            new=(1-alpha)*q+alpha*(P@alternative);new[degree==0]=q[degree==0]
            for k,e in graph_labels.items():new[self.index[k]]=0;new[self.index[k],self.entities.index(e)]=1
            delta=np.max(np.abs(new-alternative));alternative=new
            if delta<1e-6:break
        # Only propagate an anchor over measured common-surface links. Nearby
        # objects without shared measurements never gain graph confidence.
        reach=np.zeros((n,K))
        for k,e in graph_labels.items():reach[self.index[k],self.entities.index(e)]=1
        anchor=reach.copy()
        for _ in range(self.policy['graph_iterations']):
            nxt=np.maximum(anchor,alpha*(P@reach))
            if np.max(np.abs(nxt-reach))<1e-6:reach=nxt;break
            reach=nxt
        strength=reach.max(axis=1);trust=np.minimum(.5,strength)[:,None]
        proposal=(1-trust)*q+trust*alternative
        predictions={};confidence={}
        for i,k in enumerate(self.keys):
            best=int(proposal[i].argmax());order=np.sort(proposal[i]);gap=float(order[-1]-order[-2]);unstable=int(alternative[i].argmax())!=best
            winner,mixed=direct[i]
            predictions[k]=labels.get(k,winner or self.entities[best])
            if k in labels:continue
            score=float(proposal[i,best]);missing=not np.isfinite(self.appearance[i]).any()
            flags=[]
            if gap<self.policy['review_gap']:flags.append('small_joint_margin')
            if unstable:flags.append('raw_graph_alternative_disagrees')
            if missing:flags.append('no_neural_descriptor')
            if mixed:flags.append('mixed_anchor_support')
            if winner is not None and winner!=self.entities[best]:flags.append('direct_anchor_overrode_score')
            confidence[k]={'entity_id':predictions[k],'joint_score':score,'gap':gap,'flags':flags,
                'identity_scores':proposal[i].tolist(),'measured_anchor_strength':float(strength[i]),
                'direct_anchor_entity':winner,'joint_winner_entity':self.entities[best],'score_is_calibrated_probability':False,'distances_m':[float(x) if np.isfinite(x) else None for x in distance[i]]}
        anchors={key:direct[i][0] for i,key in enumerate(self.keys) if key not in labels and direct[i][0] is not None}
        groups=enforce_raw_equivalence(self.records,predictions,labels,confidence,self.entities,anchors,
            supports=self.supports,policy=self.policy)
        for key,winner in anchors.items():
            if predictions[key]!=winner:
                withheld.add(key);confidence[key]['flags'].append('raw_equivalence_anchor_conflict')
        for equivalent in groups:
            if withheld.intersection(equivalent):
                withheld.update(set(equivalent)-self.table['labels'].keys())
        grouping = group_cross_frame_masks(self.records, self.supports, predictions, confidence,
            labels, self.entities, groups, withheld, self.groups, self.policy,
            points=self.points, normals=getattr(self, 'normals', None), seed_labels=self.table['labels'])
        weak = sorted(k for k,c in confidence.items() if set(c['flags']) - {'surface_group_reassigned'})
        return {'labels':predictions,'confidence':confidence,'weak_keys':weak,'review_keys':[],
                'seed_keys':sorted(self.table['labels']),'supplemental_anchor_keys':sorted(extra_labels),
                'raw_equivalence_groups':groups,'withheld_point_masks':sorted(withheld),
                'candidates':{},'audit':{'policy':self.policy,'fixed_K':K,'surface_grouping':grouping,'unreviewed_weak_masks':len(weak)},'proposal_only':True}

def enforce_raw_equivalence(records,predictions,protected,confidence,entities,anchors=None,*,supports=None,policy=POLICY):
    """Same-frame near-identical measurements are one variable, not two votes."""
    byframe={};result=[];anchors=anchors or {}
    measured = {} if supports is None else {mask_key(m): r for m, r in zip(records, supports)}
    for m in records:byframe.setdefault((m['parent_id'],m['frame_id']),[]).append(m)
    for ms in byframe.values():
        root=list(range(len(ms)));raw=[np.unique(raw_rows_of(m)) for m in ms]
        keys=[mask_key(m) for m in ms]
        candidates=[];compatible=[set() for _ in ms]
        def find(i):
            while root[i]!=i:root[i]=root[root[i]];i=root[i]
            return i
        for i in range(len(ms)):
            for j in range(i):
                shared=len(np.intersect1d(raw[i],raw[j],assume_unique=True))
                ratio=shared/max(1,len(raw[i]),len(raw[j]))
                if ratio>=.97:
                    root[find(i)]=find(j)
                elif not measured or ratio < policy['same_frame_raw']:
                    continue
                else:
                    a,b=measured[keys[i]],measured[keys[j]]
                    common=len(np.intersect1d(a,b,assume_unique=True))
                    if common < max(policy['group_min_points'], policy['same_frame_surface']*max(len(a),len(b))):
                        continue
                    candidates.append((-ratio,i,j))
                compatible[i].add(j);compatible[j].add(i)
        # Preserve the strict raw contract. Broader surface matches must be
        # mutually compatible and cannot unite conflicting fixed evidence.
        for _,i,j in sorted(candidates):
            a,b=find(i),find(j)
            if a==b:continue
            left=[k for k in range(len(ms)) if find(k)==a]
            right=[k for k in range(len(ms)) if find(k)==b]
            if not all(y in compatible[x] for x in left for y in right):continue
            claims={source[keys[k]] for k in left+right for source in (protected,anchors) if keys[k] in source}
            if len(claims)<=1:root[a]=b
        groups={}
        for i,m in enumerate(ms):groups.setdefault(find(i),[]).append(mask_key(m))
        for keys in groups.values():
            if len(keys)<2:continue
            fixed={protected[k] for k in keys if k in protected}
            if len(fixed)>1:raise ValueError('Conflicting GPT anchors on equivalent raw masks')
            physical={anchors[k] for k in keys if k in anchors}
            if fixed:eid=next(iter(fixed))
            elif len(physical)==1:eid=next(iter(physical))
            else:
                cost=np.zeros(len(entities))
                for k in keys:
                    scores=confidence[k].get('identity_scores',[])
                    if len(scores)==len(entities):cost+=np.log(np.maximum(scores,1e-12))
                    else:cost[entities.index(predictions[k])]+=1
                eid=entities[int(cost.argmax())]
            changed=any(predictions[k]!=eid for k in keys)
            for k in keys:
                predictions[k]=eid
                if k in confidence:
                    confidence[k]['entity_id']=eid
                    if changed:confidence[k]['flags'].append('raw_equivalent_variable')
            result.append(keys)
    return result

@timed('local.fine_mask_review_selection')
def plan_supplemental_frames(inventory,tables,drafts,maximum_frames=12,excluded_keys=(),excluded_frames=()):
    """Select meaningful conflicting regions by marginal measured-surface gain."""
    bykey={mask_key(m):m for m in inventory['masks']};byframe={};regions={};scores={};excluded=set(excluded_keys)
    for pid,d in drafts.items():
        parent_size=sum(int(m.get('source_count',0)) for m in inventory['masks'] if str(m['parent_id'])==str(pid))
        frames=max(1,len({m['frame_id'] for m in inventory['masks'] if str(m['parent_id'])==str(pid)}))
        threshold=max(8,int(.002*parent_size/frames))
        # A fully seeded disagreement still needs a review witness. The seed
        # remains fixed unless the explicit identity-merge protocol succeeds.
        conflicts = d.get('audit', {}).get('surface_grouping', {}).get('anchor_conflicts', [])
        witnesses = {k for g in conflicts for k in (g['targets'] or g['references'][:1])}
        for k in sorted(set(d.get('weak_keys', [])) | witnesses):
            if k in excluded:continue
            m=bykey[k];f=m['frame_id'];c=d['confidence'].get(k, {});flags=set(c.get('flags',[]));area=int(m.get('source_count',0))
            if k in witnesses:flags.add('surface_group_conflict')
            if f in excluded_frames or (area<threshold and k not in witnesses):continue
            conflict=bool(flags&{'raw_graph_alternative_disagrees','raw_equivalent_variable','mixed_anchor_support','raw_equivalence_anchor_conflict','surface_group_conflict'})
            # Descriptor absence alone or a comfortably separated proposal is no task.
            if not conflict and float(c['gap'])>=.10:continue
            byframe.setdefault(f,[]).append(k)
            regions[k]=rows_of(m) if m.get('support') else np.array([],np.int64)
            scores[k]=(1. if 'surface_group_conflict' in flags else 1-float(c['gap']))*np.sqrt(min(area,2000))*(1.5 if conflict else 1.)
    selected=[];tasks={};seen={};initial=None
    for k in excluded:
        if k not in bykey or not bykey[k].get('support'):continue
        p=str(bykey[k]['parent_id']);seen[p]=np.union1d(seen.get(p,np.array([],np.int64)),rows_of(bykey[k]))
    def gain(k):
        m=bykey[k];p=str(m['parent_id']);r=regions[k]
        if not len(r):return scores[k]
        novel=1-len(np.intersect1d(r,seen.get(p,np.array([],np.int64)),assume_unique=True))/len(r)
        return scores[k]*novel
    available=set(byframe)
    while available and len(selected)<maximum_frames:
        ranked={f:sorted(byframe[f],key=lambda k:(-gain(k),k))[:8] for f in available}
        values={f:sum(gain(k) for k in ks) for f,ks in ranked.items()}
        f=max(available,key=lambda f:(values[f],f));value=values[f]
        if initial is None:initial=value
        # A small residue is left to local inference; do not fill an allowance.
        if value<=0 or value<.15*initial:break
        ks=[k for k in ranked[f] if gain(k)>=.2*scores[k]]
        available.remove(f)
        if not ks:continue
        selected.append(f);tasks[f]=ks
        for k in ks:
            p=str(bykey[k]['parent_id']);seen[p]=np.union1d(seen.get(p,np.array([],np.int64)),regions[k])
    pending={p for p,d in drafts.items() if d.get('weak_keys')}
    covered={str(bykey[k]['parent_id']) for ks in tasks.values() for k in ks}
    return {'schema':'conditional_supplemental_anchor_plan','frames':selected,'tasks_by_frame':tasks,
        'total_weak_masks':sum(len(d.get('weak_keys',[])) for d in drafts.values()),
        'requested_masks':sum(map(len,tasks.values())),'complete_review_coverage':False,
        'quality_accepted':False,'parents_without_supplement':sorted(pending-covered,key=int)}

@timed("local.fine_point_growth")
def complete_parent_points(points,normals,colors,rows,locked,fixed_ids,policy=None,return_diagnostics=False):
    """Existing fixed-ID growth; disconnected support gets explicit spatial inference."""
    from .fine_point_growth import build_parent_point_graph,grow_points_fixed_ids
    rows=np.asarray(rows,np.int64);locked=np.asarray(locked,np.int32)
    if len(fixed_ids)==1:
        owner=np.full(len(rows),fixed_ids[0],np.int32);audit={'inferred_points':int(np.count_nonzero(locked==0)),
            'disconnected_fallback_points':0,'low_confidence_points':0,'quality_accepted':False}
        diagnostics={'review_reason':np.zeros(len(rows),np.uint8),'runner_id':np.zeros(len(rows),np.int32)}
        return (owner,audit,diagnostics) if return_diagnostics else (owner,audit)
    graph=build_parent_point_graph(points,normals,colors,rows,policy)
    draft=grow_points_fixed_ids(graph,locked,fixed_ids);owner=draft['owner'];missing=np.flatnonzero(owner==0)
    if len(missing):
        # Work only inside this parent. RGB and normal penalties are already used
        # by graph growth; remaining components have no finite path to any root.
        anchors=np.flatnonzero(locked>0)
        if not len(anchors):raise ValueError('No same-parent measured identity support')
        _,nearest=cKDTree(points[rows[anchors]]).query(points[rows[missing]],workers=1)
        owner[missing]=locked[anchors[nearest]]
    if np.any(owner[locked>0]!=locked[locked>0]) or np.any(owner<=0) or not set(owner)<=set(fixed_ids):raise ValueError('Invalid complete point proposal')
    reason=draft['review_reason'].copy();reason[missing]|=1
    audit={'inferred_points':int(np.count_nonzero(locked==0)),'disconnected_fallback_points':len(missing),
           'low_confidence_points':int(np.count_nonzero(reason)),'quality_accepted':False}
    diagnostics={'review_reason':reason,'runner_id':draft['runner_id']}
    return (owner,audit,diagnostics) if return_diagnostics else (owner,audit)


@timed("local.fine_matching")
def match_joint_parents(out,inventory,tables,binding,backend,cache):
    from .stages.fine_mask_hierarchy import parent_checkpoint
    out=Path(out);drafts={}
    with np.load(inventory['source_geometry']['path']) as z:
        points=z['points'];normals=z['normals'] if 'normals' in z else None
    from .progress import report
    for n,pid in enumerate(inventory['parent_ids']):
        p=str(pid);key={'phase_key':binding['key'],'parent_id':pid,'table_sha':json_sha(tables[p]),'model':backend.binding}
        drafts[p]=parent_checkpoint(out/'parent_assignments'/(p+'.json'),key,inventory,pid,tables[p],
            lambda:ParentEvidence(inventory,pid,tables[p],cache,out/'joint_evidence'/p,points,normals=normals).infer())
        report(n+1,len(inventory['parent_ids']),'parents','fine_joint_matching')
        atomic_json(out/'assignment_drafts.json',drafts)
    matcher=getattr(cache,'matcher',None)
    atomic_json(out/'matching_audit.json',{'status':'complete','association_mode':'joint_camera_metric',
        'match_head':matcher.binding['name'] if matcher else 'cosine',
        'lgv2_pairs_this_run':matcher.pairs if matcher else 0,
        'lgv2_reciprocal_this_run':matcher.reciprocal if matcher else 0,
        'unreviewed_weak_masks':sum(len(d['weak_keys']) for d in drafts.values()),'quality_accepted':False,
        'cache_new_pairs':cache.computes,'cache_hits':cache.hits})


def _add_group_references(batch, drafts, bykey, requested):
    """Show conflicting anchors in the same budgeted request as their target."""
    refs = set(batch['reference_frames'])
    tasks = set(batch['review_frames'])
    disputes = []
    for p in batch['parents']:
        draft = drafts[p]
        audit = draft.get('audit', {}).get('surface_grouping', {})
        for group in audit.get('anchor_conflicts', []):
            targets = requested.intersection(group['targets'] or group['references'][:1])
            if not targets:
                continue
            for k in group['references']:
                refs.add(bykey[k]['frame_id'])
                eid = draft['labels'][k]
                batch['context_labels'][k] = eid
                if k in requested:
                    batch['source_constraints'].setdefault(p, {})[k] = {
                        'must_agree_with_seed_entities': [eid], 'must_agree_with_mask_keys': []}
            disputes.append({'targets': sorted(targets), 'references': group['references']})
    if disputes:
        batch['reference_frames'] = sorted(refs - tasks)
        batch['surface_conflicts'] = disputes


def review_joint_parents(out,inventory,tables,drafts,settings,backend,cache):
    from .fine_review_plan import build_global_batches,check_joint_review_budget
    from .fine_adaptive_review import POLICY as REVIEW_POLICY,allowance,dispatch,second_round_useful
    from .fine_mask_review import (render_frames,request_json,REVIEW_PROMPT,validate_review,apply_outdoor_review,
        validate_identity_merges,resolve_merge_decisions,apply_identity_merges)
    from .fine_mask_assignment import reconcile_source_claims
    from .progress import report
    out=Path(out);folder=out/'review';folder.mkdir(exist_ok=True);bykey={mask_key(m):m for m in inventory['masks']}
    ledger=json.loads((folder/'ledger.json').read_text()) if (folder/'ledger.json').exists() else {'frames':[],'requests':{}}
    original_tables=json.loads((out/'seed_tables.json').read_text())
    with np.load(inventory['source_geometry']['path']) as z:
        points=z['points'];normals=z['normals'] if 'normals' in z else None
    extra={p:{} for p in tables};reviews={};all_batches=[];all_plans=[];previous_useful=True;merge_groups=[]
    for round_id,cap in enumerate(REVIEW_POLICY['round_frame_limits'],1):
        if not previous_useful:break
        path=folder/('round_'+str(round_id)+'_plan.json')
        if path.exists():saved=json.loads(path.read_text());plan=saved['selection'];batches=saved['batches']
        else:
            maximum=min(cap,max(0,(len(inventory['frames'])-1)//5-len(ledger.get('frames',[]))))
            if round_id==1:plan=plan_supplemental_frames(inventory,tables,drafts,maximum)
            else:plan=plan_supplemental_frames(inventory,tables,drafts,maximum,
                excluded_keys={k for p in extra.values() for k in p},excluded_frames=set(ledger.get('task_frames',[])))
            batches=build_global_batches(inventory,tables,{'review_frames':plan['frames'],'tasks_by_frame':plan['tasks_by_frame'],
                'representation':{k:{'frame_id':f,'reference_mask_keys':[k],'direct':True} for f,ks in plan['tasks_by_frame'].items() for k in ks}},maximum_frames=3,maximum_masks=24)
            reserved=ledger;accepted=[]
            for batch in batches:
                batch['adaptive_round']=round_id
                requested={mask_key(m) for m in batch['masks']};constraints={}
                for p,d in drafts.items():
                    for equivalent in d.get('raw_equivalence_groups',[]):
                        relevant=set(equivalent)&requested
                        fixed={original_tables[p]['labels'][k] for k in equivalent if k in original_tables[p]['labels']}
                        fixed.update(extra[p][k] for k in equivalent if k in extra[p])
                        for k in sorted(relevant):constraints.setdefault(p,{})[k]={'must_agree_with_seed_entities':sorted(fixed),'must_agree_with_mask_keys':sorted(relevant-{k})}
                batch['source_constraints']=constraints
                _add_group_references(batch, drafts, bykey, requested)
                if not allowance(inventory,tables,reserved,batch)['accepted']:continue
                reserved=dispatch(reserved,batch,inventory,tables);accepted.append(batch)
            batches=accepted;atomic_json(path,{'selection':plan,'batches':batches})
        corrections=0;requested_count=0
        for n,batch in enumerate(batches):
            pictured={mask_key(m) for m in batch['masks']}
            pictured.update(k for g in batch.get('surface_conflicts', []) for k in g['references'])
            for p in batch['parents']:
                for f in batch['reference_frames']:
                    for e in tables[p]['entities']:
                        ms=[bykey[k] for k,v in tables[p]['labels'].items() if v==e['entity_id'] and bykey[k]['frame_id']==f]
                        if ms:pictured.add(mask_key(max(ms,key=lambda m:m['source_count'])))
            target=folder/('round_'+str(round_id))/str(n);display={**inventory,'masks':[bykey[k] for k in sorted(pictured)]}
            with PROFILE.span('local.fine_mask_review_render'):
                images,views=render_frames(display,batch['review_frames']+batch['reference_frames'],list(map(int,batch['parents'])),target/'images')
            ledger=dispatch(ledger,batch,inventory,tables);atomic_json(folder/'ledger.json',ledger)
            prompt = REVIEW_PROMPT
            if batch.get('surface_conflicts'):
                prompt += ('\nCompare the exact masks in surface_conflicts across views. Shared '
                           '3D support is a clue, not a merge instruction. Check for a broad '
                           'mask spanning adjacent objects. Keep protected assignments unless '
                           'the explicit identity-merge protocol is satisfied.')
            req,res,obs=request_json(settings,batch,prompt,images,views,target,validate_review)
            labels=validate_review(req,res);apply_outdoor_review(tables,req,res)
            merge_groups+=validate_identity_merges(req,res)
            for k,e in labels.items():
                p=str(bykey[k]['parent_id'])
                if k in original_tables[p]['labels']:continue
                corrections+=int(drafts[p]['labels'][k]!=e);extra[p][k]=e
            requested_count+=len(labels);reviews[str(round_id)+'_'+str(n)]={'parent_ids':list(map(int,batch['parents'])),'observations':obs}
            report(n+1,len(batches),'batches','fine_supplemental_review_round_'+str(round_id))
        for pid in inventory['parent_ids']:
            p=str(pid)
            if extra[p] or any(str(g['parent_id']) == p for g in merge_groups):
                with PROFILE.span('local.fine_review_anchor_propagation',parent_id=pid):
                    drafts[p]=ParentEvidence(inventory,pid,original_tables[p],cache,out/'joint_evidence'/p,points,normals=normals).infer_reviewed(
                        extra[p],resolve_merge_decisions(merge_groups))
            reconcile_source_claims([bykey[k] for k in drafts[p]['labels']],drafts[p])
            if drafts[p]['review_keys']:raise ValueError('RAW_EQUIVALENCE_CONFLICT parent '+p)
        conflicts=sum(bool({'surface_group_conflict','raw_graph_alternative_disagrees'}.intersection(c.get('flags',[]))) for d in drafts.values() for k,c in d.get('confidence',{}).items() if k not in extra[str(bykey[k]['parent_id'])])
        previous_useful=second_round_useful(corrections,requested_count,conflicts)
        all_batches+=batches;all_plans.append({'round':round_id,'selection':plan,'corrections':corrections,'requested_masks':requested_count,'further_round_useful':previous_useful})
    accepted_merges=resolve_merge_decisions(merge_groups)
    if accepted_merges:
        merged_tables,merged_drafts,_=apply_identity_merges(tables,drafts,accepted_merges)
        tables.clear();tables.update(merged_tables);drafts.clear();drafts.update(merged_drafts)
    atomic_json(folder/'ledger.json',ledger);atomic_json(folder/'plan.json',all_batches);atomic_json(folder/'supplemental_plan.json',all_plans)
    atomic_json(folder/'audit.json',{'followup_budget':check_joint_review_budget(inventory['frames'],ledger),
        'adaptive_policy':REVIEW_POLICY,'rounds':all_plans,'remaining_unreviewed_weak_masks':sum(len(d['weak_keys']) for d in drafts.values()),
        'complete_review_coverage':False,'quality_accepted':False,
        'identity_merges':accepted_merges,'merge_proposals':merge_groups})
    return reviews


def grow_joint_points(out,coarse,inventory,tables,drafts,binding):
    from .fine_point_growth import freeze_mask_assignments,build_locked_support,restore_nested_mask_roots,missing_identity_seed_rows,ORIGIN,validate_completed_owner
    from .progress import report
    out=Path(out);coarse_owner=np.load(Path(coarse)/'final_owner.npy')
    receipt=freeze_mask_assignments(inventory,tables,drafts);atomic_json(out/'mask_assignment_receipt.json',receipt)
    protected={k:e for table in tables.values() for k,e in table['labels'].items()}
    state=build_locked_support(receipt,inventory['masks'],coarse_owner,
        inventory.get('view_groups',{}).get('frame_to_group',{}),original_seed_keys=protected)
    for batch in json.loads((out/'review/plan.json').read_text()):
        for m in batch['masks']:
            k=mask_key(m);protected[k]=receipt['labels'][k]
    state=restore_nested_mask_roots(state,receipt,inventory['masks'],protected,coarse_owner)
    root_review_rows=state.audit.get('missing_identity_root_review_rows',{})
    with np.load(inventory['source_geometry']['path']) as z:
        points=z['points'].copy();colors=z['colors'].copy();normals=z['normals'].copy() if 'normals' in z.files else None
    result=state.owner.copy();origin=state.origin.copy();audits={}
    root_review={int(k):np.asarray(v,np.int64) for k,v in state.audit.get('missing_identity_root_review_rows',{}).items()}
    reasons=np.zeros(len(result),np.uint8);runners=np.zeros(len(result),np.int32)
    for n,pid in enumerate(inventory['parent_ids']):
        rows=np.flatnonzero(coarse_owner==pid);fixed=[int(k) for k,v in receipt['metadata'].items() if v['parent_id']==pid]
        cp=out/'point_growth'/(str(pid)+'.json');arrays=cp.with_suffix('.npz')
        key={'phase_key':binding['key'],'parent_id':pid,'receipt_sha':receipt['receipt_sha']}
        if cp.exists():
            saved=json.loads(cp.read_text())
            if saved['binding']!=key:raise ValueError('Joint point checkpoint changed')
            nested_assets(saved['arrays'])
            with np.load(arrays) as z:
                if not np.array_equal(z['source_rows'],rows):raise ValueError('Joint point row domain changed')
                owner=z['owner'].copy();diagnostics={k:z[k].copy() for k in ('review_reason','runner_id')}
            detail=saved['audit']
        else:
            owner,detail,diagnostics=complete_parent_points(points,normals,colors,rows,state.owner[rows],fixed,return_diagnostics=True)
            diagnostics['review_reason'][np.isin(rows,state.conflict_rows)]|=32
            detail['low_confidence_points']=int(np.count_nonzero(diagnostics['review_reason']))
            write_npz(arrays,source_rows=rows,owner=owner,**diagnostics);atomic_json(cp,{'binding':key,'arrays':asset(arrays),'audit':detail})
        reasons[rows]=diagnostics['review_reason'];runners[rows]=diagnostics['runner_id']
        mandatory=np.concatenate([np.asarray(v,np.int64) for identity,v in root_review_rows.items()
            if int(receipt['metadata'][identity]['parent_id'])==int(pid)]) if any(
                int(receipt['metadata'][identity]['parent_id'])==int(pid) for identity in root_review_rows) else np.array([],np.int64)
        # A provisional geometric winner is not evidence for an identity that
        # lost every seed lock. Always send its uniquely supported root rows
        # to point review, even when geometry provisionally claimed them.
        reasons[mandatory]|=32
        result[rows]=owner;origin[rows[state.owner[rows]==0]]=ORIGIN['geometry'];audits[str(pid)]=detail
        report(n+1,len(inventory['parent_ids']),'parents','fine_point_grow')
    # Root-candidate identities are explicitly pending point-level GPT review;
    # every other fixed identity and the full source domain must already close.
    pending_root_ids={identity for identity,rows in root_review_rows.items() if len(rows)}
    provisional_metadata={k:v for k,v in receipt['metadata'].items() if k not in pending_root_ids}
    validate_completed_owner(result,state.owner,coarse_owner,provisional_metadata)
    write_npz(out/'point_growth_draft.npz',owner=result,locked_owner=state.owner,assignment_origin=origin,review_rows=np.flatnonzero(reasons),review_reason=reasons,runner_id=runners)
    atomic_json(out/'point_growth_audit.json',{'parents':audits,'seed_audit':state.audit,
        'missing_identity_root_review_rows':root_review_rows,'quality_accepted':False,
        'low_confidence_points':sum(a['low_confidence_points'] for a in audits.values()),
        'disconnected_fallback_points':sum(a['disconnected_fallback_points'] for a in audits.values()),
        'complete_review_coverage':False,'association_mode':'joint_camera_metric'})
