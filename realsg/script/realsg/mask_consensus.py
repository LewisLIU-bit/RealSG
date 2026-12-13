"""AMG-adapted view consensus. Not a verbatim MaskClustering implementation.

Only measured common observers create candidate edges. Explicit separation survives
cluster merging; absent masks/occlusion abstain. Coarse functional groups are never
used as same-instance evidence.
"""
from collections import defaultdict
from itertools import combinations
import json
import numpy as np
from .observation_index import intersect,sorted_rows

POLICY={'schema':'amg_view_consensus_v1','containment':.80,'observer_purity':.80,
        'minimum_visible_points':16,'minimum_support_groups':2,'consensus':.90,
        'maximum_competitor_fraction':.10}


def explicit_separation(a,b):
    for x in a.get('identity_evidence',[]):
        for y in b.get('identity_evidence',[]):
            if x.get('multiview_request') and x.get('multiview_request')==y.get('multiview_request'):
                a0=x.get('multiview_identity') or {};b0=y.get('multiview_identity') or {}
                pair={a0.get('observation_key'),b0.get('observation_key')}
                if any(q['status']=='separate' and set(q['observations'])==pair for q in x.get('multiview_relations',[])):return True
            if x['request_id']==y['request_id'] and x['local_id']!=y['local_id']:
                A=x.get('bbox_frame');B=y.get('bbox_frame')
                if A is None or B is None:
                    # Legacy evidence lacking geometry remains conservative; it cannot prove identity.
                    return True
                inter=np.maximum(np.minimum(A[2:],B[2:])-np.maximum(A[:2],B[:2]),0).prod()
                smaller=min(np.maximum(np.array(A[2:])-A[:2],0).prod(),np.maximum(np.array(B[2:])-B[:2],0).prod())
                if inter/max(1,smaller)<.10:return True
    return False


def classify_observer(mask,visible_rows,cores,separated):
    """Return contained identities only for tight, non-undersegmented observers."""
    contained=[]
    for i,rows in visible_rows.items():
        if len(rows)>=POLICY['minimum_visible_points'] and len(intersect(rows,mask))/len(rows)>=POLICY['containment']:
            contained.append(i)
    if not contained:return []
    if any(tuple(sorted((a,b))) in separated for a,b in combinations(contained,2)):return []
    represented=sorted_rows(np.concatenate([visible_rows[i] for i in contained]))
    if len(intersect(mask,represented))/max(1,len(mask))<POLICY['observer_purity']:return []
    # A broad pool mask that contains a separate trusted identity cannot be a bridge.
    for i,core in cores.items():
        if i not in contained and len(core)>=16 and len(intersect(mask,core))/len(core)>.10:return []
    return contained


def build_consensus_graph(owner,metadata,parent,support,index_dir,*,raw_claims=None):
    """Stream per-frame pool once. Sparse mask->identity inversion, no N^2 matrix."""
    from pathlib import Path
    ids=sorted(int(i) for i in metadata if parent.get(str(i)) is not None)
    rows={i:sorted_rows(raw_claims[str(i)]) if raw_claims is not None and str(i) in raw_claims else np.flatnonzero(owner==i) for i in ids};row_owner=np.asarray(owner)
    separated={tuple(sorted((a,b))) for group in _by_parent(ids,parent).values()
               for a,b in combinations(group,2) if explicit_separation(metadata[str(a)],metadata[str(b)])}
    bound_observers=defaultdict(set)
    for cid,m in metadata.items():
        for e in m.get('identity_evidence',[]):
            for mask in e.get('masks',[]):
                if mask.get('extent') in {'whole','fragment'}:bound_observers[(str(e['frame_id']),int(mask['amg_index']))].add(int(cid))
    positive=defaultdict(set);negative=defaultdict(set);observer_count=0;undersegmented=0
    separated_by_node=defaultdict(set)
    for a,b in separated:separated_by_node[a].add(b);separated_by_node[b].add(a)
    for path in sorted(Path(index_dir).glob('*.npz')):
        fid=path.stem
        if fid not in support['frames']:continue
        fs=support['frames'][fid];visible=sorted_rows(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0])
        group=str(support.get('view_groups',{}).get('frame_to_group',{}).get(fid,fid))
        seen_ids=np.unique(row_owner[visible]);seen_ids=[int(i) for i in seen_ids if int(i) in rows]
        local={i:v for i in ids if (v:=intersect(rows[i],visible)).size>=POLICY['minimum_visible_points']}
        bymask=defaultdict(list)
        with np.load(path,allow_pickle=False) as z:
            for rid,k,key in json.loads(str(z['metadata'])):bymask[int(k)].append(z[key])
        observations=[]
        for k,parts in bymask.items():
            mask=sorted_rows(np.concatenate(parts));owner_ids=np.unique(row_owner[mask])
            parents={parent.get(str(int(i))) for i in owner_ids if int(i)>0};parents.discard(None)
            # A mixed mask spanning final coarse parents cannot prove instance identity.
            if len(parents)!=1:continue
            pid=next(iter(parents));relevant={i:v for i,v in local.items() if parent.get(str(i))==pid}
            contained=classify_observer(mask,relevant,relevant,separated)
            # A tight union of two separate chairs is still an undersegmented mask.
            # The pool mask must have an explicit first-round object binding, not
            # merely enclose several similarly named regions. Every associated
            # region needs that same measured observer identity in this frame.
            trusted=bound_observers.get((fid,k),set())
            if len(contained)>1 and not set(contained)<=trusted:contained=[]
            if not contained:undersegmented+=1;continue
            observer_count+=1;observations.append((set(contained),mask))
            for a,b in combinations(sorted(contained),2):positive[(a,b)].add(group)
        # Explicit independent seeds already provide reliable separation. Unselected
        # nested AMG alternatives alone do NOT create negative evidence.
        for a in local:
            for b in separated_by_node[a]:
                if a<b and b in local and min(len(local[a]),len(local[b]))>=16:negative[(a,b)].add(group)
    if raw_claims is not None:
        direct=[]
        for same_parent in _by_parent(ids,parent).values():
            for a,b in combinations(same_parent,2):
                if (a,b) in separated:continue
                overlap=intersect(rows[a],rows[b])
                if len(overlap)>=16 and len(overlap)/max(1,max(len(rows[a]),len(rows[b])))>=.80:direct.append((a,b))
        # Stream visible rows once per frame, never decompress all frames once per pair.
        if direct:
            for fid,fs in support['frames'].items():
                visible=sorted_rows(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0])
                local={i:intersect(rows[i],visible) for i in {i for pair in direct for i in pair}}
                for a,b in direct:
                    av,bv=local[a],local[b]
                    if min(len(av),len(bv))<16:continue
                    if len(intersect(av,bv))/max(1,max(len(av),len(bv)))>=.90:
                        group=str(support.get('view_groups',{}).get('frame_to_group',{}).get(fid,fid))
                        positive[(a,b)].add(group)
    edges=[]
    for pair,groups in sorted(positive.items()):
        conflicts=negative.get(pair,set());disputed=groups&conflicts
        supporters=groups-disputed;opponents=conflicts-disputed
        confidence=len(supporters)/max(1,len(supporters)+len(opponents))
        names=[str(metadata[str(i)].get('initial_name','unknown')).strip().lower() for i in pair]
        # Names are not association evidence. A conflicting name sends this edge to
        # the existing semantic repair lane rather than silently relabeling it.
        semantic_conflict=names[0]!=names[1] and all(n not in {'unknown','unresolved'} for n in names)
        unresolved_hint=False
        for x in metadata[str(pair[0])].get('identity_evidence',[]):
            for y in metadata[str(pair[1])].get('identity_evidence',[]):
                if x.get('multiview_request') and x.get('multiview_request')==y.get('multiview_request'):
                    keys={(x.get('multiview_identity') or {}).get('observation_key'),(y.get('multiview_identity') or {}).get('observation_key')}
                    if any(r['status']=='uncertain' and set(r['observations'])==keys for r in x.get('multiview_relations',[])):unresolved_hint=True
        approved=(not unresolved_hint and len(supporters)>=POLICY['minimum_support_groups'] and confidence>=POLICY['consensus']
                  and not opponents and pair not in separated)
        edges.append({'members':list(pair),'support_groups':sorted(supporters),'separation_groups':sorted(opponents),
                      'ambiguous_groups':sorted(disputed),'consensus':confidence,'approved':approved,
                      'semantic_conflict':semantic_conflict})
    return {'policy':POLICY,'edges':edges,'explicit_separations':[list(p) for p in sorted(separated)],
            'qualified_observers':observer_count,'unqualified_or_undersegmented_observers':undersegmented}


def _by_parent(ids,parent):
    groups=defaultdict(list)
    for i in ids:groups[parent[str(i)]].append(i)
    return groups


def cluster_instances(ids,graph,*,joint_partition=False):
    if joint_partition:
        from .identity_partition import partition_identities
        groups,audit=partition_identities(ids,graph);graph["partition_resolution"]=audit
        return groups,[e["members"] for e in graph["edges"] if e["approved"] and any(set(e["members"])<=set(g) for g in groups)]
    groups={i:{i} for i in ids};which={i:i for i in ids}
    separated={tuple(p) for p in graph['explicit_separations']};accepted=[]
    for edge in sorted(graph['edges'],key=lambda e:(-len(e['support_groups']),-e['consensus'],e['members'])):
        if not edge['approved']:continue
        a,b=map(which.get,edge['members'])
        if a is None or b is None or a==b:continue
        A,B=groups[a],groups[b]
        if any(tuple(sorted((i,j))) in separated for i in A for j in B):continue
        # Do not infer an unseen cross-member relationship from a chain.
        supported={tuple(e['members']) for e in graph['edges'] if e['approved']}
        if any(tuple(sorted((i,j))) not in supported for i in A for j in B):continue
        keep,drop=min(a,b),max(a,b);groups[keep]=A|B;groups.pop(drop)
        for i in groups[keep]:which[i]=keep
        accepted.append(edge['members'])
    return [sorted(v) for k,v in sorted(groups.items())],accepted
