"""Frozen-coarse-parent identity reconciliation before fine naming."""
from pathlib import Path
from collections import defaultdict
import copy,json
from collections import OrderedDict
import numpy as np
from .mask_consensus import build_consensus_graph,cluster_instances
from .surface_partition import solve_partition,inspect_interleaving,POLICY
from .derived_partition import make_fixed_view
from .frontend_contract import json_sha


def finalize_instances(out,coarse_owner,source,support):
    out=Path(out);owner=np.load(out/('initial_owner.npy' if (out/'initial_owner.npy').exists() else 'owner.npy'));meta=json.loads((out/('initial_metadata.json' if (out/'initial_metadata.json').exists() else 'metadata.json')).read_text())
    oldobs=json.loads((out/('initial_responses.json' if (out/'initial_responses.json').exists() else 'responses.json')).read_text())['observations'];parent={}
    for cid in meta:
        claim_file=out/'identity_repair_claims.npz'
        selected=np.flatnonzero(owner==int(cid))
        if not len(selected):
            with np.load(claim_file,allow_pickle=False) as z:selected=z[cid]
        ids=np.unique(coarse_owner[selected])
        ids=ids[ids>0]
        if len(ids)>1:raise ValueError('Preliminary identity spans final coarse parents')
        if len(ids):parent[cid]=int(ids[0])
    input_owner_sha=json_sha(owner.astype(np.int64).tolist())
    claim_path=out/'identity_repair_claims.npz'
    if claim_path.exists():
        with np.load(claim_path,allow_pickle=False) as z:raw_claims={k:z[k] for k in z.files}
    else:raw_claims={str(i):np.flatnonzero(owner==int(i)) for i in meta}
    # Remain nonexclusive through identity consensus; never infer overlap from the preliminary owner.
    graph=build_consensus_graph(owner,meta,parent,support,out/'mask_index',raw_claims=raw_claims)
    # Preserve strong spatial consensus with conflicting names for semantic-only repair.
    semantic_repairs=[e for e in graph['edges'] if e['semantic_conflict'] and len(e['support_groups'])>=2 and not e['separation_groups']]
    (out/'semantic_identity_repairs.json').write_text(json.dumps(semantic_repairs,indent=2)+'\n')
    groups,accepted=cluster_instances(sorted(map(int,meta)),graph,joint_partition=True)
    remap=np.arange(max(int(owner.max()),max(map(int,meta),default=0))+1,dtype=np.int32);newmeta={};templates={};frame_table={str(f['frame_id']):f for f in source['frames']}
    with np.load(out/'partition_evidence.npz',allow_pickle=False) as z:evidence={k:z[k] for k in z.files}
    nodegroups={}
    for members in groups:
        keep=min(members);key=str(keep);remap[members]=keep
        values=[meta[str(i)] for i in members];m=copy.deepcopy(values[0])
        m['origin_region_ids']=sorted({int(v['origin_region_id']) for v in values})
        m['identity_evidence']=[e for v in values for e in v.get('identity_evidence',[])]
        m['same_instance_members']=members
        names={v.get('initial_name','unknown') for v in values}
        m['stable_identity']=len(names)==1 and 'unknown' not in names and all(v.get('stable_identity') for v in values) and not any(v.get('requires_joint') for v in values)
        if len(names)>1:m['initial_name']='unknown'
        m['requires_joint']=not m['stable_identity'] or any(v.get('requires_joint') for v in values);m['source_count']=int(np.count_nonzero(np.isin(owner,members)))
        if len(members)>1:m['node_role']='derived_object' if all(v['node_role']=='derived_object' for v in values) else 'unsplit_region'
        m['identity_unresolved']=any(v.get('identity_unresolved') for v in values)
        m['raw_claim_members']=members
        newmeta[key]=m;templates[key]=[o for o in oldobs if int(o['region_id']) in members]
        grouped=defaultdict(list)
        for v in values:
            for item in v.get('partition_evidence',[]):grouped[item['group_id']].append(evidence[item['array_key']])
        nodegroups[keep]={g:np.unique(np.concatenate(parts)) for g,parts in grouped.items()}
    initial=remap[owner];final=initial.copy()
    # A fully overlapped raw candidate can have no preliminary exclusive owner.
    # It stays in metadata/claims and can recover via the measured support solver.
    with np.load(source['source_geometry']['path'],allow_pickle=False) as z:
        points=z['points'];normals=z['normals'] if 'normals' in z.files else None
    support_rollbacks=[]
    original=np.load(out/'geometric_owner.npy',mmap_mode='r')
    for key,m in newmeta.items():
        if m.get('node_role')!='derived_object' or len(nodegroups[int(key)])>=2:continue
        origins=set(m['origin_region_ids'])
        for bg,bmeta in newmeta.items():
            if bmeta.get('node_role') not in {'inherited_remainder','unresolved_collection'}:continue
            shared=origins&set(bmeta['origin_region_ids'])
            if not shared:continue
            hit=(initial==int(key))&np.isin(original,list(shared))
            if hit.any():
                initial[hit]=int(bg);final[hit]=int(bg)
                bmeta.update(stable_identity=False,requires_joint=True,node_role='unresolved_collection',initial_name='unknown')
                support_rollbacks.append({'child':int(key),'remainder':int(bg),'points':int(hit.sum()),'reason':'insufficient_independent_instance_groups'})
    partition_audit=[];original=np.load(out/'geometric_owner.npy',mmap_mode='r');all_groups=support.get('view_groups',{}).get('frame_to_group',{})
    frames_by_group=defaultdict(list)
    for fid in support['frames']:frames_by_group[str(all_groups.get(fid,fid))].append(fid)
    visibility_cache=OrderedDict();visibility_bytes=0
    def group_visible(group):
        nonlocal visibility_bytes
        if group in visibility_cache:visibility_cache.move_to_end(group);return visibility_cache[group]
        values=[]
        for fid in frames_by_group[group]:
            fs=support['frames'][fid];values.append(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0])
        rows=np.unique(np.concatenate(values)) if values else np.empty(0,np.int64)
        while visibility_cache and visibility_bytes+rows.nbytes>64*1024**2:
            _,old=visibility_cache.popitem(last=False);visibility_bytes-=old.nbytes
        if rows.nbytes<=64*1024**2:visibility_cache[group]=rows;visibility_bytes+=rows.nbytes
        return rows
    # One local graph at a time, with point-supported candidate labels only.
    from .progress import report
    parent_ids=sorted(set(parent.values()))
    for parent_index,pid in enumerate(parent_ids):
        report(parent_index,len(parent_ids),'parents','fine_instance_partition')
        domain=np.flatnonzero((coarse_owner==pid)&(initial>0));labels=initial[domain];candidates={}
        ids=sorted({int(k) for k,m in newmeta.items() if any(parent.get(str(member))==pid for member in m['same_instance_members'])})
        for cid in ids:
            grouped=nodegroups.get(int(cid),{})
            if len(grouped)<2:continue
            row,count=np.unique(np.concatenate(list(grouped.values())),return_counts=True)
            hit=np.searchsorted(domain,row);valid=hit<len(domain);valid[valid]=domain[hit[valid]]==row[valid]
            row,count,pos=row[valid],count[valid],hit[valid]
            # A label never crosses its original provenance domain without an approved same-instance union.
            provenance=newmeta[str(cid)]['origin_region_ids']
            valid=np.isin(original[row],provenance);row,count,pos=row[valid],count[valid],pos[valid]
            eligible_groups=set(grouped);denom=np.zeros(len(row),np.uint16)
            for group in eligible_groups:
                denom+=np.isin(row,group_visible(group))
            q=count/np.maximum(denom,1)
            candidates[int(cid)]={'positions':pos,'probability':q,'groups':count}
        resolved,audit=solve_partition(points[domain],labels,candidates,normals=None if normals is None else normals[domain])
        issues=inspect_interleaving(points[domain],resolved,newmeta,None if normals is None else normals[domain])
        # Spatial contact alone cannot retract a real bottle touching a shelf.
        # Require both broad surface interleaving AND inconsistent measured group
        # masks before retracting this local extraction.
        rollback=[]
        for issue in issues:
            cid=issue['node_id'];m=newmeta.get(str(cid),{})
            if m.get('node_role')!='derived_object':continue
            grouped=nodegroups.get(int(cid),{})
            unstable=False;comparisons=[]
            selected_groups=sorted(grouped,key=lambda g:(-len(grouped[g]),str(g)))[:8]
            for a in selected_groups:
                rows_a=grouped[a]
                for b in selected_groups:
                    rows_b=grouped[b]
                    if str(a)>=str(b):continue
                    common=np.intersect1d(group_visible(a),group_visible(b),assume_unique=True)
                    A=np.intersect1d(rows_a,common,assume_unique=True);B=np.intersect1d(rows_b,common,assume_unique=True)
                    if min(len(A),len(B))<16:continue
                    agreement=len(np.intersect1d(A,B,assume_unique=True))/max(len(A),len(B))
                    comparisons.append({'groups':[a,b],'agreement':agreement})
                    if agreement<.65:unstable=True
            issue['group_comparisons']=comparisons
            if not unstable:continue
            origins=set(m['origin_region_ids']);background=[int(k) for k,v in newmeta.items()
                if v.get('node_role') in {'inherited_remainder','unresolved_collection'} and origins&set(v['origin_region_ids'])
                and np.any(resolved==int(k))]
            if not background:continue
            # Do not hide a real neighboring instance: rollback only to the corresponding
            # measured original-region remainder, never to the nearest named object.
            child=resolved==cid
            for bg in background:
                eligible=child&np.isin(original[domain],newmeta[str(bg)]['origin_region_ids'])
                if eligible.any():
                    resolved[eligible]=bg;newmeta[str(bg)]['stable_identity']=False;newmeta[str(bg)]['requires_joint']=True
                    newmeta[str(bg)]['node_role']='unresolved_collection';newmeta[str(bg)]['initial_name']='unknown'
                    rollback.append({'child':int(cid),'remainder':bg,'points':int(eligible.sum()),'reason':'unstable_surface_interleaving'})
        # Rollbacks can invalidate the exact-mask semantic conflict proposal.
        final[domain]=resolved;partition_audit.append({'parent_id':pid,**audit,'interleaving':issues,'rollback':rollback})
    # A conflicting extraction may not be published as two interleaved independent
    # identities. Retract only the affected identities, never all children of a parent.
    unresolved_interleaving=[]
    separated={tuple(p) for p in graph['explicit_separations']}
    for pid in sorted(set(parent.values())):
        domain=np.flatnonzero((coarse_owner==pid)&(final>0))
        issues=inspect_interleaving(points[domain],final[domain],newmeta,None if normals is None else normals[domain])
        flagged={i['node_id'] for i in issues}
        for a in sorted(flagged):
            if not np.any(final==a):continue
            for b in sorted(i for i in flagged if i>a):
                if not np.any(final==b):continue
                A=newmeta[str(a)];B=newmeta[str(b)]
                if A.get('identity_unresolved') or B.get('identity_unresolved'):continue
                if any(tuple(sorted((i,j))) in separated for i in A['same_instance_members'] for j in B['same_instance_members']):continue
                ac=np.unique(np.concatenate([raw_claims[str(i)] for i in A['same_instance_members']]))
                bc=np.unique(np.concatenate([raw_claims[str(i)] for i in B['same_instance_members']]))
                overlap=len(np.intersect1d(ac,bc,assume_unique=True))/max(1,min(len(ac),len(bc)))
                if overlap<.20:continue
                final[final==b]=a
                A.update(initial_name='unknown',stable_identity=False,requires_joint=True,node_role='unresolved_collection',
                    description='Unresolved local instance partition; all measured points retained.')
                A['same_instance_members']=sorted(set(A['same_instance_members']+B['same_instance_members']))
                A['origin_region_ids']=sorted(set(A['origin_region_ids']+B['origin_region_ids']))
                A['identity_evidence']+=B['identity_evidence'];templates[str(a)]+=templates[str(b)]
                unresolved_interleaving.append({'members':[a,b],'parent_id':pid,'raw_claim_overlap':overlap,
                    'reason':'interleaved competing claims without reliable instance separation; local subdivision withheld'})
    if not np.array_equal(final>0,owner>0):raise AssertionError('Identity reconciliation changed domain')
    for cid in np.unique(final):
        if cid>0 and len(np.unique(coarse_owner[final==cid]))!=1:raise AssertionError('Final identity crosses coarse parents')
    output_obs=[];output_meta={};images=out/'identity_joint_images';images.mkdir(exist_ok=True)
    for key,m in newmeta.items():
        assigned=np.flatnonzero(final==int(key))
        if not len(assigned):continue
        m['source_count']=len(assigned);m['partition_sha256']=__import__('hashlib').sha256(assigned.astype('<i8').tobytes()).hexdigest()
        source_templates=templates[key];byframe={o['frame_id']:o for o in source_templates};req=next(iter(source_templates),None)
        if req is None:output_meta[key]=m;continue
        # Final evidence rebuilt from FINAL owner; local association is not a paid GPT observation.
        chosen=[];covered=np.zeros(len(assigned),bool);used=set()
        options=[]
        for fid in byframe:
            fs=support['frames'][fid];seen=np.unique(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0]);pos=np.searchsorted(assigned,seen);ok=pos<len(assigned);ok[ok]=assigned[pos[ok]]==seen[ok]
            options.append((fid,pos[ok]))
        while options and len(chosen)<3:
            fid,pos=max(options,key=lambda z:(str(all_groups.get(z[0],z[0])) not in used,int((~covered[z[1]]).sum()),z[0]))
            options=[v for v in options if v[0]!=fid];chosen.append(fid);covered[pos]=True;used.add(str(all_groups.get(fid,fid)))
        m['evidence']=[]
        for fid in chosen:
            base=byframe[fid];uid=json_sha({'final_identity':key,'frame':fid,'partition':m['partition_sha256']})
            fixed=make_fixed_view(base,assigned,support['frames'][fid],frame_table[fid],images,uid)
            if fixed is None:continue
            row=copy.deepcopy(base);row.update(region_id=key,region_uid='fine_'+key,target_uid='fine_'+uid,
                request_sha=uid,observation_id='fine_identity_'+uid,source_rows=fixed['source_rows'],derived_joint_view=fixed)
            if m['stable_identity']:
                row['response']={'canonical_name':m['initial_name'],'abstain':False,'reason':'Stable first-round identity after measured view consensus','target_reference':'identified','extent_hypothesis':'partial_visible','level_hypothesis':'object','description':m['description']};row['name_eligible']=True
            else:
                row['response']={'canonical_name':None,'abstain':True,'reason':'Identity ambiguity requires naming','target_reference':'unresolved','extent_hypothesis':'unresolved','level_hypothesis':'unresolved','description':m['description']};row['name_eligible']=False
            m['evidence'].append(row['observation_id']);output_obs.append(row)
        output_meta[key]=m
    np.savez_compressed(out/'final_identity_claims.npz',**{k:np.flatnonzero(final==int(k)) for k in output_meta})
    np.save(out/'owner.npy',final)
    (out/'metadata.json').write_text(json.dumps(output_meta,ensure_ascii=False,indent=2)+'\n')
    (out/'responses.json').write_text(json.dumps({'observations':output_obs,'GT_used':False,'holdout_opened':False},ensure_ascii=False,indent=2)+'\n')
    audit={'policy':POLICY,'identity_graph':graph,'accepted_same_instance_edges':accepted,
           'input_nodes':len(meta),'output_nodes':len(output_meta),'input_owner_sha256':input_owner_sha,
           'output_owner_sha256':json_sha(final.astype(np.int64).tolist()),'parents':partition_audit,'support_rollbacks':support_rollbacks,'unresolved_interleaving':unresolved_interleaving,'domain_equal':True}
    (out/'identity_partition_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    return audit
