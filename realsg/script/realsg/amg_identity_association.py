"""Measured-source anchored identity association across the complete selected frame set."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from .amg_backtracking import mapped_masks,POLICY
from .runtime_profile import PROFILE

ASSOCIATION_POLICY={'schema':'confirmed_observation_identity_v2','minimum_shared_rows':16,
    'visible_core_coverage':.65,'candidate_core_fraction':.50,'competitor_fraction':.10,
    'core_confirmation_groups':2,'ambiguous_score_margin':.10,'maximum_association_passes':8}

def intersection(a,b):
    if len(a)>len(b):a,b=b,a
    if not len(a) or not len(b):return np.empty(0,np.int64)
    pos=np.searchsorted(b,a);valid=pos<len(b);hit=np.zeros(len(a),bool);hit[valid]=b[pos[valid]]==a[valid]
    return a[hit]

def region_relation(obj,objects):
    if obj.get('relation_to_region'):return obj['relation_to_region']
    if obj['entity_role']=='part':return 'fixed_component'
    if obj['entity_role']=='uncertain':return 'uncertain'
    others=[o for o in objects if o['entity_role'] not in {'part','uncertain'}]
    if len(others)==1:return 'main_body'
    if any(o.get('possible_host_id')==obj['local_id'] for o in others):return 'main_body'
    return 'independent'

def retrieve_seed_masks(obj,req,store,candidates):
    selected=[]
    for match in obj['mask_matches']:
        if match['extent'] not in {'whole','fragment'}:continue
        rows=store.get(match['candidate_id'])
        if rows is not None and len(rows)>=POLICY['minimum_support']:selected.append(rows)
    if not selected:return None
    rows=np.unique(np.concatenate(selected))
    # Approximate GPT location validates gross mismatch without becoming a pixel boundary.
    fs=req.get('_frame_support')
    if fs is not None:
        src=np.asarray(fs['source_index']);pix=np.asarray(fs['pixel_index']);hit=np.isin(src,rows)
        if hit.any():
            width=int(req['_frame_width']);yy,xx=np.divmod(pix[hit],width)
            x,y,X,Y=req['bbox_xyxy'];b=obj['bbox_norm']
            box=np.array([x+b[0]*(X-x),y+b[1]*(Y-y),x+b[2]*(X-x),y+b[3]*(Y-y)])
            pad=np.maximum((box[2:]-box[:2])*.15,8)
            contained=(xx>=box[0]-pad[0])&(xx<=box[2]+pad[0])&(yy>=box[1]-pad[1])&(yy<=box[3]+pad[1])
            if contained.mean()<.60:return None
    # GPT has seen and explicitly judged these actual numbered masks. A mixed mask never seeds.
    return np.unique(np.concatenate(selected))

def build_frame_index(owner,support,amg,region_ids,out):
    """Decode AMG once per relevant frame; temporary sparse source rows only."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True);entries={str(x['frame_id']):x for x in amg['frames']};records=[]
    from .progress import report
    for frame_index,(fid,fs) in enumerate(support['frames'].items()):
        report(frame_index,len(support['frames']),'frames','fine_AMG_index')
        labels=np.asarray(fs['owner']);hit=np.isin(labels,list(region_ids))
        if not hit.any():continue
        dst=out/(fid+'.npz')
        if dst.exists():records.append((fid,dst));continue
        pix=np.asarray(fs['pixel_index'])[hit];src=np.asarray(fs['source_index'])[hit];lab=labels[hit]
        values={};metadata=[]
        with PROFILE.span('fine.amg_frame_index'),mapped_masks(entries[fid]['mask_path']) as masks:
            yy,xx=np.divmod(pix,masks.shape[-1])
            for k,mask in enumerate(masks):
                inside=np.asarray(mask)[yy,xx]
                if inside.sum()<16:continue
                ss=src[inside];ll=lab[inside]
                for rid in np.unique(ll):
                    rows=np.unique(ss[ll==rid])
                    if len(rows)<16:continue
                    key=f'r{int(rid)}_m{k}';values[key]=rows
                    metadata.append([int(rid),int(k),key])
        values['metadata']=np.array(json.dumps(metadata));np.savez_compressed(dst,**values);records.append((fid,dst))
    return records

def _group(fid,support):return str(support.get('view_groups',{}).get('frame_to_group',{}).get(fid,fid))

def tracks_explicitly_separate(a,b):
    """Different IDs/names alone never establish distinct physical instances."""
    for x in a['entities']:
        for y in b['entities']:
            if x['frame_id']!=y['frame_id']:continue
            shared=len(intersection(x['rows'],y['rows']))
            if shared/max(1,min(len(x['rows']),len(y['rows'])))<=.10:
                return True
    return False


def associate_all_observations(tracks,owner,support,amg,out):
    frames=build_frame_index(owner,support,amg,{int(i) for i in np.unique(owner) if i>0},Path(out)/'mask_index')
    if not tracks:return []
    audit=[]
    for track in tracks:
        track['seed_core']=np.unique(np.concatenate([e['rows'] for e in track['entities']]))
        track['core']=track['seed_core'].copy();track['accepted']={};track['rejected']=set()
        for e in track['entities']:
            track['accepted'][e['frame_id']]={'rows':e['rows'],'mask_index':None,'group':_group(e['frame_id'],support),'kind':'gpt_seed'}
    # Only independently confirmed new rows can become propagation anchors.
    seed_visibility={}
    for t in tracks:
        for e in t['entities']:
            fid=e['frame_id']
            if fid not in seed_visibility:
                fs=support['frames'][fid];seed_visibility[fid]=np.unique(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0])
    passes=0
    while True:
        passes+=1;changed=False
        from .progress import report
        for frame_index,(fid,path) in enumerate(frames):
            report(frame_index,len(frames),'frames','fine_association_pass_'+str(passes))
            fs=support['frames'][fid];visible=np.unique(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0])
            with np.load(path,allow_pickle=False) as z:
                metadata=json.loads(str(z['metadata']));byregion=defaultdict(list)
                for rid,k,key in metadata:byregion[rid].append((k,key))
                for t in tracks:
                    if fid in t['accepted'] or fid in t['rejected']:continue
                    core=intersection(t['core'],visible)
                    if len(core)<16:continue
                    options=[]
                    rivals=[v for v in tracks if v is not t and v['region_id']==t['region_id'] and tracks_explicitly_separate(t,v)]
                    for k,key in byregion[t['region_id']]:
                        rows=z[key];shared=len(intersection(core,rows))
                        if shared<16 or shared/len(core)<.65 or shared/len(rows)<.50:continue
                        # A candidate may not engulf another explicitly distinct object's anchors.
                        rival=max((len(intersection(rows,v['seed_core']))/max(1,len(intersection(v['seed_core'],visible))) for v in rivals),default=0.)
                        if rival>.10:continue
                        compatible=True
                        for e in t['entities']:
                            ev=seed_visibility[e['frame_id']]
                            common=intersection(visible,ev);anchor=intersection(e['rows'],common)
                            if len(anchor)>=16 and len(intersection(anchor,rows))/len(anchor)<.65:
                                compatible=False;break
                        if not compatible:continue
                        # Never let an expanded core justify a broad host mask that contradicts
                        # the ORIGINAL visible anchors. Newly agreed pixels do not erase seeds.
                        seed_here=intersection(t['seed_core'],visible)
                        if len(seed_here)>=16 and len(intersection(seed_here,rows))/len(rows)<.25:continue
                        # Prefer tight support; same-core nested masks otherwise swallow host surfaces.
                        score=.5*shared/len(core)+.5*shared/len(rows)
                        options.append((score,k,rows))
                    if not options:continue
                    options.sort(key=lambda x:(-x[0],x[1]));best=options[0]
                    if len(options)>1 and best[0]-options[1][0]<.10:
                        a,b=best[2],options[1][2];overlap=len(intersection(a,b))/max(len(a),len(b))
                        if overlap<.90:continue
                    t['accepted'][fid]={'rows':best[2].copy(),'mask_index':best[1],'group':_group(fid,support),'kind':'source_anchored_amg','score':best[0]}
        for t in tracks:
            # Revalidate against the compact confirmed core, not every frame pair.
            # Visibility is loaded one frame at a time; occluded samples never oppose.
            remove=[]
            for fid,item in t['accepted'].items():
                if item['kind']=='gpt_seed':continue
                fs=support['frames'][fid]
                visible=np.unique(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0])
                visible_core=intersection(t['core'],visible)
                if len(visible_core)>=16 and len(intersection(visible_core,item['rows']))/len(visible_core)<.65:remove.append(fid)
            for fid in remove:
                t['rejected'].add(fid);t['accepted'].pop(fid)
            grouped=defaultdict(list)
            for item in t['accepted'].values():grouped[item['group']].append(item['rows'])
            grouped=[np.unique(np.concatenate(v)) for v in grouped.values()]
            if len(grouped)<2:
                if not np.array_equal(t['core'],t['seed_core']):t['core']=t['seed_core'].copy();changed=True
                continue
            rows,counts=np.unique(np.concatenate(grouped),return_counts=True)
            core=np.union1d(t['seed_core'],rows[counts>=2])
            if not np.array_equal(core,t['core']):t['core']=core;changed=True
        if not changed or passes>=ASSOCIATION_POLICY['maximum_association_passes']:break
    for t in tracks:
        t['claim']=t['core'].copy()  # Unconfirmed one-view expansion is evidence, not published ownership.
        audit.append({'region_id':t['region_id'],'identity':t['identity'],'seed_frames':[e['frame_id'] for e in t['entities']],
            'associated_frames':[{ 'frame_id':fid,'kind':a['kind'],'mask_index':a['mask_index'],'source_count':len(a['rows'])} for fid,a in sorted(t['accepted'].items())],
            'seed_rows':len(t['seed_core']),'reliable_core_rows':len(t['core']),'claim_rows':len(t['claim']),'conflict_frames':sorted(t['rejected']),'passes':passes,'expansion_budget_reached':bool(changed and passes>=ASSOCIATION_POLICY['maximum_association_passes'])})
    return audit

def resolve_parent_partition(parent_rows,tracks):
    local=np.zeros(len(parent_rows),np.int32);ambiguous=np.zeros(len(parent_rows),bool)
    for i,t in enumerate(tracks,1):
        rows=intersection(parent_rows,t['claim']);pos=np.searchsorted(parent_rows,rows)
        occupied=local[pos]>0;ambiguous[pos[occupied]]=True;local[pos[~occupied]]=i
    local[ambiguous]=0
    return local,{'ambiguous_rows':int(ambiguous.sum()),'claimed_rows':int((local>0).sum())}
