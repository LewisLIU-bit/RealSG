"""First-round AMG identity binding -> parent-contained fixed fine regions."""
from __future__ import annotations
import copy,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from .amg_backtracking import POLICY,mapped_masks,candidate_rows
from .object_domain import user_granularity_kind
from .stage_evidence import asset
from .frontend_contract import json_sha
from .fine_identity_repair import identity_record

def make_fixed_view(req,rows,fs,frame,out,uid):
    """New joint-only target pictures, never misrepresented as first-round inputs."""
    pixels=np.asarray(fs['pixel_index']);src=np.asarray(fs['source_index'])
    hit=np.isin(src,rows);pix=pixels[hit];h,w=map(int,frame['rgb_shape'][:2]);yy,xx=np.divmod(pix,w)
    if not len(pix):return None
    x,y,X,Y=max(0,int(xx.min())-20),max(0,int(yy.min())-20),min(w,int(xx.max())+21),min(h,int(yy.max())+21)
    natural=np.asarray(Image.open(frame['rgb']).convert('RGB'))[y:Y,x:X].copy();marked=natural.copy()
    marked[yy-y,xx-x]=np.rint(.2*marked[yy-y,xx-x]+.8*np.array([0,255,255])).astype(np.uint8)
    refs=[]
    for tag,img in [('natural',natural),('marked',marked)]:
        path=Path(out)/(uid+'_'+tag+'.png');Image.fromarray(img).save(path);refs.append(asset(path))
    exact=np.zeros((Y-y,X-x),np.uint8);exact[yy-y,xx-x]=255
    path=Path(out)/(uid+'_mask.png');Image.fromarray(exact).save(path)
    return {'images':refs,'mask':asset(path),'bbox_xyxy':[x,y,X,Y],'source_rows':np.unique(src[hit]).tolist()}

def supported_overlap(a,b,frame_visible):
    if a['frame_id']==b['frame_id']:return False
    common=np.intersect1d(frame_visible[a['frame_id']],frame_visible[b['frame_id']],assume_unique=True)
    x=np.intersect1d(a['rows'],common,assume_unique=True);y=np.intersect1d(b['rows'],common,assume_unique=True)
    if min(len(x),len(y))<POLICY['minimum_support']:return False
    n=len(np.intersect1d(x,y,assume_unique=True))
    return min(n/len(x),n/len(y))>=POLICY['track_overlap']

def associate_entities(entities,frame_visible):
    # Same-frame distinct IDs cannot silently collapse through a third frame.
    clusters=[]
    for e in sorted(entities,key=lambda e:(e['frame_id'],e['local_id'])):
        options=[]
        for i,cluster in enumerate(clusters):
            if any(x['frame_id']==e['frame_id'] for x in cluster):continue
            def hint(x):
                if not e.get('req') or not x.get('req') or not e['req'].get('region_request_uid') or e['req'].get('request_sha')!=x['req'].get('request_sha'):return None
                a=e['req'].get('multiview_entities',{}).get(e['local_id'],{})
                b=x['req'].get('multiview_entities',{}).get(x['local_id'],{})
                if not a or not b:return None
                if a.get('uncertain') or b.get('uncertain'):return 'uncertain'
                if a['entity_id']==b['entity_id']:return 'same'
                pair={a['observation_key'],b['observation_key']}
                return next((q['status'] for q in e['req'].get('multiview_relations',[]) if set(q['observations'])==pair),None)
            relations=[hint(x) for x in cluster]
            if any(h in {'separate','uncertain'} for h in relations):continue
            evidence=[supported_overlap(e,x,frame_visible) or h=='same' for x,h in zip(cluster,relations)]
            # Complete compatibility where the tracks are jointly visible; no chaining.
            if not any(evidence):continue
            compatible=True
            for x in cluster:
                common=np.intersect1d(frame_visible[x['frame_id']],frame_visible[e['frame_id']],assume_unique=True)
                aa=np.intersect1d(x['rows'],common,assume_unique=True);bb=np.intersect1d(e['rows'],common,assume_unique=True)
                if min(len(aa),len(bb))>=POLICY['minimum_support'] and not supported_overlap(e,x,frame_visible):
                    compatible=False
                    if hint(x)=='same':
                        # Keep the valid parent name while escalating contradictory fine identity.
                        for z in [e,x]:z['req']['multiview_entities'][z['local_id']]['uncertain']=True
                        keys=[e['req']['multiview_entities'][e['local_id']]['observation_key'],x['req']['multiview_entities'][x['local_id']]['observation_key']]
                        for z in [e,x]:
                            z['req']['multiview_relations']=[q for q in z['req'].get('multiview_relations',[]) if set(q['observations'])!=set(keys)]+[
                                {'observations':keys,'status':'uncertain','reason':'GPT same identity conflicts with shared visible source support'}]
                    break
            if compatible:options.append((sum(evidence),i))
        if options:clusters[max(options)[1]].append(e)
        else:clusters.append([e])
    return clusters

def resolve_partition(owner,support,responses,source,amg,out,settings=None):
    from .amg_identity_association import (region_relation,retrieve_seed_masks,associate_all_observations,
        ASSOCIATION_POLICY)
    from .fine_exclusive_assignment import assign_exclusive
    from .runtime_profile import PROFILE
    from .coarse_assemblies import write_json
    out=Path(out);out.mkdir(parents=True,exist_ok=True);images=out/'joint_images';images.mkdir(exist_ok=True)
    PROFILE.configure(out)
    np.save(out/'geometric_owner.npy',owner)
    frames={str(f['frame_id']):f for f in source['frames']};amg_by={str(f['frame_id']):f for f in amg['frames']}
    reqs=defaultdict(list);independent=defaultdict(list);bodies=defaultdict(list);unseeded=defaultdict(list);audit=[];rescue=None
    from .progress import report
    for request_index,req in enumerate(responses['observations'],1):
        report(request_index-1,len(responses['observations']),'views','seed_retrieval')
        if req.get('query_state')!='completed':continue
        rid=int(req['region_id']);fid=req['frame_id'];reqs[rid].append(req);fs=support['frames'][fid]
        hit=np.asarray(fs['owner'])==rid;visible=np.unique(np.asarray(fs['source_index'])[hit]);objects=req.get('internal_objects',[])
        with np.load(req['internal_candidate_rows']['path'],allow_pickle=False) as z:store={k:z[k] for k in z.files}
        for obj in objects:
            role=user_granularity_kind(obj['name'],obj['entity_role']);relation=region_relation(obj,objects)
            if role=='object' and obj['entity_role']=='part' and relation=='fixed_component':relation='independent'
            if role=='part' or relation in {'fixed_component','uncertain'} or obj['entity_role']=='uncertain':continue
            if relation=='main_body':
                bodies[rid].append({'object':obj,'req':req})
                body_rows=retrieve_seed_masks(obj,{**req,'_frame_support':fs,'_frame_width':frames[fid]['rgb_shape'][1]},store,req.get('internal_candidates',[]))
                if body_rows is None:
                    unseeded[rid].append({'object':obj,'req':req,'frame_id':fid,'role':role,'visible':visible})
                continue
            rows=retrieve_seed_masks(obj,{**req,'_frame_support':fs,'_frame_width':frames[fid]['rgb_shape'][1]},store,req.get('internal_candidates',[]));requires_joint=False
            competitors=[]
            for other in objects:
                if other is obj or other['local_id']==obj.get('possible_host_id'):continue
                if region_relation(other,objects)=='independent':
                    other_rows=retrieve_seed_masks(other,req,store,req.get('internal_candidates',[]))
                    if other_rows is not None:competitors.append(other_rows)
            if rows is not None and any(len(np.intersect1d(rows,c,assume_unique=True))/max(1,len(c))>.10 for c in competitors):rows=None
            if rows is None:
                from .local_mask_rescue import LocalMaskRescue
                if rescue is None:rescue=LocalMaskRescue()
                with mapped_masks(amg_by[fid]['mask_path']) as masks:
                    pool,_=candidate_rows(masks,np.asarray(fs['pixel_index'])[hit],np.asarray(fs['source_index'])[hit],frames[fid]['rgb_shape'][1],maximum=None)
                local_fs={k:np.asarray(v)[hit] for k,v in fs.items() if isinstance(v,np.ndarray) and v.ndim and len(v)==len(hit)}
                found=rescue.retrieve(req,obj,frames[fid],local_fs,pool)
                if found is not None:
                    proposed=np.unique(found['rows'])
                    if not any(len(np.intersect1d(proposed,c,assume_unique=True))/max(1,len(c))>.10 for c in competitors):rows=proposed;requires_joint=True
                audit.append({'region':rid,'frame':fid,'entity':obj['local_id'],'local_rescue':None if found is None else found.get('rescue')})
            if rows is None:
                unseeded[rid].append({'object':obj,'req':req,'frame_id':fid,'role':role,'visible':visible})
                continue
            attached=[]
            for part in objects:
                if part.get('possible_host_id')!=obj['local_id']:continue
                if user_granularity_kind(part['name'],part['entity_role'])!='part':continue
                part_rows=retrieve_seed_masks(part,req,store,req.get('internal_candidates',[]))
                if part_rows is not None:attached.append(part_rows)
            if attached:rows=np.concatenate([rows,*attached])
            rows=np.unique(rows);rows=rows[owner[rows]==rid]
            if len(rows)<POLICY['minimum_support']:
                unseeded[rid].append({'object':obj,'req':req,'frame_id':fid,'role':role,'visible':visible})
                continue
            independent[rid].append({'rows':rows,'frame_id':fid,'local_id':obj['local_id'],'req':req,'object':obj,
                'requires_joint':requires_joint,'role':role,'visible':visible})
    if rescue is not None:
        audit.append({'local_models':rescue.records});rescue.close()
    tracks=[]
    for rid,entities in independent.items():
        visible={e['frame_id']:e['visible'] for e in entities}
        for cluster in associate_entities(entities,visible):
            # An association never uses naming status as an instance boundary.
            identity=json_sha({'region':rid,'identities':[(e['req']['request_sha'],e['local_id']) for e in cluster]})
            tracks.append({'region_id':rid,'identity':identity,'entities':cluster})
    with PROFILE.span('fine.all_observation_association'):
        association=associate_all_observations(tracks,owner,support,amg,out)
    labels=np.zeros(len(owner),np.int32);metadata={};observations=[];next_id=1;repair_claims={};partition_evidence={}
    remainder_reviews=0;remainder_budget=48;remainder_audit=[]
    def body_entities(rid):
        return [{'object':v['object'],'req':v['req'],'rows':np.flatnonzero(owner==rid),'frame_id':v['req']['frame_id'],
                 'local_id':v['object']['local_id'],'role':'object','requires_joint':False} for v in bodies[rid]]
    def emit(rid,assigned,cluster,node_role,initial_name,description,force_joint,track=None):
        nonlocal next_id
        if node_role in {'unsplit_region','inherited_remainder'} and cluster:
            body_names={e['object']['name'] for e in cluster}
            if len(body_names)>1:force_joint=True
        cid=str(next_id);next_id+=1;labels[assigned]=int(cid)
        metadata[cid]={'origin_region_id':rid,'requires_joint':force_joint,'source_count':len(assigned),
            'entity_role':'object','node_role':node_role,'initial_name':initial_name,'description':description,'evidence':[],
            'partition_sha256':__import__('hashlib').sha256(assigned.astype('<i8').tobytes()).hexdigest(),
            'identity_evidence':[identity_record(e,e['req']) for e in cluster],
            'stable_identity':not force_joint and initial_name!='unknown',
            'identity_unresolved':any(e['req'].get('multiview_entities',{}).get(e['local_id'],{}).get('uncertain') for e in cluster),
            'multiview_relations':[q for e in cluster for q in e['req'].get('multiview_relations',[])],
            'multiview_entities':[e['req'].get('multiview_entities',{}).get(e['local_id'],{}) for e in cluster]}
        if track is not None:
            grouped=defaultdict(list)
            for item in track['accepted'].values():grouped[item['group']].append(item['rows'])
            keys=[]
            for j,(group,parts) in enumerate(sorted(grouped.items())):
                key='node_'+cid+'_group_'+str(j);partition_evidence[key]=np.unique(np.concatenate(parts));keys.append({'group_id':group,'array_key':key})
            metadata[cid]['partition_evidence']=keys
            metadata[cid]['association_summary']={'identity':track['identity'],'associated_frames':len(track['accepted']),
                'seed_frames':len(track['entities']),'source_count':len(track['claim'])}
            repair_claims[cid]=track['claim']
        else:repair_claims[cid]=assigned
        evidence_rows=assigned if len(assigned) else (track['claim'] if track is not None else assigned)
        templates={e['frame_id']:e['req'] for e in cluster}
        default=next(iter(templates.values()),None) or (reqs[rid][0] if reqs[rid] else None)
        if default is None:return
        # Select final-mask evidence across ALL associated frames, with independent groups first.
        candidates=list(track['accepted']) if track is not None else [q['frame_id'] for q in reqs[rid]]
        options=[]
        for fid in candidates:
            fs=support['frames'][fid];count=len(np.intersect1d(evidence_rows,np.unique(fs['source_index']),assume_unique=True))
            if count:options.append((fid,count))
        chosen=[];used=set()
        frame_groups=support.get('view_groups',{}).get('frame_to_group',{})
        for fid,count in sorted(options,key=lambda x:(-x[1],x[0])):
            group=str(frame_groups.get(fid,fid))
            if group in used:continue
            chosen.append(fid);used.add(group)
            if len(chosen)==3:break
        for fid in chosen:
            req=templates.get(fid,default);fs=support['frames'][fid]
            identity=json_sha({'fine':cid,'frame':fid,'partition':metadata[cid]['partition_sha256']})
            fixed=make_fixed_view(req,evidence_rows,fs,frames[fid],images,identity)
            if fixed is None:continue
            original=next((e for e in cluster if e['frame_id']==fid),None)
            if node_role=='unsplit_region':response=copy.deepcopy(req['response']);eligible=bool(req.get('name_eligible',True))
            else:
                name=None if force_joint or initial_name=='unknown' else initial_name
                response={'canonical_name':name,'abstain':name is None,'reason':'Final measured partition requires naming' if force_joint else 'First-round identity with all-observation association',
                    'target_reference':'identified' if name else 'unresolved','extent_hypothesis':'partial_visible' if name else 'unresolved',
                    'level_hypothesis':'object' if name else 'unresolved','description':description}
                eligible=not force_joint and original is not None
            row={**copy.deepcopy(req),'region_id':cid,'region_uid':'fine_'+cid,'target_uid':'fine_'+identity,
                'frame_id':fid,'group_id':str(frame_groups.get(fid,fid)),'rgb':asset(frames[fid]['rgb']),
                'observation_id':'fine_obs_'+identity,'request_sha':identity,'source_rows':fixed['source_rows'],
                'response':response,'name_eligible':eligible,'derived_joint_view':fixed,'query_state':'completed'}
            # A newly selected frame is derived evidence, never a fabricated first-round GPT observation.
            if original is None and node_role!='unsplit_region':
                row.pop('call',None);row['derived_from_request_sha']=req['request_sha'];row['observation_origin']='local_all_observation_association'
                row['images']=fixed['images'];row['mask']=fixed['mask'];row['bbox_xyxy']=fixed['bbox_xyxy']
                for field in ['internal_objects','raw_target_response','internal_candidates','internal_candidate_rows','amg_source','target_support','attempt_refs']:
                    row.pop(field,None)
            observations.append(row);metadata[cid]['evidence'].append(row['observation_id'])
    region_ids=sorted(int(i) for i in np.unique(owner) if i>0)
    review_rank=[]
    if settings is not None:
        for rid in region_ids:
            candidates=[t for t in tracks if t['region_id']==rid]
            if not candidates and not unseeded.get(rid):continue
            rows=np.flatnonzero(owner==rid);provisional,_=assign_exclusive(rows,candidates)
            missing=int(np.count_nonzero(provisional==0))
            if missing>=16:
                review_rank.append((rid,missing,len(unseeded.get(rid,[]))))
    prioritized=sorted(review_rank,key=lambda x:(-x[1],-x[2],x[0]))
    review_regions={rid for rid,_,_ in prioritized[:remainder_budget]}
    rank_by_region={rid:index+1 for index,(rid,_,_) in enumerate(prioritized)}
    for region_index,rid in enumerate(region_ids,1):
        report(region_index-1,len(region_ids),'regions','partition')
        parent_rows=np.flatnonzero(owner==rid);local_tracks=[t for t in tracks if t['region_id']==rid]
        if not local_tracks and not unseeded.get(rid):
            body=bodies[rid][0]['object'] if bodies[rid] else None
            inherited=reqs[rid][0].get('coarse_semantic') if reqs[rid] else None
            emit(rid,parent_rows,body_entities(rid),'unsplit_region',(inherited or {}).get('name') or (body['name'] if body else 'unknown'),(inherited or {}).get('description') or (body['description'] if body else 'Original measured object, not subdivided.'),False)
            continue
        local,part_audit=assign_exclusive(parent_rows,local_tracks)
        remaining=parent_rows[local==0]
        review_record={'region_id':rid,'input_rows':int(len(remaining))}
        review_tracks=list(local_tracks)
        if len(remaining)>=16 and settings is not None and rid in review_regions:
            known={(e['req']['request_sha'],e['local_id']) for t in review_tracks for e in t['entities']}
            for item in unseeded.get(rid,[]):
                key=(item['req']['request_sha'],item['object']['local_id'])
                if key in known:continue
                entity={'object':item['object'],'req':item['req'],'rows':np.empty(0,np.int64),
                        'frame_id':item['frame_id'],'local_id':item['object']['local_id'],
                        'role':item['role'],'requires_joint':True,'visible':item['visible']}
                review_tracks.append({'region_id':rid,'identity':json_sha({'region':rid,'unseeded':key}),
                                      'entities':[entity],'seed_core':np.empty(0,np.int64),
                                      'core':np.empty(0,np.int64),'claim':np.empty(0,np.int64),
                                      'accepted':{},'rejected':set()})
        if len(remaining)>=16 and review_tracks and settings is not None and remainder_reviews<remainder_budget:
            from .fine_remainder_review import review_remainder
            try:
                accepted,remainder_result=review_remainder(parent_rows,remaining,review_tracks,support,frames,amg,settings,out,
                    max_requests=remainder_budget-remainder_reviews)
                remainder_reviews+=int(remainder_result.get('calls_used',0))
                if accepted:
                    local,part_audit=assign_exclusive(parent_rows,review_tracks)
                    remaining=parent_rows[local==0]
                    local_tracks=review_tracks
                review_record.update(remainder_result)
            except Exception as exc:
                review_record.update(status='failed',reason='GPT_remainder_review_failed',
                                     error_type=type(exc).__name__,error=str(exc)[:500])
        elif len(remaining)>=16:
            review_record.update(status='not_reviewed',reason=(
                'no_identified_objects_available' if not review_tracks else
                'GPT_config_unavailable' if settings is None else 'scene_request_budget_exhausted'),
                priority_rank=rank_by_region.get(rid))
        else:
            review_record.update(status='not_reviewed',reason='below_minimum_remainder_rows')
        if not local_tracks and unseeded.get(rid):
            review_record.setdefault('status','not_reviewed')
            review_record.setdefault('reason','identified_objects_have_no_confirmed_AMG_seed')
            local_tracks=review_tracks
            remaining=parent_rows
        review_record['remaining_rows_after_review']=int(len(remaining))
        review_record['remaining_fraction_after_review']=float(len(remaining)/max(1,len(parent_rows)))
        remainder_audit.append(review_record)
        part_audit['parent_region_id']=rid
        audit.append({'region':rid,'partition':part_audit})
        for i,t in enumerate(local_tracks,1):
            assigned=parent_rows[local==i]
            if not len(assigned) and not len(t['claim']):continue
            seed=t['entities'][0]['object'];changed=any(e['requires_joint'] for e in t['entities'])
            # Expanding measured support of a stable identity is not a new naming problem.
            names={e['object']['name'] for e in t['entities']}
            changed=changed or len(names)!=1 or 'unknown' in names
            emit(rid,assigned,t['entities'],'derived_object',seed['name'],seed['description'],changed,t)
        if len(remaining):
            emit(rid,remaining,[],'unresolved_collection','unknown',
                'Unassigned measured remainder; no identity was accepted by the bounded GPT mask review.',True)
            metadata[str(next_id-1)]['remainder_review']=review_record
    if not np.array_equal(labels>0,owner>0):raise AssertionError('Derived fine partition lost original domain')
    np.savez_compressed(out/'partition_evidence.npz',**partition_evidence)
    np.savez_compressed(out/'identity_repair_claims.npz',**repair_claims);np.save(out/'owner.npy',labels)
    write_json(out/'metadata.json',metadata);write_json(out/'retrieval_audit.json',audit)
    write_json(out/'remainder_review_audit.json',{'schema':'fine_remainder_review_audit_v1',
        'request_budget':remainder_budget,'requests_used':remainder_reviews,'regions':remainder_audit,
        'unresolved_policy':'never assign by proximity or category alone; retain parent-contained unresolved remainder'})
    write_json(out/'association_audit.json',{'policy':ASSOCIATION_POLICY,'tracks':association})
    write_json(out/'responses.json',{'observations':observations,'GT_used':False,'holdout_opened':False})
    PROFILE.flush()
    return labels,metadata,observations
