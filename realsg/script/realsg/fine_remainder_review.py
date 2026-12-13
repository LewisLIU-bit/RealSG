"""Bounded GPT review of fine-partition remainder against numbered AMG masks."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .amg_backtracking import candidate_rows, mapped_masks
from .stage_evidence import asset
from .frontend_contract import json_sha
from .gpt_vision import atomic_json

POLICY_REMAINDER = {"schema":"fine_remainder_mask_review_v2", "maximum_requests":48,
    "maximum_rounds_per_region":2, "maximum_views_per_request":3,
    "maximum_masks_per_view":8, "minimum_remainder_rows":16}

def _prompt(objects, views):
    return ("Review only unassigned remainder pixels in one fixed coarse region. Each image shows numbered AMG mask boundaries over RGB. The supplied object IDs are identities already proposed by GPT for this parent. For every numbered mask, decide whether its visible pixels clearly belong to exactly one listed identity. Return whole or fragment only when identity is visually supported; use mixed for multiple objects and uncertain for weak evidence. Omit masks that do not cover highlighted remainder. Do not assign by proximity, matching category alone, or because a mask is the only option. A fragment may extend an existing identity across views, but separate instances remain separate. Never invent an object ID. Classify every shown mask exactly once, either in assignments or unresolved_mask_ids. Return JSON: {\"assignments\":[{\"frame_id\":string,\"mask_id\":string,\"object_id\":string,\"extent\":\"whole|fragment|mixed|uncertain\",\"reason\":string}],\"unresolved_mask_ids\":[\"frame_id:mask_id\"]}. Objects: " + json.dumps(objects, ensure_ascii=False) + " Views in image order: " + json.dumps(views, ensure_ascii=False))

def _view_candidates(fid, parent_rows, remainder_rows, support, frame, mask_entry, output,
                     *, excluded_indices=()):
    fs=support['frames'][fid];src=np.asarray(fs['source_index']);parent_visible=np.isin(src,parent_rows);remainder_visible=np.isin(src,remainder_rows)
    if int(remainder_visible.sum())<16:return None
    pixels=np.asarray(fs['pixel_index'])[parent_visible];sources=src[parent_visible];width=int(frame['rgb_shape'][1])
    with mapped_masks(mask_entry['mask_path']) as masks:
        candidates,audit=candidate_rows(masks,pixels,sources,width,maximum=None);scored=[];remset=np.unique(remainder_rows)
        for c in candidates:
            hit=np.intersect1d(c['rows'],remset,assume_unique=True)
            if len(hit)<16:continue
            purity=len(hit)/max(1,len(c['rows']));coverage=len(hit)/max(1,int(remainder_visible.sum()));scored.append((coverage*(.5+.5*purity),c,hit))
        scored.sort(key=lambda q:(-q[0],len(q[1]['rows']),q[1]['amg_index']))
        excluded=set(map(int,excluded_indices));unseen=[q for q in scored if int(q[1]['amg_index']) not in excluded]
        selected=unseen[:POLICY_REMAINDER['maximum_masks_per_view']]
        if not selected:return None
        allpix=np.asarray(fs['pixel_index']);allsrc=np.asarray(fs['source_index']);parent_hit=np.isin(allsrc,parent_rows);py,px=np.divmod(allpix[parent_hit],width)
        if not len(px):return None
        x0,y0=max(0,int(px.min())-24),max(0,int(py.min())-24);x1=min(width,int(px.max())+25);y1=min(int(frame['rgb_shape'][0]),int(py.max())+25)
        image=Image.fromarray(np.asarray(Image.open(frame['rgb']).convert('RGB'))[y0:y1,x0:x1].copy());rem=np.isin(allsrc,remainder_rows)&parent_hit;ry,rx=np.divmod(allpix[rem],width);inside=(rx>=x0)&(rx<x1)&(ry>=y0)&(ry<y1)
        pixels=np.asarray(image).copy();pixels[ry[inside]-y0,rx[inside]-x0]=[0,220,255];image=Image.fromarray(pixels)
        mask_map={};colors=[(255,40,40),(40,255,40),(40,100,255),(255,180,0),(255,40,220),(0,200,170),(200,150,255),(255,255,0)]
        from scipy.ndimage import binary_erosion
        for rank,(_,c,hit) in enumerate(selected,1):
            mid=f"m{int(c['amg_index']):06d}";mask_map[mid]={'rows':hit,'amg_index':int(c['amg_index']),'source_count':int(len(hit))};mask=np.asarray(masks[c['amg_index']],bool);edge=mask&~binary_erosion(mask);ey,ex=np.nonzero(edge);ok=(ex>=x0)&(ex<x1)&(ey>=y0)&(ey<y1);color=colors[rank-1];pixels=np.asarray(image).copy();pixels[ey[ok]-y0,ex[ok]-x0]=color;image=Image.fromarray(pixels)
        draw=ImageDraw.Draw(image)
        for rank,(_,c,_) in enumerate(selected,1):
            cy,cx=np.divmod(c['pixels'],width);xx,yy=int(np.median(cx))-x0,int(np.median(cy))-y0;label=f'm{int(c["amg_index"]):06d}';draw.rectangle((xx,yy,xx+66,yy+16),fill=(0,0,0));draw.text((xx,yy),label,fill=colors[rank-1])
        parent_key=hashlib.sha256(np.asarray(parent_rows,dtype='<i8').tobytes()).hexdigest()[:12]
        target=Path(output)/'remainder_review'/(f'{parent_key}_{fid}_'+'_'.join(str(int(q[1]['amg_index'])) for q in selected)+'.png');target.parent.mkdir(parents=True,exist_ok=True);image.save(target)
        return {'frame_id':fid,'image':asset(target),'mask_map':mask_map,
                'audit':{**audit,'eligible_remainder_candidates':len(scored),
                         'previously_shown':len(scored)-len(unseen),
                         'reviewed_candidates':len(selected),
                         'shown_amg_indices':[int(q[1]['amg_index']) for q in selected],
                         'review_truncated':max(0,len(unseen)-len(selected))}}

def review_remainder(parent_rows,remainder_rows,tracks,support,frames,amg,settings,output,
                     *, max_requests=None):
    """Review up to two non-overlapping candidate pages for one parent."""
    remainder_rows=np.unique(np.asarray(remainder_rows,dtype=np.int64))
    if len(remainder_rows)<16 or not tracks:return [],{'status':'not_reviewed','reason':'too_few_rows_or_no_seeded_identity','calls_used':0}
    entries={str(x['frame_id']):x for x in amg['frames']};groups=support.get('view_groups',{}).get('frame_to_group',{});ranked=[]
    for fid,fs in support['frames'].items():
        visible=np.unique(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0]);count=np.intersect1d(visible,remainder_rows).size
        if count>=16 and fid in entries:ranked.append((int(count),fid))
    ranked.sort(key=lambda q:(-q[0],q[1]))
    objects=[{'object_id':f'o{i:02d}','name':t['entities'][0]['object']['name'],'description':t['entities'][0]['object']['description']} for i,t in enumerate(tracks,1)]
    from .stages.target_recognition import call,extract
    by_id={f'o{i:02d}':i-1 for i in range(1,len(tracks)+1)}
    accepted=[];decisions=[];round_records=[];seen_by_frame={};used_masks=set()
    request_limit=min(POLICY_REMAINDER['maximum_rounds_per_region'],
                      POLICY_REMAINDER['maximum_requests'] if max_requests is None else max(0,int(max_requests)))
    for round_index in range(request_limit):
        chosen=[];used_groups=set()
        # First round picks the most informative views. Second round prioritizes frames
        # whose first page was truncated, then other frames with unseen candidates.
        candidates=ranked if round_index==0 else sorted(ranked,key=lambda q:(0 if q[1] in seen_by_frame else 1,-q[0],q[1]))
        for _,fid in candidates:
            group=str(groups.get(fid,fid))
            if group in used_groups:continue
            chosen.append(fid);used_groups.add(group)
            if len(chosen)>=POLICY_REMAINDER['maximum_views_per_request']:break
        rendered=[]
        for fid in chosen:
            v=_view_candidates(fid,parent_rows,remainder_rows,support,frames[fid],entries[fid],output,
                               excluded_indices=seen_by_frame.get(fid,()))
            if v:
                rendered.append(v)
                seen_by_frame.setdefault(fid,set()).update(v['audit']['shown_amg_indices'])
        if not rendered:break
        images=[v['image'] for v in rendered]
        view_desc=[{'frame_id':v['frame_id'],'mask_ids':list(v['mask_map'])} for v in rendered]
        prompt=_prompt(objects,view_desc);raw=call(settings,images,prompt)
        payload=json.loads(extract(raw,settings.protocol))
        if not isinstance(payload,dict) or set(payload)!={'assignments','unresolved_mask_ids'} or not isinstance(payload['assignments'],list) or not isinstance(payload['unresolved_mask_ids'],list):
            raise ValueError('Invalid bounded remainder-review response')
        frame_map={v['frame_id']:v for v in rendered}
        valid_masks={f"{fid}:{mid}" for fid,row in frame_map.items() for mid in row['mask_map']}
        if (any(not isinstance(value,str) or value not in valid_masks for value in payload['unresolved_mask_ids'])
                or len(payload['unresolved_mask_ids'])!=len(set(payload['unresolved_mask_ids']))):
            raise ValueError('GPT referenced an unseen or duplicate unresolved mask')
        round_decisions=[];classified=set(payload['unresolved_mask_ids'])
        for d in payload['assignments']:
            if not isinstance(d,dict) or set(d)!={'frame_id','mask_id','object_id','extent','reason'}:
                raise ValueError('Invalid remainder mask assignment')
            fid,mid,oid=d['frame_id'],d['mask_id'],d['object_id'];key=f"{fid}:{mid}"
            if fid not in frame_map or mid not in frame_map[fid]['mask_map'] or oid not in by_id:
                raise ValueError('GPT referenced unseen mask or identity')
            if d['extent'] not in {'whole','fragment','mixed','uncertain'} or not isinstance(d['reason'],str) or not d['reason'].strip():
                raise ValueError('Invalid remainder extent/reason')
            if key in classified or (fid,mid) in used_masks:raise ValueError('Duplicate remainder mask classification')
            classified.add(key);used_masks.add((fid,mid));decisions.append(d);round_decisions.append(d)
            mask=frame_map[fid]['mask_map'][mid]
            if d['extent'] in {'whole','fragment'}:
                track=tracks[by_id[oid]];track['claim']=np.union1d(track['claim'],mask['rows'])
                prior=track['accepted'].get(fid);rows=np.union1d(prior['rows'],mask['rows']) if prior else mask['rows']
                track['accepted'][fid]={'rows':rows,'mask_index':mask['amg_index'],
                    'group':str(groups.get(fid,fid)),'kind':'gpt_remainder_review'}
                accepted.append(mask['rows'])
        if classified!=valid_masks:
            raise ValueError('GPT must classify every displayed mask exactly once')
        response_sha=json_sha(raw);call_path=Path(output)/'remainder_review'/'calls'/(response_sha+'.json')
        atomic_json(call_path,{'request':{'prompt':prompt,'images':images},'response':raw,
                               'response_sha256':response_sha,'model':settings.public()})
        round_records.append({'round':round_index+1,
            'views':[{'frame_id':v['frame_id'],'image':v['image'],'candidate_audit':v['audit']} for v in rendered],
            'decisions':round_decisions,'unresolved_mask_ids':payload['unresolved_mask_ids'],
            'response_sha256':response_sha,'call':asset(call_path)})
        if not any(v['audit']['review_truncated'] for v in rendered):break
    if not round_records:return [],{'status':'not_reviewed','reason':'no_remainder_covering_unseen_amg_masks',
                                    'policy':POLICY_REMAINDER,'calls_used':0}
    return accepted,{'status':'reviewed','policy':POLICY_REMAINDER,'calls_used':len(round_records),
        'rounds':round_records,'views':[v for r in round_records for v in r['views']],
        'decisions':decisions,'accepted_masks':len(accepted),
        'unresolved_mask_ids':[x for r in round_records for x in r['unresolved_mask_ids']]}
