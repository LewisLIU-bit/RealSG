"""Shared keyframes for coarse category naming. No object discovery or mask matching."""
from collections import defaultdict
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image
from .frontend_contract import json_sha
from .object_domain import structure_parent
from .stage_evidence import asset, complete, save, json_transport_text

SCHEMA = 'coarse_names_v2'
PALETTE = [(0,220,235),(255,128,0),(225,60,210),(130,240,55),
           (255,230,50),(110,130,255),(250,65,80),(70,230,165)]


def select_batches(support, batch_size, view_cap):
    """Group on one shared keyframe; cover each member again from distinct camera groups."""
    if not 1 <= batch_size <= len(PALETTE) or not 1 <= view_cap <= 3:
        raise ValueError('Invalid target batch or view limit')
    groups = support['view_groups']['frame_to_group']
    remaining = {str(i) for i in support['regions'] if int(i)>0}
    counts = {}; peak = defaultdict(int)
    for fid, data in support['frames'].items():
        ids, sizes = np.unique(data['owner'], return_counts=True)
        counts[fid] = {str(i):int(n) for i,n in zip(ids,sizes) if i>0}
        for rid, n in counts[fid].items():
            peak[rid] = max(peak[rid],n)
    if not remaining or remaining - peak.keys():
        raise ValueError('No visible measurement for coarse regions: '+str(sorted(remaining-peak.keys())))
    # Reject tiny glimpses relative to that region's own best visible support.
    quality = {fid:{i:(n/peak[i])**.5 for i,n in values.items()
                    if n >= min(peak[i],max(12,.15*peak[i]))} for fid,values in counts.items()}
    available = defaultdict(set)
    for fid, values in quality.items():
        for rid in values: available[rid].add(groups[fid])
    while remaining:
        def anchor(fid):
            visible = quality[fid].keys() & remaining
            return sum(sorted((quality[fid][r] for r in visible),reverse=True)[:batch_size])
        first = max(sorted(quality),key=anchor)
        ids = sorted(quality[first].keys() & remaining,
                     key=lambda i:(len(available[i]),-quality[first][i],int(i)))[:batch_size]
        selected = {i:[first] for i in ids}
        used = {i:{groups[first]} for i in ids}
        keyframes = [first]
        while len(keyframes)<6:
            def gain(fid):
                return sum(quality[fid].get(i,0)*(2 if len(used[i])==1 else 1)
                           for i in ids if len(used[i])<view_cap and groups[fid] not in used[i])
            fid = max(sorted(quality),key=gain)
            if not gain(fid):break
            keyframes.append(fid)
            for i in ids:
                if i in quality[fid] and len(used[i])<view_cap and groups[fid] not in used[i]:
                    selected[i].append(fid);used[i].add(groups[fid])
        # Requeue members missing a possible second view. Always make progress,
        # even for a small or isolated object observed by a single camera group.
        ready = {i:fs for i,fs in selected.items() if len(fs)>=min(2,view_cap,len(available[i]))}
        if not ready:raise AssertionError('Keyframe cover stalled')
        remaining.difference_update(ready)
        yield ready, [f for f in keyframes if any(f in fs for fs in ready.values())]


def render(frame, data, labels, stem):
    rgb = np.asarray(Image.open(frame['rgb']).convert('RGB'))
    h,w = rgb.shape[:2]; marked = rgb.copy(); points = {}
    for rid, label in labels.items():
        pixels = data['pixel_index'][data['owner']==int(rid)]
        y,x = np.divmod(pixels,w)
        pos = np.argmin((x-np.median(x))**2+(y-np.median(y))**2)
        points[label] = (int(x[pos]),int(y[pos]))
        mask = np.zeros((h,w),np.uint8);mask[y,x]=1
        hit = cv2.dilate(mask,np.ones((5,5),np.uint8)).astype(bool)
        marked[hit] = .25*rgb[hit]+.75*np.array(PALETTE[label-1])
    # Move tags away from one another, preserving a leader to a measured pixel.
    radius=max(9,min(h,w)//55);placed=[]
    for label,(x,y) in points.items():
        color=PALETTE[label-1];center=(x,y)
        for dx,dy in [(0,0),(2,0),(-2,0),(0,2),(0,-2),(2,2),(-2,-2),(3,-2),(-3,2)]:
            center=(int(np.clip(x+dx*radius,radius,w-radius-1)),int(np.clip(y+dy*radius,radius,h-radius-1)))
            if all(np.hypot(center[0]-a,center[1]-b)>2*radius for a,b in placed):break
        placed.append(center);cv2.line(marked,(x,y),center,color,3)
        cv2.circle(marked,center,radius,(0,0,0),-1);cv2.circle(marked,center,radius-2,color,-1)
        cv2.putText(marked,str(label),(center[0]-radius//3,center[1]+radius//3),
                    cv2.FONT_HERSHEY_SIMPLEX,radius/32,(0,0,0),max(1,radius//10),cv2.LINE_AA)
    path=stem.with_suffix('.png');Image.fromarray(marked).save(path)
    return [asset(frame['rgb']),asset(path)], [0,0,w,h]


def build_plan(out, inputs, source, support, policy, small):
    frames={str(r['frame_id']):r for r in source['frames']}
    groups=support['view_groups']['frame_to_group'];requests=[];ledger={}
    folder=out/'targets';folder.mkdir()
    for batch,(selected,keyframes) in enumerate(select_batches(support,policy['target_batch_size'],policy['max_target_groups'])):
        labels={r:n for n,r in enumerate(selected,1)};views=[];images=[];pages=[]
        for j,fid in enumerate(keyframes):
            shown={i:n for i,n in labels.items() if fid in selected[i]}
            data=support['frames'][fid];refs,box=render(frames[fid],data,shown,folder/f'{batch}_{j}')
            pages.append({'frame_id':fid,'labels':list(shown.values())});images.extend(refs)
            for rid,label in shown.items():
                uid=support['regions'][rid]['region_uid'];key=json_sha([uid,fid])
                rows=np.unique(data['source_index'][data['owner']==int(rid)])
                views.append(dict(target_uid='target_'+key,view_id='view_'+key,region_uid=uid,
                    frame_id=fid,region_id=rid,group_id=str(groups[fid]),display_label=label,
                    source_rows=rows.tolist(),images=refs,rgb=refs[0],bbox_xyxy=box,
                    round=selected[rid].index(fid),name_eligible=True))
        uid='batch_'+json_sha([labels,pages,images]);requests.append(dict(target_uid=uid,region_id=uid,
            labels=labels,views=views,pages=pages,images=images))
        for rid,fids in selected.items():ledger[rid]={'frames':fids,'batch':uid,'planned_views':len(fids)}
    save(out/'selection_before_queries.json',{'regions':ledger,'filtered_ids':small})
    save(out/'query_plan.json',{'schema':SCHEMA,'source':inputs['source'],'partition':asset(out/'eligible_owner.npy'),
        'policy':inputs['policy'],'prompt':asset(policy['target_prompt']),'requests':requests,
        'all_region_ledger':ledger,'max_requests':len(requests),'GT_used':False,'holdout_opened':False})
    complete(out,inputs,regions=len(ledger),selected_regions=len(ledger),requests=len(requests),filtered=len(small))
    print(json.dumps({'regions':len(ledger),'batches':len(requests),'filtered':len(small),
        'single_view':sum(r['planned_views']==1 for r in ledger.values())}),flush=True)


def prompt(template,req):
    return template+'\nRequested numbers: '+json.dumps(list(req['labels'].values()))+'\nImage pairs in order: '+json.dumps(req['pages'])


def parse(raw,req):
    def unique(pairs):
        if len(dict(pairs))!=len(pairs):raise ValueError('Repeated target number')
        return dict(pairs)
    data=json.loads(json_transport_text(raw),object_pairs_hook=unique)
    if not isinstance(data,dict) or set(data)!={str(n) for n in req['labels'].values()}:
        raise ValueError('Return exactly the requested target numbers')
    names={}
    for rid,num in req['labels'].items():
        name=data[str(num)]
        if name is not None:
            if not isinstance(name,str) or not name.strip() or len(name)>96:raise ValueError('Expected a short name or null')
            name=' '.join(name.lower().split())
            if name in {'unknown','unresolved','thing','object','null','none'}:name=None
        names[rid]={'name':name,'scope':'surface' if structure_parent({'name': name}) else 'object' if name else 'uncertain',
                    'description':name or 'Unidentified region','reason':'Shared keyframe category' if name else 'Insufficient visual evidence'}
    return {'coarse':names},[]


def expand(req,value,ref,sha,attempts):
    result=[]
    for v in req['views']:
        c=value['coarse'][v['region_id']]
        result.append({**v,'query_state':'completed','request_sha':sha,'region_request_uid':req['target_uid'],
            'response':{'canonical_name':c['name'],'abstain':c['name'] is None,'reason':c['reason'],'description':c['description']},
            'raw_target_response':c,'coarse_semantic':c,'coarse_semantic_estimator':sha,
            'call':ref,'attempt_refs':attempts,'observation_id':'obs_'+json_sha([sha,v['view_id']])})
    return result
