"""Shared AMG candidate retrieval and first-round identity binding; no new model."""
from __future__ import annotations
import json,zipfile,tempfile,contextlib,copy
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
from .stage_evidence import asset
from .frontend_contract import json_sha
from .mask_entities import PACKED_MASKS, mask_stream, read_mask_block

POLICY={'schema':'amg_identity_backtracking_v2','maximum_candidates':24,'page_size':6,
        'minimum_support':16,'duplicate_overlap':.97,'track_overlap':.60,'maximum_joint_views':3}

@contextlib.contextmanager
def mapped_masks(path):
    # Read one frame to disk rather than materializing its full K*H*W masks in RAM.
    with tempfile.TemporaryDirectory(prefix='amg-read-') as td:
        with zipfile.ZipFile(path) as z:
            if PACKED_MASKS + '.npy' not in z.namelist():
                z.extract('masks.npy',td)
            else:
                with mask_stream(z) as (stream, shape, _, dtype, packed):
                    n, h, w = shape
                    dst = np.lib.format.open_memmap(Path(td)/'masks.npy', mode='w+', dtype=dtype, shape=shape)
                    for i in range(n):
                        dst[i] = read_mask_block(stream, 1, h, w, dtype, packed)[0]
                    del dst
        masks=np.load(Path(td)/'masks.npy',mmap_mode='r',allow_pickle=False)
        yield masks
        del masks

def candidate_rows(masks,pixels,source_rows,width,maximum=24):
    y,x=np.divmod(pixels,width);result=[]
    for i,mask in enumerate(masks):
        hit=np.asarray(mask)[y,x].astype(bool);rows=np.unique(source_rows[hit])
        if len(rows)<POLICY['minimum_support']:continue
        yy,xx=np.nonzero(mask)
        result.append({'amg_index':i,'rows':rows,'pixels':pixels[hit],
            'bbox_frame':[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1]})
    # Prefer diverse sizes, not only large covering masks; retain nested masks.
    result.sort(key=lambda c:(len(c['rows']),c['amg_index']))
    unique=[]
    for c in result:
        duplicate=False
        for old in unique:
            if min(len(c['rows']),len(old['rows']))/max(len(c['rows']),len(old['rows']))<POLICY['duplicate_overlap']:continue
            n=len(np.intersect1d(c['rows'],old['rows'],assume_unique=True))
            if n/max(len(c['rows']),len(old['rows']))>=POLICY['duplicate_overlap']:duplicate=True;break
        if not duplicate:unique.append(c)
    if maximum is not None and len(unique)>maximum:
        choose=np.unique(np.rint(np.linspace(0,len(unique)-1,maximum)).astype(int))
        selected=[unique[i] for i in choose]
    else:selected=unique
    return selected,{'eligible':len(result),'distinct':len(unique),'displayed':len(selected),'truncated':len(unique)-len(selected)}

def attach_candidates(requests,support,amg_manifest,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    byframe={}
    for req in requests:byframe.setdefault(req['frame_id'],[]).append(req)
    entries={str(f['frame_id']):f for f in amg_manifest['frames']}
    from .progress import report
    for frame_index,(fid,reqs) in enumerate(byframe.items()):
        report(frame_index,len(byframe),'frames','AMG_candidate_pages')
        fs=support['frames'][fid];path=entries[fid]['mask_path']
        with mapped_masks(path) as masks:
            width=int(masks.shape[-1])
            for req in reqs:
                hit=np.asarray(fs['owner'])==int(req['region_id']);pixels=np.asarray(fs['pixel_index'])[hit];rows=np.asarray(fs['source_index'])[hit]
                choices,audit=candidate_rows(masks,pixels,rows,width)
                req['internal_candidates']=[];req['internal_candidate_audit']=audit
                stem=req['target_uid'];store={};x,y,X,Y=req['bbox_xyxy']
                natural=np.asarray(Image.open(req['images'][0]['path']).convert('RGB'))
                for rank,c in enumerate(choices):
                    cid=f'm{rank+1:03d}';store[cid]=c['rows']
                    req['internal_candidates'].append({'candidate_id':cid,'amg_index':c['amg_index'],
                        'source_count':len(c['rows']),'bbox_frame':c['bbox_frame']})
                target=out/(stem+'.npz');np.savez_compressed(target,**store)
                req['internal_candidate_rows']=asset(target);req['amg_source']=asset(path)
                for offset in range(0,len(choices),POLICY['page_size']):
                    marked=natural.copy();labels=[]
                    for j,c in enumerate(choices[offset:offset+POLICY['page_size']]):
                        mask=np.asarray(masks[c['amg_index']],bool)[y:Y,x:X];edge=mask&~binary_erosion(mask)
                        color=[(255,30,30),(0,200,30),(40,90,255),(255,150,0),(200,30,255),(0,180,180)][j]
                        marked[edge]=color;py,px=np.divmod(c['pixels'],width)
                        labels.append((int(np.median(px))-x,int(np.median(py))-y,f'm{offset+j+1:03d}',color))
                    image=Image.fromarray(marked);draw=ImageDraw.Draw(image)
                    for xx,yy,label,color in labels:
                        draw.rectangle((xx,yy,xx+40,yy+15),fill=(0,0,0));draw.text((xx,yy),label,fill=color)
                    target=out/(stem+f'_page{offset//6}.png');image.save(target);req['images'].append(asset(target))
    return requests

def validate_internal(objects,candidates):
    if not isinstance(objects,list) or len(objects)>32:raise ValueError('Invalid internal objects')
    allowed={c['candidate_id'] for c in candidates};ids=[]
    required={'local_id','name','description','entity_role','possible_host_id','bbox_norm','interior_point_norm','mask_matches'}
    for o in objects:
        if not isinstance(o,dict) or set(o) not in (required,required|{'relation_to_region'}):raise ValueError('Invalid internal object fields')
        if 'relation_to_region' in o and o['relation_to_region'] not in {'main_body','independent','fixed_component','uncertain'}:raise ValueError('Invalid region relation')
        if any(not isinstance(o[k],str) or not o[k].strip() for k in ['local_id','name','description']):raise ValueError('Missing internal identity')
        ids.append(o['local_id'])
        if o['entity_role'] not in {'object','part','structure','collection','uncertain'}:raise ValueError('Invalid entity role')
        b=o['bbox_norm'];pt=o['interior_point_norm']
        for a,n in [(b,4),(pt,2)]:
            if not isinstance(a,list) or len(a)!=n or any(type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=1 for v in a):raise ValueError('Invalid location')
        if not(b[0]<b[2] and b[1]<b[3]):raise ValueError('Invalid box extent')
        if not isinstance(o['mask_matches'],list):raise ValueError('Invalid matches')
        seen=set()
        for m in o['mask_matches']:
            if set(m)!={'candidate_id','extent','reason'} or m['candidate_id'] not in allowed or m['candidate_id'] in seen:raise ValueError('Unseen or duplicate mask ID')
            seen.add(m['candidate_id'])
            if m['extent'] not in {'whole','fragment','mixed','uncertain'} or not isinstance(m['reason'],str) or not m['reason'].strip():raise ValueError('Invalid mask judgment')
    if sum(o.get('relation_to_region')=='main_body' for o in objects)>1:raise ValueError('Multiple main bodies')
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate local object')
    for o in objects:
        if o['possible_host_id'] is not None and (o['possible_host_id'] not in ids or o['possible_host_id']==o['local_id']):raise ValueError('Invalid host reference')
    hosts={o['local_id']:o['possible_host_id'] for o in objects}
    for key in hosts:
        seen=set();current=key
        while current is not None:
            if current in seen:raise ValueError('Cyclic host relation')
            seen.add(current);current=hosts[current]
    return objects
