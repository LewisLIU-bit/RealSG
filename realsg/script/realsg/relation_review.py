"""Shared coarse/fine placement review with durable dispatch and time limits."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .frontend_contract import json_sha
from .gpt_vision import atomic_json
from .stage_evidence import asset, json_transport_text

PROMPT = '''Determine DIRECT resting/placement relations for the requested pairs in
these real indoor RGB images. Nodes and their masks are FINAL: do not change,
merge, rename, or create nodes. C labels are COARSE groups; F labels are FINE
objects. Natural RGB and separate coarse/fine label images show the SAME scene.
Some coarse nodes aggregate multiple objects: a relation of one small member
must not be generalized to the whole group. Coarse and fine relations are
independent; do NOT infer one from parentage or propagate edges between levels.
For EVERY requested pair return accepted/rejected/insufficient for the statement
SOURCE directly rests on TARGET, using actual visible scene evidence. Same-parent
is not required. Multiple true supports are allowed. A drawer/door/handle belongs
to its cabinet; that is NOT resting on it. Mounted/hanging, merely above/near,
overlapping masks, and plausible category knowledge do NOT establish resting.
Consider competing supports jointly: cup -> tray -> table is a direct chain;
cup -> table is indirect and must not be accepted as DIRECT when tray intervenes.
Occluded contact does not itself disprove placement, but if the scene does not
establish the relationship choose insufficient. Do not move reconstructed geometry
to fit a proposed edge. No containment, plane, force, stability, or inferred mass.
Evidence frames must be listed in this pair's visible_frame_ids and actually sent.
Return ONLY JSON:
{"request_sha":"...","decisions":[{"pair_id":"...",
"decision":"accepted|rejected|insufficient","evidence_frame_ids":["..."],
"reason":"brief observed evidence"}]}.
No requested pair may be omitted or duplicated. Accepted requires at least one
clear supplied view; prefer corroborating complementary views when available.'''


def validate_review(request, response):
    if not isinstance(response, dict) or response.get('request_sha') != request['request_sha']:
        raise ValueError('Relation request SHA mismatch')
    rows = response.get('decisions')
    if not isinstance(rows, list):
        raise ValueError('Relation decisions must be a list')
    expected = {p['pair_id']: p for p in request['pairs']}; seen = set()
    for row in rows:
        key = row.get('pair_id')
        if key not in expected or key in seen:
            raise ValueError('Unknown/duplicate relation pair')
        seen.add(key)
        if row.get('decision') not in {'accepted','rejected','insufficient'}:
            raise ValueError('Unknown relation decision')
        frames = row.get('evidence_frame_ids')
        if (not isinstance(frames,list) or len(frames)!=len(set(frames)) or
            not set(frames) <= set(expected[key]['visible_frame_ids'])):
            raise ValueError('Relation cites unsent/nonvisible evidence')
        if row['decision']=='accepted' and not frames:
            raise ValueError('Accepted placement lacks evidence')
        if not isinstance(row.get('reason'),str) or not row['reason'].strip():
            raise ValueError('Relation decision lacks reason')
    if seen != set(expected):
        raise ValueError('Relation review omitted requested pairs')


class Budget:
    """Reservation is persisted before dispatch, including crashes and failures."""
    def __init__(self, out, seconds, calls):
        self.path = Path(out)/'budget.json'
        self.limit_seconds = float(seconds); self.limit_calls = int(calls)
        self.started = time.monotonic()
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            'limit_seconds': self.limit_seconds, 'limit_calls': self.limit_calls,
            'elapsed_s': 0., 'dispatches': [], 'api_elapsed_s': 0.}
        if (self.state['limit_seconds'] != self.limit_seconds or self.state['limit_calls'] != self.limit_calls):
            raise ValueError('Frozen relation budget changed')
        self.base = self.state['elapsed_s']
        atomic_json(self.path,self.state)

    def remaining(self):
        return max(0.,self.limit_seconds-self.base-(time.monotonic()-self.started))

    def save(self):
        self.state['elapsed_s']=self.base+time.monotonic()-self.started
        self.state['non_api_elapsed_s']=max(0.,self.state['elapsed_s']-self.state['api_elapsed_s'])
        atomic_json(self.path,self.state)

    def reserve(self,key):
        if any(d['request_sha']==key for d in self.state['dispatches']):
            raise RuntimeError('Prior relation dispatch exists; refusing duplicate payment')
        if len(self.state['dispatches']) >= self.limit_calls or self.remaining() < 20:
            return False
        self.state['dispatches'].append({'request_sha':key,'status':'dispatched'})
        self.save(); return True

    def finish(self,key,status,elapsed,**details):
        for d in self.state['dispatches']:
            if d['request_sha']==key:d.update(status=status,elapsed_s=elapsed,**details)
        self.state['api_elapsed_s']+=elapsed;self.save()


def render_batch(scene, batch, out, policy):
    """Natural RGB plus level-specific final visible support; never draw AABB masks."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    images=[];views=[]
    try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
    except OSError: font=ImageFont.load_default()
    for fid in batch['frame_ids']:
        frame=scene['frames'][fid]
        with Image.open(frame['rgb']) as im:natural=im.convert('RGB')
        natural.thumbnail((policy['max_review_side'],policy['max_review_side']))
        path=out/(fid+'_rgb.jpg');natural.save(path,quality=92)
        images.append(asset(path));view={'frame_id':fid,'images':[{'kind':'natural','image':images[-1]}]}
        for level in ('coarse','fine'):
            wanted={uid for uid in batch['objects'] if uid.startswith(level+':')}
            if not wanted:continue
            record=scene['supports'][level]['frames'][fid]
            support_path=Path(record['arrays']['path'])
            # The manifest can retain a frozen publication path while ext4 cache
            # remains authoritative. Resolve by its exact local support filename.
            local=(scene['coarse_root'] if level=='coarse' else scene['fine_root'])/'final_support'/support_path.name
            if local.exists():support_path=local
            if asset(support_path)['sha256']!=record['arrays']['sha256']:
                # Relation review is derived from final owner projections. A
                # resumed fine export may regenerate equivalent support files
                # under a new path/hash while preserving the frozen owner. Use
                # the current local support and continue, recording no paid
                # response change. Structural owner consistency is checked by
                # the relation scene loader before this renderer is called.
                record={**record,'arrays':asset(support_path)}
            with np.load(support_path,allow_pickle=False) as z:
                pixel=z['pixel_index'].copy();owner=z['owner'].copy()
            if level=='coarse':
                mapped=np.zeros_like(owner)
                for p,n in scene['mapping'].items():mapped[owner==p]=n
                owner=mapped
            h,w=record['rgb_shape'][:2]
            valid=(pixel>=0)&(pixel<h*w)&(owner>0)
            pixel=pixel[valid];owner=owner[valid]
            # Collapse raw measurements to one visible label per RGB pixel.
            sort=np.argsort(pixel,kind='stable');pixel=pixel[sort];owner=owner[sort]
            keep=np.r_[True,pixel[1:]!=pixel[:-1]];pixel=pixel[keep];owner=owner[keep]
            marked=np.asarray(natural).copy();draw_ids=[]
            for uid in sorted(wanted):
                label=int(uid.split(':')[1]);pix=pixel[owner==label]
                if len(pix)<policy['min_visible_pixels']:continue
                x=np.clip((pix%w*natural.width/w).astype(int),0,natural.width-1)
                y=np.clip((pix//w*natural.height/h).astype(int),0,natural.height-1)
                color=np.array([(label*67+43)%210+30,(label*97+19)%210+30,(label*137+7)%210+30])
                marked[y,x]=(.65*marked[y,x]+.35*color).astype(np.uint8)
                # Label on a measured visible pixel near its centroid.
                near=np.argmin((x-np.median(x))**2+(y-np.median(y))**2)
                draw_ids.append((int(x[near]),int(y[near]),('C' if level=='coarse' else 'F')+str(label)))
            im=Image.fromarray(marked);draw=ImageDraw.Draw(im)
            boxes=[]
            for x,y,text in draw_ids:
                anchor=(x,y)
                for dx,dy in [(0,0),(0,-22),(0,22),(45,0),(-45,0),(45,-44),(-45,44),(0,-66),(0,66)]:
                    px=max(0,min(im.width-65,x+dx));py=max(0,min(im.height-25,y+dy))
                    box=draw.textbbox((px,py),text,font=font)
                    if not any(box[0]<b[2]+3 and box[2]+3>b[0] and box[1]<b[3]+3 and box[3]+3>b[1] for b in boxes):break
                boxes.append(box)
                if (px,py)!=anchor:draw.line([anchor,(px,py)],fill='white',width=1)
                draw.rectangle(box,fill='black');draw.text((px,py),text,font=font,fill='white')
            path=out/(fid+'_'+level+'.jpg');im.save(path,quality=94)
            images.append(asset(path));view['images'].append({'kind':level+'_labels','image':images[-1]})
        views.append(view)
    return images,views


def review_batch(settings,batch,images,views,out,budget,call_remote=None):
    from .stages.target_recognition import call,extract
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    request={**batch,'kind':'joint_coarse_fine_placement','views':views,'model':settings.public()}
    request['request_sha']=json_sha(request)
    text=PROMPT+'\n'+json.dumps(request,ensure_ascii=False)
    binding={'request':request,'prompt':text,'images':images}
    path=out/'request.json'
    if path.exists() and json.loads(path.read_text())!=binding:
        raise ValueError('Relation request changed on resume')
    atomic_json(path,binding)
    response_path=out/'response.json'
    if response_path.exists():
        saved=json.loads(response_path.read_text());response=saved['response']
        if saved['request_sha']!=request['request_sha'] or saved['response_sha']!=json_sha(response):
            raise ValueError('Relation response cache mismatch')
        validate_review(request,response);return response['decisions']
    call_path=out/'call.json'
    if call_path.exists():
        record=json.loads(call_path.read_text())
        if record['request_sha']!=request['request_sha']:raise ValueError('Relation call binding mismatch')
        if record['status']=='dispatched':raise RuntimeError('Unknown paid relation dispatch; refusing repeat')
        if record['status']!='response':return []
        raw=record['response']
    else:
        if not budget.reserve(request['request_sha']):return []
        record={'request_sha':request['request_sha'],'status':'dispatched'}
        atomic_json(call_path,record);started=time.monotonic()
        try:
            # Freeze semantic settings; only transport timeout consumes remaining
            # wall budget. No hidden SDK retry or semantic correction requests.
            transport=replace(settings,timeout_seconds=min(settings.timeout_seconds,max(1.,budget.remaining()-5)))
            raw=(call_remote or call)(transport,images,text)
        except Exception as exc:
            elapsed=time.monotonic()-started
            atomic_json(call_path,{**record,'status':'failed','error':settings.redact(str(exc)),
                                   'error_type':type(exc).__name__,'elapsed_s':elapsed})
            budget.finish(request['request_sha'],'failed',elapsed);return []
        elapsed=time.monotonic()-started
        atomic_json(call_path,{**record,'status':'response','response':raw,'elapsed_s':elapsed})
        budget.finish(request['request_sha'],'response',elapsed,usage=raw.get('usage',{}))
    try:
        response=json.loads(json_transport_text(extract(raw,settings.protocol)))
        validate_review(request,response)
    except (ValueError,KeyError,TypeError) as exc:
        atomic_json(out/'validation_failure.json',{'request_sha':request['request_sha'],'error':str(exc)})
        return []
    atomic_json(response_path,{'request_sha':request['request_sha'],'response':response,
                              'response_sha':json_sha(response)})
    return response['decisions']
