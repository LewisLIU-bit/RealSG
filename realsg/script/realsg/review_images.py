"""Content-addressed review pixels, bounded RGB reuse and immutable preparation receipts."""
from __future__ import annotations
import hashlib,io,json,os
from collections import OrderedDict
from pathlib import Path
import numpy as np
from PIL import Image
from .frontend_contract import json_sha
from .stage_evidence import asset,nested_assets
from .runtime_profile import PROFILE

MEMBER_PALETTE=[[0,255,255],[255,0,255],[255,255,0],[0,128,255],[128,255,0],[255,128,0],
                [160,80,255],[255,100,160],[0,170,110],[140,100,30],[80,180,255],[180,180,180],
                [180,40,80],[100,160,30],[30,70,170],[150,90,20],[70,160,160],[170,100,170]]
PAIR_LAYOUT='natural_members_context_v1'
LEGACY_LAYOUT='natural_union_members_v1'
ENCODER={'format':'PNG','compress_level':1,'optimize':False,'version':1}


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');os.replace(temp,path)


class RGBPool:
    def __init__(self,maximum_bytes=96*1024*1024):
        self.maximum=maximum_bytes;self.bytes=0;self.cache=OrderedDict();self.assets={}
    def ref(self,path):
        path=Path(path);s=path.stat();key=(str(path.resolve()),s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if key not in self.assets:self.assets[key]=asset(path)
        return self.assets[key]
    def load(self,path):
        ref=self.ref(path);key=ref['sha256']
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        with Image.open(path) as im:rgb=np.asarray(im.convert('RGB')).copy()
        rgb.flags.writeable=False
        if rgb.nbytes<=self.maximum:
            while self.cache and self.bytes+rgb.nbytes>self.maximum:
                _,old=self.cache.popitem(last=False);self.bytes-=old.nbytes
            self.cache[key]=rgb;self.bytes+=rgb.nbytes
        return rgb


def png_asset(image,root):
    """Encode identical pixel arrays once, including identical full/request pictures."""
    image=image.convert('RGB');raw=image.tobytes()
    key=json_sha({'pixels':hashlib.sha256(raw).hexdigest(),'size':image.size,'encoder':ENCODER})
    path=Path(root)/'image_store'/(key+'.png');path.parent.mkdir(parents=True,exist_ok=True)
    receipt=path.with_suffix('.json')
    if receipt.exists():
        value=json.loads(receipt.read_text());nested_assets(value)
        if value['key']!=key:raise ValueError('Review pixel cache binding changed')
        return value['image']
    with PROFILE.span('review.png_encode',pixels=len(raw)):
        image.save(path,**{k:v for k,v in ENCODER.items() if k!='version'})
    ref=asset(path);atomic_json(receipt,{'key':key,'image':ref});return ref


def preparation_binding(proposal,chosen,source,support,frames,pool,prompt,settings,layout):
    projections={}
    for fid in chosen:
        fs=support['frames'][fid];digest=hashlib.sha256()
        for name in ('owner','pixel_index','source_index'):
            a=np.ascontiguousarray(fs[name]);digest.update(name.encode());digest.update(str(a.dtype).encode());digest.update(str(a.shape).encode());digest.update(a.tobytes())
        projections[fid]={'sha256':digest.hexdigest(),'rgb':pool.ref(frames[fid]['rgb']),
            'shape':frames[fid]['rgb_shape'],'group':support['view_groups']['frame_to_group'][fid]}
    return json_sha({'schema':'review_preparation_v1','proposal':proposal,'chosen':chosen,
        'owner':support['owner_partition_sha256'],'projections':projections,
        'prompt':prompt,'settings':settings.public(),'layout':layout,'encoder':ENCODER,
        'context_geometry':{k:source[k] for k in ('source_geometry','run_id','scan_id') if k in source}})


def prepare_images(proposal,chosen,source,support,frames,settings,out,key,prompt,layout,pool,crop,context_renderer):
    """Validate before heavy work; preserve exact paid legacy evidence without rerendering."""
    out=Path(out);path=out/'prepared_requests'/(key+'.json')
    binding=preparation_binding(proposal,chosen,source,support,frames,pool,prompt,settings,layout)
    if path.exists():
        rec=json.loads(path.read_text())
        if rec['binding']!=binding:raise ValueError('Review preparation inputs changed; use a fresh run')
        nested_assets({'images':rec['images'],'observations':rec['observations']})
        return rec['images'],rec['observations']
    images=[];observations=[];legacy=layout==LEGACY_LAYOUT and (out/('gpt_'+key+'.json')).exists()
    labels=('natural','marked','members_marked') if layout==LEGACY_LAYOUT else ('natural','members_marked')
    for fid in chosen:
        obs=crop(frames[fid],support['frames'][fid],proposal['members'],proposal.get('context_ids',[]),out,key,
            image_layout=layout,rgb_loader=pool.load,render=not legacy)
        refs=[];specs=[]
        for label in labels:
            if legacy:
                # A paid/failed old binding may only use the exact existing old files.
                full=asset(out/(key+'_'+fid+'_'+label+'_full.png'));transport=asset(out/(key+'_'+fid+'_'+label+'.png'))
                with Image.open(transport['path']) as im:size=list(im.size)
            else:
                original=Image.fromarray(obs[label]);full=png_asset(original,out)
                original.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                transport=full if original.size==(obs[label].shape[1],obs[label].shape[0]) else png_asset(original,out)
                size=list(original.size)
            images.append(transport);refs.append(full)
            specs.append({'sha256':transport['sha256'],'size':size,'source_image_sha256':full['sha256'],
                'resize':'PIL thumbnail LANCZOS, max side 1024','label':label})
        observations.append({'observation_id':'coarse_review_'+key+'_'+fid,'proposal_id':str(proposal['members'][0]),
            'frame_id':fid,'rgb':frames[fid]['rgb'],'rgb_sha256':pool.ref(frames[fid]['rgb'])['sha256'],
            'kind':'coarse_assembly_gpt','bbox_xyxy':obs['bbox_xyxy'],'images':refs,
            'source_rows':obs['source_rows'].tolist(),'context_colors':obs['context_colors'],
            'context_ids':proposal.get('context_ids',[]),'group_id':str(support['view_groups']['frame_to_group'][fid]),
            'request_image_specs':specs,'image_layout':layout})
    if support.get('coverage_geometry') is not None:
        if legacy:context=asset(out/(key+'_metric_context.png'))
        else:
            g=support['coverage_geometry'];context=context_renderer(g['points'],g['owner'],proposal,out,key)
        images.append(context)
        if observations:observations[0]['standalone_images']=[context]
    # Immutable manifest references every original and request picture, before any API attempt.
    atomic_json(path,{'binding':binding,'images':images,'observations':observations})
    return images,observations
