"""Lazy, local-only GroundingDINO/SAM2 rescue on GPT-located crops."""
from __future__ import annotations
import hashlib,sys,os
from pathlib import Path
import numpy as np
from PIL import Image
from .runtime_profile import PROFILE
ROOT=Path(__file__).resolve().parents[3]
class LocalMaskRescue:
    def __init__(self):self.detector=None;self.predictor=None;self.records=[]
    def _load(self):
        import torch
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
        sys.path.insert(0,str(ROOT/'realsg/script/thirdparty/Grounded-Segment-Anything/GroundingDINO'))
        sys.path.insert(0,str(ROOT/'realsg/script/thirdparty/sam2'))
        from groundingdino.util.inference import load_model
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        base=ROOT/'realsg/script/thirdparty/Grounded-Segment-Anything'
        self.detector=load_model(str(base/'GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py'),str(base/'groundingdino_swint_ogc.pth'),device='cuda')
        self.predictor=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(ROOT/'realsg/script/thirdparty/sam2/sam2.1_hiera_large.pt'),device='cuda'))
        for p in [base/'groundingdino_swint_ogc.pth',ROOT/'realsg/script/thirdparty/sam2/sam2.1_hiera_large.pt']:
            h=hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
            self.records.append({'model_file':str(p),'sha256':h.hexdigest()})
    def retrieve(self,req,obj,frame,fs,mask_pool):
        import torch
        from torchvision.ops import box_convert
        if obj['name'].strip().lower() in {'unknown','unresolved','object','objects'}:return None
        if self.detector is None:
            with PROFILE.span('fine.rescue_model_load'):self._load()
        from groundingdino.util.inference import predict
        import groundingdino.datasets.transforms as T
        x,y,X,Y=map(int,req['bbox_xyxy']);image=np.asarray(Image.open(frame['rgb']).convert('RGB'))
        b=obj['bbox_norm'];box=np.array([x+b[0]*(X-x),y+b[1]*(Y-y),x+b[2]*(X-x),y+b[3]*(Y-y)])
        pt=np.array([x+obj['interior_point_norm'][0]*(X-x),y+obj['interior_point_norm'][1]*(Y-y)])
        # A padded local crop prevents another same-category instance across the room being selected.
        pad=np.maximum((box[2:]-box[:2])*.5,24);lo=np.maximum(box[:2]-pad,0).astype(int);hi=np.minimum(box[2:]+pad,[image.shape[1],image.shape[0]]).astype(int)
        crop=image[lo[1]:hi[1],lo[0]:hi[0]]
        if min(crop.shape[:2])<8:return None
        transform=T.Compose([T.RandomResize([800],max_size=1333),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
        tensor,_=transform(Image.fromarray(crop),None)
        with PROFILE.span('fine.rescue_detection'),torch.inference_mode():
            boxes,scores,_=predict(self.detector,tensor,obj['name'],box_threshold=.25,text_threshold=.20,device='cuda')
        if not len(boxes):return None
        boxes=box_convert(boxes,'cxcywh','xyxy').cpu().numpy()*np.array([crop.shape[1],crop.shape[0]]*2)
        boxes+=np.tile(lo,2)
        eligible=[i for i,bb in enumerate(boxes) if np.all(pt>=bb[:2]-8) and np.all(pt<=bb[2:]+8)]
        if not eligible:return None
        # Distinct detections with comparable scores remain ambiguous.
        eligible.sort(key=lambda i:float(scores[i]),reverse=True)
        if len(eligible)>1 and float(scores[eligible[0]]-scores[eligible[1]])<.10:return None
        found=boxes[eligible[0]]
        options=[]
        for c in mask_pool:
            cb=np.asarray(c['bbox_frame']);area=max(1,np.prod(cb[2:]-cb[:2]));inter=np.maximum(np.minimum(cb[2:],found[2:])-np.maximum(cb[:2],found[:2]),0).prod()
            iou=inter/max(1,area+np.prod(found[2:]-found[:2])-inter)
            if iou>=.5:options.append((float(iou),c))
        if options:
            options.sort(key=lambda q:q[0],reverse=True)
            if len(options)==1 or options[0][0]-options[1][0]>=.1:return {**options[0][1],'rescue':'groundingdino_amg'}
        with PROFILE.span('fine.rescue_sam'),torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            self.predictor.set_image(crop)
            masks,quality,_=self.predictor.predict(point_coords=(pt-lo)[None],point_labels=np.array([1]),box=found-np.tile(lo,2),multimask_output=True)
        best=int(np.argmax(quality))
        if float(quality[best])<.8:return None
        pix=np.asarray(fs['pixel_index']);yy,xx=np.divmod(pix,image.shape[1]);inside=(xx>=lo[0])&(xx<hi[0])&(yy>=lo[1])&(yy<hi[1]);hit=np.zeros(len(pix),bool)
        hit[inside]=masks[best,yy[inside]-lo[1],xx[inside]-lo[0]]
        rows=np.unique(np.asarray(fs['source_index'])[hit])
        return {'rows':rows,'amg_index':-1,'bbox_frame':found.tolist(),'rescue':'groundingdino_sam2','quality':float(quality[best])}
    def close(self):
        self.detector=None;self.predictor=None
        import gc,torch
        gc.collect();torch.cuda.empty_cache()
