"""SegMASt3R dense head + original masked mean; fixed K decoding lives elsewhere."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
import numpy as np
from .stage_evidence import asset
from .frontend_contract import json_sha
from .deployment import installed_path, configuration

UPSTREAM_COMMIT='cd6583ec507ad6365a9e30bc94192e254d2d0002'
HF_REVISION='769237c4f6e8efc244c7a262db54828398e916da'
REPO=Path(__file__).resolve().parents[1]/'thirdparty/segmast3r'
CHECKPOINT=installed_path('segmast3r_checkpoint', '/home/lewisliu/models/segmast3r/segmast3r_spp.ckpt')

MODEL_PYTHON=installed_path('segmast3r_python', Path(__file__).resolve().parents[2]/'.runtime/segmast3r/bin/python')

def model_binding(pool_batch=16):
    if not MODEL_PYTHON.is_file():raise RuntimeError('SegMASt3R runtime missing: '+str(MODEL_PYTHON))
    lock_path=configuration('segmast3r_model')
    lock=json.loads(lock_path.read_text())
    if lock['upstream_commit']!=UPSTREAM_COMMIT:raise ValueError('Unexpected SegMASt3R source revision')
    for ref in lock['code_assets']:
        if asset(ref['path'])['sha256']!=ref['sha256']:raise ValueError('SegMASt3R source SHA changed: '+ref['path'])
    if asset(lock['checkpoint']['path'])['sha256']!=lock['checkpoint']['sha256']:raise ValueError('SegMASt3R checkpoint SHA changed')
    return {'lock':asset(lock_path),'adapter':asset(__file__),
            'checkpoint':lock['checkpoint'],'upstream_commit':UPSTREAM_COMMIT,
            'preprocess':{'id':'official_gradio_square512_rgb01_nearest_v1','resolution':512,'full_frame':True},
            'runtime':{'python':str(MODEL_PYTHON),'torch':'2.14.0+cu130','huggingface_hub':'0.25.2'},
            'precision':'float32_weights_bfloat16_encoder_autocast_heads_float32','pooling':f'original_masked_average_pooling_chunk{pool_batch}'}

class SegMASt3RAdapter:
    def __init__(self, pool_batch=16):
        self.pool_batch = pool_batch
        self.binding=model_binding(self.pool_batch);self.model=None;self.timings=[];self.load_seconds=0.

    def _load(self):
        if self.model is not None:return
        import torch,huggingface_hub
        if str(torch.__version__)!=self.binding['runtime']['torch'] or huggingface_hub.__version__!=self.binding['runtime']['huggingface_hub']:
            raise RuntimeError('Use the frozen SegMASt3R runtime: '+str(MODEL_PYTHON))
        start=time.perf_counter()
        if not torch.cuda.is_available():raise RuntimeError('SegMASt3R requires the admitted CUDA device')
        sys.path.insert(0,str(REPO))
        from configs.default import cfg
        from model_infer import MASt3RSegFeatInfer
        config=cfg.clone();config.merge_from_file(str(REPO/'configs/config_eval_spp_resz.yaml'))
        model=MASt3RSegFeatInfer(config)
        # Match official constructor/checkpoint exactly, including its published
        # dataset branch. No architecture "fix" without checkpoint validation.
        ckpt=torch.load(self.binding['checkpoint']['path'],map_location='cpu',weights_only=False,mmap=True)
        model.load_state_dict(ckpt['state_dict'],strict=True)
        model.prepare('cuda');self.model=model
        from src.models.mast3r_segfeat.diff_masked_pooling import masked_average_pooling
        self.pool=masked_average_pooling
        self.load_seconds=time.perf_counter()-start

    def mutual_score(self, pair, first, second):
        """Published Sinkhorn+dustbin reciprocal decision on cached descriptors.

        An original AMG region can occur in several parents. Compete once per
        original region, with the parent-local 3-D check done by the caller.
        """
        import torch
        self._load()
        def unique(side, record):
            indices = {}
            desc = pair['desc_'+side]
            for i, mask in enumerate(pair['masks_'+side]):
                if np.isfinite(desc[i]).all():
                    indices.setdefault(mask['amg_index'], i)
            if record['amg_index'] not in indices:
                return None, None
            x = torch.from_numpy(desc[list(indices.values())].T[None]).to(self.model.device)
            return x, list(indices).index(record['amg_index'])
        a, i = unique('a', first)
        b, j = unique('b', second)
        if i is None or j is None:
            return 0.
        with torch.inference_mode():
            prob = self.model.feature_matcher(a, b).exp()[0]
            if int(prob[i].argmax()) != j or int(prob[:, j].argmax()) != i:
                return 0.
            return float(prob[i, j])

    def infer_mask_features(self,frame_a,frame_b,masks_a,masks_b):
        self._load()
        import torch,cv2
        from PIL import Image
        size=self.binding['preprocess']['resolution']
        def view(frame):
            im=cv2.resize(np.asarray(Image.open(frame['rgb']['path']).convert('RGB')),(size,size),interpolation=cv2.INTER_LINEAR)
            return {'img':torch.from_numpy(im).permute(2,0,1).float().unsqueeze(0).cuda()/255.,
                    'true_shape':torch.tensor([[size,size]],device='cuda'),'instance':[frame['frame_id']]}
        torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            va,vb=view(frame_a),view(frame_b)
            encoder=self.model.encoder
            with torch.autocast('cuda',dtype=torch.bfloat16):
                (shape_a,shape_b),(feat_a,feat_b),(pos_a,pos_b)=encoder._encode_symmetrized(va,vb)
                dec_a,dec_b=encoder._decoder(feat_a,pos_a,feat_b,pos_b)
            with torch.autocast('cuda',enabled=False):
                ha=encoder._downstream_head(1,[x.float() for x in dec_a],shape_a)['desc']
                hb=encoder._downstream_head(2,[x.float() for x in dec_b],shape_b)['desc']
            da=self._pool_masks(ha.permute(0,3,1,2).float(),masks_a,size)
            db=self._pool_masks(hb.permute(0,3,1,2).float(),masks_b,size)
        torch.cuda.synchronize()
        self.timings.append({'seconds':time.perf_counter()-start,'peak_bytes':torch.cuda.max_memory_allocated()})
        return da,db

    def _pool_masks(self,features,records,size):
        import torch
        from .amg_backtracking import mapped_masks
        result=np.full((len(records),24),np.nan,np.float32)
        groups={}
        for i,m in enumerate(records):groups.setdefault(m['mask_source']['path'],[]).append((i,m['amg_index']))
        for path,items in groups.items():
            with mapped_masks(path) as masks:
                for start in range(0,len(items),self.pool_batch):
                    block=items[start:start+self.pool_batch]
                    values=np.stack([masks[j] for _,j in block]).astype(np.float32)
                    masks_gpu=torch.nn.functional.interpolate(torch.from_numpy(values).unsqueeze(1).cuda(),size=(size,size),mode='nearest').squeeze(1)
                    valid=masks_gpu.flatten(1).sum(1)>0
                    pooled=self.pool(features,masks_gpu.unsqueeze(0)).squeeze(0).T.cpu().numpy().astype(np.float32)
                    valid_cpu = valid.cpu().numpy()
                    for n, (i, _) in enumerate(block):
                        if valid_cpu[n]:result[i]=pooled[n]
        return result
