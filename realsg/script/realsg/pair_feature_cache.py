"""Scene-wide, canonical pair-conditioned descriptors; identity-free cache boundary."""
from __future__ import annotations
import fcntl,json,os
from pathlib import Path
import numpy as np
from .frontend_contract import json_sha
from .stage_evidence import asset
from .gpt_vision import atomic_json
from .fine_mask_inventory import mask_key,write_npz

class PairFeatureCache:
    def __init__(self,root,inventory,backend):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.inventory=inventory;self.backend=backend;self.hits=0;self.computes=0
        self.byframe={f:sorted([m for m in inventory['masks'] if m['frame_id']==f],key=mask_key) for f in inventory['frames']}

    def get_or_compute(self,frame_a,frame_b):
        if frame_a==frame_b:raise ValueError('Seed-seed/self pair is unnecessary')
        a,b=sorted((str(frame_a),str(frame_b)));ma,mb=self.byframe[a],self.byframe[b]
        binding={'schema':'realsg_pair_features_v1','namespace':self.inventory['source']['sha256'],
                 'frames':[a,b],'rgb':[self.inventory['frames'][f]['rgb'] for f in (a,b)],
                 'model':self.backend.binding,'adapter':asset(__file__),
                 'masks':[[{'key':mask_key(m),'contour':m['mask_source'],'index':m['amg_index']} for m in ms] for ms in (ma,mb)]}
        key=json_sha(binding);path=self.root/(key+'.npz');receipt=self.root/(key+'.json')
        with (self.root/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if receipt.exists():
                saved=json.loads(receipt.read_text())
                if saved.get('binding')!=binding or saved.get('data')!=asset(path):raise ValueError('Pair cache integrity/binding mismatch')
                self.hits+=1
            else:
                # A crash may leave uncommitted data. It is never considered a cache hit.
                fa,fb=self.backend.infer_mask_features(self.inventory['frames'][a],self.inventory['frames'][b],ma,mb)
                self._validate(fa,ma);self._validate(fb,mb)
                write_npz(path,desc_a=fa,desc_b=fb)
                atomic_json(receipt,{'binding':binding,'data':asset(path),'keys_a':[mask_key(m) for m in ma],
                    'keys_b':[mask_key(m) for m in mb]});self.computes+=1
            with np.load(path,allow_pickle=False) as z:da,db=z['desc_a'].copy(),z['desc_b'].copy()
            self._validate(da,ma);self._validate(db,mb)
        pair={'pair_key':key,'frames':(a,b),'masks_a':ma,'masks_b':mb,'desc_a':da,'desc_b':db}
        if str(frame_a)!=a:
            pair.update(frames=(b,a),masks_a=mb,masks_b=ma,desc_a=db,desc_b=da)
        return pair

    @staticmethod
    def _validate(desc,masks):
        if desc.shape!=(len(masks),24) or desc.dtype!=np.float32 or np.any(np.isinf(desc)):
            raise ValueError('Invalid pair descriptors')
        # Entire NaN row means a mask vanished in the frozen nearest resampling.
        # It must enter review, never become a fabricated zero feature.
        partial=np.any(np.isnan(desc),axis=1)&~np.all(np.isnan(desc),axis=1)
        if np.any(partial):raise ValueError('Partial invalid descriptor')

    @staticmethod
    def score_parent(pair,parent_id):
        # Slice BEFORE dot product, normalization, max or any competition.
        ia=[i for i,m in enumerate(pair['masks_a']) if int(m['parent_id'])==int(parent_id)]
        ib=[i for i,m in enumerate(pair['masks_b']) if int(m['parent_id'])==int(parent_id)]
        return ([pair['masks_a'][i] for i in ia],[pair['masks_b'][i] for i in ib],
                pair['desc_a'][ia]@pair['desc_b'][ib].T/np.sqrt(24.))
