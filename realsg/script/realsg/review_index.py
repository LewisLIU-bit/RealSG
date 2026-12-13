"""Exact reusable component geometry and lazy visible-owner views."""
from __future__ import annotations
from collections import OrderedDict
from collections.abc import Mapping
import numpy as np
from scipy.spatial import cKDTree
from .runtime_profile import PROFILE

class GeometryIndex:
    def __init__(self,points,owner,tree_limit=4):
        self.points=points;self.rows={};self.distances={};self.trees=OrderedDict();self.tree_limit=tree_limit
        order=np.argsort(owner,kind='stable');ids,starts,n=np.unique(owner[order],return_index=True,return_counts=True)
        self.rows={int(i):order[s:s+k] for i,s,k in zip(ids,starts,n) if i>0}
    def _tree(self,i):
        if i in self.trees:self.trees.move_to_end(i);return self.trees[i]
        tree=cKDTree(self.points[self.rows[i]]);self.trees[i]=tree
        while len(self.trees)>self.tree_limit:self.trees.popitem(last=False)
        return tree
    def _distance(self,a,b):
        key=tuple(sorted((a,b)))
        if key not in self.distances:
            with PROFILE.span('geometry.surface_distance'):
                if len(self.rows[a])>len(self.rows[b]):a,b=b,a
                tree=self._tree(b);best=float('inf')
                for start in range(0,len(self.rows[a]),65536):
                    best=min(best,float(tree.query(self.points[self.rows[a][start:start+65536]],k=1,workers=4)[0].min()))
                self.distances[key]=best
        return self.distances[key]
    def distance(self,a,b):
        return min(self._distance(i,j) for i in a for j in b)

class RemappedFrames(Mapping):
    def __init__(self,frames,remap,limit=6):self.frames=frames;self.remap=remap;self.cache=OrderedDict();self.limit=limit
    def __len__(self):return len(self.frames)
    def __iter__(self):return iter(self.frames)
    def __getitem__(self,fid):
        if fid not in self.cache:
            fs=self.frames[fid];old=np.asarray(fs['owner']);valid=old>=0;owner=old.copy();owner[valid]=self.remap[old[valid]]
            self.cache[fid]={**fs,'owner':owner}
            while len(self.cache)>self.limit:self.cache.popitem(last=False)
        self.cache.move_to_end(fid);return self.cache[fid]

class VisibilityIndex:
    def __init__(self,support):
        with PROFILE.span('review.visibility_index'):
            self.counts={}
            for fid,fs in support['frames'].items():
                ids,n=np.unique(fs['owner'],return_counts=True);self.counts[fid]=dict(zip(map(int,ids),map(int,n)))
    def remapped(self,components):
        return {fid:{i:sum(counts.get(m,0) for m in members) for i,members in components.items()}
                for fid,counts in self.counts.items()}

class FrameSupportCache(Mapping):
    """Bound frame arrays rather than keeping every view's six large arrays resident."""
    def __init__(self,frames,limit=4):self.frames=frames;self.cache=OrderedDict();self.limit=limit
    def __iter__(self):return iter(self.frames)
    def __len__(self):return len(self.frames)
    def __getitem__(self,fid):
        if fid not in self.cache:
            f=self.frames[fid]
            if 'arrays' not in f:return f
            rec=f['arrays']
            with np.load(rec['path'],allow_pickle=False) as z:
                self.cache[fid]={**{k:v for k,v in f.items() if k!='arrays'},**{k:z[k] for k in z.files}}
            while len(self.cache)>self.limit:self.cache.popitem(last=False)
        self.cache.move_to_end(fid);return self.cache[fid]
