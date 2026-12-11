"""Sparse, measured source-row evidence shared by coverage and mask association."""
from collections import OrderedDict
from pathlib import Path
import numpy as np


def sorted_rows(rows):
    return np.unique(np.asarray(rows,dtype=np.int64))


def intersect(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if len(a)>len(b):a,b=b,a
    pos=np.searchsorted(b,a);ok=pos<len(b)
    ok[ok]=b[pos[ok]]==a[ok]
    return a[ok]


class ObservationIndex:
    """Disk-backed member-local row lists; never allocate points x frames."""
    def __init__(self,owner,support,out,cache_bytes=96*1024**2):
        self.owner=np.asarray(owner);self.frames=list(support['frames'])
        self.groups=support.get('view_groups',{}).get('frame_to_group',{})
        self.rows={int(i):np.flatnonzero(self.owner==i) for i in np.unique(self.owner) if i>0}
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.cache=OrderedDict();self.bytes=0;self.limit=cache_bytes;self.paths={m:{} for m in self.rows}
        for fid in self.frames:
            fs=support['frames'][fid]
            src=sorted_rows(np.asarray(fs['source_index'])[np.asarray(fs['owner'])>0])
            labels=self.owner[src];values={}
            for i in np.unique(labels):
                if i>0:
                    values[str(int(i))]=np.searchsorted(self.rows[int(i)],src[labels==i]).astype(np.uint32)
            # Per-member mmap leaves avoid decompressing hundreds of frame archives
            # for every proposed component. Bound total loaded arrays via the LRU.
            for member,positions in values.items():
                directory=self.out/member;directory.mkdir(exist_ok=True)
                path=directory/(str(fid)+'.npy');np.save(path,positions)
                self.paths[int(member)][fid]=path

    def member(self,member):
        member=int(member)
        if member in self.cache:
            self.cache.move_to_end(member);return self.cache[member]
        result={}
        for fid,path in self.paths[member].items():result[fid]=np.load(path,allow_pickle=False)
        size=sum(v.nbytes for v in result.values())
        while self.cache and self.bytes+size>self.limit:
            _,old=self.cache.popitem(last=False);self.bytes-=sum(v.nbytes for v in old.values())
        if size<=self.limit:self.cache[member]=result;self.bytes+=size
        return result

    def source_rows(self,members,fid):
        values=[self.rows[int(m)][self.member(m)[fid]] for m in members if fid in self.member(m)]
        return sorted_rows(np.concatenate(values)) if values else np.empty(0,np.int64)
