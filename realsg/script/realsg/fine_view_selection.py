"""Deterministic, parent-local coverage and complementary-view selection."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from .runtime_profile import timed

POLICY = {'maximum_views': 6, 'local_bins_per_axis': 4,
          'minimum_new_fraction': .015, 'minimum_view_change': .08,
          'swap_improvement': .002, 'swap_passes': 2}

@lru_cache(maxsize=4096)
def image_sharpness(path):
    with Image.open(path) as image:
        gray=image.convert('L');gray.thumbnail((256,256))
        a=np.asarray(gray,float)/255.
    if min(a.shape)<3:return 0.
    lap=4*a[1:-1,1:-1]-a[:-2,1:-1]-a[2:,1:-1]-a[1:-1,:-2]-a[1:-1,2:]
    return float(np.mean(lap*lap))

@lru_cache(maxsize=1)
def _geometry(path):
    with np.load(path,allow_pickle=False) as data:return data['points'].copy()


@timed("local.fine_view_selection")
def select_views(inventory,parent_id,maximum=6):
    from .fine_mask_inventory import rows_of
    records=[m for m in inventory['masks'] if int(m['parent_id'])==int(parent_id)]
    byframe={};pixels={}
    for m in records:
        fid=m['frame_id'];byframe.setdefault(fid,[]).append(rows_of(m))
        with np.load(m['support']['path'],allow_pickle=False) as support:
            if 'pixel_index' in support.files:pixels.setdefault(fid,[]).append(support['pixel_index'].copy())
    if not byframe or maximum<=0:return [],{'frames':[],'reason':'no_candidate_views'}
    fids=sorted(byframe);supports=[np.unique(np.concatenate(byframe[f])) for f in fids]
    union=np.unique(np.concatenate(supports));local=[np.searchsorted(union,r) for r in supports]
    poses=[np.loadtxt(inventory['frames'][f]['pose']['path']) for f in fids]
    for pose in poses:
        if pose.shape!=(4,4) or not np.isfinite(pose).all():raise ValueError('Invalid seed camera pose')
    geom=inventory.get('source_geometry');xyz=_geometry(geom['path'])[union] if geom else None
    if xyz is not None:
        lo=np.min(xyz,axis=0);span=np.maximum(np.ptp(xyz,axis=0),1e-6)
        cell=np.minimum((POLICY['local_bins_per_axis']*(xyz-lo)/span).astype(int),POLICY['local_bins_per_axis']-1)
        _,bins=np.unique(cell,axis=0,return_inverse=True);center=np.median(xyz,axis=0)
        directions=np.array([p[:3,3]-center for p in poses])
    else:
        # In-memory fixtures without source geometry still get exact set cover.
        bins=np.zeros(len(union),int);directions=np.array([p[:3,2] for p in poses])
    norm=np.linalg.norm(directions,axis=1);directions/=np.maximum(norm[:,None],1e-9)
    angle=(1-np.clip(directions@directions.T,-1,1))/2
    size=np.array([len(r) for r in supports]);sharp=[];area=[]
    for f,r in zip(fids,supports):
        frame=inventory['frames'][f];sharp.append(image_sharpness(frame['rgb']['path']) if frame.get('rgb') else 1.)
        area.append(len(np.unique(np.concatenate(pixels[f]))) if f in pixels else len(r))
    sharp=np.asarray(sharp);area=np.asarray(area,float)
    # Soft weights retain unusual but informative views; no absolute blur cutoff.
    sharpq=np.clip(sharp/max(float(np.percentile(sharp,75)),1e-9),0,1) if sharp.max()>0 else np.ones(len(fids))
    areaq=np.sqrt(np.minimum(area/max(float(area.max()),1),1))
    quality=.5+.3*sharpq+.2*areaq
    mass=np.bincount(bins);binweight=np.sqrt(mass);binweight/=binweight.sum()
    incidence=csr_matrix((np.ones(sum(map(len,local)),np.int32),
        (np.repeat(np.arange(len(local)),list(map(len,local))),np.concatenate(local))),
        shape=(len(local),len(union)))
    common=(incidence@incidence.T).toarray()
    overlap=common/np.maximum(1,np.minimum(size[:,None],size[None,:]))
    novelty=1-common/np.maximum(1,size[:,None]+size[None,:]-common)
    pairchange=.65*angle+.35*novelty
    rowweight=.70/len(union)+.25*binweight[bins]/mass[bins]
    def coverage(indices):
        values=np.zeros(len(union))
        for i in indices:values[local[i]]=np.maximum(values[local[i]],quality[i])
        return values
    def diversity(indices):
        return .05*float(np.mean(np.max(pairchange[np.ix_(indices,indices)],axis=1))) if len(indices)>1 else 0.
    def objective(indices):
        return float(coverage(indices)@rowweight)+diversity(indices) if indices else 0.
    selected=[];trace=[];maximum=min(int(maximum),POLICY['maximum_views'],len(fids))
    while len(selected)<maximum:
        covered=coverage(selected);seen=covered>0;options=[]
        olddiv=diversity(selected)
        for i in range(len(fids)):
            if i in selected:continue
            new=int(np.count_nonzero(~seen[local[i]]))
            change=min((pairchange[i,j] for j in selected),default=1.)
            # A complementary tiny surface remains eligible; repeated images do not fill slots.
            if selected and new==0 and change<POLICY['minimum_view_change']:continue
            if selected and new/max(1,size[i])<POLICY['minimum_new_fraction'] and change<POLICY['minimum_view_change']:continue
            gain=float(np.maximum(quality[i]-covered[local[i]],0)@rowweight[local[i]])+diversity(selected+[i])-olddiv
            link=max((overlap[i,j] for j in selected),default=1.)
            score=gain*(.85+.15*link)
            if score>1e-9:options.append((score,int(size[i]),-i,i,new,change,link))
        if not options:break
        _,_,_,i,new,change,link=max(options);selected.append(i)
        trace.append({'frame_id':fids[i],'new_points':int(new),'view_change':float(change),'shared_surface_fraction':float(link)})
    for _ in range(POLICY['swap_passes']):
        before=objective(selected);best=None
        for slot in range(len(selected)):
            base=coverage(selected[:slot]+selected[slot+1:]);basevalue=float(base@rowweight)
            for i in range(len(fids)):
                if i in selected:continue
                trial=selected.copy();trial[slot]=i
                value=basevalue+float(np.maximum(quality[i]-base[local[i]],0)@rowweight[local[i]])+diversity(trial)
                # Do not replace a linking view by a disconnected view merely for a tiny gain.
                links=[max((overlap[a,b] for b in trial if b!=a),default=1.) for a in trial]
                oldlinks=[max((overlap[a,b] for b in selected if b!=a),default=1.) for a in selected]
                if sum(x==0 for x in links)>sum(x==0 for x in oldlinks):continue
                candidate=(value,-slot,-i,trial)
                if value>before+POLICY['swap_improvement'] and (best is None or candidate[:3]>best[:3]):best=candidate
        if best is None:break
        selected=best[3]
    frames=[fids[i] for i in selected];covered=np.unique(np.concatenate([supports[i] for i in selected])) if selected else []
    audit={'policy':POLICY,'frames':frames,'candidate_frames':len(fids),'covered_points':len(covered),
           'available_points':len(union),'objective':objective(selected),'greedy_trace':trace,
           'selected_quality':{fids[i]:float(quality[i]) for i in selected},'unused_slots':maximum-len(selected)}
    return frames,audit
