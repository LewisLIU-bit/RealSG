"""Deterministic, parent-local coverage and complementary-view selection."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from .runtime_profile import timed

POLICY = {'maximum_views': 12, 'coverage_views': 6, 'density_tie_fraction': .05,
          'min_region_points': 24, 'min_regions': 2,
          'max_extra_image_ratio': 1.0, 'local_bins_per_axis': 4,
          'cell_size_m': .05, 'coverage_target': .90, 'repeat_target': .50,
          'minimum_quality': .70, 'minimum_gain': .02, 'repeat_weight': .50,
          'near_view_min_new': .05,
          'duplicate_distance_m': .10, 'duplicate_direction_cos': .98}

# Keep the historical policy for legacy requests and the inventory contract.
ADAPTIVE_POLICY = {k:v for k,v in POLICY.items() if k not in
                   ('max_extra_image_ratio','minimum_gain','repeat_target','repeat_weight')}
ADAPTIVE_POLICY.update(adaptive=True, maximum_views=24, minimum_views=3,
                       coverage_target=.80, coverage_bands=[.50,.75,.80],
                       area_percentile=90, distance_percentile=25,
                       near_distance_ratio=1.5, max_distance_ratio=3.,
                       min_area_ratio=.10, context_limit=2, detail_cell_limit=64,
                       min_context_gain=.025, near_area_ratio=.50, context_area_ratio=.25,
                       context_distance_ratio=1.75, detail_gain=.75,
                       distance_soft_limit=1.25, edge_margin=.03)


def _eligible(covered, new, second, detailed):
    """Fractions of the parent's supported cells, after the initial three views."""
    low, medium, target = ADAPTIVE_POLICY['coverage_bands']
    if covered < low:
        return new >= .005
    if covered < medium:
        return new >= .03 or (detailed and (new >= .01 or second >= .08))
    return covered < target and (new >= .04 or (detailed and new >= .02))


@lru_cache(maxsize=4096)
def image_sharpness(path):
    with Image.open(path) as image:
        gray=image.convert('L');gray.thumbnail((256,256))
        a=np.asarray(gray,float)/255.
    if min(a.shape)<3:return 0.
    lap=4*a[1:-1,1:-1]-a[:-2,1:-1]-a[2:,1:-1]-a[1:-1,:-2]-a[1:-1,2:]
    return float(np.mean(lap*lap))

@lru_cache(maxsize=512)
def _target_edges(path):
    """Cache a small edge map, not a separate crop per parent."""
    with Image.open(path) as image:
        w, h = image.size
        gray = image.convert('L')
        gray.thumbnail((512, 512))
        a = np.asarray(gray, dtype=np.int16)
    edge = np.zeros_like(a, dtype=np.uint8)
    lap = 4*a[1:-1,1:-1]-a[:-2,1:-1]-a[2:,1:-1]-a[1:-1,:-2]-a[1:-1,2:]
    edge[1:-1,1:-1] = np.minimum(np.abs(lap), 255)
    return w, h, edge


def _target_sharpness(path, pixels):
    w, h, edges = _target_edges(path)
    y, x = np.divmod(pixels.astype(np.int64), w)
    values = edges[y*edges.shape[0]//h, x*edges.shape[1]//w]
    return float(np.mean(np.square(values.astype(float))))


def _detail_cells(byframe, fids, union, cell):
    """Only count small, supported masks once per cell, even with nested contours."""
    result = []
    for fid in fids:
        detail = set()
        for rows in byframe[fid]:
            if len(rows) < POLICY['min_region_points']:
                continue
            occupied = np.unique(cell[np.searchsorted(union, rows)])
            if len(occupied) <= ADAPTIVE_POLICY['detail_cell_limit']:
                detail.update(occupied.tolist())
        result.append(np.asarray(sorted(detail), dtype=np.intp))
    return result


def _read_geometry(path, include_colors):
    with np.load(path, allow_pickle=False) as data:
        points = data['points']
        colors = data['colors'] if include_colors and 'colors' in data.files else None
    points.setflags(write=False)
    if colors is not None:
        colors.setflags(write=False)
    return points, colors


@lru_cache(maxsize=1)
def _geometry(path, revision, include_colors):
    # Also verify on a cache miss if the file changed after inventory validation.
    if include_colors:
        from .graph_contract import sha256_file
        if sha256_file(path) != revision[0]:
            raise ValueError('Seed geometry digest mismatch')
    return _read_geometry(path, include_colors)


def seed_geometry(inventory, *, colors=False):
    """Share immutable coordinates and RGB between selection and contact sheets."""
    from .execution_tuning import GIB, automatic, hardware
    ref = inventory['source_geometry']
    path = Path(ref['path'])
    stat = path.stat()
    revision = (ref.get('sha256'), stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns)
    # Each source row contains three float32 coordinates and three uint8 colors.
    size = 15 * inventory.get('source_row_count', 0)
    if not automatic():
        result = _read_geometry(path, True) if colors else _geometry(path, revision, False)
    elif (not ref.get('sha256') or not 0 < size <= 256 * 1024**2
          or hardware()['available_bytes'] < 4 * GIB + 2 * size):
        _geometry.cache_clear()
        result = _read_geometry(path, colors)
    else:
        result = _geometry(path, revision, True)
        if sum(x.nbytes for x in result if x is not None) > 256 * 1024**2:
            _geometry.cache_clear()
    if colors and result[1] is None:
        raise ValueError('Seed contact sheet requires source colors')
    return result


def _region_count(parts):
    """Approximate co-visible regions without counting duplicate contours twice."""
    # Prefer small masks so a single large mask cannot hide its component parts.
    claimed=set();count=0
    for rows in sorted(parts,key=len):
        if len(rows)<POLICY['min_region_points']:continue
        fresh=set(rows.tolist())-claimed
        if len(fresh)>=max(POLICY['min_region_points'],.6*len(rows)):
            count+=1;claimed.update(fresh)
    return count


@timed("local.fine_view_selection")
def select_views(inventory,parent_id,maximum=None,*,adaptive=True):
    policy=ADAPTIVE_POLICY if adaptive else POLICY
    if maximum is None:maximum=policy['maximum_views']
    records=[m for m in inventory['masks'] if int(m['parent_id'])==int(parent_id)]
    byframe={};pixels={}
    for m in records:
        fid=m['frame_id']
        with np.load(m['support']['path'],allow_pickle=False) as support:
            byframe.setdefault(fid,[]).append(support['source_rows'])
            if 'pixel_index' in support.files:pixels.setdefault(fid,[]).append(support['pixel_index'].copy())
    minimum=policy['minimum_views'] if adaptive else 1
    if adaptive and min(len(byframe),int(maximum))<minimum:
        raise ValueError(f'Parent {parent_id} needs {minimum} distinct seed frames, '
                         f'found {len(byframe)} with limit {maximum}. No request sent.')
    if not byframe or int(maximum)<=0:return [],{'frames':[],'reason':'no_candidate_views','stop_reason':'no_candidate_views'}
    fids=sorted(byframe);supports=[np.unique(np.concatenate(byframe[f])) for f in fids]
    union=np.unique(np.concatenate(supports));local=[np.searchsorted(union,r) for r in supports]
    poses=[np.loadtxt(inventory['frames'][f]['pose']['path']) for f in fids]
    for pose in poses:
        if pose.shape!=(4,4) or not np.isfinite(pose).all():raise ValueError('Invalid seed camera pose')
    geom=inventory.get('source_geometry');xyz=seed_geometry(inventory)[0][union] if geom else None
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
    size=np.array([len(r) for r in supports]);sharp=[];area=[];framing=[]
    for f,r in zip(fids,supports):
        frame=inventory['frames'][f]
        px=np.unique(np.concatenate(pixels[f])) if f in pixels else None
        area.append(len(px) if px is not None else len(r))
        if adaptive and px is not None and len(px) and frame.get('rgb_shape'):
            h,w=frame['rgb_shape'][:2]
            y,x=np.divmod(px,w)
            margin=policy['edge_margin']
            border=(x<margin*w)|(x>=(1-margin)*w)|(y<margin*h)|(y>=(1-margin)*h)
            framing.append(1.-min(.30, 12.*float(np.mean(border))))
        else:
            framing.append(1.)
        if adaptive and px is not None and len(px) and frame.get('rgb'):
            sharp.append(_target_sharpness(frame['rgb']['path'],px))
        else:
            sharp.append(image_sharpness(frame['rgb']['path']) if frame.get('rgb') else 1.)
    sharp=np.asarray(sharp);area=np.asarray(area,float)
    # Parent-local sharpness and support are relative to the available evidence.
    sharpq=np.clip(sharp/max(float(np.percentile(sharp,75)),1e-9),0,1) if sharp.max()>0 else np.ones(len(fids))
    areaq=np.sqrt(np.minimum(area/max(float(area.max()),1),1))
    quality=.5+.3*sharpq+.2*areaq
    if adaptive:
        # The distance is to what the frame actually shows, not the parent centroid.
        distance=np.array([np.median(np.linalg.norm(xyz[r]-pose[:3,3], axis=1))
                           for r,pose in zip(local,poses)]) if xyz is not None else np.ones(len(fids))
        # A long stretch of distant views should not set the reference distance.
        ref_area=max(1.,float(np.percentile(area,policy['area_percentile'])),.5*float(area.max()))
        scale=area/ref_area
        substantial=scale>=policy['near_area_ratio']
        reference=distance[substantial] if substantial.any() else distance
        ref_distance=max(1e-6,float(np.percentile(reference,policy['distance_percentile'])))
        relative=distance/ref_distance
        # A distant view that contains only a sliver of the support is neither
        # useful context nor a close-up, even if the surrounding room is sharp.
        visibility_quality=np.sqrt(np.minimum(1.,scale))/np.maximum(1.,relative/policy['distance_soft_limit'])
        quality=.4+.3*sharpq+.3*visibility_quality
        near=(relative<=policy['near_distance_ratio']) & substantial
        near &= (relative<=policy['distance_soft_limit']) | (area>=policy['near_area_ratio']*area.max())
        wide=(relative>policy['context_distance_ratio']) | (scale<policy['context_area_ratio'])
        usable=(relative<=policy['max_distance_ratio']) & (scale>=policy['min_area_ratio'])
        usable &= (relative<=policy['distance_soft_limit']) | (scale>=policy['context_area_ratio'])
        # Reject a distant, clipped fragment even when it adds peripheral cells.
        usable &= ~((relative>policy['context_distance_ratio']) & ~substantial & (np.asarray(framing)<.85))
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
    # A new depth sample on an already observed surface is not new coverage.
    # Each camera contributes at most one observation per spatial cell.
    if xyz is None:
        cells=local
    else:
        _,cell=np.unique(np.floor(xyz/POLICY['cell_size_m']).astype(np.int64),axis=0,return_inverse=True)
        cells=[np.unique(cell[r]) for r in local]
    if adaptive:
        details=_detail_cells(byframe,fids,union,cell.ravel()) if xyz is not None else [np.empty(0,int) for _ in fids]
        detail_seen=np.zeros(max(int(c.max()) for c in cells)+1,bool)
        wide_count=0
    total=sum(map(len,cells))
    visibility=csr_matrix((np.ones(total,np.int32),np.concatenate(cells),
                           np.r_[0,np.cumsum(list(map(len,cells)))]),shape=(len(fids),max(int(c.max()) for c in cells)+1))
    hits=np.zeros(visibility.shape[1],np.int32)
    centers=np.array([pose[:3,3] for pose in poses]);axes=np.array([pose[:3,2] for pose in poses])
    close=(np.linalg.norm(centers[:,None]-centers[None,:],axis=-1)<POLICY['duplicate_distance_m']) & (
        axes@axes.T>POLICY['duplicate_direction_cos'])
    # Do not let a near-identical pose inflate the independent second-view count.
    first_camera=np.full(len(hits),-1,np.int32)
    costs=[1+len(byframe[f]) for f in fids]
    regions=[_region_count(byframe[f]) for f in fids]
    selected=[];trace=[];context=[];budget=0
    limit=min(int(maximum),policy['maximum_views'])
    reason='view_limit';best_remaining=None
    while len(selected)<limit:
        if len(selected)==len(fids):
            reason='all_candidates_used';break
        fraction=float(np.mean(hits>0))
        enough_views=(len(selected)>=policy['minimum_views'] if adaptive
                      else np.mean(hits>=2)>=policy['repeat_target'])
        if fraction>=policy['coverage_target'] and enough_views:
            reason='coverage_satisfied';break
        extra=len(selected)>=POLICY['coverage_views']
        if not adaptive and extra and not context:
            budget=int(sum(costs[i] for i in selected)*POLICY['max_extra_image_ratio'])
        first=visibility@(hits==0).astype(np.int32)
        repeat=visibility@(hits==1).astype(np.int32)
        for j in selected:
            nearby=np.flatnonzero(close[:,j]);once=cells[j][(hits[cells[j]]==1)&(first_camera[cells[j]]==j)]
            if len(once) and len(nearby):
                repeat[nearby]-=np.asarray(visibility[nearby][:,once].sum(axis=1)).ravel().astype(np.int32)
        # First fill holes. A second independent observation helps disambiguate parts.
        weight=(.10 if fraction<policy['coverage_bands'][0] else .25) if adaptive else policy['repeat_weight']
        gains=quality*(first+weight*repeat)/len(hits)
        covered=coverage(selected);seen=covered>0;options=[];best_remaining=None
        olddiv=diversity(selected)
        if adaptive:
            # Reward only distinct surfaces resolved at close range. Leave one
            # of the first three slots for detail even when the anchor sees it all.
            fresh_detail=np.zeros(len(fids),int)
            for i in np.flatnonzero(near & ~wide):
                fresh_detail[i]=np.count_nonzero(~detail_seen[details[i]])
            detail_slot=len(selected) in (1,2) and fresh_detail.max()>0
            # Prefer a well-framed overview before resolving smaller objects.
            preferred=(near if selected else substantial) & (quality>=policy['minimum_quality']) & ~wide
            if selected:
                preferred &= ~close[:,selected].any(axis=1) | (first>=policy['near_view_min_new']*len(hits))
            if detail_slot and np.any(preferred & (fresh_detail>0)):
                preferred &= fresh_detail>0
            use_preferred=len(selected)<minimum and preferred.any()
        for i in range(len(fids)):
            if i in selected:continue
            if not adaptive and extra and (costs[i]>budget or regions[i]<POLICY['min_regions']):continue
            if adaptive:
                if not usable[i] or (wide[i] and wide_count>=policy['context_limit']):continue
                if use_preferred and not preferred[i]:continue
                if wide[i] and (len(selected)<minimum or first[i]<policy['min_context_gain']*len(hits)):continue
            if selected and quality[i]<POLICY['minimum_quality']:continue
            if first[i]<POLICY['near_view_min_new']*len(hits) and close[i,selected].any():continue
            new=int(np.count_nonzero(~seen[local[i]]))
            change=min((pairchange[i,j] for j in selected),default=1.)
            best_remaining=max(best_remaining or 0.,float(gains[i]))
            if adaptive:
                if not first[i] and not repeat[i] and not (detail_slot and fresh_detail[i]):continue
                if len(selected)>=policy['minimum_views'] and not _eligible(
                        fraction,first[i]/len(hits),repeat[i]/len(hits),regions[i]>=policy['min_regions']):
                    continue
            elif selected and gains[i]<POLICY['minimum_gain']:continue
            link=max((overlap[i,j] for j in selected),default=1.)
            if adaptive and not selected:
                score=float(gains[i]*framing[i])
            elif adaptive:
                bonus = (policy['detail_gain'] if detail_slot else .25)*fresh_detail[i]/len(hits)
                score=float((gains[i]+quality[i]*bonus)*visibility_quality[i])
            else:
                gain=float(np.maximum(quality[i]-covered[local[i]],0)@rowweight[local[i]])+diversity(selected+[i])-olddiv
                score=gain*(.85+.15*link)
            options.append((score,int(size[i]),-i,i,new,change,link))
        # Only relax the filters if the initial three cannot otherwise be filled.
        # Keep distinct frame IDs and do not credit nearby poses as independent.
        fallback=not options and adaptive and len(selected)<minimum
        if fallback:
            def preference(i):
                return (bool(usable[i]), not bool(wide[i]), bool(near[i]), not close[i,selected].any(),
                        float(quality[i]), float(gains[i]), int(size[i]), -i)
            i=max((j for j in range(len(fids)) if j not in selected),key=preference)
            new=int(np.count_nonzero(~seen[local[i]]))
            change=min((float(pairchange[i,j]) for j in selected),default=1.)
            link=max((float(overlap[i,j]) for j in selected),default=1.)
            options.append((float(gains[i]),int(size[i]),-i,i,new,change,link))
        if not options:
            reason='low_gain' if best_remaining is not None else 'no_eligible_view';break
        choice=max(options)
        if extra or (adaptive and selected):
            cutoff=choice[0]-abs(choice[0])*POLICY['density_tie_fraction']
            shortlist=[item for item in options if item[0]>=cutoff]
            choice=max(shortlist,key=lambda item:(regions[item[3]],item))
        score,_,_,i,new,change,link=choice
        selected.append(i)
        fresh=cells[i][hits[cells[i]]==0];once=cells[i][hits[cells[i]]==1]
        hits[once[~close[i,first_camera[once]]]]=2
        hits[fresh]=1;first_camera[fresh]=i
        if not adaptive and extra:budget-=costs[i]
        entry={'frame_id':fids[i],'distinct_regions':regions[i],'new_points':new,
               'view_change':float(change),'shared_surface_fraction':float(link),'score':float(score),
               'quality':float(quality[i]),'marginal_gain':float(gains[i]),
               'new_cells':int(first[i]),'second_view_cells':int(repeat[i]),
               'coverage':float(np.mean(hits>0)),'repeat_coverage':float(np.mean(hits>=2))}
        if adaptive:
            wide_count+=int(wide[i])
            if near[i] and not wide[i]:detail_seen[details[i]]=True
            entry.update(distance_m=float(distance[i]) if xyz is not None else None,
                         support_pixels=int(area[i]), new_detail_cells=int(fresh_detail[i]),
                         view_role='anchor' if len(selected)==1 else 'context' if wide[i] else 'detail' if near[i] else 'complement')
        if fallback:entry['minimum_views_fallback']=True
        (context if extra else trace).append(entry)
        best_remaining=None
    frames=[fids[i] for i in selected];covered=np.unique(np.concatenate([supports[i] for i in selected]))
    audit={'policy':policy,'frames':frames,'candidate_frames':len(fids),'covered_points':len(covered),
           'available_points':len(union),'objective':objective(selected),'greedy_trace':trace,'context_trace':context,
           'selected_quality':{fids[i]:float(quality[i]) for i in selected},'unused_slots':limit-len(selected),
           'stop_reason':reason,'best_remaining_gain':best_remaining,'available_cells':len(hits),
           'coverage':float(np.mean(hits>0)),'repeat_coverage':float(np.mean(hits>=2))}
    if adaptive:
        audit.update(reference_pixels=ref_area, reference_distance_m=ref_distance if xyz is not None else None)
    return frames,audit
