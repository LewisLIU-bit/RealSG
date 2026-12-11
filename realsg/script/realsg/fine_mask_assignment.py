"""Fixed-K many-to-one mask decoding and complete source partition validation."""
from __future__ import annotations
import math
import numpy as np
from .fine_mask_inventory import POLICY,mask_key,rows_of,raw_rows_of,parent_frames
from .pair_feature_cache import PairFeatureCache

# Counts are original pixels, never probabilities or fused-centroid matches.
REPROJECTION_POLICY={'depth_tolerance_m':.01,'minimum_pixels':12,
                     'minimum_target_fraction':.15,'dominance':.90,
                     'new_surface_max_distance_m':.15,'new_surface_distance_gap_m':.05}


class RawReprojection:
    """Same-parent raw-depth correspondences with explicit occlusion abstention.

    A different seed-view argmax is not evidence of a different object. Only
    measured, depth-consistent seed support can cast an identity vote. This
    class never changes masks, seeds or coarse ownership.
    """
    def __init__(self,inventory,records,table,policy=None):
        import json
        from pathlib import Path
        from .entity_incidence import _matrix
        self.inventory=inventory;self.entities=[e['entity_id'] for e in table['entities']]
        self.policy={**REPROJECTION_POLICY,**(policy or {})};self.table=table
        source=json.loads(Path(inventory['source']['path']).read_text())
        if (source.get('policy',{}).get('pose')!='camera_to_world'
            or source.get('depth_type')!='axial_z'
            or source.get('camera_extrinsics')!='source metadata color/depth extrinsics both identity, explicitly checked'):
            raise ValueError('RAW_REPROJECTION_COORDINATE_CONTRACT_UNSUPPORTED')
        self.kd=np.asarray(source['intrinsics_depth'],float);self.kc=np.asarray(source['intrinsics_rgb'],float)
        for k in (self.kd,self.kc):
            if k.shape!=(3,3) or not np.isfinite(k).all() or abs(np.linalg.det(k))<1e-12:
                raise ValueError('Invalid raw camera intrinsics')
        self.inverse_kd=np.linalg.inv(self.kd)
        self.scale=float(source['depth_scale'])
        if not np.isfinite(self.scale) or self.scale<=0:raise ValueError('Invalid depth scale')
        frames={str(f['frame_id']):f for f in source['frames']}
        self.poses={fid:_matrix(np.loadtxt(frames[fid]['pose'])) for fid in inventory['frames']}
        self.groups=inventory.get('view_groups',{}).get('frame_to_group',{})
        self.seed_data={};self.current_fid=None;self.current_raw=None
        import cv2
        for fid in table['seed_frames']:
            h,w=inventory['frames'][fid]['rgb_shape']
            depth=cv2.imread(frames[fid]['depth'],cv2.IMREAD_UNCHANGED)
            if depth is None or depth.ndim!=2:raise ValueError('Missing measured seed depth')
            depth=depth.astype(float)/self.scale
            low=np.full(h*w,len(self.entities),np.int32);high=np.full(h*w,-1,np.int32)
            # Only actual parent-clipped first-surface support, not full SAM
            # silhouettes or geometry projected across parent boundaries.
            for m in records:
                key=mask_key(m)
                if m['frame_id']!=fid or key not in table['labels']:continue
                with np.load(m['support']['path'],allow_pickle=False) as z:pix=z['pixel_index'].astype(np.int64)
                if np.any(pix<0) or np.any(pix>=h*w):raise ValueError('Invalid seed support pixels')
                value=self.entities.index(table['labels'][key])
                np.minimum.at(low,pix,value);np.maximum.at(high,pix,value)
            pixel_labels=np.where(low==high,high,-1)
            self.seed_data[fid]=(depth,pixel_labels)

    def world_samples(self,m):
        fid=m['frame_id']
        if fid!=self.current_fid:
            with np.load(self.inventory['frames'][fid]['raw_index']['path'],allow_pickle=False) as z:
                data={k:z[k].copy() for k in z.files}
            order=np.argsort(data['raw_row_ids'])
            self.current_raw={k:v[order] for k,v in data.items()};self.current_fid=fid
        data=self.current_raw
        with np.load(m['support']['path'],allow_pickle=False) as z:ids=z['raw_row_ids'].astype(np.int64)
        at=np.searchsorted(data['raw_row_ids'],ids)
        if np.any(at>=len(data['raw_row_ids'])) or not np.array_equal(data['raw_row_ids'][at],ids):
            raise ValueError('Mask raw support absent from frame index')
        pix=data['pixel_index'][at];dp=data['depth_pixel_index'][at];z=data['depth_m'][at]
        dh,dw=self.seed_data[fid][0].shape if fid in self.seed_data else self._depth_shape(fid)
        good=(pix>=0)&(dp>=0)&(dp<dh*dw)&np.isfinite(z)&(z>0)
        good&=data.get('visible',np.ones(len(data['raw_row_ids']),bool))[at]
        # Stable frontmost measurement per original target RGB pixel.
        chosen=np.flatnonzero(good);order=np.lexsort((ids[chosen],z[chosen],pix[chosen]));chosen=chosen[order]
        _,first=np.unique(pix[chosen],return_index=True);chosen=chosen[first]
        xyz=np.column_stack((dp[chosen]%dw,dp[chosen]//dw,np.ones(len(chosen))))@self.inverse_kd.T*z[chosen,None]
        pose=self.poses[fid]
        return xyz@pose[:3,:3].T+pose[:3,3]

    def _depth_shape(self,fid):
        # Reading the captured image avoids assuming RGB and depth dimensions
        # are equal. Only one target frame remains cached at a time.
        import cv2
        if getattr(self,'shape_fid',None)!=fid:
            image=cv2.imread(self.inventory['frames'][fid]['depth']['path'],cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim!=2:raise ValueError('Missing target depth')
            self.shape_fid=fid;self.shape_value=image.shape
        return self.shape_value

    def evidence(self,m):
        world=self.world_samples(m);n=len(world);views={};group_votes={}
        for fid,(depth,labels) in self.seed_data.items():
            if fid==m['frame_id']:continue
            pose=self.poses[fid];cam=(world-pose[:3,3])@pose[:3,:3];z=cam[:,2]
            positive=np.isfinite(cam).all(1)&(z>0)
            cuv=np.full((n,2),-1,np.int64);duv=cuv.copy()
            cp=cam@self.kc.T;dp=cam@self.kd.T
            # Source RGB sampling is floor; depth is the nearest measured ray.
            cuv[positive]=np.floor(cp[positive,:2]/cp[positive,2:]+1e-7).astype(np.int64)
            duv[positive]=np.rint(dp[positive,:2]/dp[positive,2:]).astype(np.int64)
            h,w=self.inventory['frames'][fid]['rgb_shape'];dh,dw=depth.shape
            valid=positive&(cuv[:,0]>=0)&(cuv[:,0]<w)&(cuv[:,1]>=0)&(cuv[:,1]<h)&(duv[:,0]>=0)&(duv[:,0]<dw)&(duv[:,1]>=0)&(duv[:,1]<dh)
            ix=np.flatnonzero(valid);observed=depth[duv[ix,1],duv[ix,0]]
            ix=ix[(observed>0)&np.isfinite(observed)&(np.abs(z[ix]-observed)<=self.policy['depth_tolerance_m'])]
            # Don't let many target pixels collapsing onto one seed pixel
            # become independent measurements of that identity.
            pix=cuv[ix,1]*w+cuv[ix,0]
            order=np.lexsort((ix,np.abs(z[ix]-depth[duv[ix,1],duv[ix,0]]),pix));ix=ix[order];pix=pix[order]
            _,first=np.unique(pix,return_index=True);ix=ix[first];pix=pix[first]
            values=np.full(n,-1,np.int32);values[ix]=labels[pix]
            counts=np.bincount(values[values>=0],minlength=len(self.entities))
            views[fid]={'counts':counts.tolist(),'visible_count':len(ix),'labelled_count':int(counts.sum())}
            group=self.groups.get(fid,fid)
            low,high=group_votes.setdefault(group,(np.full(n,len(self.entities),np.int32),np.full(n,-1,np.int32)))
            hit=values>=0;low[hit]=np.minimum(low[hit],values[hit]);high[hit]=np.maximum(high[hit],values[hit])
        counts=np.zeros(len(self.entities),np.int64);groups=[];conflicts=0
        for group,(low,high) in group_votes.items():
            valid=(low==high)&(high>=0);local=np.bincount(high[valid],minlength=len(self.entities))
            conflicts+=int(np.count_nonzero((high>=0)&(low!=high)))
            counts+=local
            groups.append({'group_id':group,'counts':local.tolist()})
        return {'sample_count':n,'counts':counts.tolist(),'views':views,'groups':groups,'group_conflicts':conflicts}


def reliable_projection(evidence,policy=None):
    p={**REPROJECTION_POLICY,**(policy or {})};counts=np.asarray(evidence['counts']);total=int(counts.sum())
    if not total:return None
    best=int(counts.argmax())
    required=max(p['minimum_pixels'],int(math.ceil(p['minimum_target_fraction']*evidence['sample_count'])))
    if total<required or counts[best]/total<p['dominance']:return None
    # Every sufficiently informative independent group must agree. A single
    # view may suffice with enough measured support; empty views abstain.
    for group in evidence['groups']:
        c=np.asarray(group['counts']);n=int(c.sum())
        if n>=p['minimum_pixels'] and (int(c.argmax())!=best or c[best]/n<p['dominance']):return None
    if evidence['group_conflicts']>max(1,total*(1-p['dominance'])):return None
    return best

# A near-duplicate measurement footprint is a mask identity constraint.
# A few intersecting boundary pixels cannot force whole-object equality.
RAW_EQUIVALENCE_FRACTION=.97

class SourceRows:
    """Per-parent support index; no scene-wide repeated NPZ reads."""
    def __init__(self,records):self.records={mask_key(m):m for m in records};self.cache={}
    def __call__(self,m):
        key=mask_key(m)
        if key not in self.cache:self.cache[key]=rows_of(m)
        return self.cache[key]

def spatial_evidence(records,seed_labels,entities,rows_loader,points=None):
    """Exact reliable RGB-D/source correspondences, used before identity argmax.

    Unknown/new surfaces abstain. No old bbox/seed coverage rejection. Source
    intersections express measured position, not appearance or near-neighbor
    identity. Competing seeded surface is an explicit negative term.
    """
    seeds={e:set() for e in entities}
    for m in records:
        key=mask_key(m)
        if key in seed_labels:seeds[seed_labels[key]].update(map(int,rows_loader(m)))
    claimed={};ambiguous=set()
    for eid,rows in seeds.items():
        for r in rows:
            if r in claimed and claimed[r]!=eid:ambiguous.add(r)
            claimed[r]=eid
    for e in seeds:seeds[e]-=ambiguous
    known=set(claimed)-ambiguous;result={}
    trees={}
    if points is not None:
        from scipy.spatial import cKDTree
        trees={e:cKDTree(points[sorted(sr)]) for e,sr in seeds.items() if sr}
    for m in records:
        rows=set(map(int,rows_loader(m)));visible=rows&known;den=max(1,len(visible))
        positive=np.asarray([len(visible&seeds[e])/den for e in entities],np.float64)
        distances=[]
        if trees and rows:
            ids=np.asarray(sorted(rows),np.int64);ids=ids[np.unique(np.rint(np.linspace(0,len(ids)-1,min(128,len(ids)))).astype(int))]
            distances=[float(np.median(trees[e].query(points[ids],k=1)[0])) if e in trees else None for e in entities]
        # Relative measured 3D location is a soft tie-break for new views. It
        # never bounds growth or invalidates a surface outside the old seed.
        proximity=np.zeros(len(entities))
        if distances:
            finite=np.asarray([d if d is not None else np.inf for d in distances]);nearest=float(np.min(finite))
            proximity=np.exp(-(finite-nearest)/0.10)*np.exp(-nearest/0.30)
        result[mask_key(m)]={'support':positive,'competition':np.asarray([len(visible-seeds[e])/den for e in entities]),
             'known_source_count':len(visible),'source_count':len(rows),
             'relative_proximity':proximity,'median_seed_distances_m':distances}
    return result

def assign_parent(inventory,parent_id,table,pair_cache,policy=None):
    p={**POLICY,**(policy or {})};records=[m for m in inventory['masks'] if int(m['parent_id'])==int(parent_id)]
    labels=dict(table['labels']);entities=[e['entity_id'] for e in table['entities']]
    seeds=set(labels)
    if len(entities)==1:
        return {'labels':{mask_key(m):entities[0] for m in records},'review_keys':[],
                'candidates':{},'audit':{'single_identity_fast_path':True},'seed_keys':sorted(seeds)}
    rows=SourceRows(records)
    points=None
    if inventory.get('source_geometry'):
        with np.load(inventory['source_geometry']['path'],allow_pickle=False) as geom:points=geom['points'].copy()
    spatial=spatial_evidence(records,labels,entities,rows,points)
    projector=RawReprojection(inventory,records,table) if inventory.get('source_geometry') else None
    audit={};review=set();candidates={};seeds=set(labels)
    frame_ids=sorted({m['frame_id'] for m in records});seed_frames=table['seed_frames']
    jobs=len(seed_frames)*len(set(frame_ids)-set(seed_frames));done=0
    from .progress import report
    report(0,jobs,'pairs','fine_parent_'+str(parent_id))
    for fid in frame_ids:
        targets=[m for m in records if m['frame_id']==fid]
        if fid in seed_frames:continue
        views={mask_key(m):[] for m in targets}
        for sf in seed_frames:
            pair=pair_cache.get_or_compute(sf,fid)
            done+=1;report(done,jobs,'pairs','fine_parent_'+str(parent_id))
            sm,tm,q=PairFeatureCache.score_parent(pair,parent_id)
            for j,m in enumerate(tm):
                scores=np.full(len(entities),np.nan)
                for k,eid in enumerate(entities):
                    indices=[i for i,s in enumerate(sm) if labels.get(mask_key(s))==eid]
                    valid=q[indices,j] if indices else np.empty(0)
                    valid=valid[np.isfinite(valid)]
                    if len(valid):scores[k]=float(np.max(valid))
                views[mask_key(m)].append((sf,scores))
        for m in targets:
            key=mask_key(m);per=views[key];evidence=spatial[key]
            projected=projector.evidence(m) if projector is not None else None
            appearance=np.full(len(entities),-np.inf);view_winners=[]
            for sf,score in per:
                if np.any(np.isfinite(score)):view_winners.append(int(np.nanargmax(score)))
            for k in range(len(entities)):
                useful=sorted((float(s[k]) for _,s in per if np.isfinite(s[k])),reverse=True)[:p['top_views']]
                if useful:
                    weights=np.asarray([1.,.5][:len(useful)])
                    appearance[k]=float(np.dot(useful,weights)/weights.sum())
            total=appearance+p['spatial_weight']*(evidence['support']-evidence['competition'])+0.03*evidence['relative_proximity']
            order=np.argsort(total);best=int(order[-1]);second=int(order[-2]);gap=float(total[best]-total[second]) if np.isfinite(total[best]) and np.isfinite(total[second]) else None
            reasons=[]
            mode='legacy_without_raw_geometry'
            geometric_best=reliable_projection(projected) if projected is not None else None
            if geometric_best is not None:
                best=geometric_best;mode='measured_depth_reprojection'
                # Appearance logits cannot outweigh a consistent measured
                # surface. Fused source-row aliases never veto raw geometry.
            else:
                if not np.isfinite(appearance[best]) or appearance[best]<p['appearance_min']:reasons.append('low_appearance')
                if gap is None or gap<p['winner_gap']:reasons.append('small_winner_gap')
                if projected is not None:
                    mode='appearance_and_new_surface_position'
                    d=np.asarray([v if v is not None else np.inf for v in evidence['median_seed_distances_m']])
                    other=np.delete(d,best) if len(d)==len(entities) else np.array([])
                    position=(len(d)==len(entities) and np.isfinite(d[best])
                        and d[best]<=REPROJECTION_POLICY['new_surface_max_distance_m']
                        and len(other)>0 and np.isfinite(other).any()
                        and np.min(other)-d[best]>=REPROJECTION_POLICY['new_surface_distance_gap_m'])
                    if not position:reasons.append('insufficient_spatial_confirmation')
                    c=np.asarray(projected['counts']);n=int(c.sum())
                    if n>=REPROJECTION_POLICY['minimum_pixels'] and (c[best]/n<REPROJECTION_POLICY['dominance'] or projected['group_conflicts']>n*.1):
                        reasons.append('contradictory_measured_surface')
                else:
                    if evidence['competition'][best]>p['spatial_conflict_fraction']:reasons.append('competing_measured_surface')
                    if len(set(view_winners))>1 and evidence['known_source_count']==0:reasons.append('view_conflict_without_measured_overlap')
            labels[key]=entities[best]
            candidates[key]=list(entities)
            if reasons:review.add(key)
            audit[key]={'entity_id':entities[best],'appearance':[float(x) if np.isfinite(x) else None for x in appearance],
                'score':[float(x) if np.isfinite(x) else None for x in total],'winner_gap':gap,
                'known_source_count':evidence['known_source_count'],'source_count':evidence['source_count'],
                'median_seed_distances_m':evidence['median_seed_distances_m'],'relative_proximity':evidence['relative_proximity'].tolist(),
                'spatial_support':evidence['support'].tolist(),'spatial_competition':evidence['competition'].tolist(),
                'acceptance_mode':mode,'raw_reprojection':projected,'appearance_winner_entity':entities[int(order[-1])],
                'appearance_winner_gap':gap,'review_reasons':reasons}
    draft={'labels':labels,'review_keys':sorted(review),'candidates':candidates,'audit':audit,'seed_keys':sorted(seeds)}
    return reconcile_source_claims(records,draft,rows)

def reconcile_source_claims(records,draft,rows_loader=rows_of,raw_loader=raw_rows_of):
    """Near-duplicate masks agree; partial raw collisions become point questions."""
    review=set(draft['review_keys']);seeds=set(draft['seed_keys']);byframe={}
    ids={e:i+1 for i,e in enumerate(sorted(set(draft['labels'].values())))}
    supports=[np.asarray(rows_loader(m),np.int64) for m in records]
    n=max((int(r.max())+1 for r in supports if len(r)),default=0)
    lower=np.full(n,len(ids)+1,np.int32);upper=np.zeros(n,np.int32)
    for m in records:
        byframe.setdefault(m['frame_id'],[]).append(m)
    for m,sr in zip(records,supports):
        v=ids[draft['labels'][mask_key(m)]];np.minimum.at(lower,sr,v);np.maximum.at(upper,sr,v)
    constraints={};raw_conflicts=0;boundary_conflicts=0;equivalent_conflicts=0
    for frame_records in byframe.values():
        parts=[];members=[]
        for i,m in enumerate(frame_records):
            raw=raw_loader(m) if 'support' in m else m.get('raw_row_ids',[])
            raw=np.unique(raw);parts.append(raw);members.append(np.full(len(raw),i,np.int32))
        if not parts:continue
        raw=np.concatenate(parts);member=np.concatenate(members)
        order=np.argsort(raw,kind='stable');raw=raw[order];member=member[order]
        duplicate=np.flatnonzero(raw[1:]==raw[:-1]);pair_counts={};conflicting=[]
        for r in np.unique(raw[duplicate]):
            lo,hi=np.searchsorted(raw,r,'left'),np.searchsorted(raw,r,'right')
            keys={mask_key(frame_records[int(i)]) for i in member[lo:hi]}
            if len({draft['labels'][k] for k in keys})<2:continue
            raw_conflicts+=1;members_here=sorted(set(map(int,member[lo:hi])))
            conflicting.append(members_here)
            for i,a in enumerate(members_here):
                for b in members_here[i+1:]:pair_counts[(a,b)]=pair_counts.get((a,b),0)+1
        equivalent=set()
        for (a,b),shared in pair_counts.items():
            # Use both footprint sizes: a small child inside a broad mask is
            # not equivalent to the broad mask, even when fully contained.
            if shared/max(1,len(parts[a]),len(parts[b]))<RAW_EQUIVALENCE_FRACTION:continue
            ka,kb=mask_key(frame_records[a]),mask_key(frame_records[b])
            if draft['labels'][ka]==draft['labels'][kb]:continue
            equivalent.add((a,b));equivalent_conflicts+=1
            keys={ka,kb};protected={draft['labels'][k] for k in keys&seeds}
            if len(protected)>1:raise ValueError('SEED_RAW_CONFLICT: protected raw measurement has different identities')
            for key in keys-seeds:
                review.add(key);c=constraints.setdefault(key,{'must_agree_with_seed_entities':[], 'must_agree_with_mask_keys':[]})
                c['must_agree_with_seed_entities']=sorted(set(c['must_agree_with_seed_entities'])|protected)
                c['must_agree_with_mask_keys']=sorted(set(c['must_agree_with_mask_keys'])|(keys-seeds-{key}))
        for members_here in conflicting:
            if not any((a,b) in equivalent for i,a in enumerate(members_here) for b in members_here[i+1:]):boundary_conflicts+=1
    draft['source_constraints']=constraints;draft['review_keys']=sorted(review)
    draft['raw_conflict_count']=raw_conflicts
    draft['raw_boundary_conflict_count']=boundary_conflicts
    draft['raw_equivalent_conflict_pairs']=equivalent_conflicts
    draft['source_conflict_count']=int(np.count_nonzero((upper>0)&(lower!=upper)))
    return draft


def boundary_conflict_rows(records,labels):
    """Map shared raw observations with rival labels to source points for explicit review."""
    byframe={}
    for m in records:byframe.setdefault(m['frame_id'],[]).append(m)
    if len(byframe)>1:
        parts=[boundary_conflict_rows(items,labels) for items in byframe.values()]
        return np.unique(np.concatenate(parts)).astype(np.int64)
    if len({labels[mask_key(m)] for m in records})<2:return np.empty(0,np.int64)
    raw_parts=[];source_parts=[];values=[];ids={e:i+1 for i,e in enumerate(sorted(set(labels.values())))}
    for m in records:
        with np.load(m['support']['path'],allow_pickle=False) as z:
            raw=z['raw_row_ids'];sr=z['raw_source_rows'] if 'raw_source_rows' in z.files else z['source_rows']
            if len(raw)!=len(sr):raise ValueError('Raw/source alignment required for boundary conflict review')
            raw_parts.append(raw);source_parts.append(sr);values.append(np.full(len(raw),ids[labels[mask_key(m)]],np.int32))
    if not raw_parts:return np.empty(0,np.int64)
    raw=np.concatenate(raw_parts);sr=np.concatenate(source_parts);value=np.concatenate(values)
    if not len(raw):return np.empty(0,np.int64)
    order=np.argsort(raw,kind='stable');raw,sr,value=raw[order],sr[order],value[order]
    starts=np.r_[0,np.flatnonzero(raw[1:]!=raw[:-1])+1]
    low=np.minimum.reduceat(value,starts);high=np.maximum.reduceat(value,starts)
    source_low=np.minimum.reduceat(sr,starts);source_high=np.maximum.reduceat(sr,starts)
    if np.any(source_low!=source_high):raise ValueError('Identical raw observation maps to different source points')
    return np.unique(source_low[low!=high]).astype(np.int64)

def validate_assignment_draft(inventory,parent_id,table,draft):
    """Exact mask universe and immutable seeds, also on checkpoint resume."""
    expected={mask_key(m) for m in inventory['masks'] if int(m['parent_id'])==int(parent_id)}
    allowed={e['entity_id'] for e in table['entities']}
    if set(draft['labels'])!=expected or not set(draft['labels'].values())<=allowed:
        raise ValueError('Invalid parent checkpoint mask universe/identities')
    review=draft['review_keys']
    if len(review)!=len(set(review)) or not set(review)<=expected-set(table['labels']):
        raise ValueError('Invalid parent checkpoint review keys')
    if set(draft['seed_keys'])!=set(table['labels']) or any(draft['labels'].get(k)!=e for k,e in table['labels'].items()):
        raise ValueError('Protected seed changed in parent checkpoint')
    for key,choices in draft.get('candidates',{}).items():
        if key not in expected or not choices or not set(choices)<=allowed:
            raise ValueError('Invalid parent checkpoint candidates')
    return draft


def review_budget(inventory,parent_id,draft):
    records=[m for m in inventory['masks'] if int(m['parent_id'])==int(parent_id)]
    bykey={mask_key(m):m for m in records};frames=parent_frames(inventory,parent_id)
    doubtful={bykey[k]['frame_id'] for k in draft['review_keys']}
    limit=max(0,(len(frames)-1)//4)
    rows=set()
    for k in draft['review_keys']:rows.update(map(int,rows_of(bykey[k])))
    return {'total_frames':len(frames),'review_frames':len(doubtful),'maximum_review_frames':limit,
            'frame_fraction':len(doubtful)/max(1,len(frames)),'mask_count':len(draft['review_keys']),
            'unique_source_count':len(rows),'accepted':len(doubtful)*4<len(frames)}

