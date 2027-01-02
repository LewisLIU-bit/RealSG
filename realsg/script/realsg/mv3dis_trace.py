"""Complete, scoped v5 trace of the existing MV3DIS numerical operators.

No third-party helper is replaced by a numerical reimplementation. Original
functions run once; a Python return-frame observer copies compute_mask_weights
locals for provenance. The hooks are deliberately single-process/nonreentrant.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys
import threading
import numpy as np
from .mv3dis_lineage import _LOCK, _asset, _save, _frame_mapping


def stable_geometry_order(masks, scores, uids):
    masks, scores = np.asarray(masks), np.asarray(scores)
    if masks.ndim != 3 or len(masks) == 0:
        raise ValueError('EMPTY_MASK_FRAME_UNSUPPORTED: expected nonempty K,H,W masks')
    if scores.shape != (len(masks),) or not np.isfinite(scores).all():
        raise ValueError('Geometry scores must be finite and match mask rows')
    if len(uids) != len(masks) or len(set(uids)) != len(uids) or any(not isinstance(u,str) or not u or u=='0' for u in uids):
        raise ValueError('Every geometry row requires a unique nonbackground UID')
    order = np.asarray(sorted(range(len(uids)), key=lambda i: uids[i]), dtype=np.int64)
    return masks[order], scores[order], [uids[i] for i in order], order


def _normalized_owner(raw):
    raw = np.asarray(raw)
    if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError('MV point roots must be a one-dimensional integer array')
    roots, inverse = np.unique(raw, return_inverse=True)
    return (inverse + 1).astype(np.int32), roots


class CompleteTrace:
    def __init__(self, core, masks, uids, scores, out, frame_ids, binding):
        self.core, self.masks, self.uids = core, masks, uids
        self.scores = [np.asarray(x) for x in scores]
        self.out = Path(out).expanduser().resolve()
        self.frame_ids = list(map(str,frame_ids))
        self.thread = threading.get_ident()
        self.stages, self.filters, self.partitions = [], [], []
        self.coverage = None
        self.postfilter = None
        self.visibility = None
        self.state = {'schema':'realsg_mv3dis_lineage_v5','status':'recording',
            'recorded_utc':datetime.now(timezone.utc).isoformat(),
            'numeric_core_unchanged':True,'frame_ids':self.frame_ids,
            'mask_uids':uids,'binding':binding,'stages':self.stages,
            'filter_calls':self.filters,'partitions':self.partitions,
            'selection_policy':'simultaneous_pairwise_IoU_gt_0.5; score_desc_index_asc_pixel_winner',
            'observer':'original calls once; compute_mask_weights return-frame locals copied; no numerical return substituted'}

    def check_thread(self):
        if threading.get_ident() != self.thread:
            raise RuntimeError('MV v5 trace cannot cross threads')

    def frame_index(self, masks):
        for i, candidate in enumerate(self.masks):
            if masks is candidate:
                return i
        raise ValueError('Trace helper mask is not a bound original frame array')

    def array(self, name, array):
        path = self.out/name
        if path.exists():
            raise FileExistsError(path)
        np.save(path,np.asarray(array),allow_pickle=False)
        return _asset(path)

    def save_filter(self, masks, weights, result, overlap_cache, threshold):
        self.check_thread()
        frame = self.frame_index(masks)
        if isinstance(result,tuple):
            keep, cache = result
        else:
            keep, cache = result, overlap_cache
        if cache is None:
            raise ValueError('TRACE_INCOMPLETE: MV overlap cache not exposed')
        pairs = cache['high_overlap_indices']
        if hasattr(pairs,'detach'):
            pairs = pairs.detach().cpu().numpy()
        pairs = np.asarray(pairs,dtype=np.int64).reshape(-1,2)
        weights=np.asarray(weights)
        if weights.shape!=(len(masks),) or not np.isfinite(weights).all():
            raise ValueError('Nonfinite or mismatched mask weights')
        rows=[]
        for first,second in pairs:
            first,second=int(first),int(second)
            loser=first if weights[first]<weights[second] else second
            inter=int(np.count_nonzero(np.asarray(masks[first],bool)&np.asarray(masks[second],bool)))
            union=int(np.count_nonzero(np.asarray(masks[first],bool)|np.asarray(masks[second],bool)))
            rows.append({'first_index':first,'second_index':second,
                'first_uid':self.uids[frame][first],'second_uid':self.uids[frame][second],
                'intersection_pixels':inter,'union_pixels':union,
                'iou':inter/union if union else None,'loser_index':loser,
                'loser_uid':self.uids[frame][loser],
                'first_weight':float(weights[first]),'second_weight':float(weights[second])})
        expected=np.ones(len(masks),bool)
        if rows:expected[[x['loser_index'] for x in rows]]=False
        if not np.array_equal(expected,np.asarray(keep)):
            raise ValueError('MV filter behavior differs from frozen simultaneous pairwise policy')
        call={'call_index':len(self.filters),'stage':'coarse' if len(self.filters)<len(self.masks) else 'refined',
              'frame_index':frame,'frame_id':self.frame_ids[frame],
              'overlap_threshold':float(threshold),'pairs':rows,'keep':np.asarray(keep).tolist(),
              'weights':weights.tolist()}
        self.filters.append(call)

    def save_update(self, masks, keeps, weights, labels):
        mappings=[_frame_mapping(m,k,w,u,fid) for m,k,w,u,fid in zip(masks,keeps,weights,self.uids,self.frame_ids)]
        if len(self.stages)>=2:raise ValueError('Expected exactly two mask updates')
        if labels.dtype!=np.uint8 or labels.shape!=(len(masks),*masks[0].shape[1:]):
            raise ValueError('MV label-map contract changed')
        for layer,mapping in zip(labels,mappings):
            if set(map(int,np.unique(layer)))-set(map(int,mapping['label_to_uid'])):
                raise ValueError('MV label has no bound UID')
        stage='coarse' if not self.stages else 'refined'
        if stage=='refined':
            if self.coverage is None:raise ValueError('TRACE_INCOMPLETE: missing compute_mask_weights return locals')
            for f,ww in enumerate(weights):
                ss=np.asarray(self.coverage['raw_mask_consistency'][f],dtype=np.float32)
                expected=np.where(ss==0,self.scores[f]-1,ss)
                if not np.array_equal(expected,np.asarray(ww)):
                    raise ValueError('Refined fallback differs from frozen core q-1 policy')
        asset=self.array(stage+'_labels.npy',labels)
        self.stages.append({'stage':stage,'labels':asset,'frames':mappings})

    def save_partition(self, labels):
        names=['coarse','intermediate_refined','refined']
        if len(self.partitions)>=len(names):raise ValueError('Unexpected extra region-growth call')
        raw=np.asarray(self.core._segment_labels_to_points(labels))
        owner,roots=_normalized_owner(raw)
        if len(owner)!=self.core.N:raise ValueError('Point partition length differs from source')
        name=names[len(self.partitions)]
        self.partitions.append({'stage':name,'raw_roots':self.array(name+'_root_labels.npy',raw),
            'owner':self.array(name+'_owner.npy',owner),'owner_to_raw_root':{str(i+1):int(x) for i,x in enumerate(roots)},
            'source_count':len(owner),'region_count':len(roots)})

    def save_coverage(self, local, result):
        required=['dist_cache','pairs_dict','cos_sim_avg_dict','A_dict','super_point_mask_info']
        if any(x not in local for x in required):
            raise ValueError('TRACE_INCOMPLETE: compute_mask_weights locals changed')
        arrays={};vectors=[];by_mask={}
        # Coverage-vector axes use the actual merged-members keys, while
        # candidate groups follow the size-sorted guide order in the caller.
        # Preserve both instead of assuming those IDs are interchangeable.
        arrays['coverage_axis_point2seg']=np.asarray(local['point2seg'])
        axes=[]
        union_members=local['seg_member_count_union']
        for key,member in union_members.items():
            array_key='axis_member_'+str(int(key))
            arrays[array_key]=np.asarray(member.get('point_indices',[]),dtype=np.int64)
            axes.append({'coverage_axis':int(key),'source_indices_key':array_key})
        ordered=sorted(union_members.values(),key=lambda member:len(member['point_indices']),reverse=True)
        ordered=[member for member in ordered if member['seg_num']>-1]
        guide_order=[]
        for index,member in enumerate(ordered):
            key='candidate_guide_member_'+str(index)
            arrays[key]=np.asarray(member['point_indices'],dtype=np.int64).copy()
            guide_order.append({'candidate_group_index':index,'source_indices_key':key,'seg_num':int(member['seg_num'])})
        selected_frames=[]
        for group,frames in enumerate(local['top_k_frames_list']):
            rows=[]
            for frame_index,coords in zip(frames,local['top_k_coords_list'][group]):
                key='candidate_coords_'+str(group)+'_'+str(int(frame_index))
                arrays[key]=np.asarray(coords)
                rows.append({'frame_index':int(frame_index),'frame_id':self.frame_ids[int(frame_index)],'coords_key':key})
            selected_frames.append({'candidate_group_index':group,'frames':rows})
        for (f,m),vector in sorted(local['dist_cache'].items()):
            f,m=int(f),int(m);key='coverage_'+str(f)+'_'+str(m)
            vector=np.asarray(vector)
            if vector.ndim!=1 or not np.isfinite(vector).all():raise ValueError('Invalid actual coverage vector')
            arrays[key]=vector
            vectors.append({'frame_index':f,'mask_index':m,'mask_uid':self.uids[f][m],
                            'array_key':key,'zero_vector':bool(np.linalg.norm(vector)==0)})
            by_mask[(f,m)]={'participations':[],'zero_vector':bool(np.linalg.norm(vector)==0)}
        groups=[]
        for group,pairs in sorted(local['pairs_dict'].items()):
            rows=[]
            cosine=np.asarray(local['cos_sim_avg_dict'][group])
            for index,(f,m) in enumerate(pairs):
                f,m=int(f),int(m)
                row={'frame_index':f,'mask_index':m,'mask_uid':self.uids[f][m],
                     'cosine_average':float(cosine[index])}
                rows.append(row)
                by_mask[(f,m)]['participations'].append({'coarse_region_key':int(group),
                     'candidate_count':len(pairs),'singleton':len(pairs)==1,
                     'cosine_average':float(cosine[index])})
            groups.append({'coarse_region_key':int(group),'candidate_count':len(pairs),
                           'singleton':len(pairs)==1,'candidates':rows})
        path=self.out/'coverage_vectors.npz'
        with path.open('xb') as stream:np.savez_compressed(stream,**arrays)
        masks=[]
        for f,frame in enumerate(self.masks):
            for m in range(len(frame)):
                info=by_mask.get((f,m),{'participations':[],'zero_vector':None})
                score=float(result[f][m]);candidate=bool(info['participations'])
                reason=None if score!=0 else ('zero_consistency' if candidate else 'not_candidate')
                masks.append({'frame_index':f,'mask_index':m,'mask_uid':self.uids[f][m],
                              'raw_consistency':score,'fallback_applied':score==0,
                              'fallback_reason':reason,**info})
        self.coverage={'vectors_asset':_asset(path),'vectors':vectors,'coarse_groups':groups,
                       'masks':masks,'coverage_axis':axes,'candidate_guide_order':guide_order,
                       'selected_frames':selected_frames,'candidate_mask_coverage_threshold':float(local['threshold']),
                       'raw_mask_consistency':[np.asarray(x).tolist() for x in result]}
        self.state['coverage']=self.coverage

    def save_visibility(self,result):
        _,seen,weights=result
        weights=np.asarray(weights);visible=np.asarray(seen,dtype=bool)
        minimum=float('inf');maximum=float('-inf');visible_count=0;negative_count=0
        # Production maps are column-major. Reading row blocks of an N x M
        # disk map touches every frame repeatedly and causes DrvFS random I/O.
        # Aggregate the same statistics in storage order, with bounded blocks.
        axis = 1 if weights.flags.f_contiguous and not weights.flags.c_contiguous else 0
        other = weights.shape[1-axis]
        step = max(1, (4 * 1024 * 1024) // max(1, other))
        total = weights.shape[axis]
        from .progress import report
        for lo in range(0, total, step):
            hi = min(lo + step, total)
            selection = (slice(None), slice(lo, hi)) if axis == 1 else (slice(lo, hi), slice(None))
            w = np.asarray(weights[selection]); v = np.asarray(visible[selection])
            if not np.isfinite(w).all():raise ValueError('Nonfinite depth consistency weights')
            active=w[v]
            visible_count+=int(v.sum());negative_count+=int(np.count_nonzero(active<0))
            if active.size:
                minimum=min(minimum,float(active.min()));maximum=max(maximum,float(active.max()))
            report(hi, total, 'blocks', 'depth_weight_audit')
        self.visibility={'shape':list(weights.shape),'visible_count':visible_count,
            'min':minimum if visible_count else None,'max':maximum if visible_count else None,
            'negative_count':negative_count,
            'policy':'unmodified np.isclose rtol; no clamp; negative values are disclosed'}
        self.state['depth_weight_statistics']=self.visibility
        # The audit only needs scalar statistics. Drop the dense visibility maps
        # before refinement allocates its mask-consistency vectors.
        del weights, visible
        import gc
        gc.collect()

    def record_postfilter(self, owner, *, minimum=200):
        self.check_thread()
        owner=np.asarray(owner)
        if owner.shape!=(self.core.N,) or not np.issubdtype(owner.dtype,np.integer) or (owner<0).any():
            raise ValueError('Postfilter owner must be an N-row nonnegative integer vector')
        if len(self.partitions)!=3:raise ValueError('TRACE_INCOMPLETE: missing three growth partitions')
        raw=np.load(self.partitions[-1]['raw_roots']['path'],allow_pickle=False)
        from .execution_tuning import automatic, hardware, GIB
        # Independent audit from the saved roots, not the producer's remap.
        if automatic() and hardware()['available_bytes'] >= 2*GIB + 64*len(raw):
            roots, inverse, counts = np.unique(raw,return_inverse=True,return_counts=True)
            keep = counts >= minimum
            ids = np.where(keep,np.cumsum(keep),0).astype(np.int32)
            expected = ids[inverse.reshape(-1)]
        else:
            expected=np.zeros(len(raw),np.int32);next_id=1
            for root in np.unique(raw):
                members=np.flatnonzero(raw==root)
                if len(members)>=minimum:expected[members]=next_id;next_id+=1
        if not np.array_equal(owner,expected):raise ValueError('Postfilter owner differs from frozen minimum and final raw partition')
        self.postfilter={'minimum_source_points':int(minimum),'owner':self.array('final_owner.npy',owner.astype(np.int32)),
            'assigned':int(np.count_nonzero(owner)),'residual':int(np.count_nonzero(owner==0))}
        coarse=np.load(self.partitions[0]['owner']['path'],allow_pickle=False)
        pairs,counts=np.unique(np.stack([coarse,owner],axis=1),axis=0,return_counts=True)
        path=self.out/'coarse_final_counts.npz'
        with path.open('xb') as stream:np.savez_compressed(stream,row=pairs[:,0].astype(np.int64),col=pairs[:,1].astype(np.int64),data=counts.astype(np.int64))
        self.postfilter['coarse_final_counts']=_asset(path)
        self.state['postfilter']=self.postfilter

    def finish(self):
        if len(self.stages)!=2 or len(self.filters)!=2*len(self.masks) or len(self.partitions)!=3 or self.coverage is None or self.visibility is None or self.postfilter is None:
            raise ValueError('TRACE_INCOMPLETE: require two updates, two filters/frame, three growths, coverage, visibility and postfilter')
        self.state['status']='complete'
        self.state['assets']=[_asset(p) for p in sorted(self.out.iterdir()) if p.is_file()]
        _save(self.out/'trace_manifest.json',self.state)


@contextmanager
def capture_complete_mv_trace(core, mask_list, mask_uids, scores, output_dir, *, frame_ids, binding=None, utils_module=None):
    """Run unchanged core under complete v5 provenance hooks.

    Caller must record the post-min200 owner with ``record_postfilter`` before
    leaving the context. A missing trace part fails instead of publishing a
    complete manifest. Original helper/methods/profile are restored in finally.
    """
    if not _LOCK.acquire(blocking=False):raise RuntimeError('MV3DIS trace is single-process nonreentrant')
    recorder=None;patched=[];thread=threading.get_ident()
    def patch(obj,name,value):
        had=name in getattr(obj,'__dict__',{})
        previous=getattr(obj,name)
        patched.append((obj,name,had,previous));setattr(obj,name,value)
    try:
        if not mask_list or len(mask_list)!=len(mask_uids) or len(scores)!=len(mask_list) or len(frame_ids)!=len(mask_list):
            raise ValueError('Trace frame inputs must match')
        if len(set(map(str,frame_ids)))!=len(frame_ids):raise ValueError('Duplicate trace frame ID')
        nonempty_shapes=[]
        for masks in mask_list:
            # The packed reader exposes the original shape without decoding pixels.
            shape=masks.shape if hasattr(masks,'shape') else np.asarray(masks).shape
            if len(shape)!=3:
                raise ValueError('Frame masks must be KxHxW arrays')
            if len(masks):nonempty_shapes.append(shape[1:])
        if not nonempty_shapes or any(shape!=nonempty_shapes[0] for shape in nonempty_shapes):
            raise ValueError('Nonempty frame masks must share H,W')
        all_uids=[u for us in mask_uids for u in us]
        if len(set(all_uids))!=len(all_uids):raise ValueError('Globally duplicate mask UID')
        for masks,uids,q in zip(mask_list,mask_uids,scores):
            _frame_mapping(masks,np.ones(len(masks),bool) if len(masks)<=255 else np.zeros(len(masks),bool),q,uids,'validation')
            if len(masks)!=len(uids):raise ValueError('Mask/UID rows differ')
        recorder=CompleteTrace(core,mask_list,mask_uids,scores,output_dir,frame_ids,binding or {})
        recorder.out.mkdir(parents=True,exist_ok=False)
        module=utils_module or importlib.import_module('helpers.mv3dis_utils')
        original_filter=module.filter_masks
        def filter_hook(masks,weights,*args,**kwargs):
            recorder.check_thread()
            result=original_filter(masks,weights,*args,**kwargs)
            threshold=kwargs.get('overlap_threshold',args[0] if args else 0.5)
            cache=kwargs.get('overlap_cache',args[1] if len(args)>1 else None)
            recorder.save_filter(masks,weights,result,cache,threshold)
            return result
        patch(module,'filter_masks',filter_hook)
        original_update=module.update_masks
        def update_hook(masks,keeps,weights):
            recorder.check_thread()
            if len(masks)!=len(mask_list) or any(a is not b for a,b in zip(masks,mask_list)):
                raise ValueError('update_masks is not bound to original arrays')
            # Validate uint8 capacity BEFORE original helper executes.
            for m,k,w,u,f in zip(masks,keeps,weights,mask_uids,frame_ids):_frame_mapping(m,k,w,u,f)
            result=original_update(masks,keeps,weights)
            recorder.save_update(masks,keeps,weights,result)
            return result
        patch(module,'update_masks',update_hook)
        original_compute=module.compute_mask_weights
        target_code=original_compute.__code__
        def compute_hook(*args,**kwargs):
            recorder.check_thread()
            if recorder.coverage is not None:raise ValueError('Unexpected repeated consistency computation')
            previous_profile=sys.getprofile()
            if previous_profile is not None:raise RuntimeError('v5 return-frame observer requires no existing Python profiler')
            captured={}
            def profile(frame,event,arg):
                if frame.f_code is target_code and event=='return':captured.update(frame.f_locals)
            try:
                sys.setprofile(profile)
                result=original_compute(*args,**kwargs)
            finally:sys.setprofile(previous_profile)
            recorder.save_coverage(captured,result)
            return result
        patch(module,'compute_mask_weights',compute_hook)
        original_growth=core.region_growth_scannet
        def growth_hook(*args,**kwargs):
            recorder.check_thread();result=original_growth(*args,**kwargs)
            recorder.save_partition(result[0]);return result
        patch(core,'region_growth_scannet',growth_hook)
        original_visibility=core.get_points_label_seen
        def visibility_hook(*args,**kwargs):
            recorder.check_thread();result=original_visibility(*args,**kwargs)
            recorder.save_visibility(result);return result
        patch(core,'get_points_label_seen',visibility_hook)
        yield recorder
        recorder.finish()
    except Exception as error:
        if recorder is not None and recorder.out.is_dir():
            _save(recorder.out/'failure_trace.json',{**recorder.state,'status':'failed','error_type':type(error).__name__,'error':str(error)})
        raise
    finally:
        for obj,name,had,previous in reversed(patched):
            if had:setattr(obj,name,previous)
            else:delattr(obj,name)
        _LOCK.release()
