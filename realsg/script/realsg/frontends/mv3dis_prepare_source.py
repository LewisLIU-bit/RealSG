"""Build the shared measured source: depth reliability, SOR, then normals for MV3DIS."""
from pathlib import Path
import sys, json, hashlib, argparse, time, tempfile
import numpy as np
import cv2
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'realsg/script'))
from realsg.geometry import load_capture
from realsg.execution_tuning import query_workers
from realsg.visualization_bundle import write_source_visualization

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def select_frame_indices(total_frames, frame_count):
    """Choose only capture-manifest build frames, without duplicate samples."""
    if total_frames < 1:
        raise ValueError('Capture manifest has no build frames')
    if frame_count < 0:
        raise ValueError('--frame-count must be nonnegative; 0 selects all manifest build frames')
    count = total_frames if frame_count == 0 else frame_count
    if count > total_frames:
        raise ValueError(f'Requested {count} build frames, but capture manifest contains only {total_frames}')
    selected = np.floor(np.linspace(0, total_frames - 1, count)).astype(int)
    if len(np.unique(selected)) != count:
        raise ValueError('Frame selection produced duplicate source indices')
    return selected


def statistical_inliers(points, neighbors, std_ratio):
    """Global SOR with k nonself neighbors; bounded query memory, exact distances."""
    if neighbors < 1 or len(points) <= neighbors:
        raise ValueError('SOR requires 1 <= neighbors < source point count')
    if not np.isfinite(std_ratio) or std_ratio <= 0:
        raise ValueError('SOR standard-deviation ratio must be finite and positive')
    if not np.isfinite(points).all():
        raise ValueError('SOR source must contain only finite coordinates')
    tree = cKDTree(points)
    distances = np.empty(len(points), dtype=np.float64)
    from realsg.execution_tuning import automatic, hardware, GIB
    block = 16384
    if automatic() and hardware()['available_bytes'] > 2*GIB:
        block = max(block, min(65536, (64*1024**2)//(32*(neighbors+1))))
    count = query_workers(tree,points,neighbors+1,'source_sor',block=block)
    for start in range(0, len(points), block):
        stop = min(start + block, len(points))
        distance, _ = tree.query(points[start:stop], k=neighbors + 1, workers=min(count,stop-start))
        # The first zero-distance entry accounts for self, including tied duplicates.
        distances[start:stop] = distance[:, 1:].mean(axis=1)
    mean = float(distances.mean())
    std = float(distances.std(ddof=1))
    threshold = mean + std_ratio * std
    return np.flatnonzero(distances <= threshold), distances, {
        'neighbors_excluding_self': neighbors, 'std_ratio': std_ratio,
        'mean_neighbor_distance_m': mean, 'sample_std_neighbor_distance_m': std,
        'threshold_m': threshold, 'rule': 'mean_distance <= mean + std_ratio * sample_std',
        'implementation': 'scipy.cKDTree exact Euclidean queries; ddof=1',
    }



def depth_reliability_filter(raw_points, raw_frame_index, source_points, raw_to_source,
                             frame_records, intrinsics, depth_scale,
                             *, min_support=2, reprojection_px=2.5,
                             relative_depth_m=0.05, absolute_depth_m=0.12,
                             min_consistent_fraction=0.5, observed_frame_counts=None, single_observed_frame=None, visibility_mode="occlusion-aware", return_legacy=False, reference_policy=None):
    """Conservative multi-view first-surface support for fused measured points.

    A source voxel is retained when its raw observations have enough independent
    frames and its measured depth agrees with the first measured surface in the
    other available RGB-D views. Closer foreground surfaces occlude the point
    and do not cast votes. This is a geometric reliability filter, not an
    object/window classifier. It never uses color semantics or scene-graph IDs.
    """
    if visibility_mode not in {'legacy','occlusion-aware'}:raise ValueError('Invalid depth visibility mode')
    if reference_policy is not None:
        from realsg.spatial_boundary import validate_reference_votes
        validate_reference_votes(reference_policy)
        if not return_legacy:
            raise ValueError('Reference votes require the separate reference result')
    if len(source_points) == 0:
        raise ValueError('Depth reliability requires a nonempty source')
    K = np.asarray(intrinsics, np.float64)
    if K.shape != (3, 3):
        raise ValueError('Depth reliability requires a 3x3 depth intrinsics matrix')
    # The previous implementation performed a Python loop over every source
    # voxel, every raw observation, and every frame.  ARKitScenes therefore
    # turned this stage into an effectively quadratic job.  The rule is kept,
    # but the computation is now frame-batched: one first-surface image per
    # frame, followed by vectorized projection/query of all source centroids.
    poses = np.stack([np.loadtxt(row['pose']) for row in frame_records], axis=0).astype(np.float64)
    rotations = poses[:, :3, :3]
    translations = poses[:, :3, 3]
    frame_count = len(frame_records)
    first_surfaces = []
    radius = max(0, int(np.ceil(reprojection_px)))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
    for row in frame_records:
        image = cv2.imread(str(row['depth']), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 2:
            raise ValueError('Cannot read depth frame for reliability filtering')
        depth = image.astype(np.float32) / float(depth_scale)
        # cv2.erode computes the minimum over exactly the same square support
        # that the old per-point patch loop used.  Invalid depth is +inf and
        # is converted back to zero after the erosion.
        finite_depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.inf).astype(np.float32)
        surface = cv2.erode(finite_depth, kernel, borderType=cv2.BORDER_CONSTANT,
                            borderValue=float('inf'))
        surface[~np.isfinite(surface)] = 0.0
        first_surfaces.append(surface)

    source_points = np.asarray(source_points, dtype=np.float64)
    if observed_frame_counts is not None:
        observed_frames = np.asarray(observed_frame_counts, np.int32)
        single_frame = np.asarray(single_observed_frame, np.int32)
        if observed_frames.shape != (len(source_points),) or single_frame.shape != observed_frames.shape:
            raise ValueError('Observed-frame statistics differ from source domain')
    else:
        raw_frame_index = np.asarray(raw_frame_index, dtype=np.int64)
        raw_to_source = np.asarray(raw_to_source, dtype=np.int64)
        if raw_frame_index.shape != raw_to_source.shape:
            raise ValueError('Raw frame/source mappings must have the same shape')
        if np.any(raw_frame_index < 0) or np.any(raw_frame_index >= frame_count):
            raise ValueError('Raw frame indices fall outside frame_records')

        # Count distinct observed frames per source voxel without Python lists.
        pair_keys = raw_to_source * int(frame_count) + raw_frame_index
        unique_pairs = np.unique(pair_keys)
        observed_frames = np.bincount(unique_pairs // int(frame_count),
                                      minlength=len(source_points)).astype(np.int16)
        # For a voxel seen in exactly one frame, that frame is the source
        # observation and must not vote for itself.  With two or more source
        # observations, every target frame has at least one different source
        # observation, matching the original nested-loop rule.
        single_frame = np.full(len(source_points), -1, dtype=np.int64)
        single_pairs = unique_pairs[observed_frames[unique_pairs // int(frame_count)] == 1]
        if len(single_pairs):
            single_frame[single_pairs // int(frame_count)] = single_pairs % int(frame_count)
    support = np.zeros(len(source_points), dtype=np.int16)
    view_count = np.zeros(len(source_points), dtype=np.int16)
    legacy_view_count = np.zeros(len(source_points), dtype=np.int16) if return_legacy else None
    reference_support = np.zeros(len(source_points),dtype=np.int16) if reference_policy is not None else None
    agreement = np.zeros(len(source_points), dtype=np.float32)
    vote_totals = {"consistent": 0, "occluded": 0, "free_space_conflict": 0}
    # Keep batches bounded because a scene can contain millions of 1 cm voxels.
    batch_size = 65536
    from realsg.progress import report
    for start in range(0, len(source_points), batch_size):
        report(start,len(source_points),'points','depth_reliability')
        stop = min(start + batch_size, len(source_points))
        points = source_points[start:stop]
        consistent = np.zeros(len(points), dtype=np.int16)
        visible = np.zeros(len(points), dtype=np.int16)
        legacy_visible = np.zeros(len(points), dtype=np.int16) if return_legacy else None
        reference_consistent = np.zeros(len(points),dtype=np.int16) if reference_policy is not None else None
        for frame_index in range(frame_count):
            camera = (points - translations[frame_index]) @ rotations[frame_index]
            z = camera[:, 2]
            valid = z > 0
            u = np.zeros(len(points), dtype=np.int32)
            v = np.zeros(len(points), dtype=np.int32)
            positive = z > 0
            u[positive] = np.rint(K[0, 0] * camera[positive, 0] / z[positive] + K[0, 2]).astype(np.int32)
            v[positive] = np.rint(K[1, 1] * camera[positive, 1] / z[positive] + K[1, 2]).astype(np.int32)
            surface = first_surfaces[frame_index]
            h, w = surface.shape
            valid &= (u >= 0) & (v >= 0) & (u < w) & (v < h)
            valid &= (observed_frames[start:stop] >= 2) | (
                (observed_frames[start:stop] == 1) & (single_frame[start:stop] != frame_index))
            rows = np.flatnonzero(valid)
            if len(rows) == 0:
                continue
            observed = surface[v[rows], u[rows]]
            valid_depth = observed > 0
            rows = rows[valid_depth]
            if len(rows) == 0:
                continue
            observed = observed[valid_depth].astype(np.float64)
            residual = np.abs(observed - z[rows])
            tolerance = np.maximum(float(absolute_depth_m), float(relative_depth_m) * z[rows])
            # A measured foreground blocks this source point; it provides no
            # evidence against the hidden point. Only agreement or a measured
            # surface BEHIND the predicted point is an evaluable depth vote.
            occluded = observed < z[rows] - tolerance
            agrees = residual <= tolerance
            visible[rows] += ((~occluded) if visibility_mode=='occlusion-aware' else np.ones(len(rows),bool)).astype(np.int16)
            if return_legacy: legacy_visible[rows] += 1
            consistent[rows] += agrees.astype(np.int16)
            if reference_consistent is not None:
                reference_tolerance=np.maximum(reference_policy['absolute_depth_m'],
                                               reference_policy['relative_depth_m']*z[rows])
                reference_consistent[rows]+=(residual<=reference_tolerance).astype(np.int16)
            vote_totals['consistent'] += int(agrees.sum())
            vote_totals['occluded'] += int(occluded.sum())
            vote_totals['free_space_conflict'] += int((~occluded & ~agrees).sum())
        if reference_policy is not None:
            # Strict counts share the projection pass, but never replace target counts.
            reference_support[start:stop]=reference_consistent
        support[start:stop] = consistent
        view_count[start:stop] = visible
        if return_legacy: legacy_view_count[start:stop] = legacy_visible

    fraction = support.astype(np.float32) / np.maximum(1, view_count)
    agreement[:] = fraction
    keep = ((support >= int(min_support)) & (fraction >= float(min_consistent_fraction)))
    # Preserve the original conservative fallback for multiply observed voxels
    # with no evaluable alternate-view votes (missing depth or occlusion).
    # Occlusion alone must not turn multiply observed source into a rejection.
    keep |= (view_count == 0) & (observed_frames >= 2)
    record = {'schema': 'realsg_depth_reliability_v2',
        'rule': 'occlusion-aware independent-view first-surface depth agreement',
        'visibility_mode': visibility_mode,
        'occlusion_policy': 'no vote' if visibility_mode=='occlusion-aware' else 'legacy disagreement vote',
        'conflict_policy': 'observed > projected_depth + tolerance: free-space conflict',
        'observation_vote_counts': vote_totals,
        'min_independent_support': min_support,
        'min_consistent_fraction': min_consistent_fraction,
        'reprojection_px': reprojection_px,
        'relative_depth_m': relative_depth_m,
        'absolute_depth_m': absolute_depth_m,
        'input_source_points': int(len(source_points)),
        'retained_source_points': int(keep.sum()),
        'removed_source_points': int((~keep).sum()),
        'support_quantiles': np.quantile(support, [0,.25,.5,.75,1]).tolist(),
        'agreement_quantiles': np.quantile(agreement, [0,.25,.5,.75,1]).tolist(),
        'limitations': ['Conservative multi-view geometry; not a semantic window detector',
                        'No evaluable alternate-view vote retains only multiply observed voxels']}
    if return_legacy:
        legacy_fraction=support.astype(np.float32)/np.maximum(1,legacy_view_count)
        legacy_keep=(support>=int(min_support)) & (legacy_fraction>=float(min_consistent_fraction))
        legacy_keep|=(legacy_view_count==0)&(observed_frames>=2)
        legacy_record={**record,'visibility_mode':'legacy','occlusion_policy':'legacy disagreement vote',
            'retained_source_points':int(legacy_keep.sum()),'removed_source_points':int((~legacy_keep).sum()),
            'agreement_quantiles':np.quantile(legacy_fraction,[0,.25,.5,.75,1]).tolist()}
        if reference_policy is not None:
            reference_fraction=reference_support.astype(np.float32)/np.maximum(1,legacy_view_count)
            legacy_keep=((reference_support>=reference_policy['min_support']) &
                         (reference_fraction>=reference_policy['min_consistent_fraction']))
            if reference_policy['retain_unvoted']:
                legacy_keep|=(legacy_view_count==0)&(observed_frames>=2)
            legacy_record={**legacy_record,'rule':'configured strict SpatialLM reference only',
                'min_independent_support':reference_policy['min_support'],
                'min_consistent_fraction':reference_policy['min_consistent_fraction'],
                'absolute_depth_m':reference_policy['absolute_depth_m'],
                'relative_depth_m':reference_policy['relative_depth_m'],
                'retain_unvoted':reference_policy['retain_unvoted'],
                'observation_vote_counts':{'consistent':int(reference_support.sum()),
                    'nonagree_including_occluded':int(legacy_view_count.sum()-reference_support.sum())},
                'limitations':['Strict reference may remove occluded real surfaces; not a semantic noise detector'],
                'support_quantiles':np.quantile(reference_support,[0,.25,.5,.75,1]).tolist(),
                'agreement_quantiles':np.quantile(reference_fraction,[0,.25,.5,.75,1]).tolist(),
                'retained_source_points':int(legacy_keep.sum()),
                'removed_source_points':int((~legacy_keep).sum())}
        return keep,record,legacy_keep,legacy_record
    return keep,record

def compact_measurements(measurements,indices,remap,workspace,label):
    result={}
    for key,value in measurements.items():
        target=np.lib.format.open_memmap(workspace/(label+'_'+key+'.npy'),mode='w+',dtype=value.dtype,shape=(len(indices),*value.shape[1:]))
        for start in range(0,len(indices),262144):
            stop=min(start+262144,len(indices));chunk=value[indices[start:stop]]
            target[start:stop]=remap[chunk] if key=='raw_to_source' else chunk
        result[key]=target
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--frame-count',type=int,default=20,help='Uniform build-frame count; 0 uses all frames in the capture manifest')
    ap.add_argument('--voxel-m',type=float,default=0.01,help='Measured source voxel size in meters (default 0.01; 1cm)')
    ap.add_argument('--sor-neighbors',type=int,default=50,help='Default 50 nonself neighbors; 0 disables SOR')
    ap.add_argument('--sor-std-ratio',type=float,default=2.0)
    ap.add_argument('--boundary-policy',help='Frozen execution policy containing spatial_boundary; internal runner only')
    ap.add_argument('--depth-reliability',action='store_true',default=True)
    ap.add_argument('--depth-visibility-mode',choices=['legacy','occlusion-aware'],default='occlusion-aware')
    ap.add_argument('--depth-min-support',type=int,default=2)
    ap.add_argument('--depth-min-consistent-fraction',type=float,default=.5)
    ap.add_argument('--depth-absolute-m',type=float,default=.12)
    ap.add_argument('--depth-relative-m',type=float,default=.05)
    a=ap.parse_args()
    if (not np.isfinite([a.depth_absolute_m,a.depth_relative_m]).all()
            or a.depth_absolute_m<=0 or a.depth_relative_m<0
            or a.depth_min_support<1 or not 0<a.depth_min_consistent_fraction<=1):
        ap.error('Invalid depth reliability thresholds')
    if not np.isfinite(a.voxel_m) or a.voxel_m <= 0:
        ap.error('--voxel-m must be finite and positive')
    if a.sor_neighbors < 0 or not np.isfinite(a.sor_std_ratio) or a.sor_std_ratio <= 0:
        ap.error('Invalid SOR neighbor count / standard-deviation ratio')
    boundary_policy=None;mirror_policy=None
    if a.boundary_policy:
        execution_policy=json.loads(Path(a.boundary_policy).read_text())
        boundary_policy=execution_policy.get('spatial_boundary')
        mirror_policy=execution_policy.get('mirror_detection')
        if mirror_policy and mirror_policy.get('enabled'):
            from realsg.mirror_detection import verify_policy
            verify_policy(mirror_policy)
        if boundary_policy and boundary_policy.get('enabled'):
            from realsg.spatial_boundary import load_policy
            load_policy(boundary_policy)
            if a.depth_visibility_mode!='occlusion-aware':raise ValueError('Boundary target must use occlusion-aware votes')
    a.spatial_boundary=boundary_policy
    a.mirror_policy=mirror_policy
    data,jobs,kd,kc,scale=load_capture(a.manifest)
    selected=select_frame_indices(len(jobs),a.frame_count)
    if not data.get('coordinate_frame_id'):
        raise ValueError('Capture manifest needs an explicit coordinate_frame_id')
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    capture_info=Path(data['camera_info'])
    camera_metadata={}
    for line in capture_info.read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1);camera_metadata[k.strip()]=v.strip()
    for key in ('m_calibrationColorExtrinsic','m_calibrationDepthExtrinsic'):
        matrix=np.fromstring(camera_metadata[key],sep=' ').reshape(4,4)
        if not np.allclose(matrix,np.eye(4)):
            raise ValueError('This first adapter requires explicitly identity camera extrinsics')
    frames=[jobs[i] for i in selected]
    policy={'frame_selection':'all capture-manifest build frames' if a.frame_count == 0 else f'floor(linspace(0,{len(jobs)-1},{len(selected)})) on capture-manifest build frames',
            'requested_frame_count':a.frame_count,'available_build_frames':len(jobs),'selected_frame_count':len(selected),
            'holdout_policy':'only frames explicitly listed in capture manifest; no additional raw frames',
            'raw_stride':1,'max_depth_m':0,'voxel_m':a.voxel_m,'voxel_origin':'world zero',
            'voxel_representative':'centroid','rgb_sampling':'Kd->Kc identity extrinsic, floor',
            'length_unit':'m','pose':'camera_to_world','normal_radius_m':0.10,'normal_max_nn':30,
            'no_GT_no_v19':True,
            'depth_reliability':{'visibility_mode':a.depth_visibility_mode,'enabled':True,'min_support':a.depth_min_support,'min_consistent_fraction':a.depth_min_consistent_fraction,
                                  'absolute_depth_m':a.depth_absolute_m,'relative_depth_m':a.depth_relative_m},
            'sor':{'enabled':a.sor_neighbors > 0,'neighbors':a.sor_neighbors,'std_ratio':a.sor_std_ratio}}
    if boundary_policy:policy['spatial_boundary']=boundary_policy
    if mirror_policy:policy['mirror_detection']=mirror_policy
    # Persist the policy before inspecting any segmentation output.
    policy_text=json.dumps(policy,indent=2)+'\n'
    policy_file=out/'frozen_input_policy.json'
    if policy_file.exists() and policy_file.read_text()!=policy_text:raise ValueError('Failed source retry policy differs')
    policy_file.write_text(policy_text)
    # Disk-backed raw arrays and per-frame voxel reduction bound RAM independently
    # of raw frame count. Temporary storage is never part of delivered products.
    temporary = tempfile.TemporaryDirectory(prefix='source_fusion_temporary_',dir=out)
    try:
        build_source(a,data,jobs,kd,kc,scale,selected,frames,policy,out,capture_info,Path(temporary.name))
    finally:
        temporary.cleanup()


def build_source(a,data,jobs,kd,kc,scale,selected,frames,policy,out,capture_info,workspace):
    assets=[];frame_records=[];mirror_record=None
    mirror_policy=getattr(a,'mirror_policy',None)
    if mirror_policy and mirror_policy.get('enabled'):
        from realsg.mirror_detection import prepare_mirror_depth
        clean,mirror_record,mirror_assets=prepare_mirror_depth(frames,kd,kc,scale,out/'mirror_detection',mirror_policy)
        assets+=mirror_assets
        # Preserve raw inputs; only this run's frame records cite cleaned copies.
        original_frames=frames
        frames=[{**job,'depth':clean.get(i,job['depth'])} for i,job in enumerate(frames)]
        for i in clean:
            original=original_frames[i]['depth'];assets.append({'path':str(original),'sha256':sha(original)})
    lengths=[]
    for job in frames:
        dep=cv2.imread(str(job['depth']),cv2.IMREAD_UNCHANGED)
        v,u=np.mgrid[:dep.shape[0],:dep.shape[1]]
        ur=(u-kd[0,2])*kc[0,0]/kd[0,0]+kc[0,2]
        vr=(v-kd[1,2])*kc[1,1]/kd[1,1]+kc[1,2]
        rgb=cv2.imread(str(job['rgb']))
        lengths.append(int(((dep>0)&(ur>=0)&(vr>=0)&(ur<rgb.shape[1])&(vr<rgb.shape[0])).sum()))
    total=sum(lengths)
    def disk(name,dtype,shape):
        return np.lib.format.open_memmap(workspace/(name+'.npy'),mode='w+',dtype=dtype,shape=shape)
    measurements={name:disk(name,dtype,(total,*tail)) for name,dtype,tail in [
        ('points',np.float32,(3,)),('colors',np.uint8,(3,)),('frame_index',np.int16,()),
        ('depth_uv',np.int16,(2,)),('rgb_uv',np.int16,(2,)),('raw_to_source',np.int32,())]}
    raw_keys=disk('voxel_keys',np.int64,(total,))
    keys=np.empty(0,np.int64);counts=np.empty(0,np.int64)
    sums=np.empty((0,3),np.float64);color_sums=sums.copy()
    observed_frames=np.empty(0,np.int32);single_frame=np.empty(0,np.int32)
    offset=1<<20;cursor=0
    from realsg.progress import report
    for fi,job in enumerate(frames):
        report(fi,len(frames),'frames','depth_fusion')
        rgb=cv2.cvtColor(cv2.imread(str(job['rgb'])),cv2.COLOR_BGR2RGB)
        dep=cv2.imread(str(job['depth']),cv2.IMREAD_UNCHANGED);pose=np.loadtxt(job['pose'])
        v,u=np.mgrid[:dep.shape[0],:dep.shape[1]];z=dep.astype(float)/scale
        ur=(u-kd[0,2])*kc[0,0]/kd[0,0]+kc[0,2]
        vr=(v-kd[1,2])*kc[1,1]/kd[1,1]+kc[1,2]
        valid=(z>0)&(ur>=0)&(vr>=0)&(ur<rgb.shape[1])&(vr<rgb.shape[0])
        camera=np.column_stack([(u[valid]-kd[0,2])*z[valid]/kd[0,0],(v[valid]-kd[1,2])*z[valid]/kd[1,1],z[valid]])
        xyz=camera@pose[:3,:3].T+pose[:3,3]
        cu=ur[valid].astype(int);cv=vr[valid].astype(int);cols=rgb[cv,cu]
        vox=np.floor(xyz/a.voxel_m).astype(np.int64)+offset
        if np.any(vox<0) or np.any(vox>=2*offset):raise ValueError('Voxel coordinates exceed signed 21-bit fusion domain')
        packed=(vox[:,0]<<42)|(vox[:,1]<<21)|vox[:,2]
        local,inverse=np.unique(packed,return_inverse=True);lc=np.bincount(inverse)
        ls=np.column_stack([np.bincount(inverse,weights=xyz[:,k]) for k in range(3)])
        cs=np.column_stack([np.bincount(inverse,weights=cols[:,k]) for k in range(3)])
        merged=np.union1d(keys,local);old=np.searchsorted(merged,keys);new=np.searchsorted(merged,local)
        def expand(value):
            result=np.zeros((len(merged),*value.shape[1:]),value.dtype);result[old]=value;return result
        counts=expand(counts);counts[new]+=lc
        sums=expand(sums);sums[new]+=ls
        color_sums=expand(color_sums);color_sums[new]+=cs
        observed_frames=expand(observed_frames);observed_frames[new]+=1
        single_frame=expand(single_frame);single_frame[new]=fi
        keys=merged
        end=cursor+len(xyz)
        for name,value in [('points',xyz),('colors',cols),('frame_index',np.full(len(xyz),fi,np.int16)),('depth_uv',np.column_stack([u[valid],v[valid]])),('rgb_uv',np.column_stack([cu,cv]))]:measurements[name][cursor:end]=value
        raw_keys[cursor:end]=packed;cursor=end
        rec={'frame_id':job['frame_id'],'source_index':int(selected[fi]),'rgb_shape':list(rgb.shape),'depth_shape':list(dep.shape)}
        for name in ('rgb','depth','pose'):
            rec[name]=str(job[name]);assets.append({'path':str(job[name]),'sha256':sha(job[name])})
        frame_records.append(rec)
        if (fi+1)%50==0:print(json.dumps({'fusion_frames':fi+1,'total_frames':len(frames),'source_voxels':len(keys)}),flush=True)
    points=(sums/counts[:,None]).astype(np.float32)
    cols=np.rint(color_sums/counts[:,None]).clip(0,255).astype(np.uint8)
    del sums,color_sums
    for start in range(0,total,262144):
        stop=min(start+262144,total);measurements['raw_to_source'][start:stop]=np.searchsorted(keys,raw_keys[start:stop])
    del keys,raw_keys
    raw=measurements['points'];inverse=measurements['raw_to_source']
    raw_valid_count = len(raw)
    unfiltered_count = len(points)
    reliability_record = None
    sor_record = {'enabled':False}
    boundary_record=None
    boundary_policy=getattr(a,'spatial_boundary',None)
    boundary_enabled=bool(boundary_policy and boundary_policy.get('enabled'))
    if a.depth_reliability:
        depth_result = depth_reliability_filter(
            None, None, points, None,
            frame_records, kd, scale, min_support=a.depth_min_support,
            min_consistent_fraction=a.depth_min_consistent_fraction,
            absolute_depth_m=a.depth_absolute_m,relative_depth_m=a.depth_relative_m,
            observed_frame_counts=observed_frames,single_observed_frame=single_frame,visibility_mode=a.depth_visibility_mode,return_legacy=boundary_enabled,
            reference_policy=boundary_policy.get('reference_depth_reliability') if boundary_enabled else None)
        keep,reliability_record=depth_result[:2]
        if boundary_enabled:
            legacy_keep,legacy_record=depth_result[2:]
            legacy_points,legacy_colors=points[legacy_keep],cols[legacy_keep]
            legacy_sor={'enabled':False}
            if a.sor_neighbors:
                rows,_,statistics=statistical_inliers(legacy_points,a.sor_neighbors,a.sor_std_ratio)
                legacy_sor={**statistics,'enabled':True,'input_points':len(legacy_points),'retained_points':len(rows)}
                legacy_points,legacy_colors=legacy_points[rows],legacy_colors[rows]
            if len(legacy_points)<2:
                raise ValueError('Strict SpatialLM reference retained fewer than two points; no silent relaxation')
            from realsg.spatial_boundary import predict_boundary
            print(json.dumps({'source_step':'legacy_boundary_prediction','reference_points':len(legacy_points)}),flush=True)
            boundary,boundary_record=predict_boundary(legacy_points,legacy_colors,boundary_policy,out/'spatial_boundary',workspace,data['coordinate_frame_id'])
            boundary_record.update(reference_depth_reliability=legacy_record,reference_sor=legacy_sor)
            del legacy_points,legacy_colors,legacy_keep,depth_result
        if int(keep.sum()) < 2:
            raise ValueError('Depth reliability retained fewer than two source points')
        remap = np.full(len(points), -1, dtype=np.int32); remap[keep] = np.arange(int(keep.sum()), dtype=np.int32)
        raw_keep = np.flatnonzero(remap[inverse] >= 0)
        measurements = compact_measurements(measurements,raw_keep,remap,workspace,'reliable')
        points, cols, counts = points[keep], cols[keep], counts[keep]
        reliability_record.update({'selection': 'source rows retained in original order', 'raw_valid_after': int(len(raw_keep)),
            'removed_raw_rows': int(len(raw) - len(raw_keep))})
    if a.sor_neighbors:
        sor_input_count=len(points);sor_raw_input_count=len(measurements["points"])
        from realsg.progress import report
        report(0,1,'operation','SOR',force=True)
        keep, distances, statistics = statistical_inliers(points, a.sor_neighbors, a.sor_std_ratio)
        report(1,1,'operation','SOR',force=True)
        if len(keep) < 2:
            raise ValueError('SOR retained fewer than two source points')
        np.savez_compressed(out/'unfiltered_geometry.npz', points=points, colors=cols,
                            voxel_count=counts.astype(np.int32))
        remap = np.full(len(points), -1, dtype=np.int32)
        remap[keep] = np.arange(len(keep), dtype=np.int32)
        # ``inverse`` belongs to the pre-reliability voxel domain.  After the
        # reliability subset is applied, the authoritative raw-row mapping is
        # the remapped array stored in ``measurements``.
        current_raw_to_source = measurements['raw_to_source']
        raw_keep = np.flatnonzero(remap[current_raw_to_source] >= 0)
        np.savez_compressed(out/'sor_selection.npz', kept_source_rows=keep,
                            kept_raw_rows=raw_keep, mean_neighbor_distance_m=distances)
        measurements = compact_measurements(measurements,raw_keep,remap,workspace,'sor')
        points, cols, counts = points[keep], cols[keep], counts[keep]
        sor_record = {**statistics, 'enabled':True, 'input_points':sor_input_count,
            'retained_points':len(points), 'removed_points':sor_input_count-len(points),
            'raw_valid_before':sor_raw_input_count, 'raw_valid_after':len(raw_keep),
            'unfiltered_geometry':{'path':str(out/'unfiltered_geometry.npz'),
                                   'sha256':sha(out/'unfiltered_geometry.npz')},
            'selection':{'path':str(out/'sor_selection.npz'),'sha256':sha(out/'sor_selection.npz')},
            'coordinates_colors':'unchanged subset in original order',
            'reference':'https://pointclouds.org/documentation/tutorials/statistical_outlier.html'}
        (out/'sor_filter.json').write_text(json.dumps(sor_record,indent=2)+'\n')
        assets += [sor_record['unfiltered_geometry'], sor_record['selection'],
                   {'path':str(out/'sor_filter.json'),'sha256':sha(out/'sor_filter.json')}]
    if boundary_enabled and boundary is not None:
        from realsg.spatial_boundary import boundary_keep
        input_points=len(points);input_raw=len(measurements['points'])
        keep=boundary_keep(points,boundary)
        if keep.sum()<2:raise ValueError('Spatial boundary retained fewer than two source points')
        remap=np.full(len(points),-1,np.int32);remap[keep]=np.arange(int(keep.sum()),dtype=np.int32)
        raw_keep=np.flatnonzero(remap[measurements['raw_to_source']]>=0)
        measurements=compact_measurements(measurements,raw_keep,remap,workspace,'boundary')
        points,cols,counts=points[keep],cols[keep],counts[keep]
        boundary_record.update(applied=True,input_points=input_points,retained_points=len(points),
            removed_points=input_points-len(points),raw_valid_before=input_raw,raw_valid_after=len(raw_keep),
            selection='unchanged subset in original source row order')
        boundary_path=out/'spatial_boundary/crop_receipt.json'
        boundary_path.parent.mkdir(parents=True,exist_ok=True)
        boundary_path.write_text(json.dumps(boundary_record,indent=2)+'\n')
        assets.append({'path':str(boundary_path),'sha256':sha(boundary_path)})
        print(json.dumps({'source_step':'spatial_boundary_crop','input_points':input_points,'retained_points':len(points),'removed_points':input_points-len(points),'margin_m':boundary['margin_m']}),flush=True)
    elif boundary_enabled:
        boundary_record.update(applied=False,input_points=len(points),retained_points=len(points),
            removed_points=0,raw_valid_before=len(measurements['points']),
            raw_valid_after=len(measurements['points']),
            selection='identity; invalid SpatialLM boundary never crops measured source')
        boundary_path=out/'spatial_boundary/crop_receipt.json'
        boundary_path.parent.mkdir(parents=True,exist_ok=True)
        boundary_path.write_text(json.dumps(boundary_record,indent=2)+'\n')
        assets.append({'path':str(boundary_path),'sha256':sha(boundary_path)})
        print(json.dumps({'source_step':'spatial_boundary_crop','status':'skipped_invalid_prediction',
            'input_points':len(points),'retained_points':len(points),'removed_points':0,
            'reason':boundary_record.get('validation_error','no valid closed boundary after bounded retries')}),flush=True)
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(points);cloud.colors=o3d.utility.Vector3dVector(cols.astype(float)/255)
    from realsg.progress import report
    report(0,1,'operation','normal_estimation',force=True)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.10,max_nn=30))
    # Local normal sign does not carry camera orientation; methods use abs normal agreement.
    report(1,1,'operation','normal_estimation',force=True)
    normals=np.asarray(cloud.normals).astype(np.float32)
    np.savez_compressed(out/'source_geometry.npz',points=points,colors=cols,normals=normals,voxel_count=counts.astype(np.int32))
    np.savez_compressed(out/'raw_measurements.npz',**measurements)
    assets.append({'path':str(Path(a.manifest).resolve()),'sha256':sha(a.manifest)})
    assets.append({'path':str(capture_info),'sha256':sha(capture_info)})
    m={'schema':'realsg_shared_geometry_v1','dataset':data['dataset'],'scan_id':data['scene_id'],
       'run_id':out.parent.name,'length_unit':'m','coordinate_frame':data['coordinate_frame_id'],
       'source_geometry':{'path':str(out/'source_geometry.npz'),'sha256':sha(out/'source_geometry.npz')},
       'raw_measurements':{'path':str(out/'raw_measurements.npz'),'sha256':sha(out/'raw_measurements.npz')},
       'source_assets':assets,'frames':frame_records,'intrinsics_depth':kd.tolist(),'intrinsics_rgb':kc.tolist(),
       'depth_scale':scale,'depth_type':'axial_z','policy':policy,'counts':{'raw_valid':len(measurements['points']),'raw_valid_before_sor':raw_valid_count,'source_voxels_before_sor':unfiltered_count,'source_voxels':len(points),'available_build_frames':len(jobs),'selected_frames':len(frames)},
       'depth_reliability':reliability_record,
       'sor_filter':sor_record,'spatial_boundary':boundary_record,'mirror_detection':mirror_record,
       'mapping_semantics':'raw_to_source exact measurement membership; source centroids/projected observations approximate',
       'camera_extrinsics':'source metadata color/depth extrinsics both identity, explicitly checked',
       'builder':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)},
       'GT_used':False,'v19_used':False}
    (out/'source_manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    write_source_visualization(out/'source_geometry.npz', out, source_manifest=out/'source_manifest.json')
    print(json.dumps({'manifest':str(out/'source_manifest.json'),'counts':m['counts'],'frames':[r['frame_id'] for r in frame_records]}))

if __name__=='__main__':main()
