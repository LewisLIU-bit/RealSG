"""Build a shared, label-free measured source for A2 frontend trials."""
from pathlib import Path
import sys, json, hashlib, argparse, time
import numpy as np
import cv2
import open3d as o3d

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'scannet/script'))
from realsg.geometry import load_capture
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


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--frame-count',type=int,default=20,help='Uniform build-frame count; 0 uses all frames in the capture manifest')
    ap.add_argument('--voxel-m',type=float,default=0.01,help='Measured source voxel size in meters (default 0.01; 1cm)')
    a=ap.parse_args()
    if not np.isfinite(a.voxel_m) or a.voxel_m <= 0:
        ap.error('--voxel-m must be finite and positive')
    data,jobs,kd,kc,scale=load_capture(a.manifest)
    selected=select_frame_indices(len(jobs),a.frame_count)
    if not data.get('coordinate_frame_id'):
        raise ValueError('Capture manifest needs an explicit coordinate_frame_id')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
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
            'no_GT_no_v19':True}
    # Persist the policy before inspecting any segmentation output.
    (out/'frozen_input_policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    xyz=[];colors=[];frame_ids=[];depth_uv=[];rgb_uv=[];assets=[];frame_records=[]
    for fi,job in enumerate(frames):
        rgb=cv2.cvtColor(cv2.imread(str(job['rgb'])),cv2.COLOR_BGR2RGB)
        dep=cv2.imread(str(job['depth']),cv2.IMREAD_UNCHANGED);pose=np.loadtxt(job['pose'])
        v,u=np.mgrid[:dep.shape[0],:dep.shape[1]];z=dep.astype(float)/scale
        ur=(u-kd[0,2])*kc[0,0]/kd[0,0]+kc[0,2]
        vr=(v-kd[1,2])*kc[1,1]/kd[1,1]+kc[1,2]
        valid=(z>0)&(ur>=0)&(vr>=0)&(ur<rgb.shape[1])&(vr<rgb.shape[0])
        x=(u[valid]-kd[0,2])*z[valid]/kd[0,0];y=(v[valid]-kd[1,2])*z[valid]/kd[1,1]
        camera=np.column_stack([x,y,z[valid]])
        p=camera@pose[:3,:3].T+pose[:3,3]
        cu=ur[valid].astype(int);cv=vr[valid].astype(int)
        xyz.append(p);colors.append(rgb[cv,cu]);frame_ids.append(np.full(len(p),fi,np.int16))
        depth_uv.append(np.column_stack([u[valid],v[valid]]).astype(np.int16));rgb_uv.append(np.column_stack([cu,cv]).astype(np.int16))
        rec={'frame_id':job['frame_id'],'source_index':int(selected[fi])}
        for key in ('rgb','depth','pose'):
            pth=job[key];rec[key]=str(pth);assets.append({'path':str(pth),'sha256':sha(pth)})
        rec.update(rgb_shape=list(rgb.shape),depth_shape=list(dep.shape));frame_records.append(rec)
    raw=np.concatenate(xyz);raw_rgb=np.concatenate(colors)
    vox=np.floor(raw/a.voxel_m).astype(np.int64)
    _,inverse=np.unique(vox,axis=0,return_inverse=True);counts=np.bincount(inverse)
    points=np.column_stack([np.bincount(inverse,weights=raw[:,k])/counts for k in range(3)]).astype(np.float32)
    cols=np.rint(np.column_stack([np.bincount(inverse,weights=raw_rgb[:,k])/counts for k in range(3)])).clip(0,255).astype(np.uint8)
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(points);cloud.colors=o3d.utility.Vector3dVector(cols.astype(float)/255)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.10,max_nn=30))
    # Local normal sign does not carry camera orientation; methods use abs normal agreement.
    normals=np.asarray(cloud.normals).astype(np.float32)
    np.savez_compressed(out/'source_geometry.npz',points=points,colors=cols,normals=normals,voxel_count=counts.astype(np.int32))
    np.savez_compressed(out/'raw_measurements.npz',points=raw.astype(np.float32),colors=raw_rgb,
        frame_index=np.concatenate(frame_ids),depth_uv=np.concatenate(depth_uv),rgb_uv=np.concatenate(rgb_uv),raw_to_source=inverse.astype(np.int32))
    assets.append({'path':str(Path(a.manifest).resolve()),'sha256':sha(a.manifest)})
    assets.append({'path':str(capture_info),'sha256':sha(capture_info)})
    m={'schema':'realsg_shared_geometry_v1','dataset':data['dataset'],'scan_id':data['scene_id'],
       'run_id':out.parent.name,'length_unit':'m','coordinate_frame':data['coordinate_frame_id'],
       'source_geometry':{'path':str(out/'source_geometry.npz'),'sha256':sha(out/'source_geometry.npz')},
       'raw_measurements':{'path':str(out/'raw_measurements.npz'),'sha256':sha(out/'raw_measurements.npz')},
       'source_assets':assets,'frames':frame_records,'intrinsics_depth':kd.tolist(),'intrinsics_rgb':kc.tolist(),
       'depth_scale':scale,'depth_type':'axial_z','policy':policy,'counts':{'raw_valid':len(raw),'source_voxels':len(points),'available_build_frames':len(jobs),'selected_frames':len(frames)},
       'mapping_semantics':'raw_to_source exact measurement membership; source centroids/projected observations approximate',
       'camera_extrinsics':'source metadata color/depth extrinsics both identity, explicitly checked',
       'builder':{'path':str(Path(__file__).resolve()),'sha256':sha(__file__)},
       'GT_used':False,'v19_used':False}
    (out/'source_manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    write_source_visualization(out/'source_geometry.npz', out, source_manifest=out/'source_manifest.json')
    print(json.dumps({'manifest':str(out/'source_manifest.json'),'counts':m['counts'],'frames':[r['frame_id'] for r in frame_records]}))

if __name__=='__main__':main()
