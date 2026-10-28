import json,hashlib
from pathlib import Path
import cv2,numpy as np,open3d as o3d
from scipy.spatial import cKDTree
import sys
sys.path.insert(0,'/home/lewisliu/RealSG/scannet/script')
from prepare_arkitscenes import trajectory_matrix
raw=Path('/home/lewisliu/datasets/arkitscenes/raw/Training/47333462')
base=Path('/home/lewisliu/datasets/scannet-sg-input/arkitscenes/47333462')
out=Path('/home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462')
m=json.loads((base/'manifest.json').read_text());d=json.loads((base/'input_diagnostics.json').read_text())
rows=np.loadtxt(raw/'lowres_wide.traj')
frames=[]
for p in sorted((raw/'lowres_depth').glob('*.png')):
    stamp=p.stem.split('_',1)[1];ts=float(stamp);i=int(np.abs(rows[:,0]-ts).argmin())
    intr=raw/'lowres_wide_intrinsics'/(p.stem+'.pincam');rgb=raw/'lowres_wide'/p.name
    if abs(rows[i,0]-ts)<=.005 and intr.exists() and rgb.exists():frames.append((ts,p,intr,trajectory_matrix(rows[i])))
frames.sort()
pairs=[]
for i in np.rint(np.linspace(0,len(frames)-2,32)).astype(int):
    a,b=frames[i],frames[i+1]
    if not 0 < b[0]-a[0] <= .2:continue
    za=cv2.imread(str(a[1]),-1)/1000.;zb=cv2.imread(str(b[1]),-1)/1000.
    ka,kb=np.loadtxt(a[2]),np.loadtxt(b[2]);v,u=np.mgrid[0:za.shape[0]:3,0:za.shape[1]:3]
    z=za[v,u];pts=np.c_[(u.ravel()-ka[4])*z.ravel()/ka[2],(v.ravel()-ka[5])*z.ravel()/ka[3],z.ravel()]
    good=z.ravel()>0;pts=pts[good];world=pts@a[3][:3,:3].T+a[3][:3,3]
    cam=(world-b[3][:3,3])@b[3][:3,:3];safe=np.maximum(cam[:,2],1e-8)
    uv=np.rint(cam[:,:2]/safe[:,None]*kb[2:4]+kb[4:6]).astype(int)
    ok=(cam[:,2]>0)&(uv[:,0]>0)&(uv[:,0]<zb.shape[1]-1)&(uv[:,1]>0)&(uv[:,1]<zb.shape[0]-1)
    c,uv=cam[ok],uv[ok];observed=zb[uv[:,1],uv[:,0]];valid=observed>0
    # Exclude observed discontinuities from smooth-surface consistency summary.
    dil=cv2.dilate(zb,np.ones((3,3)));ero=cv2.erode(zb,np.ones((3,3)))
    smooth=(dil-ero)[uv[:,1],uv[:,0]]<.1
    residual=c[:,2]-observed;r=residual[valid & smooth]
    pairs.append({'source_timestamp':a[0],'target_timestamp':b[0],'delta_seconds':b[0]-a[0],
        'smooth_valid_comparisons':len(r),'median_abs_z_residual_m':float(np.median(np.abs(r))) if len(r) else None,
        'p90_abs_z_residual_m':float(np.quantile(np.abs(r),.9)) if len(r) else None,
        'abs_z_over_5cm_fraction':float(np.mean(np.abs(r)>.05)) if len(r) else None})
points,colors=[],[]
for frame in m['frames']:
    vals=np.loadtxt(frame['source_intrinsics']);rgb=cv2.imread(frame['source_rgb']);depth=cv2.imread(frame['source_depth'],-1)/1000.;pose=np.loadtxt(base/frame['pose'])
    v,u=np.mgrid[0:depth.shape[0]:2,0:depth.shape[1]:2];z=depth[v,u];valid=z>0
    p=np.c_[(u[valid]-vals[4])*z[valid]/vals[2],(v[valid]-vals[5])*z[valid]/vals[3],z[valid]]
    points.append(p@pose[:3,:3].T+pose[:3,3]);colors.append(rgb[v[valid],u[valid]][:,::-1]/255.)
pc=o3d.geometry.PointCloud();pc.points=o3d.utility.Vector3dVector(np.vstack(points));pc.colors=o3d.utility.Vector3dVector(np.vstack(colors));pc=pc.voxel_down_sample(.01)
o3d.io.write_point_cloud(str(out/'observed_scene_rgb.ply'),pc)
f=d['frames'];k=np.array([x['source_intrinsics'] for x in f])
summary={'scope':'one RAW consumer capture; consistency residuals are not pose ground truth',
    'source_depth_frames':len(list((raw/'lowres_depth').glob('*.png'))),'eligible':m['sampling']['eligible_count'],'used':len(f),
    'valid_depth_fraction_mean':float(np.mean([x['source_valid_depth_fraction'] for x in f])),
    'low_confidence_fraction_valid_mean':float(np.mean([x['source_low_confidence_fraction_valid'] for x in f])),
    'high_confidence_fraction_valid_mean':float(np.mean([x['source_high_confidence_fraction_valid'] for x in f])),
    'fx_range':k[:,2].tolist() and [float(k[:,2].min()),float(k[:,2].max())],
    'fy_range':[float(k[:,3].min()),float(k[:,3].max())],
    'maximum_pose_timestamp_delta_seconds':max(x['pose_delta_seconds'] for x in m['frames']),
    'minimum_rectification_valid_fraction':min(x['rectification_valid_fraction'] for x in f),
    'adjacent_pair_rule':'32 equally spaced adjacent eligible pairs <=0.2 sec; stride3; 3x3 depth range<0.1m; no correspondence optimization',
    'pairs':pairs,'median_of_pair_median_abs_z_residual_m':float(np.median([p['median_abs_z_residual_m'] for p in pairs])),
    'raw_color_point_count':len(pc.points),'new_repair_applied':False,'labels_used':False,
    'important_limit':'Residual mixes sensor depth, trajectory, quantization, occlusion, rolling exposure and imperfect correspondences; cannot attribute all to pose or infer global drift.'}
(out/'input_quality_receipt.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='pairs'},indent=2))
