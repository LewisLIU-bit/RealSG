"""DAM mirror proposals with finite-plane, independent-view depth rejection.

DINOv2/DPT source and mirror-trained weights are pinned external assets. The
geometry verification below is RealSG policy, not an upstream DAM algorithm.
"""
from __future__ import annotations
import hashlib, json, math, sys
from pathlib import Path
import cv2
import numpy as np
from .deployment import installed_path

MODEL_ROOT = installed_path('mirror_root', '/home/lewisliu/models/mirror/DAM')
WEIGHT_SHA = '57aab9a1a879aa151def349de42d32928e681a3a95cc9dd1cbde59ffe8b48135'
REVISION = '3197663779617b4e0e3ca6bb7f53d50a778a770f'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def frozen_policy():
    weight=MODEL_ROOT/'latest.pth';source=installed_path('mirror_source', MODEL_ROOT/'source')
    if sha(weight)!=WEIGHT_SHA:raise ValueError('DAM checkpoint checksum differs')
    files=sorted(source.rglob('*.py'))
    return {'schema':'realsg_dam_finite_mirror_v1','enabled':True,
        'checkpoint':{'path':str(weight),'sha256':WEIGHT_SHA},
        'source_revision':REVISION,'source_root':str(source),
        'source_assets':[{'path':str(p),'sha256':sha(p)} for p in files],
        'input_size':518,'confidence':.90,'minimum_pixels':64,
        'plane_tolerance_m':.025,'plane_match_m':.05,'plane_match_degrees':10.,
        'minimum_baseline_m':.15,'minimum_rotation_degrees':10.,
        'minimum_plane_support':40,'minimum_ring_inlier_fraction':.65,
        'minimum_cross_mask_fraction':.60,'behind_plane_m':.08,
        'preprocessing':'square bilinear 518; ImageNet normalization; upstream dataset.transform absent, exact training transform not supplied',
        'physical_plane_source':'surrounding depth ring only; never reflected interior depth',
        'removal':'two independent finite-mask ray supports and measured depth behind verified physical plane'}


def verify_policy(policy):
    if policy.get('schema')!='realsg_dam_finite_mirror_v1':raise ValueError('Unknown mirror policy')
    for a in [policy['checkpoint'],*policy['source_assets']]:
        if sha(a['path'])!=a['sha256']:raise ValueError('Changed mirror model asset: '+a['path'])
    if policy['checkpoint']['sha256']!=WEIGHT_SHA:raise ValueError('Unexpected DAM weights')


class Detector:
    def __init__(self,policy):
        import torch
        verify_policy(policy)
        sys.path.insert(0,policy['source_root'])
        from model.semseg.dpt import DPT
        self.torch=torch;self.policy=policy
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.model=DPT(encoder_size='small',features=64,out_channels=[48,96,192,384],nclass=2)
        state=torch.load(policy['checkpoint']['path'],map_location='cpu',weights_only=True)['model']
        self.model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
        self.model=self.model.eval().to(self.device)
        self.mean=torch.tensor([.485,.456,.406],device=self.device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=self.device)[None,:,None,None]

    def __call__(self,rgb):
        torch=self.torch;n=self.policy['input_size']
        im=cv2.resize(rgb,(n,n),interpolation=cv2.INTER_LINEAR)
        x=torch.from_numpy(im.copy()).permute(2,0,1)[None].to(self.device).float()/255
        with torch.inference_mode():prob=self.model((x-self.mean)/self.std).softmax(1)[0,1].cpu().numpy()
        if not np.isfinite(prob).all():raise ValueError('DAM returned nonfinite probabilities')
        return cv2.resize(prob,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR)


def camera_points(uv,z,k):
    return np.column_stack([(uv[:,0]-k[0,2])*z/k[0,0],(uv[:,1]-k[1,2])*z/k[1,1],z])


def fit_plane(mask,depth,k,scale,pose,policy):
    ring=cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)&~mask
    yy,xx=np.nonzero(ring&(depth>0))
    if len(xx)<policy['minimum_plane_support']:return None
    step=max(1,len(xx)//2000);yy,xx=yy[::step],xx[::step]
    pts=camera_points(np.column_stack([xx,yy]),depth[yy,xx]/scale,k)
    rng=np.random.default_rng(0);best=np.zeros(len(pts),bool)
    for _ in range(96):
        a,b,c=pts[rng.choice(len(pts),3,replace=False)]
        normal=np.cross(b-a,c-a);length=np.linalg.norm(normal)
        if length<1e-8:continue
        normal/=length;hit=np.abs((pts-a)@normal)<=policy['plane_tolerance_m']
        if hit.sum()>best.sum():best=hit
    if best.sum()<policy['minimum_plane_support'] or best.mean()<policy['minimum_ring_inlier_fraction']:return None
    center=pts[best].mean(0);_,_,v=np.linalg.svd(pts[best]-center,full_matrices=False);normal=v[-1]
    if normal@center>0:normal=-normal
    # Require actual surrounding support, rather than a single edge at a different depth.
    mx,my=np.nonzero(mask);cx=float(my.mean());cy=float(mx.mean())
    quadrants=(xx[best]>=cx).astype(int)+2*(yy[best]>=cy).astype(int)
    if len(np.unique(quadrants))<3:return None
    world_normal=pose[:3,:3]@normal;world_center=pose[:3,:3]@center+pose[:3,3]
    return {'normal':world_normal,'offset':float(-world_normal@world_center),'center':world_center,
        'ring_points':int(best.sum()),'ring_inlier_fraction':float(best.mean())}


def intersections(uv,k,pose,plane):
    rays=camera_points(uv,np.ones(len(uv)),k)@pose[:3,:3].T
    den=rays@plane['normal'];numer=-(pose[:3,3]@plane['normal']+plane['offset'])
    z=np.divide(numer,den,out=np.full(len(uv),np.nan),where=np.abs(den)>1e-6)
    return pose[:3,3]+rays*z[:,None],z


def projected_inside(world,other,k):
    cam=(world-other['pose'][:3,3])@other['pose'][:3,:3]
    z=cam[:,2];valid=np.isfinite(cam).all(1)&(z>0)
    uv=np.zeros((len(cam),2),int)
    uv[valid]=np.rint(cam[valid,:2]/z[valid,None]*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]).astype(int)
    h,w=other['mask'].shape
    valid &= (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    ids=np.flatnonzero(valid);valid[ids]=other['mask'][uv[ids,1],uv[ids,0]]
    return valid


def independent(a,b,policy):
    baseline=np.linalg.norm(a['pose'][:3,3]-b['pose'][:3,3])
    r=a['pose'][:3,:3].T@b['pose'][:3,:3]
    angle=math.degrees(math.acos(float(np.clip((np.trace(r)-1)/2,-1,1))))
    return baseline>=policy['minimum_baseline_m'] or angle>=policy['minimum_rotation_degrees']


def verify_candidates(candidates,k,policy):
    for a in candidates:a['verified_with']=[]
    for i,a in enumerate(candidates):
        for j in range(i):
            b=candidates[j]
            if a['frame_index']==b['frame_index'] or not independent(a,b,policy):continue
            dot=float(a['plane']['normal']@b['plane']['normal']);sign=1 if dot>=0 else -1
            if abs(dot)<math.cos(math.radians(policy['plane_match_degrees'])):continue
            if abs(a['plane']['offset']-sign*b['plane']['offset'])>policy['plane_match_m']:continue
            ok=True
            for src,dst in [(a,b),(b,a)]:
                y,x=np.nonzero(src['mask']);step=max(1,len(x)//256)
                world,z=intersections(np.column_stack([x[::step],y[::step]]),k,src['pose'],src['plane'])
                if np.mean(projected_inside(world,dst,k)&(z>0))<policy['minimum_cross_mask_fraction']:ok=False;break
            if ok:a['verified_with'].append(j);b['verified_with'].append(i)
    return candidates


def rejection_mask(candidate,candidates,depth,k,scale,policy):
    rejected=np.zeros(depth.shape,bool)
    if not candidate['verified_with']:return rejected
    y,x=np.nonzero(candidate['mask']&(depth>0))
    uv=np.column_stack([x,y]);world,z=intersections(uv,k,candidate['pose'],candidate['plane'])
    hit=np.isfinite(z)&(z>0)&(depth[y,x]/scale>z+policy['behind_plane_m'])
    cross=np.zeros(len(y),bool)
    for j in candidate['verified_with']:cross|=projected_inside(world,candidates[j],k)
    rejected[y,x]=hit&cross
    return rejected


def prepare_mirror_depth(frames,kd,kc,scale,out,policy):
    from .progress import report
    verify_policy(policy);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    detector=Detector(policy);candidates=[];records=[];assets=[]
    for i,job in enumerate(frames):
        report(i,len(frames),'frames','mirror_detection')
        rgb=cv2.cvtColor(cv2.imread(str(job['rgb'])),cv2.COLOR_BGR2RGB)
        depth=cv2.imread(str(job['depth']),cv2.IMREAD_UNCHANGED);pose=np.loadtxt(job['pose'])
        prob=detector(rgb);mask=prob>=policy['confidence']
        # Intrinsic-only RGB->depth mapping; canonical adapter verifies identity extrinsics.
        y,x=np.mgrid[:depth.shape[0],:depth.shape[1]]
        u=np.rint((x-kd[0,2])*kc[0,0]/kd[0,0]+kc[0,2]).astype(int)
        v=np.rint((y-kd[1,2])*kc[1,1]/kd[1,1]+kc[1,2]).astype(int)
        valid=(u>=0)&(v>=0)&(u<mask.shape[1])&(v<mask.shape[0]);mapped=np.zeros(depth.shape,np.uint8);mapped[valid]=mask[v[valid],u[valid]]
        n,labels,stats,_=cv2.connectedComponentsWithStats(mapped,8)
        count=0
        for label in range(1,n):
            if stats[label,cv2.CC_STAT_AREA]<policy['minimum_pixels']:continue
            component=labels==label;plane=fit_plane(component,depth,kd,scale,pose,policy)
            if plane is None:continue
            core=cv2.erode(component.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            if not core.any():continue
            candidates.append({'frame_index':i,'frame_id':str(job['frame_id']),'mask':core,'pose':pose,'plane':plane});count+=1
        path=out/(f'{i:06d}_mask.png');cv2.imwrite(str(path),mapped*255)
        assets.append({'path':str(path),'sha256':sha(path)})
        records.append({'frame_id':str(job['frame_id']),'candidate_planes':count,'mask_pixels':int(mapped.sum()),'mask':assets[-1]})
    report(len(frames),len(frames),'frames','mirror_detection',force=True)
    del detector
    import torch,gc
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    verify_candidates(candidates,kd,policy)
    byframe={};removed=0
    for i,job in enumerate(frames):
        report(i,len(frames),'frames','mirror_geometry')
        local=[c for c in candidates if c['frame_index']==i and c['verified_with']]
        if not local:continue
        depth=cv2.imread(str(job['depth']),cv2.IMREAD_UNCHANGED);reject=np.zeros(depth.shape,bool)
        for c in local:reject|=rejection_mask(c,candidates,depth,kd,scale,policy)
        if not reject.any():continue
        clean=depth.copy();clean[reject]=0;path=out/(f'{i:06d}_depth.png')
        if not cv2.imwrite(str(path),clean):raise IOError('Failed mirror-cleaned depth write')
        byframe[i]=path;removed+=int(reject.sum());records[i]['removed_depth_pixels']=int(reject.sum())
        assets.append({'path':str(path),'sha256':sha(path)})
    report(len(frames),len(frames),'frames','mirror_geometry',force=True)
    receipt={'schema':'realsg_mirror_receipt_v1','policy':policy,'frames':records,
        'candidate_planes':len(candidates),'verified_planes':sum(bool(c['verified_with']) for c in candidates),
        'changed_frames':len(byframe),'removed_depth_observations':removed,
        'no_verified_reflection_identity':not bool(byframe),'GT_used':False,
        'planes':[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in c['plane'].items()}|
            {'frame_id':c['frame_id'],'verified_with':c['verified_with']} for c in candidates]}
    path=out/'receipt.json';path.write_text(json.dumps(receipt,indent=2)+'\n')
    assets.append({'path':str(path),'sha256':sha(path)})
    return byframe,receipt,assets
