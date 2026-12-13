"""SpatialLM closed horizontal perimeters and measured-source cropping."""
from pathlib import Path
import json
import subprocess
import numpy as np
from .spatial_layout import sha256, save_json
from .deployment import configuration

CONFIG = configuration('spatial_boundary')


def frozen_policy():
    cfg = json.loads(CONFIG.read_text())
    model_identity = Path(cfg['model_path']) / 'model_identity.json'
    return {'schema':'realsg_spatial_boundary_policy_v1', 'enabled':True,
            'reference_visibility_mode':'legacy', 'target_visibility_mode':'occlusion-aware',
            'reference_depth_reliability':cfg['reference_depth_reliability'],
            'margin_m':cfg['margin_m'], 'vertical_crop':False,
            'config':{'path':str(CONFIG),'sha256':sha256(CONFIG)},
            'model_identity':{'path':str(model_identity),'sha256':sha256(model_identity)}}


def load_policy(policy):
    for key in ('config','model_identity'):
        if sha256(policy[key]['path']) != policy[key]['sha256']:
            raise ValueError('Frozen spatial boundary asset changed: '+key)
    cfg=json.loads(Path(policy['config']['path']).read_text())
    if cfg['margin_m'] != policy['margin_m'] or policy.get('vertical_crop') is not False:
        raise ValueError('Spatial boundary policy/config mismatch')
    reference=policy.get('reference_depth_reliability')
    if reference is not None:
        if reference!=cfg.get('reference_depth_reliability'):
            raise ValueError('Frozen SpatialLM reference vote policy/config mismatch')
        validate_reference_votes(reference)
    return cfg


def validate_reference_votes(reference):
    if set(reference)!={'visibility_mode','min_support','min_consistent_fraction',
                         'absolute_depth_m','relative_depth_m','retain_unvoted'}:
        raise ValueError('Incomplete SpatialLM reference vote policy')
    if reference['visibility_mode']!='legacy' or not isinstance(reference['retain_unvoted'],bool):
        raise ValueError('SpatialLM reference requires legacy visibility and explicit unvoted policy')
    support=reference['min_support']
    if isinstance(support,bool) or not isinstance(support,int) or support<2:
        raise ValueError('SpatialLM reference needs at least two supporting frames')
    f,a,r=(reference[k] for k in ('min_consistent_fraction','absolute_depth_m','relative_depth_m'))
    if not np.isfinite([f,a,r]).all() or not .5<=f<=1 or not 0<a<=.12 or not 0<=r<=.05:
        raise ValueError('Invalid strict SpatialLM reference vote thresholds')


def verify_model(cfg):
    root=Path(cfg['model_path'])
    identity=json.loads((root/'model_identity.json').read_text())
    if identity['revision'] != cfg['model_revision'] or identity['repository'] != cfg['model_repository']:
        raise ValueError('SpatialLM model identity mismatch')
    for row in identity['files']:
        path=root/row['path']
        if path.stat().st_size != row['bytes'] or sha256(path) != row['sha256']:
            raise ValueError('SpatialLM model file changed: '+row['path'])
    revision=subprocess.check_output(['git','-C',cfg['repository'],'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',cfg['repository'],'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision != cfg['repository_revision'] or dirty:
        raise ValueError('SpatialLM upstream source differs from frozen revision')


def boundary_from_layout(layout, margin_m=.20):
    if not np.isfinite(margin_m) or margin_m < 0:
        raise ValueError('Invalid boundary margin')
    if not layout.get('generation_complete') or layout.get('parse_errors'):
        raise ValueError('Incomplete or invalid SpatialLM architecture')
    R=np.asarray(layout['world_to_aligned']['rotation'],float)
    if R.shape!=(3,3) or not np.isfinite(R).all() or not np.allclose(R@R.T,np.eye(3),atol=1e-8) or np.linalg.det(R)<.99999:
        raise ValueError('Invalid boundary rotation')
    vertices=[];edges=[];adj={}
    def vertex(x):
        x=np.asarray(x,float)[:2]
        if not np.isfinite(x).all():raise ValueError('Nonfinite wall endpoint')
        matches=[i for i,v in enumerate(vertices) if np.linalg.norm(v-x)<=1e-6]
        if len(matches)>1:raise ValueError('Ambiguous wall endpoint')
        if matches:return matches[0]
        vertices.append(x);return len(vertices)-1
    for wall in layout['entities']:
        if wall['kind']!='wall':continue
        a,b=vertex(wall['a_aligned']),vertex(wall['b_aligned'])
        if a==b or tuple(sorted((a,b))) in edges:raise ValueError('Degenerate/duplicate wall')
        edges.append(tuple(sorted((a,b))))
        adj.setdefault(a,[]).append(b);adj.setdefault(b,[]).append(a)
    if len(edges)<3 or any(len(v)!=2 for v in adj.values()):
        raise ValueError('Wall perimeter is open or branched; no invented closure')
    # Closed wall cycles may be concave. Crossing/touching nonincident edges fail.
    def cross(a,b,c):
        u,v=b-a,c-a
        return float(u[0]*v[1]-u[1]*v[0])
    for i,(a,b) in enumerate(edges):
        A,B=vertices[a],vertices[b]
        for c,d in edges[i+1:]:
            if {a,b}&{c,d}:continue
            C,D=vertices[c],vertices[d]
            if np.any(np.maximum(np.minimum(A,B),np.minimum(C,D)) > np.minimum(np.maximum(A,B),np.maximum(C,D))+1e-9):continue
            if cross(A,B,C)*cross(A,B,D)<=1e-12 and cross(C,D,A)*cross(C,D,B)<=1e-12:
                raise ValueError('Crossing or overlapping predicted wall edges')
    unused=set(adj);polygons=[]
    while unused:
        start=min(unused);previous=None;current=start;ring=[]
        while True:
            if current not in unused:raise ValueError('Invalid repeated wall vertex')
            unused.remove(current);ring.append(vertices[current].tolist())
            options=adj[current];nxt=options[0] if options[0]!=previous else options[1]
            previous,current=current,nxt
            if current==start:break
        p=np.asarray(ring)
        area=abs(float(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))/2)
        if len(ring)<3 or area<1e-6:raise ValueError('Empty wall perimeter')
        polygons.append(ring)
    return {'schema':'realsg_horizontal_boundary_v1','rotation':R.tolist(),
            'polygons_aligned_xy':polygons,'margin_m':float(margin_m),
            'vertical_crop':False,'endpoint_snap_tolerance_m':1e-6,
            'opening_policy':'doors/windows do not create perimeter holes',
            'rule':'inside polygon union or Euclidean distance to union <= margin'}


def validate_layout_candidate(layout, margin_m=.20):
    """Accept only complete predictions whose wall graph forms valid cycles."""
    if layout.get('parse_errors'):
        raise ValueError('SpatialLM parse errors: '+str(len(layout['parse_errors'])))
    if not layout.get('generation_complete'):
        raise ValueError('SpatialLM generation is incomplete')
    return boundary_from_layout(layout,margin_m)


def select_boundary_candidate(candidates, margin_m=.20, max_attempts=3):
    """Select the first complete, parse-clean prediction with a valid perimeter.

    Invalid candidates are audit-only. No endpoints are invented, snapped or
    bridged, and the last invalid candidate never becomes a crop boundary.
    """
    if not 1 <= len(candidates) <= max_attempts:
        raise ValueError('Unexpected SpatialLM boundary attempt count')
    attempts=[]
    for index,candidate in enumerate(candidates,1):
        layout=candidate['layout'];generation=candidate['generation']
        try:
            boundary=validate_layout_candidate(layout,margin_m)
            attempts.append({'attempt':index,'seed':generation['seed'],'valid':True,
                             'parse_error_count':len(layout.get('parse_errors',[])),
                             'generated_tokens':generation['generated_tokens']})
            return layout,boundary,{'status':'boundary_validated','applied':True,
                                    'attempt_count':index,'attempts':attempts}
        except ValueError as exc:
            attempts.append({'attempt':index,'seed':generation['seed'],'valid':False,
                             'parse_error_count':len(layout.get('parse_errors',[])),
                             'generated_tokens':generation['generated_tokens'],
                             'rejection_reason':str(exc)})
    return candidates[-1]['layout'],None,{'status':'fallback_uncropped','applied':False,
        'reason':'spatial_boundary_not_validated','attempt_count':len(candidates),
        'validation_error':attempts[-1]['rejection_reason'],
        'attempts':attempts,
        'fallback':'retain depth/SOR filtered source without SpatialLM crop'}


def boundary_keep(points, boundary):
    points=np.asarray(points)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Boundary crop expects finite XYZ')
    R=np.asarray(boundary['rotation']);margin=float(boundary['margin_m'])
    result=np.zeros(len(points),bool)
    for start in range(0,len(points),65536):
        q=(points[start:start+65536].astype(float)@R.T)[:,:2]
        keep=np.zeros(len(q),bool)
        for ring in boundary['polygons_aligned_xy']:
            p=np.asarray(ring,float);inside=np.zeros(len(q),bool);near=np.zeros(len(q),bool)
            for A,B in zip(p,np.roll(p,-1,axis=0)):
                delta=B-A;length=float(delta@delta)
                t=np.clip((q-A)@delta/length,0,1)
                near|=np.sum((q-(A+t[:,None]*delta))**2,axis=1)<=(margin+1e-9)**2
                if B[1]!=A[1]:
                    crossing=((A[1]>q[:,1])!=(B[1]>q[:,1])) & (q[:,0]<(B[0]-A[0])*(q[:,1]-A[1])/(B[1]-A[1])+A[0])
                    inside^=crossing
            keep|=inside|near
        result[start:start+len(q)]=keep
    return result


def predict_boundary(points,colors,policy,out,workspace,coordinate_frame):
    """Only the legacy reference copy enters the independent model process."""
    import open3d as o3d
    cfg=load_policy(policy);out=Path(out);out.mkdir(exist_ok=True)
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(float)))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.10,max_nn=30))
    geometry=Path(workspace)/'legacy_boundary_geometry.npz'
    np.savez_compressed(geometry,points=points,colors=colors,normals=np.asarray(cloud.normals).astype(np.float32))
    manifest=Path(workspace)/'legacy_boundary_manifest.json'
    save_json(manifest,{'source_geometry':{'path':str(geometry),'sha256':sha256(geometry)},'coordinate_frame':coordinate_frame})
    worker=Path(__file__).parent/'stages/spatial_layout_prediction.py'
    subprocess.run([cfg['python'],str(worker),'--source-manifest',str(manifest),
                    '--config',policy['config']['path'],'--output',str(out)],check=True)
    layout=json.loads((out/'layout.json').read_text())
    generation=json.loads((out/'generation.json').read_text())
    boundary=layout.get('validated_boundary')
    status=layout.get('boundary_validation',{})
    layout={k:v for k,v in layout.items() if k not in {'validated_boundary','boundary_validation'}}
    if status.get('applied') is not True:boundary=None
    record={'schema':'realsg_spatial_boundary_crop_v1',**status,'boundary':boundary,
            'reference_points':len(points),'reference_geometry_sha256':sha256(geometry),
            'model_revision':cfg['model_revision'],'repository_revision':cfg['repository_revision'],
            'layout_sha256':sha256(out/'layout.json'),'policy':policy,
            'prediction':layout,'binding':json.loads((out/'input_binding.json').read_text()),
            'generation':generation}
    # The per-point model copy is working data, never a final asset.
    (out/'model_input.npy').unlink()
    return boundary,record


def archival_evidence(value):
    """Historical hashes remain provenance, not live dependencies on deleted work."""
    if isinstance(value,dict):
        result={k:archival_evidence(v) for k,v in value.items()}
        if isinstance(result.get('path'),str) and result.get('sha256'):
            result['recorded_path_at_build']=result.pop('path')
            result['recorded_sha256']=result.pop('sha256')
        return result
    if isinstance(value,list):return [archival_evidence(v) for v in value]
    return value
