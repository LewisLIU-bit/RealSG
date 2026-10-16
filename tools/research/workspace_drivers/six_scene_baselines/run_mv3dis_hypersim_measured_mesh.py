"""MV3DIS native core on fixed RGB-D reconstructed meshes and official geometric superpoints."""
import argparse,datetime,fcntl,hashlib,importlib.util,json,os,shutil,subprocess,sys,traceback
from pathlib import Path
WORK=Path(__file__).resolve().parent
REPO=Path('/home/lewisliu/PartAware-SG')
SOURCE=WORK/'baseline_sources/MV3DIS-3f1b7023c45c6d08dedbf9db3201e2f0620378c0'
SERVICE=WORK/'six_scene_runtime/mv3dis_hypersim_measured_mesh_v1'
BASE=Path('/home/lewisliu/baselines/mv3dis_hypersim_measured_mesh_v1')
OLD_INPUT=Path('/home/lewisliu/baselines/mv3dis_hypersim_inputs')
SEG_SOURCE=Path('/home/lewisliu/ScanNet/Segmentator')
PY='/home/lewisliu/baselines/mv3dis-env/bin/python'
EVAL_PY='/home/lewisliu/miniconda3/envs/scannet-sg/bin/python'
SCENES=('ai_005_001','ai_008_005','ai_010_003')
PARAMS=dict(voxel_length_m=.04,sdf_trunc_m=.16,depth_trunc_m=65.536,volume_unit_resolution=16,depth_sampling_stride=4,
            segmentator_k=.01,segmentator_min_vertices=20)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def prepare(scene):
    import cv2,numpy as np,open3d as o3d,torch
    sys.path[:0]=[str(REPO/'scannet/script')]
    from partaware.geometry import load_capture
    from plyfile import PlyData
    declaration=json.loads((SERVICE/'frozen_spec.json').read_text());assert declaration['parameters']==PARAMS
    row=next(r for r in declaration['inputs'] if r['scene']==scene)
    manifest=Path(row['manifest']);assert sha(manifest)==row['manifest_sha256']
    data,jobs,kd,kc,scale=load_capture(manifest)
    assert data['scene_id']==scene and 'ground_truth_source' not in data and scale==1000 and np.array_equal(kd,kc)
    assert len(jobs)==row['frames']
    out=SERVICE/scene
    native=BASE/'images'/scene
    for name in ['color','depth','pose','intrinsic']:(native/name).mkdir(parents=True)
    source_cache=Path(row['frontend_cache']);assert sha(source_cache)==row['frontend_sha256']
    original=torch.load(source_cache,map_location='cpu',weights_only=False)
    adapted={str(int(k)):v for k,v in original.items()}
    assert len(adapted)==len(original)==len(jobs)
    mask_path=BASE/'masks/2d_pth_score'/(scene+'.pth');mask_path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(adapted,mask_path)
    roundtrip=torch.load(mask_path,map_location='cpu',weights_only=False)
    for key,v in original.items():
        other=roundtrip[str(int(key))];assert v['masks']==other['masks']
        assert torch.equal(torch.as_tensor(v['conf']),torch.as_tensor(other['conf']))
        assert torch.equal(torch.as_tensor(v['score']),torch.as_tensor(other['score']))
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=PARAMS['voxel_length_m'],sdf_trunc=PARAMS['sdf_trunc_m'],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,volume_unit_resolution=16,depth_sampling_stride=4)
    records=[]
    for i,job in enumerate(jobs):
        name=f'{i:06d}'
        for field,folder,suffix in [('rgb','color','.jpg'),('depth','depth','.png'),('pose','pose','.txt')]:
            source=Path(job[field]);target=native/folder/(name+suffix);target.symlink_to(source)
            assert sha(source)==sha(target)
        rgb=cv2.cvtColor(cv2.imread(str(job['rgb'])),cv2.COLOR_BGR2RGB)
        depth=cv2.imread(str(job['depth']),cv2.IMREAD_UNCHANGED)
        assert depth.dtype==np.uint16 and rgb.shape[:2]==depth.shape
        pose=np.loadtxt(job['pose']);assert np.isfinite(pose).all() and np.allclose(pose[3],[0,0,0,1])
        h,w=depth.shape
        intrinsic=o3d.camera.PinholeCameraIntrinsic(w,h,kd[0,0],kd[1,1],kd[0,2],kd[1,2])
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb),o3d.geometry.Image(depth),
            depth_scale=scale,depth_trunc=PARAMS['depth_trunc_m'],convert_rgb_to_intensity=False)
        # load_capture poses are camera-to-world; Open3D integrate expects world-to-camera.
        volume.integrate(rgbd,intrinsic,np.linalg.inv(pose))
        records.append(dict(index=i,frame_id=job['frame_id'],**{key+'_sha256':sha(job[key]) for key in ['rgb','depth','pose']}))
        save(out/'geometry_progress.json',dict(state='integrating_fixed_RGBD',frames_done=i+1,frames_total=len(jobs),updated_at_utc=now()))
    mesh=volume.extract_triangle_mesh()
    assert len(mesh.vertices)>0 and len(mesh.triangles)>0 and np.isfinite(np.asarray(mesh.vertices)).all()
    # Remove only zero-area/duplicate reconstruction elements before freezing vertex order.
    mesh.remove_duplicated_vertices();mesh.remove_duplicated_triangles();mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    geom=BASE/'dataset/scans'/scene;geom.mkdir(parents=True)
    ply=geom/(scene+'_vh_clean_2.ply')
    assert o3d.io.write_triangle_mesh(str(ply),mesh,write_ascii=False)
    disk=PlyData.read(ply);vertices=np.column_stack([disk['vertex'].data[a] for a in ['x','y','z']]).astype(np.float32)
    assert len(vertices)==len(mesh.vertices)
    points=BASE/'points'/scene;points.mkdir(parents=True)
    np.savetxt(points/'points.pts',vertices)
    assert np.array_equal(np.loadtxt(points/'points.pts').astype(np.float32),vertices)
    for name in ['intrinsic_color.txt','intrinsic_depth.txt']:
        matrix=np.eye(4);matrix[:3,:3]=kd;np.savetxt(native/'intrinsic'/name,matrix)
    # Author executable defaults: purely geometric normals, no semantic or instance labels.
    with (out/'superpoints.log').open('x') as log:
        p=subprocess.run([str(BASE/'segmentator/segmentator'),str(ply),'0.01','20'],stdout=log,stderr=subprocess.STDOUT)
    (out/'superpoints.exit').write_text(str(p.returncode)+'\n');assert p.returncode==0
    seg=ply.with_suffix('.0.010000.segs.json')
    labels=np.asarray(json.loads(seg.read_text())['segIndices']);assert len(labels)==len(vertices)
    num=len(np.unique(labels));n=len(vertices);m=len(jobs)
    estimate=n*m*48+num*num*40+2*1024**3
    save(out/'input_completion.json',dict(complete=True,scene=scene,frames=m,vertices=n,triangles=len(mesh.triangles),superpoints=num,
        geometry_kind='RGB-D TSDF reconstruction from only fixed measured depth/pose; surface interpolation, no amodal completion or GT mesh',
        parameters=PARAMS,manifest_sha256=sha(manifest),input_records=records,mesh_path=str(ply),mesh_sha256=sha(ply),
        points_path=str(points/'points.pts'),points_sha256=sha(points/'points.pts'),superpoints_path=str(seg),superpoints_sha256=sha(seg),
        frontend_original_sha256=sha(source_cache),adapted_cache_sha256=sha(mask_path),mask_conf_score_values_unchanged=True,
        estimated_native_RAM_bytes=estimate,GT_in_preparation=False,API_calls=0,model_frontend_reruns=0,
        full_official_paper_reproduction=False,open3d_version=o3d.__version__))
    assert estimate<12*1024**3,'Native whole-scene arrays exceed declared 12GiB RAM guard; preserve prepared geometry and stop rather than OOM/tune'
    print('MEASURED_MESH_READY',scene,n,num,estimate,flush=True)
def evaluate(scene):
    import numpy as np,torch
    completion=json.loads((SERVICE/scene/'input_completion.json').read_text())
    points=Path(completion['points_path']);assert sha(points)==completion['points_sha256']
    xyz=np.loadtxt(points).astype(np.float32)
    pred=BASE/'outputs'/scene/'final'/(scene+'.pth');before=sha(pred)
    values=torch.load(pred,map_location='cpu',weights_only=False)
    decoder=module('native_rle_decoder',SOURCE/'evaluation/eval_class_agnostic_scannet200.py')
    bounds=[]
    for rle in values['ins']:
        mask=decoder.decode_mask(rle).astype(bool);assert len(mask)==len(xyz)
        bounds.append((xyz[mask].min(0),xyz[mask].max(0)) if mask.any() else (np.zeros(3),np.zeros(3)))
    sys.path.insert(0,str(REPO/'scannet/script'))
    from evaluate_hypersim import average_precision,box_overlap
    gt_path=WORK/'six_scene_runtime/esam'/scene/'independent_evaluation.json'
    gt=json.loads(gt_path.read_text())['ground_truth_objects']
    matrix=np.array([[box_overlap(np.asarray(g['bounds']),b)[0] for g in gt] for b in bounds]).reshape(len(bounds),len(gt))
    scores=np.ones(len(bounds))
    metrics={name:float(average_precision(matrix,scores,threshold,strict=False)) for name,threshold in [('AP25',.25),('AP50',.5)]}
    metrics['AP']=float(np.mean([average_precision(matrix,scores,float(t),strict=False) for t in np.arange(.5,1,.05)]))
    assert sha(pred)==before
    save(SERVICE/scene/'evaluation.json',dict(complete=True,scene=scene,metrics=metrics,predictions=len(bounds),eligible_GT=len(gt),
        protocol='strict_geometry_box_0.50_0.95; >=; native strict=False',native_constant_confidence=1.,
        prediction_path=str(pred),prediction_sha256=before,mesh_sha256=completion['mesh_sha256'],superpoints_sha256=completion['superpoints_sha256'],
        independent_GT_receipt_sha256=sha(gt_path),GT_in_construction=False,full_official_paper_reproduction=False,
        variant='Unmodified native MV3DIS + official frontend cache + measured RGB-D TSDF/official ScanNet superpoint input adapter',
        box_source='AABB of all native exported predicted mesh masks; no added NMS/filter or learned/amodal box head'))
    print('MV3DIS_HYPERSIM_AP',scene,metrics,flush=True)
def main():
    SERVICE.mkdir(parents=True,exist_ok=True)
    lock=(SERVICE/'service.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (SERVICE/'frozen_spec.json').exists() and not BASE.exists(),'Existing declaration/output: inspect, do not repeat'
    frontend=json.loads((WORK/'six_scene_runtime/mv3dis_hypersim_frontend_v1/service_status.json').read_text())
    assert frontend['state']=='frontend_complete_3D_pending'
    inputs=[]
    validation=json.loads((WORK/'hypersim_transfer_inputs/validation_recovery_v2/receipt.json').read_text())
    for scene in SCENES:
        f=next(r for r in frontend['scenes'] if r['scene']==scene)
        assert sha(f['path'])==f['sha256']
        v=next(r for r in validation['scenes'] if r['scene']==scene)
        manifest=Path('/home/lewisliu/datasets/scannet-sg-input/hypersim')/(scene+'_v3/inference_manifest.json')
        assert sha(manifest)==v['inference_manifest_sha256']
        inputs.append(dict(scene=scene,frames=v['frames'],manifest=str(manifest),manifest_sha256=sha(manifest),frontend_cache=f['path'],frontend_sha256=f['sha256']))
    sources={str(p.relative_to(SOURCE)):sha(p) for p in sorted(SOURCE.rglob('*.py'))}
    seg_sources={name:sha(SEG_SOURCE/name) for name in ['segmentator.cpp','tinyply.cpp','tinyply.h','tiny_obj_loader.h']}
    save(SERVICE/'frozen_spec.json',dict(schema='eviscene.MV3DIS_measured_mesh_adapter.v1',created_at_utc=now(),
        supervisor_sha256=sha(__file__),source_files=sources,segmentator_sources=seg_sources,parameters=PARAMS,inputs=inputs,
        scope='All three preregistered Hypersim scenes with one uniform measured reconstruction adapter, frozen before new 3D predictions/AP',
        native_model_and_geometry_thresholds_unchanged=True,GT_in_construction=False,training=False,API_calls=0,
        source_qualification='Author native MV3DIS core; domain mesh preparation is an explicit adaptation, not official paper reproduction',
        max_native_RAM_estimate_bytes=12*1024**3))
    BASE.mkdir();build=BASE/'segmentator';build.mkdir()
    for name in seg_sources:shutil.copyfile(SEG_SOURCE/name,build/name)
    with (SERVICE/'segmentator_build.log').open('x') as log:
        p=subprocess.run(['g++','-std=c++11','-O2','-o',str(build/'segmentator'),str(build/'segmentator.cpp'),str(build/'tinyply.cpp')],stdout=log,stderr=subprocess.STDOUT)
    (SERVICE/'segmentator_build.exit').write_text(str(p.returncode)+'\n');assert p.returncode==0
    save(SERVICE/'segmentator_build.json',dict(complete=True,binary_sha256=sha(build/'segmentator'),sources=seg_sources,official_source_bytes_unchanged=True))
    meta=BASE/'dataset/meta_data';meta.mkdir(parents=True);(meta/'scannetv2_train.txt').write_text('');(meta/'scannetv2_val.txt').write_text('\n'.join(SCENES)+'\n')
    state=dict(state='measured_mesh_and_native_core',pid=os.getpid(),scenes=[],started_at_utc=now())
    (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
    def update():state['updated_at_utc']=now();save(SERVICE/'service_status.json',state)
    update();env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONHASHSEED='0')
    try:
        for scene in SCENES:
            out=SERVICE/scene;out.mkdir();row=dict(scene=scene,state='measured_TSDF_reconstruction');state['scenes'].append(row);update()
            with (out/'preparation.log').open('x') as log:
                p=subprocess.run([PY,str(Path(__file__).resolve()),'--prepare',scene],env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'preparation.exit').write_text(str(p.returncode)+'\n')
            if p.returncode:row.update(state='preparation_failed_preserved',exit_code=p.returncode);update();continue
            row['state']='waiting_shared_GPU';update()
            with Path('/home/lewisliu/.cache/partaware-sg/gpu.lock').open('a+') as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX);row['state']='native_MV3DIS_3D_inference';update()
                cwd=out/'native_cwd';cwd.mkdir()
                cmd=[PY,str(SOURCE/'mv3dis_main.py'),'--base_dir',str(BASE/'dataset'),'--scans_dir',str(BASE/'dataset'),
                    '--points_path',str(BASE/'points'),'--sam2d_path',str(BASE/'masks'),'--data2d_path',str(BASE/'images'),
                    '--scene_id',scene,'--view_freq','1','--eval_dir',str(BASE/'outputs'/scene)]
                save(out/'native_command.json',dict(command=cmd,cwd=str(cwd)))
                with (out/'construction.log').open('x') as log:p=subprocess.run(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'construction.exit').write_text(str(p.returncode)+'\n')
            if p.returncode:row.update(state='native_failed_preserved',exit_code=p.returncode);update();continue
            row['state']='independent_evaluation';update()
            with (out/'evaluation.log').open('x') as log:p=subprocess.run([EVAL_PY,str(Path(__file__).resolve()),'--evaluate',scene],env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'evaluation.exit').write_text(str(p.returncode)+'\n')
            if p.returncode:row.update(state='evaluation_failed_preserved',exit_code=p.returncode)
            else:
                e=json.loads((out/'evaluation.json').read_text());row.update(state='complete',metrics=e['metrics'],evaluation_sha256=sha(out/'evaluation.json'),predictions=e['predictions'])
            update()
        assert sources=={str(p.relative_to(SOURCE)):sha(p) for p in sorted(SOURCE.rglob('*.py'))}
        ok=all(r['state']=='complete' for r in state['scenes']) and len(state['scenes'])==3
        state['state']='complete' if ok else 'completed_with_failures'
        if ok:state['hypersim_mean']={m:sum(r['metrics'][m] for r in state['scenes'])/3 for m in ['AP25','AP50','AP']}
        state.update(native_source_unchanged=True,GT_in_construction=False,API_calls=0,training=False,full_official_paper_reproduction=False)
    except Exception as e:
        state.update(state='failed_preserved',failure=dict(type=type(e).__name__,message=str(e)))
        (SERVICE/'traceback.log').write_text(traceback.format_exc())
    finally:update();(SERVICE/'service.exit').write_text('0\n' if state['state']=='complete' else '1\n')
    return 0 if state['state']=='complete' else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',choices=SCENES);p.add_argument('--evaluate',choices=SCENES);a=p.parse_args()
    if a.prepare:prepare(a.prepare)
    elif a.evaluate:evaluate(a.evaluate)
    else:raise SystemExit(main())
