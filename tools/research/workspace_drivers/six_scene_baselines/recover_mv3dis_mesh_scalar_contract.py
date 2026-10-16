"""Reuse completed TSDF meshes, encode native float32 PLY, then native MV3DIS and fixed AP."""
import fcntl,importlib.util,json,os,subprocess,sys,traceback
from pathlib import Path
import run_mv3dis_hypersim_measured_mesh as old
WORK=Path(__file__).resolve().parent
SERVICE=WORK/'six_scene_runtime/mv3dis_hypersim_mesh_scalar_recovery'
BASE=Path('/home/lewisliu/baselines/mv3dis_hypersim_mesh_scalar_recovery')
def prepare(scene):
    import numpy as np
    from plyfile import PlyData,PlyElement
    original=old.BASE/'dataset/scans'/scene/(scene+'_vh_clean_2.ply')
    data=PlyData.read(original);n=len(data['vertex'].data)
    vertex=np.empty(n,dtype=[(a,'f4') for a in ['x','y','z']])
    for a in ['x','y','z']:vertex[a]=data['vertex'].data[a].astype(np.float32)
    faces=np.stack(data['face'].data['vertex_indices']).astype(np.int32)
    face=np.empty(len(faces),dtype=[('vertex_indices','i4',(3,))]);face['vertex_indices']=faces
    target=BASE/'dataset/scans'/scene/(scene+'_vh_clean_2.ply');target.parent.mkdir(parents=True)
    PlyData([PlyElement.describe(vertex,'vertex'),PlyElement.describe(face,'face')],text=False,byte_order='<').write(target)
    xyz=np.column_stack([vertex[a] for a in ['x','y','z']])
    points=old.BASE/'points'/scene/'points.pts'
    assert np.array_equal(xyz,np.loadtxt(points).astype(np.float32)),'Float conversion must equal already frozen native points exactly'
    loaded=PlyData.read(target);assert np.array_equal(np.stack(loaded['face'].data['vertex_indices']),faces)
    logdir=SERVICE/scene
    with (logdir/'superpoints.log').open('x') as log:
        p=subprocess.run([str(old.BASE/'segmentator/segmentator'),str(target),'0.01','20'],stdout=log,stderr=subprocess.STDOUT)
    (logdir/'superpoints.exit').write_text(str(p.returncode)+'\n');assert p.returncode==0
    seg=target.with_suffix('.0.010000.segs.json');labels=np.asarray(json.loads(seg.read_text())['segIndices']);assert len(labels)==len(xyz)
    num=len(np.unique(labels));frozen=json.loads((old.SERVICE/'frozen_spec.json').read_text());row=next(r for r in frozen['inputs'] if r['scene']==scene)
    estimate=n*row['frames']*48+num*num*40+2*1024**3
    old.save(logdir/'input_completion.json',dict(complete=True,scene=scene,vertices=n,triangles=len(faces),superpoints=num,frames=row['frames'],
        original_TSDF_mesh=str(original),original_TSDF_mesh_sha256=old.sha(original),mesh_path=str(target),mesh_sha256=old.sha(target),
        points_path=str(points),points_sha256=old.sha(points),superpoints_path=str(seg),superpoints_sha256=old.sha(seg),
        float32_vertices_equal_frozen_native_points=True,triangle_indices_unchanged=True,TSDF_reconstruction_rerun=False,
        parameters=old.PARAMS,estimated_native_RAM_bytes=estimate,GT_used=False,full_official_paper_reproduction=False))
    assert estimate<12*1024**3,'Declared 12GiB native array guard exceeded; stop without tuning/deleting geometry'
    print('SCALAR_CONTRACT_READY',scene,n,num,estimate,flush=True)
def evaluate(scene):
    # The evaluator only needs the frozen prepared points and adapted output path.
    old.SERVICE=SERVICE
    old.BASE=BASE
    old.evaluate(scene)
def main():
    SERVICE.mkdir(exist_ok=True);lock=(SERVICE/'service.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (SERVICE/'frozen_spec.json').exists() and not BASE.exists()
    assert (old.SERVICE/'service.exit').read_text().strip()=='1'
    declaration=json.loads((old.SERVICE/'frozen_spec.json').read_text());assert declaration['parameters']==old.PARAMS
    sources={str(p.relative_to(old.SOURCE)):old.sha(p) for p in sorted(old.SOURCE.rglob('*.py'))};assert sources==declaration['source_files']
    failures=[]
    for scene in old.SCENES:
        path=old.SERVICE/scene/'superpoints.log';assert 'destination vector is wrongly typed' in path.read_text()
        failures.append(dict(scene=scene,failure_sha256=old.sha(path),original_mesh_sha256=old.sha(old.BASE/'dataset/scans'/scene/(scene+'_vh_clean_2.ply'))))
    old.save(SERVICE/'frozen_spec.json',dict(schema='eviscene.MV3DIS_PLY_scalar_recovery.v1',created_at_utc=old.now(),supervisor_sha256=old.sha(__file__),
        old_declaration_sha256=old.sha(old.SERVICE/'frozen_spec.json'),failures=failures,source_files=sources,
        repair='Encode float32 x/y/z required by official tinyply destination; coordinates equal prior frozen points.pts exactly; triangle indices preserved',
        TSDF_rerun=False,frontend_rerun=False,parameters_unchanged=old.PARAMS,GT_in_construction=False,API_calls=0,training=False))
    BASE.mkdir();(BASE/'dataset/meta_data').mkdir(parents=True)
    for name in ['scannetv2_train.txt','scannetv2_val.txt']:(BASE/'dataset/meta_data'/name).symlink_to(old.BASE/'dataset/meta_data'/name)
    (BASE/'images').symlink_to(old.BASE/'images');(BASE/'masks').symlink_to(old.BASE/'masks');(BASE/'points').symlink_to(old.BASE/'points')
    state=dict(state='native_scalar_recovery',pid=os.getpid(),scenes=[],started_at_utc=old.now())
    (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
    def update():state['updated_at_utc']=old.now();old.save(SERVICE/'service_status.json',state)
    update();env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONHASHSEED='0')
    try:
        for scene in old.SCENES:
            out=SERVICE/scene;out.mkdir();row=dict(scene=scene,state='reencode_completed_mesh');state['scenes'].append(row);update()
            with (out/'preparation.log').open('x') as log:p=subprocess.run([old.PY,str(Path(__file__).resolve()),'--prepare',scene],env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'preparation.exit').write_text(str(p.returncode)+'\n')
            if p.returncode:row.update(state='preparation_failed_preserved',exit_code=p.returncode);update();continue
            row['state']='waiting_shared_GPU';update()
            with Path('/home/lewisliu/.cache/partaware-sg/gpu.lock').open('a+') as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX);row['state']='native_MV3DIS_3D_inference';update()
                cwd=out/'native_cwd';cwd.mkdir()
                cmd=[old.PY,str(old.SOURCE/'mv3dis_main.py'),'--base_dir',str(BASE/'dataset'),'--scans_dir',str(BASE/'dataset'),
                    '--points_path',str(BASE/'points'),'--sam2d_path',str(BASE/'masks'),'--data2d_path',str(BASE/'images'),
                    '--scene_id',scene,'--view_freq','1','--eval_dir',str(BASE/'outputs'/scene)]
                with (out/'construction.log').open('x') as log:p=subprocess.run(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'construction.exit').write_text(str(p.returncode)+'\n')
            if p.returncode:row.update(state='native_failed_preserved',exit_code=p.returncode);update();continue
            row['state']='independent_evaluation';update()
            with (out/'evaluation.log').open('x') as log:p=subprocess.run([old.EVAL_PY,str(Path(__file__).resolve()),'--evaluate',scene],env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'evaluation.exit').write_text(str(p.returncode)+'\n')
            if p.returncode:row.update(state='evaluation_failed_preserved',exit_code=p.returncode)
            else:
                e=json.loads((out/'evaluation.json').read_text());row.update(state='complete',metrics=e['metrics'],predictions=e['predictions'],evaluation_sha256=old.sha(out/'evaluation.json'))
            update()
        assert sources=={str(p.relative_to(old.SOURCE)):old.sha(p) for p in sorted(old.SOURCE.rglob('*.py'))}
        ok=len(state['scenes'])==3 and all(r['state']=='complete' for r in state['scenes']);state['state']='complete' if ok else 'completed_with_failures'
        if ok:state['hypersim_mean']={m:sum(r['metrics'][m] for r in state['scenes'])/3 for m in ['AP25','AP50','AP']}
    except Exception as e:
        state.update(state='failed_preserved',failure=dict(type=type(e).__name__,message=str(e)));(SERVICE/'traceback.log').write_text(traceback.format_exc())
    finally:update();(SERVICE/'service.exit').write_text('0\n' if state['state']=='complete' else '1\n')
    return 0 if state['state']=='complete' else 1
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--prepare',choices=old.SCENES);p.add_argument('--evaluate',choices=old.SCENES);a=p.parse_args()
    if a.prepare:prepare(a.prepare)
    elif a.evaluate:evaluate(a.evaluate)
    else:raise SystemExit(main())
