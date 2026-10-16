"""Uniform mesh-budget adaptation of measured reconstructions; no scene-specific policy selection."""
import argparse,fcntl,json,os,subprocess,sys,traceback
from pathlib import Path
import run_mv3dis_hypersim_measured_mesh as native
WORK=Path(__file__).resolve().parent
SERVICE=WORK/'six_scene_runtime/mv3dis_hypersim_uniform_mesh_budget'
BASE=Path('/home/lewisliu/baselines/mv3dis_hypersim_uniform_mesh_budget')
SCALAR=Path('/home/lewisliu/baselines/mv3dis_hypersim_mesh_scalar_recovery')
TRIANGLE_BUDGET=500000
def prepare(scene):
    import numpy as np,open3d as o3d
    from plyfile import PlyData,PlyElement
    source=SCALAR/'dataset/scans'/scene/(scene+'_vh_clean_2.ply')
    original=o3d.io.read_triangle_mesh(str(source));n_before=len(original.vertices);f_before=len(original.triangles)
    mesh=original.simplify_quadric_decimation(target_number_of_triangles=TRIANGLE_BUDGET,maximum_error=float('inf'),boundary_weight=1.) if f_before>TRIANGLE_BUDGET else original
    mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices()
    xyz=np.asarray(mesh.vertices).astype(np.float32);faces=np.asarray(mesh.triangles).astype(np.int32)
    assert len(xyz)>0 and len(faces)>0 and np.isfinite(xyz).all()
    # Verify the observed-surface approximation directly against the immutable input mesh.
    rays=o3d.t.geometry.RaycastingScene();rays.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(original))
    distances=rays.compute_distance(o3d.core.Tensor(xyz)).numpy()
    verts=np.empty(len(xyz),dtype=[(k,'f4') for k in ['x','y','z']])
    for i,k in enumerate(['x','y','z']):verts[k]=xyz[:,i]
    triangles=np.empty(len(faces),dtype=[('vertex_indices','i4',(3,))]);triangles['vertex_indices']=faces
    out=BASE/'dataset/scans'/scene;out.mkdir(parents=True);ply=out/(scene+'_vh_clean_2.ply')
    PlyData([PlyElement.describe(verts,'vertex'),PlyElement.describe(triangles,'face')],text=False,byte_order='<').write(ply)
    points=BASE/'points'/scene;points.mkdir(parents=True);np.savetxt(points/'points.pts',xyz)
    logdir=SERVICE/scene
    with (logdir/'superpoints.log').open('x') as log:p=subprocess.run([str(native.BASE/'segmentator/segmentator'),str(ply),'0.01','20'],stdout=log,stderr=subprocess.STDOUT)
    (logdir/'superpoints.exit').write_text(str(p.returncode)+'\n');assert p.returncode==0
    seg=ply.with_suffix('.0.010000.segs.json');ids=np.asarray(json.loads(seg.read_text())['segIndices']);assert len(ids)==len(xyz)
    num=len(np.unique(ids));spec=json.loads((native.SERVICE/'frozen_spec.json').read_text());entry=next(r for r in spec['inputs'] if r['scene']==scene)
    estimated=len(xyz)*entry['frames']*48+num*num*40+2*1024**3
    native.save(logdir/'input_completion.json',dict(complete=True,scene=scene,vertices=len(xyz),triangles=len(faces),superpoints=num,frames=entry['frames'],
        original_measured_mesh_sha256=native.sha(source),original_vertices=n_before,original_triangles=f_before,
        resource_budget_triangles=TRIANGLE_BUDGET,uniform_algorithm='Open3D quadric decimation with boundary_weight1; native superpoint defaults .01/20',
        measured_surface_approximation_m={'max':float(distances.max()),'mean':float(distances.mean()),'p95':float(np.quantile(distances,.95))},
        mesh_path=str(ply),mesh_sha256=native.sha(ply),points_path=str(points/'points.pts'),points_sha256=native.sha(points/'points.pts'),
        superpoints_path=str(seg),superpoints_sha256=native.sha(seg),estimated_native_RAM_bytes=estimated,
        GT_used=False,frontend_rerun=False,TSDF_rerun=False,full_official_paper_reproduction=False))
    assert estimated<12*1024**3,'Fixed uniform mesh budget still exceeds resource guard; preserve and stop'
    print('UNIFORM_MESH_PREPARED',scene,len(xyz),num,estimated,flush=True)
def evaluate(scene):native.SERVICE=SERVICE;native.BASE=BASE;native.evaluate(scene)
def main():
    SERVICE.mkdir(exist_ok=True);lock=(SERVICE/'service.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (SERVICE/'frozen_spec.json').exists() and not BASE.exists()
    old=WORK/'six_scene_runtime/mv3dis_hypersim_mesh_scalar_recovery'
    assert (old/'service.exit').read_text().strip()=='1'
    failure=json.loads((old/'ai_005_001/input_completion.json').read_text());assert failure['estimated_native_RAM_bytes']>12*1024**3
    sources={str(p.relative_to(native.SOURCE)):native.sha(p) for p in sorted(native.SOURCE.rglob('*.py'))}
    native.save(SERVICE/'frozen_spec.json',dict(schema='eviscene.MV3DIS_uniform_measured_mesh_budget.v1',created_at_utc=native.now(),
        supervisor_sha256=native.sha(__file__),official_sources=sources,source_reconstruction_declaration_sha256=native.sha(native.SERVICE/'frozen_spec.json'),
        prior_resource_failure_sha256=native.sha(old/'ai_005_001/input_completion.json'),
        cause='3.19M reconstructed vertices and 41,386 superpoints predict75.87GB native dense arrays on15.6GB WSL RAM',
        uniform_input_mesh_triangle_budget=TRIANGLE_BUDGET,budget_chosen_before_new_variant_predictions=True,
        apply_identically_to_all_three=True,GT_in_input_processing=False,training=False,API_calls=0,
        native_MV3DIS_thresholds_unchanged=True,not_official_paper_reproduction=True,
        earlier_full_mesh_008_010_scores_are_secondary_sensitivity_not_mixed_with_this_uniform_variant=True))
    BASE.mkdir();(BASE/'dataset/meta_data').mkdir(parents=True)
    for n in ['scannetv2_train.txt','scannetv2_val.txt']:(BASE/'dataset/meta_data'/n).symlink_to(native.BASE/'dataset/meta_data'/n)
    (BASE/'images').symlink_to(native.BASE/'images');(BASE/'masks').symlink_to(native.BASE/'masks')
    state=dict(state='uniform_geometry_preparation',pid=os.getpid(),started_at_utc=native.now(),scenes=[])
    (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
    def update():state['updated_at_utc']=native.now();native.save(SERVICE/'service_status.json',state)
    update();env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONHASHSEED='0')
    try:
        for scene in native.SCENES:
            out=SERVICE/scene;out.mkdir();row=dict(scene=scene,state='uniform_measured_mesh_budget');state['scenes'].append(row);update()
            with (out/'preparation.log').open('x') as log:p=subprocess.run([native.PY,str(Path(__file__).resolve()),'--prepare',scene],env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'preparation.exit').write_text(str(p.returncode)+'\n');row.update(state='prepared' if p.returncode==0 else 'preparation_failed_preserved',preparation_exit=p.returncode);update()
        for row in state['scenes']:
            if row['state']!='prepared':continue
            scene=row['scene'];out=SERVICE/scene;row['state']='waiting_shared_GPU';update()
            with Path('/home/lewisliu/.cache/partaware-sg/gpu.lock').open('a+') as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX);row['state']='native_MV3DIS_3D';update()
                cwd=out/'native_cwd';cwd.mkdir()
                cmd=[native.PY,str(native.SOURCE/'mv3dis_main.py'),'--base_dir',str(BASE/'dataset'),'--scans_dir',str(BASE/'dataset'),
                    '--points_path',str(BASE/'points'),'--sam2d_path',str(BASE/'masks'),'--data2d_path',str(BASE/'images'),
                    '--scene_id',scene,'--view_freq','1','--eval_dir',str(BASE/'outputs'/scene)]
                with (out/'construction.log').open('x') as log:p=subprocess.run(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'construction.exit').write_text(str(p.returncode)+'\n')
            if p.returncode:row.update(state='native_failed_preserved',exit_code=p.returncode);update();continue
            row['state']='independent_evaluation';update()
            with (out/'evaluation.log').open('x') as log:p=subprocess.run([native.EVAL_PY,str(Path(__file__).resolve()),'--evaluate',scene],env=env,stdout=log,stderr=subprocess.STDOUT)
            (out/'evaluation.exit').write_text(str(p.returncode)+'\n')
            if p.returncode:row.update(state='evaluation_failed_preserved',exit_code=p.returncode)
            else:
                e=json.loads((out/'evaluation.json').read_text());row.update(state='complete',metrics=e['metrics'],predictions=e['predictions'],evaluation_sha256=native.sha(out/'evaluation.json'))
            update()
        assert sources=={str(p.relative_to(native.SOURCE)):native.sha(p) for p in sorted(native.SOURCE.rglob('*.py'))}
        ok=len(state['scenes'])==3 and all(r['state']=='complete' for r in state['scenes']);state['state']='complete' if ok else 'completed_with_failures'
        if ok:state['hypersim_mean']={m:sum(r['metrics'][m] for r in state['scenes'])/3 for m in ['AP25','AP50','AP']}
    except Exception as e:state.update(state='failed_preserved',failure=dict(type=type(e).__name__,message=str(e)));(SERVICE/'traceback.log').write_text(traceback.format_exc())
    finally:update();(SERVICE/'service.exit').write_text('0\n' if state['state']=='complete' else '1\n')
    return 0 if state['state']=='complete' else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',choices=native.SCENES);p.add_argument('--evaluate',choices=native.SCENES);a=p.parse_args()
    if a.prepare:prepare(a.prepare)
    elif a.evaluate:evaluate(a.evaluate)
    else:raise SystemExit(main())
