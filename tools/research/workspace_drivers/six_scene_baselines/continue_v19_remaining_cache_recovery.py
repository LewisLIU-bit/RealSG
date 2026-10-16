"""Recover only explicitly transient relay upstream errors; construct every complete scene immediately."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
import run_six_scene_v19 as frozen
WORK=Path(__file__).resolve().parent
SERVICE=WORK/'six_scene_runtime/v19_remaining_cache_recovery'
SCENES=('ai_008_005','ai_010_003') # 005 already dispatched, never duplicate
def sha(p):return frozen.sha(p)
def save(p,x):frozen.save(p,x)
def cache(scene):return frozen.CACHE/'hypersim'/scene
def manifest(scene):return Path('/home/lewisliu/datasets/scannet-sg-input/hypersim')/(scene+'_v3/inference_manifest.json')
def construct(scene):
    sys.path.insert(0,str(frozen.SCRIPT))
    import run_gpt_comparison as cmp
    from vision_api import attach_cache
    out=SERVICE/scene;target=frozen.OUTPUT/scene
    p=cache(scene)/'recognition_provenance.json';provenance=json.loads(p.read_text())
    assert provenance['complete'] and not provenance['ground_truth_used']
    assert cmp.construction_fingerprint()==frozen.FINGERPRINT and not target.exists()
    validation=json.loads((WORK/'hypersim_transfer_inputs/validation_recovery_v2/receipt.json').read_text())
    v=next(r for r in validation['scenes'] if r['scene']==scene)
    m=manifest(scene);assert sha(m)==v['inference_manifest_sha256']
    target.mkdir(parents=True);attach_cache(cache(scene),target,str(m))
    state=dict(scene=scene,state='frozen_v19_construction',pid=os.getpid(),started_at_utc=frozen.now(),
        input_manifest_sha256=sha(m),recognition_provenance_sha256=sha(p),construction_fingerprint=frozen.FINGERPRINT)
    save(out/'construction_status.json',state)
    env=dict(os.environ,PYTHONPATH=str(frozen.SCRIPT),PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4')
    result=1
    try:
        with (out/'construction.log').open('x') as log:
            proc=subprocess.run([frozen.PY,str(frozen.SCRIPT/'run_gpt_comparison.py'),'--worker','v19','--manifest',str(m),'--processed-scene',str(target)],cwd=frozen.REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        (out/'construction.exit').write_text(str(proc.returncode)+'\n');assert proc.returncode==0,'Frozen construction failed'
        names=('topology_map.json','topology_map_observed.json','scene_graph.json','instance_cloud_cleaned.ply','instance_cloud_regularized.ply','object_tracks.json','validated_object_tracks.json','partaware_summary.json')
        hashes={name:sha(target/name) for name in names if (target/name).is_file()}
        assert 'topology_map.json' in hashes and 'instance_cloud_cleaned.ply' in hashes
        save(target/'six_scene_construction_completion.json',dict(complete=True,scene=scene,frozen_v19=True,GT_in_construction=False,
            input_manifest_sha256=sha(m),recognition_provenance_sha256=sha(p),construction_fingerprint=frozen.FINGERPRINT,files=hashes))
        state['state']='independent_evaluation';save(out/'construction_status.json',state)
        gt_manifest=m.parent/'manifest.json';assert sha(gt_manifest)==v['manifest_sha256']
        with (out/'evaluation.log').open('x') as log:
            proc=subprocess.run([frozen.PY,str(frozen.SCRIPT/'evaluate_hypersim.py'),'--manifest',str(gt_manifest),'--processed-scene',str(target),'--output',str(target/'evaluation.json')],cwd=frozen.REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        (out/'evaluation.exit').write_text(str(proc.returncode)+'\n');assert proc.returncode==0,'Independent evaluation failed'
        assert all(sha(target/name)==h for name,h in hashes.items()) and cmp.construction_fingerprint()==frozen.FINGERPRINT
        e=json.loads((target/'evaluation.json').read_text())
        state.update(state='complete',files=hashes,evaluation_sha256=sha(target/'evaluation.json'),metrics={k:e[k] for k in ['geometry_only_box_AP25','geometry_only_box_AP50','geometry_only_box_AP']})
        result=0
    except Exception as e:state.update(state='failed_preserved',failure=dict(type=type(e).__name__,message=str(e)))
    finally:
        state['updated_at_utc']=frozen.now();save(out/'construction_status.json',state);(out/'worker.exit').write_text(str(result)+'\n')
    return result
def main():
    SERVICE.mkdir(exist_ok=True);lock=(SERVICE/'service.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (SERVICE/'recovery_declaration.json').exists()
    previous=WORK/'six_scene_runtime/v19_transport_causal_recovery'
    assert (previous/'service.exit').read_text().strip()=='1'
    sys.path.insert(0,str(frozen.SCRIPT));import vision_api as api
    import run_gpt_comparison as cmp
    from qwen_tools.manifest_io import load_manifest_images
    settings=api.Settings.load(frozen.REPO/'.gpt-vision.local.json')
    assert cmp.construction_fingerprint()==frozen.FINGERPRINT
    assert api.request_fingerprint(settings)==json.loads((previous/'recovery_declaration.json').read_text())['request_fingerprint']
    protected=[];transient=[];missing=[]
    for scene in SCENES:
        _,_,frames=load_manifest_images(manifest(scene))
        for frame in frames:
            path=cache(scene)/'vlm_responses'/(frame['frame_id']+'.json')
            r=dict(scene=scene,frame_id=frame['frame_id'],path=str(path),image_sha256=sha(frame['image_path']))
            if not path.exists():missing.append(r);continue
            d=json.loads(path.read_text());api.validate_cached_request(d,settings,api.request_fingerprint(settings));assert d['image_sha256']==r['image_sha256']
            try:api.parse_response(d['response'],settings.protocol)
            except ValueError:
                code=(d['response'].get('error') or {}).get('code');assert code=='upstream_http2_stream_error','Unapproved failure type: stop'
                transient.append({**r,'sha256':sha(path),'cause_code':code})
            else:protected.append({**r,'sha256':sha(path)})
    assert len(transient)==1 and transient[0]['frame_id']=='cam_00_0033'
    save(SERVICE/'recovery_declaration.json',dict(schema='eviscene.v19_error_specific_backoff.v1',created_at_utc=frozen.now(),
        authorization='Direct user instruction to solve pending on 2026-10-16',cause='Saved relay response.failed upstream_http2_stream_error, explicitly upstream overload and unrelated to user account',
        unchanged_settings_fingerprint=api.request_fingerprint(settings),previous_service_sha256=sha(previous/'service_status.json'),
        source_sha256=sha(__file__),existing_successes=protected,existing_transient_failure=transient,
        missing=missing,allowed_error_codes=['upstream_http2_stream_error'],max_attempts_per_frame_including_saved_failure=3,
        retry_delays_seconds=[30,90],SDK_max_retries=0,stop_paid_work_on_other_error_or_exhausted_bound=True,
        same_endpoint_model_account_protocol_cache_root=True,GT_in_construction=False,training=False,new_algorithm_attempts=0))
    state=dict(state='cache_recovery_and_ready_scene_construction',pid=os.getpid(),started_at_utc=frozen.now(),scenes=[],requests=[],archived_failures=[])
    (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
    def update():state['updated_at_utc']=frozen.now();save(SERVICE/'service_status.json',state)
    update();jobs=[];original=api.request_image;attempts={r['image_sha256']:1 for r in transient};allowed={r['image_sha256']:r for r in transient+missing};last=None
    def audited(client,actual,bytes_,fmt):
        nonlocal last
        digest=hashlib.sha256(bytes_).hexdigest();assert digest in allowed and actual.public()==settings.public()
        r=allowed[digest];assert not Path(r['path']).exists();attempts[digest]=attempts.get(digest,0)+1;assert attempts[digest]<=3
        last={**r,'attempt':attempts[digest],'state':'inflight','time_utc':frozen.now()};state['requests'].append(last);update()
        try:response=original(client,actual,bytes_,fmt)
        except Exception as e:last.update(state='transport_failure_stop',type=type(e).__name__,message=settings.redact(str(e)));update();raise
        last['state']='response_received';update();return response
    api.request_image=audited
    env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    def archive_failure(row):
        path=Path(row['path']);data=json.loads(path.read_text());assert (data['response'].get('error') or {}).get('code')=='upstream_http2_stream_error'
        h=sha(path);dest=cache(row['scene'])/'vlm_failed_responses'/(row['frame_id']+'_upstream_'+h[:16]+'.json');dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,dest);assert sha(dest)==h
        state['archived_failures'].append(dict(scene=row['scene'],frame_id=row['frame_id'],path=str(dest),sha256=h,cause_code='upstream_http2_stream_error'))
        update();path.unlink()
    paid_stop=False
    try:
        for scene in SCENES:
            out=SERVICE/scene;out.mkdir();row=dict(scene=scene,state='cache_recovery');state['scenes'].append(row);update()
            while True:
                try:
                    # Only the one declared transient record may be archived and replayed.
                    for failed in transient:
                        if failed['scene']==scene and Path(failed['path']).exists():
                            archive_failure(failed);time.sleep(30)
                    transient=[]
                    api.recognize_manifest(str(manifest(scene)),str(frozen.CACHE),settings,workers=1)
                    p=cache(scene)/'recognition_provenance.json';assert json.loads(p.read_text())['complete']
                    row.update(state='construction_dispatched',provenance_sha256=sha(p));update()
                    log=(out/'worker.log').open('x');proc=subprocess.Popen([frozen.PY,str(Path(__file__).resolve()),'--construct',scene],env=env,stdout=log,stderr=subprocess.STDOUT)
                    jobs.append((scene,proc,log));row['construction_pid']=proc.pid;update();break
                except Exception as e:
                    if last is None or not Path(last['path']).exists():raise
                    data=json.loads(Path(last['path']).read_text());code=(data['response'].get('error') or {}).get('code')
                    if code!='upstream_http2_stream_error' or attempts[last['image_sha256']]>=3:raise
                    last.update(state='explicit_transient_backoff',cause_code=code);update();archive_failure(last)
                    time.sleep([30,90][min(attempts[last['image_sha256']]-1,1)])
        state['state']='waiting_real_construction_and_fixed_evaluation';update()
    except Exception as e:
        paid_stop=True;state.update(state='paid_work_stopped_preserved',failure=dict(type=type(e).__name__,message=settings.redact(str(e))[:2400]));update()
    finally:
        api.request_image=original
        for scene,proc,log in jobs:
            code=proc.wait();log.close();row=next(r for r in state['scenes'] if r['scene']==scene);row['worker_exit']=code
            p=SERVICE/scene/'construction_status.json'
            if p.exists():row['construction_result']=json.loads(p.read_text())
            update()
        for row in protected:assert sha(row['path'])==row['sha256']
        ok=not paid_stop and len(jobs)==len(SCENES) and all(p.returncode==0 for _,p,_ in jobs)
        state.update(state='complete' if ok else 'completed_with_preserved_failures',successful_raws_unchanged=True,training=False,new_algorithm_attempts=0)
        update();(SERVICE/'service.exit').write_text('0\n' if ok else '1\n')
    return 0 if ok else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--construct',choices=SCENES);a=p.parse_args()
    if a.construct:raise SystemExit(construct(a.construct))
    raise SystemExit(main())
