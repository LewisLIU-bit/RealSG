"""Explicit producer-supported budget recovery after proven4096-token truncation, remaining scenes only."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
import run_six_scene_v19 as frozen
import continue_v19_causal_upstream_recovery as constructor
WORK=Path(__file__).resolve().parent
SERVICE=WORK/'six_scene_runtime/v19_verified_budget_recovery'
SCENES=('ai_008_005','ai_010_003')
BUDGET=16384
def main():
    SERVICE.mkdir(exist_ok=True);lock=(SERVICE/'service.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (SERVICE/'recovery_declaration.json').exists()
    prior=WORK/'six_scene_runtime/v19_remaining_cache_recovery';assert (prior/'service.exit').read_text().strip()=='1'
    sys.path.insert(0,str(frozen.SCRIPT));import vision_api as api;import run_gpt_comparison as cmp
    from qwen_tools.manifest_io import load_manifest_images
    settings=api.Settings.load(frozen.REPO/'.gpt-vision.local.json')
    assert settings.max_output_tokens==4096 and cmp.construction_fingerprint()==frozen.FINGERPRINT
    saved=[];failures=[];allow={}
    for scene in SCENES:
        _,_,frames=load_manifest_images(constructor.manifest(scene))
        assert not (frozen.OUTPUT/scene).exists()
        for frame in frames:
            path=constructor.cache(scene)/'vlm_responses'/(frame['frame_id']+'.json');digest=frozen.sha(frame['image_path'])
            row=dict(scene=scene,frame_id=frame['frame_id'],path=str(path),image_sha256=digest)
            if path.exists():
                value=json.loads(path.read_text());api.validate_cached_request(value,settings,api.request_fingerprint(settings));assert value['image_sha256']==digest
                try:api.parse_response(value['response'],settings.protocol)
                except ValueError:
                    assert api.budget_exhausted(value) and value['request_settings']['max_output_tokens']==4096
                    usage=value['response'].get('usage',{});assert usage.get('output_tokens')==4096
                    failures.append({**row,'sha256':frozen.sha(path),'usage':usage});allow[digest]=row
                else:saved.append({**row,'sha256':frozen.sha(path)})
            else:allow[digest]=row
    assert len(failures)==1 and failures[0]['frame_id']=='cam_00_0072'
    frozen.save(SERVICE/'recovery_declaration.json',dict(schema='eviscene.verified_reasoning_output_budget_recovery.v1',created_at_utc=frozen.now(),
        user_authorization='2026-10-16 direct request to solve pending work',cause='Saved response.incomplete max_output_tokens;4096 output tokens include3911 reasoning tokens',
        previous_status_sha256=frozen.sha(prior/'service_status.json'),source_sha256=frozen.sha(__file__),
        base_request_fingerprint=api.request_fingerprint(settings),same_endpoint_account_model_protocol_prompt=True,
        original_max_output_tokens=4096,explicit_new_and_failed_budget=BUDGET,original_producer_supported_budget_override=True,
        existing_successes=saved,failed_budget_response=failures,maximum_total_new_generation_requests=len(allow),SDK_max_retries=0,
        no_successful_frame_resend=True,one_attempt_per_missing_or_verified_budget_failed_frame=True,
        GT_in_construction=False,training=False,algorithm_attempts=0))
    state=dict(state='verified_budget_cache_then_frozen_construction',pid=os.getpid(),scenes=[],requests=[],started_at_utc=frozen.now())
    (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
    def update():state['updated_at_utc']=frozen.now();frozen.save(SERVICE/'service_status.json',state)
    update();request=api.request_image;sent=set();jobs=[]
    def audit(client,actual,b,fmt):
        import hashlib
        digest=hashlib.sha256(b).hexdigest();assert digest in allow and digest not in sent
        assert actual.max_output_tokens==BUDGET
        assert all(getattr(actual,k)==getattr(settings,k) for k in settings.__dataclass_fields__ if k!='max_output_tokens')
        sent.add(digest);row={**allow[digest],'state':'inflight','actual_max_output_tokens':BUDGET,'time_utc':frozen.now()};state['requests'].append(row);update()
        try:r=request(client,actual,b,fmt)
        except Exception as e:row.update(state='transport_failed_stop',type=type(e).__name__,message=settings.redact(str(e)));update();raise
        row['state']='response_received';update();return r
    api.request_image=audit
    env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    failed=False
    try:
        for scene in SCENES:
            out=SERVICE/scene;out.mkdir();row=dict(scene=scene,state='cache');state['scenes'].append(row);update()
            api.recognize_manifest(str(constructor.manifest(scene)),str(frozen.CACHE),settings,workers=1,
                retry_max_output_tokens=BUDGET,new_max_output_tokens=BUDGET)
            provenance=constructor.cache(scene)/'recognition_provenance.json';assert json.loads(provenance.read_text())['complete']
            row.update(state='construction_dispatched',provenance_sha256=frozen.sha(provenance));update()
            # Use the unchanged constructor in a copied supervisor path that binds only this service.
            worker=SERVICE/'frozen_constructor_worker.py'
            if not worker.exists():
                value=Path(constructor.__file__).read_text();old="SERVICE=WORK/'six_scene_runtime/v19_upstream_transient_recovery'"
                assert value.count(old)==1;worker.write_text(value.replace(old,"SERVICE=WORK/'six_scene_runtime/v19_verified_budget_recovery'"))
            log=(out/'worker.log').open('x');proc=subprocess.Popen([frozen.PY,str(worker),'--construct',scene],env=env,stdout=log,stderr=subprocess.STDOUT)
            jobs.append((scene,proc,log));row['construction_pid']=proc.pid;update()
        state['state']='waiting_real_cloud_graph_and_fixed_evaluation';update()
    except Exception as e:failed=True;state.update(state='paid_work_stopped_preserved',failure=dict(type=type(e).__name__,message=settings.redact(str(e))[:2400]));update()
    finally:
        api.request_image=request
        for scene,proc,log in jobs:
            code=proc.wait();log.close();row=next(r for r in state['scenes'] if r['scene']==scene);row['worker_exit']=code
            p=SERVICE/scene/'construction_status.json'
            if p.exists():row['construction_result']=json.loads(p.read_text())
            update()
        for row in saved:assert frozen.sha(row['path'])==row['sha256']
        ok=not failed and len(jobs)==2 and all(p.returncode==0 for _,p,_ in jobs)
        state.update(state='complete' if ok else 'completed_with_preserved_failures',successful_raws_unchanged=True,algorithm_attempts=0,training=False);update();(SERVICE/'service.exit').write_text('0\n' if ok else '1\n')
    return 0 if ok else 1
if __name__=='__main__':raise SystemExit(main())
