"""User-authorized bounded same-relay recovery, missing frames only, stop at first failure."""
import fcntl,hashlib,json,os,sys,traceback
from pathlib import Path
import run_six_scene_v19 as frozen
WORK=Path(__file__).resolve().parent
SERVICE=WORK/'six_scene_runtime/v19_transport_causal_recovery'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):frozen.save(p,x)
def main():
    lock=(SERVICE/'service.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (SERVICE/'recovery_declaration.json').exists(),'Declared recovery exists: inspect instead of repeating'
    sys.path.insert(0,str(frozen.SCRIPT))
    import vision_api as api
    import run_gpt_comparison as comparison
    from qwen_tools.manifest_io import load_manifest_images
    audit=json.loads((SERVICE/'transport_audit.json').read_text())
    settings=api.Settings.load(frozen.REPO/'.gpt-vision.local.json')
    assert audit['transport_currently_available'] and api.request_fingerprint(settings)==audit['request_fingerprint']
    assert comparison.construction_fingerprint()==frozen.FINGERPRINT
    original_spec=json.loads((WORK/'six_scene_runtime/v19/frozen_spec.json').read_text())
    assert original_spec['request_fingerprint']==api.request_fingerprint(settings)
    validation=json.loads((WORK/'hypersim_transfer_inputs/validation_recovery_v2/receipt.json').read_text())
    successes=[];missing=[];manifests=[]
    for entry in validation['scenes']:
        scene=entry['scene'];assert scene in frozen.SCENES
        manifest=Path('/home/lewisliu/datasets/scannet-sg-input/hypersim')/(scene+'_v3/inference_manifest.json')
        assert sha(manifest)==entry['inference_manifest_sha256'] and 'ground_truth_source' not in json.loads(manifest.read_text())
        dataset,scene_id,frames=load_manifest_images(manifest);assert scene==scene_id and dataset=='hypersim'
        assert not (frozen.OUTPUT/scene).exists(),'Existing construction needs a separate audited resume'
        manifests.append((scene,manifest))
        for frame in frames:
            raw=frozen.CACHE/dataset/scene/'vlm_responses'/(frame['frame_id']+'.json')
            digest=sha(frame['image_path'])
            if raw.exists():
                r=json.loads(raw.read_text());assert r['image_sha256']==digest
                api.validate_cached_request(r,settings,api.request_fingerprint(settings));api.parse_response(r['response'],settings.protocol)
                successes.append(dict(scene=scene,frame_id=frame['frame_id'],path=str(raw),sha256=sha(raw),image_sha256=digest))
            else:missing.append(dict(scene=scene,frame_id=frame['frame_id'],image_sha256=digest))
    assert len(successes)==31 and len(missing)==137
    assert len(set(r['image_sha256'] for r in missing))==len(missing)
    save(SERVICE/'recovery_declaration.json',dict(schema='eviscene.v19_same_transport_bounded_recovery.v2',created_at_utc=frozen.now(),
        user_authorization='User explicitly requested solving pending work on 2026-10-16: pending你倒是解决啊',
        transport_audit_sha256=sha(SERVICE/'transport_audit.json'),original_spec_sha256=sha(WORK/'six_scene_runtime/v19/frozen_spec.json'),
        supervisor_sha256=sha(__file__),frozen_driver_sha256=sha(frozen.__file__),construction_fingerprint=frozen.FINGERPRINT,
        request_fingerprint=api.request_fingerprint(settings),successful_raw_bytes=successes,exact_missing_frames=missing,
        total_missing_request_budget=len(missing),automatic_retries=0,per_frame_attempts=1,stop_globally_at_first_failure=True,
        same_endpoint_account_model_protocol_settings_and_cache_root=True,first_missing_frame_is_bounded_real_transport_probe=True,
        GT_in_construction=False,new_training=False,new_algorithm_attempts=0))
    state=dict(state='missing_GPT_cache_acquisition',pid=os.getpid(),started_at_utc=frozen.now(),requests=[],scenes=[])
    (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
    def update():state['updated_at_utc']=frozen.now();save(SERVICE/'service_status.json',state)
    update(); original_request=api.request_image
    allowed={r['image_sha256']:r for r in missing};sent=set()
    def audited_request(client,actual,image_bytes,image_format):
        digest=hashlib.sha256(image_bytes).hexdigest()
        assert digest in allowed and digest not in sent and len(sent)<len(missing)
        assert actual.public()==settings.public()
        frame=allowed[digest];raw=frozen.CACHE/'hypersim'/frame['scene']/'vlm_responses'/(frame['frame_id']+'.json')
        assert not raw.exists(),'Never resend a present raw record'
        sent.add(digest);row={**frame,'state':'request_inflight','time_utc':frozen.now()};state['requests'].append(row);update()
        try:
            response=original_request(client,actual,image_bytes,image_format)
            row['state']='response_received';update();return response
        except Exception as e:
            causes=[];seen=set();current=e
            while current is not None and id(current) not in seen:
                seen.add(id(current));causes.append(dict(type=type(current).__name__,message=settings.redact(str(current))[:2000]))
                current=current.__cause__ or current.__context__
            row.update(state='failed_global_stop',causes=causes);update();raise
    api.request_image=audited_request
    result=1
    try:
        for scene,manifest in manifests:
            row=dict(scene=scene,state='shared_cache');state['scenes'].append(row);update()
            api.recognize_manifest(str(manifest),str(frozen.CACHE),settings,workers=1)
            provenance=frozen.CACHE/'hypersim'/scene/'recognition_provenance.json'
            p=json.loads(provenance.read_text());assert p['complete'] and not p['ground_truth_used']
            row.update(state='shared_cache_complete',provenance_sha256=sha(provenance),frames=len(p['frames']));update()
        for r in successes:assert sha(r['path'])==r['sha256']
        assert comparison.construction_fingerprint()==frozen.FINGERPRINT
        api.request_image=original_request
        # All caches now complete. Frozen worker reuses them and performs actual cloud/graph/evaluation.
        state['state']='frozen_v19_construction';update()
        frozen.SERVICE=SERVICE/'completed_cache_construction'
        result=frozen.main()
        state['state']='complete' if result==0 else 'construction_failed_preserved'
    except Exception as e:
        state.update(state='failed_preserved_global_stop',failure=dict(type=type(e).__name__,message=settings.redact(str(e))[:2400]))
        print('V19_BOUNDED_RECOVERY_STOP',state['failure'],flush=True)
    finally:
        api.request_image=original_request
        for r in successes:assert sha(r['path'])==r['sha256']
        state.update(existing_successes_unchanged=True,requests_attempted=len(sent),new_algorithm_attempts=0,training=False)
        update();(SERVICE/'service.exit').write_text(str(result)+'\n')
    return result
if __name__=='__main__':raise SystemExit(main())
