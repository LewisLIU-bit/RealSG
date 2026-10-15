"""Record completed MV3DIS Hypersim frontend and explicit 3D/AP boundary."""
import datetime, hashlib, json
from pathlib import Path

ROOT=Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin')
WORK=ROOT/'v20_work'
SCENES=('ai_005_001','ai_008_005','ai_010_003')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x): Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def main():
    service=WORK/'six_scene_runtime/mv3dis_hypersim_frontend_v1'
    status=read(service/'service_status.json'); spec=read(service/'frozen_spec.json')
    audit=read(service/'3d_contract_audit.json')
    assert status['state']=='frontend_complete_3D_pending'
    assert (service/'frontend.exit').read_text().strip()=='0'
    assert audit['complete'] and audit['ap_computed'] is False
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    actual_path=WORK/'six_scene_runtime/actual_baseline_measurements_v2.json'
    actual=read(actual_path)
    frontend=dict(service='v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1',
        state=status['state'],frontend_exit=0,frontend_status_sha256=sha(service/'service_status.json'),
        frozen_spec_sha256=sha(service/'frozen_spec.json'),contract_audit='v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1/3d_contract_audit.json',
        contract_audit_sha256=sha(service/'3d_contract_audit.json'),frames={r['scene']:r['frames'] for r in status['scenes']},
        masks_sha256={r['scene']:r['sha256'] for r in status['scenes']},full_3D_AP_complete=False,AP_computed=False,
        official_source_unchanged=True,API_calls=0,training=False,
        boundary='Official MV3DIS 3D loader requires ScanNet-style mesh and .segs.json superpoints; fixed Hypersim workspaces contain only RGB-D/pose and GT-free observed domains. No synthetic voxel/mesh substitute was run.')
    actual['updated_at_utc']=now
    actual['MV3DIS']['new_hypersim_frontend']=frontend
    actual['MV3DIS']['hypersim_status']='Frontend exit0; native 3D/AP pending because official mesh/superpoint input contract is unavailable'
    actual['MV3DIS']['six_scene_composite']=None
    write(actual_path,actual)
    results_path=WORK/'six_scene_baseline_results.json'; results=read(results_path); results['updated_at_utc']=now
    results['MV3DIS']['new_hypersim_frontend']=frontend
    results['MV3DIS']['hypersim_status']=actual['MV3DIS']['hypersim_status']
    results['MV3DIS']['six_scene_mean_AP']=None
    results['MV3DIS']['full_six_scene_complete']=False
    write(results_path,results)
    status_path=WORK/'six_scene_status.json'; cohort=read(status_path); cohort['updated_at_utc']=now
    for row in cohort['baselines']:
        if row['name']=='MV3DIS':
            row['status']='Official native 2D frontend exit0 on all 168 new Hypersim RGBs; official 3D/AP pending because mesh/superpoint input contract is unavailable'
            row['actual_new_inference_this_turn']=True
            row['hypersim_frontend']=frontend
            row['six_scene_mean_AP']=None; row['cohort_complete']=False
    cohort['blocker']='v19 GPT image relay remains failed; MV3DIS new Hypersim frontend is complete but native 3D mesh/superpoint input contract is unavailable; no synthetic substitute run'
    write(status_path,cohort)
    print(json.dumps(dict(updated=True,frontend_exit=0,three_d_ap_complete=False,updated_at_utc=now)))
if __name__=='__main__': main()
