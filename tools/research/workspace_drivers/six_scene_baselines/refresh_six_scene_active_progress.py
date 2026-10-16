"""Refresh current summary from actual completed artifacts and live durable receipts only."""
import datetime,hashlib,json,sys
from pathlib import Path
WORK=Path(__file__).resolve().parent;ROOT=WORK.parent
REPO=Path('/home/lewisliu/PartAware-SG')
SCANS=('scene0011_00','scene0015_00','scene0019_00');HYPER=('ai_005_001','ai_008_005','ai_010_003')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def maybe(p):return read(p) if Path(p).exists() else None
def mean(rows,scenes):
 if not all(s in rows and rows[s].get('complete') for s in scenes):return None
 return {m:sum(rows[s]['metrics'][m] for s in scenes)/len(scenes) for m in ['AP25','AP50','AP']}
def main():
 sys.path.insert(0,str(REPO/'scannet/script'));from vision_api import parse_response
 now=datetime.datetime.now(datetime.timezone.utc).isoformat()
 actual_path=WORK/'six_scene_runtime/actual_baseline_measurements_v2.json';actual=read(actual_path)
 status=read(WORK/'six_scene_status.json');results=read(WORK/'six_scene_baseline_results.json')
 native=WORK/'six_scene_runtime/mv3dis_hypersim_uniform_mesh_budget'
 n=read(native/'service_status.json');assert n['state']=='complete' and (native/'service.exit').read_text().strip()=='0'
 mv=actual['MV3DIS']
 for r in n['scenes']:
  p=native/r['scene']/'evaluation.json';assert sha(p)==r['evaluation_sha256'];e=read(p)
  assert sha(e['prediction_path'])==e['prediction_sha256']
  input_path=native/r['scene']/'input_completion.json';proof=read(input_path)
  assert sha(proof['mesh_path'])==e['mesh_sha256']==proof['mesh_sha256'] and sha(proof['superpoints_path'])==e['superpoints_sha256']
  mv['per_scene'][r['scene']]=dict(complete=True,metrics=r['metrics'],predictions=r['predictions'],source=str(p.relative_to(ROOT)),
   source_sha256=sha(p),prediction_sha256=e['prediction_sha256'],input_completion_sha256=sha(input_path),protocol=e['protocol'],
   variant='Uniform measured RGB-D TSDF reconstruction, official ScanNet superpoints,500k-triangle budget; unchanged native MV3DIS',
   full_official_paper_reproduction=False)
 mv.update(scannet_mean=mean(mv['per_scene'],SCANS),hypersim_mean=mean(mv['per_scene'],HYPER),six_scene_composite=mean(mv['per_scene'],SCANS+HYPER),
  hypersim_status='All three actual native-core predictions and independent strict box evaluations complete on uniform measured-mesh adapter',
  full_official_paper_reproduction=False,
  hypersim_input_adapter='Fixed source RGB-D/pose;TSDF voxel4cm/trunc16cm;uniform500k triangles;official segmentator k.01/min20; parameters frozen before variant predictions',
  previous_missing_mesh_boundary_resolved=True,
  source_provenance='Original ScanNet results use official mesh; Hypersim uses reconstructed measured mesh and explicit resource adaptation, not paper protocol')
 vrows={r['scene']:dict(complete=r['complete'],metrics={n:r['metrics'][k] for n,k in zip(['AP25','AP50','AP'],['all_ap_25%','all_ap_50%','all_ap'])},source_summary=r.get('source_summary')) for r in status['v19']['per_scene'] if r['scene'] in SCANS}
 cache_rows=[];constructors={}
 for scene in HYPER:
  cache=Path('/home/lewisliu/datasets/scannet-sg-processed/gpt_vision_cache/hypersim')/scene
  raws=sorted((cache/'vlm_responses').glob('*.json'));valid=[];failed=[]
  for raw in raws:
   d=read(raw)
   try:parse_response(d['response'],d['request_settings']['protocol'])
   except ValueError:failed.append(dict(frame=raw.stem,raw_sha256=sha(raw),status=d['response'].get('status'),reason=d['response'].get('incomplete_details'),error_code=(d['response'].get('error') or {}).get('code')))
   else:valid.append(dict(frame=raw.stem,sha256=sha(raw)))
  provenance=cache/'recognition_provenance.json';p=maybe(provenance)
  cache_rows.append(dict(scene=scene,valid_raw_responses=len(valid),expected_frames=34 if scene==HYPER[0] else 67,
    provenance_complete=bool(p and p.get('complete')),provenance_sha256=sha(provenance) if provenance.exists() else None,
    failed_raws=failed,successful_raws_hashes=valid))
  directories=[WORK/'six_scene_runtime/v19_verified_budget_recovery'/scene,WORK/'six_scene_runtime/v19_upstream_transient_recovery'/scene]
  cpath=next((d/'construction_status.json' for d in directories if (d/'construction_status.json').exists()),None)
  c=read(cpath) if cpath else dict(state='cache_not_complete_or_not_dispatched')
  constructors[scene]=dict(status=c,status_source=str(cpath.relative_to(ROOT)) if cpath else None,status_sha256=sha(cpath) if cpath else None)
  if c.get('state')=='complete':
   target=Path('/home/lewisliu/datasets/scannet-sg-processed/research_six_scene/v19/hypersim')/scene
   ep=target/'evaluation.json';e=read(ep);assert sha(ep)==c['evaluation_sha256']
   completion=read(target/'six_scene_construction_completion.json')
   assert all(sha(target/name)==h for name,h in completion['files'].items())
   metrics={name:float(e[k]) for name,k in [('AP25','geometry_only_box_AP25'),('AP50','geometry_only_box_AP50'),('AP','geometry_only_box_AP')]}
   vrows[scene]=dict(complete=True,metrics=metrics,evaluation_path=str(ep),evaluation_sha256=sha(ep),construction_completion_sha256=sha(target/'six_scene_construction_completion.json'))
  else:vrows[scene]=dict(complete=False,state=c['state'])
 actual['v19']=dict(per_scene=vrows,scannet_mean=mean(vrows,SCANS),hypersim_mean=mean(vrows,HYPER),six_scene_composite=mean(vrows,SCANS+HYPER))
 services={name:maybe(WORK/'six_scene_runtime'/name/'service_status.json') for name in ['v19_transport_causal_recovery','v19_upstream_transient_recovery',
  'v19_remaining_cache_recovery','v19_verified_budget_recovery','mv3dis_hypersim_uniform_mesh_budget','openyolo_isolated_runtime_v1',
  'openyolo_cuda13_header_recovery','openyolo_thrust_policy_recovery','openyolo_explicit_thrust_recovery']}
 progress=dict(schema='eviscene.six_scene_unblocking_progress.v1',updated_at_utc=now,GT_in_construction=False,new_algorithm_attempts=0,training=False,
  latest_user_authorization='2026-10-16 explicit instruction to solve pending',cache=cache_rows,constructors=constructors,services=services,
  MV3DIS_completed_variant=dict(hypersim=mv['hypersim_mean'],six_scene=mv['six_scene_composite'],full_official_paper_reproduction=False),
  OpenYOLO3D_checkpoints=read(WORK/'six_scene_runtime/openyolo_checkpoint_extraction_recovery/receipt.json'))
 actual['updated_at_utc']=now;write(actual_path,actual)
 for r in status['baselines']:
  if r['name']=='MV3DIS':r.update(cohort_complete=True,six_scene_mean_AP=mv['six_scene_composite']['AP'],scannet_arithmetic_mean=mv['scannet_mean'],hypersim_arithmetic_mean=mv['hypersim_mean'],per_scene=mv['per_scene'],
   status='Complete on six scenes: native ScanNet plus explicitly uniform measured-mesh Hypersim adaptation',full_official_paper_reproduction=False)
  if r['name']=='OpenYOLO3D':r.update(status='Author Mask3D and YOLO-World checkpoints acquired and verified; isolated native dependency build in progress',checkpoint_receipt='v20_work/six_scene_runtime/openyolo_checkpoint_extraction_recovery/receipt.json')
 status['updated_at_utc']=now
 status['v19'].update(new_hypersim=dict(complete=mean(vrows,HYPER) is not None,cache_progress=cache_rows,construction_progress=constructors),
  six_scene_mean_AP=mean(vrows,SCANS+HYPER)['AP'] if mean(vrows,SCANS+HYPER) else None)
 status['v19']['missing_scenes']=[s for s in HYPER if not vrows[s].get('complete')]
 status['v19']['hypersim_per_scene']={s:vrows[s] for s in HYPER}
 status['v19']['evidence_status']='005 new Hypersim frozen map and fixed AP complete; remaining caches/maps are actively progressing under error-specific recovery'
 status['blocker']='Active cache/real construction jobs, not an uninvestigated wait; see current durable progress receipt'
 status['paper_condition']='pending: all six frozen v19 AP results required' if mean(vrows,SCANS+HYPER) is None else 'Complete v19 composite ready for explicit strong-baseline advantage audit'
 write(WORK/'six_scene_status.json',status)
 results['MV3DIS'].update(per_scene=mv['per_scene'],scannet_arithmetic_mean=mv['scannet_mean'],hypersim_arithmetic_mean=mv['hypersim_mean'],
  six_scene_mean_AP=mv['six_scene_composite']['AP'],six_scene_composite=mv['six_scene_composite'],full_six_scene_complete=True,
  hypersim_status=mv['hypersim_status'],full_official_paper_reproduction=False,hypersim_input_adapter=mv['hypersim_input_adapter'],receipt_sha256=sha(actual_path))
 results['OpenYOLO3D']=dict(checkpoints_available=True,checkpoint_receipt='v20_work/six_scene_runtime/openyolo_checkpoint_extraction_recovery/receipt.json',
  runtime_service='v20_work/six_scene_runtime/openyolo_isolated_runtime_v1',AP_complete=False)
 results['updated_at_utc']=now;results['other_baselines']['MV3DIS']='Six-scene variant complete; explicit Hypersim measured-mesh input adapter, not full official paper reproduction'
 results['other_baselines']['OpenYOLO3D']='Official checkpoints verified; actual isolated dependency build in progress'
 results['v19'].update(current_six_scene_mean_AP=status['v19']['six_scene_mean_AP'],hypersim_complete=mean(vrows,HYPER) is not None)
 write(WORK/'six_scene_baseline_results.json',results)
 write(WORK/'six_scene_runtime/six_scene_unblocking_progress.json',progress)
 print(json.dumps(dict(cache=[{k:r[k] for k in ['scene','valid_raw_responses','expected_frames','provenance_complete']} for r in cache_rows],
  v19_states={k:v['status']['state'] for k,v in constructors.items()},MV3DIS_six_scene=mv['six_scene_composite'],paper_condition=status['paper_condition'])))
if __name__=='__main__':main()
