"""Sync named completed evidence and live-progress snapshot, verifying prior canonical hashes."""
import datetime,hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=Path('/home/lewisliu/PartAware-SG')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 prior=ROOT/'outputs/six_scene_wsl_sync_2727.json';old=json.loads(prior.read_text());expected={r['destination']:r['sha256'] for r in old['records']}
 pairs=[(r['source'],r['destination']) for r in old['records']]
 for name in ['six_scene_report_qa_2728.json','six_scene_latex_compile_2728.json']:
  pairs.append((str(ROOT/'outputs'/name),str(REPO/'tools/research/results'/name)))
 runtime=['six_scene_unblocking_progress.json','mv3dis_hypersim_measured_mesh_v1/frozen_spec.json','mv3dis_hypersim_measured_mesh_v1/service_status.json',
 'mv3dis_hypersim_mesh_scalar_recovery/frozen_spec.json','mv3dis_hypersim_mesh_scalar_recovery/service_status.json',
 'mv3dis_hypersim_uniform_mesh_budget/frozen_spec.json','mv3dis_hypersim_uniform_mesh_budget/service_status.json',
 'openyolo_official_release_inspection/receipt.json','openyolo_checkpoint_acquisition/declaration.json','openyolo_checkpoint_acquisition/service_status.json',
 'openyolo_checkpoint_extraction_recovery/receipt.json','openyolo_isolated_runtime_v1/frozen_spec.json','openyolo_isolated_runtime_v1/service_status.json',
 'openyolo_cuda13_header_recovery/declaration.json','openyolo_thrust_policy_recovery/declaration.json',
 'openyolo_explicit_thrust_recovery/declaration.json','openyolo_cuda13_prefetch_recovery/declaration.json',
 'v19_transport_causal_recovery/transport_audit.json','v19_transport_causal_recovery/recovery_declaration.json','v19_transport_causal_recovery/service_status.json',
 'v19_upstream_transient_recovery/recovery_declaration.json','v19_upstream_transient_recovery/ai_005_001/construction_status.json',
 'v19_remaining_cache_recovery/recovery_declaration.json','v19_remaining_cache_recovery/service_status.json',
 'v19_verified_budget_recovery/recovery_declaration.json','v19_verified_budget_recovery/constructor_binding.json']
 for scene in ['ai_005_001','ai_008_005','ai_010_003']:
  for name in ['evaluation.json','input_completion.json']:runtime.append('mv3dis_hypersim_uniform_mesh_budget/'+scene+'/'+name)
 for f in runtime:pairs.append((str(ROOT/'v20_work/six_scene_runtime'/f),str(REPO/'tools/research/results/six_scene_baselines'/f)))
 target=Path('/home/lewisliu/datasets/scannet-sg-processed/research_six_scene/v19/hypersim/ai_005_001')
 for name in ['evaluation.json','six_scene_construction_completion.json']:
  pairs.append((str(target/name),str(REPO/'tools/research/results/six_scene_baselines/v19_completed/ai_005_001'/name)))
 drivers=['audit_relay_transport_current.py','resume_v19_verified_transport.py','continue_v19_causal_upstream_recovery.py',
 'continue_v19_remaining_cache_recovery.py','launch_v19_remaining_recovery.py','recover_v19_verified_output_budget.py','bind_budget_constructor_worker.py',
 'run_mv3dis_hypersim_measured_mesh.py','recover_mv3dis_mesh_scalar_contract.py','run_mv3dis_hypersim_mesh_budget.py',
 'inspect_openyolo_official_release.py','fetch_openyolo_official_checkpoints.py','extract_openyolo_downloaded_checkpoints.py',
 'setup_openyolo_isolated_runtime.py','recover_openyolo_cuda13_headers.py','recover_openyolo_thrust_policy_header.py','recover_openyolo_explicit_thrust_headers.py',
 'recover_openyolo_cuda13_prefetch.py','refresh_six_scene_active_progress.py','publish_six_scene_unblocking_2728.py',
 'six_scene_report_qa_2728.cjs','sync_six_scene_handoff_2728.py','commit_six_scene_handoff_2728.py']
 for f in drivers:pairs.append((str(ROOT/'v20_work'/f),str(REPO/'tools/research/workspace_drivers/six_scene_baselines'/f)))
 unique={b:a for a,b in pairs};rows=[]
 for dst,src in unique.items():
  sp,dp=Path(src),Path(dst);assert sp.is_file() and dp.resolve().is_relative_to(REPO.resolve())
  before=sha(dp) if dp.exists() else None
  if dst in expected:assert before==expected[dst],'Canonical file changed since previous sync: '+dst
  elif dp.exists():assert before==sha(sp),'New canonical target differs: '+dst
  rows.append(dict(source=src,destination=dst,before_sha256=before,sha256=sha(sp)))
 for row in rows:
  dp=Path(row['destination']);dp.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(row['source'],dp);assert sha(dp)==row['sha256']
 result=dict(schema='eviscene.six_scene_canonical_sync.v4',complete=True,report='27.28',created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
  prior_receipt_sha256=sha(prior),images_or_weights_or_pointcloud_copied=False,formal_default='v19',records=rows)
 out=ROOT/'outputs/six_scene_wsl_sync_2728.json';out.write_text(json.dumps(result,indent=2)+'\n');shutil.copyfile(out,REPO/'tools/research/results/six_scene_wsl_sync_2728.json')
 print(json.dumps(dict(complete=True,files=len(rows),receipt_sha256=sha(out))))
if __name__=='__main__':main()
