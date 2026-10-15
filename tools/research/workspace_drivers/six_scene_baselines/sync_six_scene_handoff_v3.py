"""Synchronize reviewed 27.27 docs and compact receipts with prior-hash guards."""
import datetime,hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin');REPO=Path('/home/lewisliu/PartAware-SG')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 prior=ROOT/'outputs/six_scene_wsl_sync_2726.json'; assert prior.is_file()
 expected={r['destination']:r['sha256'] for r in json.loads(prior.read_text())['records']}
 pairs=[('AGENTS.md','AGENTS.md'),('outputs/README_PartAware-SG.md','README.md'),('outputs/RESEARCH_REPORT.md','docs/RESEARCH_REPORT.md'),('outputs/RESEARCH_LOG.html','RESEARCH_LOG.html'),('outputs/RESEARCH_LOG.tex','RESEARCH_LOG.tex')]
 for name in ['hypersim_cross_domain_preregistration.json','measured_entity_envelope_complete_mean_receipt.json','six_scene_decision.json','six_scene_status.json','six_scene_baseline_results.json']:
  pairs.append(('v20_work/'+name,'tools/research/results/'+name))
 for name in ['cross_domain_report_qa.json','six_scene_report_qa_2727.json','six_scene_latex_compile_2727.json']:
  pairs.append(('outputs/'+name,'tools/research/results/'+name))
 runtime=['actual_baseline_measurements_v2.json','mv3dis_native_cli_v3/service_status.json','mv3dis_native_cli_v3/frozen_spec.json',
  'mv3dis_hypersim_frontend_v1/frozen_spec.json','mv3dis_hypersim_frontend_v1/service_status.json','mv3dis_hypersim_frontend_v1/3d_contract_audit.json',
  'maskclustering_native_graph_v1/service_spec.json','maskclustering_native_graph_v1/service_status.json',
  'maskclustering_depth_recovery_v2/service_status.json','maskclustering_depth_recovery_v2/frozen_spec.json',
  'maskclustering_depth_recovery_v2/depth_audit.json','maskclustering_ballquery_ninja_recovery/build_receipt.json']
 for name in runtime:pairs.append(('v20_work/six_scene_runtime/'+name,'tools/research/results/six_scene_baselines/'+name))
 drivers=['adapt_mv3dis_frame_keys.py','audit_maskclustering_depth.py','build_official_ball_query_v2.py','mv3dis_native_cli_v3.py',
  'recover_maskclustering_depth.py','run_maskclustering_six.py','run_mv3dis_hypersim_frontend.py','audit_mv3dis_hypersim_3d_contract.py',
  'update_mv3dis_frontend_completion_2726.py','update_mv3dis_handoff_2727.py','six_scene_report_qa_2727.cjs',
  'update_six_scene_measurements.py','update_baseline_report_2726.py','sync_six_scene_handoff_v3.py','commit_six_scene_handoff_2727.py']
 for name in drivers:pairs.append(('v20_work/'+name,'tools/research/workspace_drivers/six_scene_baselines/'+name))
 actual=json.loads((ROOT/'v20_work/six_scene_runtime/actual_baseline_measurements_v2.json').read_text())
 for row in actual['MaskClustering']['per_scene'].values():
  e=ROOT/row['source']; c=e.parent/'construction_completion.json'; folder=e.parent.name
  pairs += [(str(e.relative_to(ROOT)),'tools/research/results/six_scene_baselines/MaskClustering/'+folder+'/evaluation.json'),
            (str(c.relative_to(ROOT)),'tools/research/results/six_scene_baselines/MaskClustering/'+folder+'/construction_completion.json')]
 for row in actual['MV3DIS']['per_scene'].values():pairs.append((row['source'],'tools/research/results/six_scene_baselines/MV3DIS/'+Path(row['source']).name))
 rows=[]
 for src,dst in pairs:
  sp=ROOT/src;dp=REPO/dst;assert sp.is_file() and dp.resolve().is_relative_to(REPO.resolve())
  before=sha(dp) if dp.exists() else None
  if str(dp) in expected:assert before==expected[str(dp)],'Prior canonical target changed independently: '+dst
  elif dp.exists():assert before==sha(sp),'New target exists with different content: '+dst
  rows.append(dict(source=str(sp),destination=str(dp),before_sha256=before,sha256=sha(sp)))
 for row in rows:
  dst=Path(row['destination']);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(row['source'],dst);assert sha(dst)==row['sha256']
 receipt=dict(schema='eviscene.six_scene_canonical_sync.v3',created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  complete=True,report='27.27',formal_default='v19',images_weights_or_dataset_copied=False,prior_sync_receipt_sha256=sha(prior),records=rows)
 out=ROOT/'outputs/six_scene_wsl_sync_2727.json';out.write_text(json.dumps(receipt,indent=2)+'\n')
 shutil.copyfile(out,REPO/'tools/research/results/six_scene_wsl_sync_2727.json')
 print(json.dumps(dict(complete=True,files=len(rows),receipt_sha256=sha(out))))
 subprocess.run(['git','status','--short'],cwd=REPO,check=True)
if __name__=='__main__':main()
