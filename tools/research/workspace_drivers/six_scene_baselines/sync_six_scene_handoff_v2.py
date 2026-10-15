"""Validate prior canonical hashes, then sync named code/docs/compact receipts only."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin')
REPO=Path('/home/lewisliu/PartAware-SG')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    prior_path=ROOT/'outputs/six_scene_wsl_sync_2726.json'
    if not prior_path.exists(): prior_path=ROOT/'outputs/cross_domain_wsl_sync_receipt.json'
    prior_hash=sha(prior_path)
    previous=json.loads(prior_path.read_text())
    expected={row['destination']:row['sha256'] for row in previous['records']}
    pairs=[('AGENTS.md','AGENTS.md'),('outputs/README_PartAware-SG.md','README.md'),
        ('outputs/RESEARCH_REPORT.md','docs/RESEARCH_REPORT.md'),('outputs/RESEARCH_LOG.html','RESEARCH_LOG.html'),
        ('outputs/RESEARCH_LOG.tex','RESEARCH_LOG.tex')]
    for name in ['hypersim_cross_domain_preregistration.json','measured_entity_envelope_complete_mean_receipt.json',
                 'six_scene_decision.json','six_scene_status.json','six_scene_baseline_results.json']:
        pairs.append(('v20_work/'+name,'tools/research/results/'+name))
    for name in ['cross_domain_report_qa.json','six_scene_report_qa_2726.json','six_scene_latex_compile_2726.json']:
        pairs.append(('outputs/'+name,'tools/research/results/'+name))
    for path in [
        'actual_baseline_measurements_v2.json',
        'mv3dis_native_cli_v3/service_status.json','mv3dis_native_cli_v3/frozen_spec.json',
        'maskclustering_native_graph_v1/service_spec.json','maskclustering_native_graph_v1/service_status.json',
        'maskclustering_depth_recovery_v2/service_status.json','maskclustering_depth_recovery_v2/frozen_spec.json',
        'maskclustering_depth_recovery_v2/depth_audit.json','maskclustering_ballquery_ninja_recovery/build_receipt.json',
        'mv3dis_hypersim_frontend_v1/frozen_spec.json',
    ]:
        pairs.append(('v20_work/six_scene_runtime/'+path,'tools/research/results/six_scene_baselines/'+path))
    for name in ['run_maskclustering_six.py','audit_maskclustering_depth.py','recover_maskclustering_depth.py',
                 'run_mv3dis_hypersim_frontend.py','mv3dis_native_cli_v3.py','adapt_mv3dis_frame_keys.py',
                 'update_six_scene_measurements.py','update_baseline_report_2726.py','six_scene_report_qa_2726.cjs',
                 'build_official_ball_query_v2.py','sync_six_scene_handoff_v2.py']:
        pairs.append(('v20_work/'+name,'tools/research/workspace_drivers/six_scene_baselines/'+name))
    actual=json.loads((ROOT/'v20_work/six_scene_runtime/actual_baseline_measurements_v2.json').read_text())
    for row in actual['MaskClustering']['per_scene'].values():
        ev=ROOT/row['source']; completion=ev.parent/'construction_completion.json'
        name=ev.parent.name
        pairs.extend([(str(ev.relative_to(ROOT)),'tools/research/results/six_scene_baselines/MaskClustering/'+name+'/evaluation.json'),
                      (str(completion.relative_to(ROOT)),'tools/research/results/six_scene_baselines/MaskClustering/'+name+'/construction_completion.json')])
    for row in actual['MV3DIS']['per_scene'].values():
        pairs.append((row['source'],'tools/research/results/six_scene_baselines/MV3DIS/'+Path(row['source']).name))
    records=[]
    for source,target in pairs:
        src=ROOT/source; dst=REPO/target
        assert src.is_file() and dst.resolve().is_relative_to(REPO.resolve())
        before=sha(dst) if dst.exists() else None
        if str(dst) in expected:
            assert before==expected[str(dst)],f'Canonical file changed after prior sync: {target}'
        elif dst.exists():
            assert before==sha(src),f'New named target already exists with different bytes: {target}'
        records.append(dict(source=str(src),destination=str(dst),before_sha256=before,sha256=sha(src)))
    for row in records:
        dst=Path(row['destination']); dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(row['source'],dst); assert sha(dst)==row['sha256']
    receipt=dict(schema='eviscene.six_scene_canonical_sync.v2',created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        complete=True,report='27.26',formal_default='v19',images_weights_or_data_copied=False,
        prior_sync_receipt_sha256=prior_hash,records=records)
    path=ROOT/'outputs/six_scene_wsl_sync_2726.json'; path.write_text(json.dumps(receipt,indent=2)+'\n')
    target=REPO/'tools/research/results/six_scene_wsl_sync_2726.json'; shutil.copyfile(path,target)
    print(json.dumps(dict(complete=True,files=len(records),receipt_sha256=sha(path))))
    subprocess.run(['git','status','--short'],cwd=REPO,check=True)
if __name__=='__main__': main()
