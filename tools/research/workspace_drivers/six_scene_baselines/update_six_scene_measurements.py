"""Import actual signed baseline receipts; never estimate missing scene AP."""
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin')
WORK = ROOT / 'v20_work'
SCANS = ['scene0011_00', 'scene0015_00', 'scene0019_00']
HYPER = ['ai_005_001', 'ai_008_005', 'ai_010_003']
METRICS = ['AP25', 'AP50', 'AP']

def read(p):
    return json.loads((ROOT / p).read_text(encoding='utf-8'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def mean(rows, scenes):
    if not all(s in rows and rows[s].get('complete') for s in scenes):
        return None
    return {m: sum(rows[s]['metrics'][m] for s in scenes) / len(scenes) for m in METRICS}

def normalized(values):
    return {m: values[k] for m,k in zip(METRICS,['all_ap_25%','all_ap_50%','all_ap'])}

def main():
    status = read('v20_work/six_scene_status.json')
    results = read('v20_work/six_scene_baseline_results.json')
    esam = {}
    esam_scans = ROOT / 'scan200_work/esam_evaluation.json'
    for row in json.loads(esam_scans.read_text())['results']:
        if row['scene_id'] in SCANS:
            esam[row['scene_id']] = dict(complete=True, metrics=normalized(row['metrics']),
                source='scan200_work/esam_evaluation.json', source_sha256=sha(esam_scans), protocol='class_agnostic_point_mask_0.50_0.90')
    esam_hyper = ROOT/'v20_work/six_scene_runtime/esam/independent_evaluation.json'
    for row in json.loads(esam_hyper.read_text())['results']:
        esam[row['scene']] = dict(complete=row['complete'], metrics=row['primary_strict_geometry_box_AP'],
            source='v20_work/six_scene_runtime/esam/independent_evaluation.json', source_sha256=sha(esam_hyper),
            protocol='strict_geometry_box_0.50_0.95')
    assert len(esam) == 6
    mv_path = WORK/'six_scene_runtime/mv3dis_native_cli_v3/service_status.json'
    mv_state = json.loads(mv_path.read_text()); assert mv_state['state']=='complete'
    assert (mv_path.parent/'service.exit').read_text().strip()=='0'
    mv = {}
    for row in mv_state['scenes']:
        evaluation = mv_path.parent/(row['scene']+'_evaluation.json')
        assert sha(evaluation)==row['evaluation_sha256']
        ev = json.loads(evaluation.read_text())
        assert sha(ev['native_prediction'])==row['prediction_sha256']==ev['native_prediction_sha256']
        mv[row['scene']] = dict(complete=True, metrics=normalized(row['metrics']), predictions=row['predictions'],
            source=str(evaluation.relative_to(ROOT)), source_sha256=sha(evaluation), prediction_sha256=row['prediction_sha256'],
            protocol='class_agnostic_point_mask_0.50_0.90')
    mc_path = WORK/'six_scene_runtime/maskclustering_depth_recovery_v2/service_status.json'
    mc_state = json.loads(mc_path.read_text())
    mc={}
    for row in mc_state['scenes']:
        if row['state'].startswith('complete'):
            ev_path=Path(row['evaluation_path']); assert sha(ev_path)==row['evaluation_sha256']
            ev=json.loads(ev_path.read_text())
            mc[row['scene']]=dict(complete=True, metrics=row['metrics'], predictions=row['predictions'],
                source=str(ev_path.relative_to(ROOT)), source_sha256=sha(ev_path), prediction_sha256=ev['prediction_sha256'],
                protocol=ev['protocol']['protocol'])
        else:
            mc[row['scene']]=dict(complete=False,state=row['state'])
    for s in SCANS+HYPER:
        mc.setdefault(s,dict(complete=False,state='pending'))
    if mean(mc,SCANS+HYPER) is not None:
        assert mc_state['state']=='complete' and mc_state['official_source_unchanged']
        assert (mc_path.parent/'service.exit').read_text().strip()=='0'
        for row in mc_state['scenes']:
            ev_path=Path(row['evaluation_path']); completion=json.loads((ev_path.parent/'construction_completion.json').read_text())
            assert sha(completion['output'])==completion['output_sha256']==mc[row['scene']]['prediction_sha256']
    summary=dict(schema='eviscene.actual_six_scene_baseline_measurements.v2', updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        fixed_cohort=SCANS+HYPER, formal_default='v19', equal_scene_weights=[1/6]*6,
        protocols={'scannet':'class-agnostic point-mask AP .50-.90','hypersim':'strict geometry-box AP .50-.95; >=; native strict=False'},
        composite_is_user_defined_not_single_official_benchmark=True, new_algorithm_attempts_since_user_cap='0/3', training=False,
        ESAM=dict(per_scene=esam, scannet_mean=mean(esam,SCANS),hypersim_mean=mean(esam,HYPER),six_scene_composite=mean(esam,SCANS+HYPER)),
        MV3DIS=dict(per_scene=mv,scannet_mean=mean(mv,SCANS),hypersim_mean=None,six_scene_composite=None,
            actual_frontend='Official GroundingDINO + SAM2.1-Hiera-L, fixed 125 frames; not CropFormer',
            unchanged_official_core=True, native_confidence='constant1.0',hypersim_status='pending native input/superpoint adaptation; no completed Hypersim AP'),
        MaskClustering=dict(per_scene=mc,scannet_mean=mean(mc,SCANS),hypersim_mean=mean(mc,HYPER),six_scene_composite=mean(mc,SCANS+HYPER),
            state=mc_state['state'], full_official_paper_reproduction=False,
            variant='Unmodified official graph/postprocessing and native CUDA BallQuery, existing fullshape-v2 CropFormer cache; all selected frames step1',
            box_source='Axis-aligned bounds of predicted measured masks; no learned or amodal box head',
            recovery='Uniformly apply existing native depth>0 and depth<20 criterion before float-depth projection. Four byte-identical input-domain results reused, two failed scenes recovered.',
            recovery_status_sha256=sha(mc_path)))
    new_frontend=WORK/'six_scene_runtime/mv3dis_hypersim_frontend_v1/service_status.json'
    if new_frontend.exists():
        summary['MV3DIS']['new_hypersim_frontend']=dict(service='v20_work/six_scene_runtime/mv3dis_hypersim_frontend_v1',
            status=json.loads(new_frontend.read_text()),status_sha256=sha(new_frontend),full_3D_AP_complete=False)
    path=WORK/'six_scene_runtime/actual_baseline_measurements_v2.json'
    path.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    results['updated_at_utc']=summary['updated_at_utc']
    for name,data in [('ESAM',summary['ESAM']),('MV3DIS',summary['MV3DIS']),('MaskClustering',summary['MaskClustering'])]:
        target=results.setdefault(name,{})
        target.update(per_scene=data['per_scene'],scannet_arithmetic_mean=data['scannet_mean'],hypersim_arithmetic_mean=data['hypersim_mean'],
            six_scene_mean_AP=data['six_scene_composite']['AP'] if data['six_scene_composite'] else None,
            six_scene_composite=data['six_scene_composite'],actual_measurement_receipt=str(path.relative_to(ROOT)),receipt_sha256=sha(path))
        if name=='MV3DIS':
            target.update(backend_rerun='Actual official native core + independent evaluation complete on all three ScanNet anchors',
                frontend='Official GroundingDINO + SAM2.1-Hiera-L; signed key adapter preserves all mask/conf/score values',
                full_six_scene_complete=False)
            target['new_hypersim_frontend']=summary['MV3DIS'].get('new_hypersim_frontend')
        if name=='MaskClustering':
            target.update(state=data['state'],variant=data['variant'],full_official_paper_reproduction=False)
    results['other_baselines'].update(MV3DIS='ScanNet native frontend + 3D/evaluation complete; Hypersim pending',
        MaskClustering='Native graph with existing CropFormer-v2 adapter; see actual per-scene results and explicit scope',
        Open3DIS='Pinned text source fetched; complete weights/runtime not available')
    for row in status['baselines']:
        row['runtime_recheck']='WSL access restored; actual receipts/processes inspected 2026-10-16 local'
        name=row['name']
        if name in ['ESAM','MV3DIS','MaskClustering']:
            data=summary[name]
            row.update(cohort_complete=data['six_scene_composite'] is not None,
                six_scene_mean_AP=data['six_scene_composite']['AP'] if data['six_scene_composite'] else None,
                scannet_arithmetic_mean=data['scannet_mean'],hypersim_arithmetic_mean=data['hypersim_mean'],
                per_scene=data['per_scene'],actual_new_inference_this_turn=True,actual_receipt=str(path.relative_to(ROOT)))
        if name=='MV3DIS':
            row['status']='Official native 2D + 3D inference/evaluation complete on three ScanNet anchors; Hypersim AP pending'
            row['backend_failure']='Historical input-key and processed.txt early-marker failures preserved; resolved by signed key-only cache adapter and fresh isolated native CLI cwd'
        if name=='MaskClustering':
            row['status']=mc_state['state']+': native graph, common CropFormer-v2 frontend adapter; full official paper reproduction false'
        if name=='Open3DIS':
            row['status']='Pinned official text source fetched; complete compatible weights/runtime still missing'
    status['updated_at_utc']=summary['updated_at_utc']
    status['v19']['evidence_status']='Existing frozen v19 ScanNet receipts retained; no complete new Hypersim GPT provenance/map/AP'
    status['inputs']['validation_recovery_on_actual_inputs_executed']=True
    status['inputs']['validation_complete']=[True,True,True]
    status['inputs']['validation_receipt']='v20_work/hypersim_transfer_inputs/validation_recovery_v2/receipt.json'
    status['blocker']='Persistent GPT image relay connection failure; local WSL/GPU execution is available'
    for p,val in [(WORK/'six_scene_status.json',status),(WORK/'six_scene_baseline_results.json',results)]:
        p.write_text(json.dumps(val,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({name:{k:v for k,v in summary[name].items() if k.endswith('mean') or k=='six_scene_composite'} for name in ['ESAM','MV3DIS','MaskClustering']}))

if __name__=='__main__':
    main()
