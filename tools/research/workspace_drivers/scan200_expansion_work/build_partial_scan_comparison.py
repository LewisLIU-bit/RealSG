"""Create a signed partial comparison without implying suite completion."""
import hashlib
import json
from pathlib import Path

WORK=Path(__file__).resolve().parent
ROOT=Path('/home/lewisliu/datasets/scannet-sg-processed')
REPO=Path('/home/lewisliu/PartAware-SG')
SCENES=['scene0025_00','scene0030_00','scene0046_00','scene0050_00','scene0063_00']
KEYS=['all_ap_25%','all_ap_50%','all_ap']
EXPECTED={'scene0025_00':49,'scene0030_00':63,'scene0046_00':62,'scene0050_00':117,'scene0063_00':15}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

registration=json.loads((WORK/'preregistration.json').read_text())
assert registration['scenes']==SCENES and registration['training'] is False
baseline=json.loads((WORK/'esam_only_evaluation.json').read_text());assert baseline['complete']
baseline_by={row['scene_id']:row for row in baseline['results']}
assert all(scene in baseline_by for scene in SCENES)
comparisons=[]
for scene in SCENES:
    if scene=='scene0025_00':
        path=WORK/'first_completed_scan_evaluation.json'
    else:
        path=WORK/(scene+'_independent_evaluation.json')
    cache=ROOT/'gpt_vision_cache/scannet'/scene
    raw=list((cache/'vlm_responses').glob('*.json')) if (cache/'vlm_responses').is_dir() else []
    parsed=list((cache/'vlm_parsed').glob('*.json')) if (cache/'vlm_parsed').is_dir() else []
    provenance_path=cache/'recognition_provenance.json'
    provenance=json.loads(provenance_path.read_text()) if provenance_path.is_file() else None
    complete=bool(provenance and provenance.get('complete') and
                  len(provenance.get('frames',[]))==EXPECTED[scene] and
                  len(parsed)==EXPECTED[scene])
    row=dict(scene=scene,selected_frames=EXPECTED[scene],cache_raw_response_count=len(raw),
             cache_parsed_count=len(parsed),cache_complete=complete,
             manifest_sha256=sha(Path(json.loads((WORK/(scene+'_input.json')).read_text())['manifest'])),
             cache_request_fingerprint=provenance.get('request_fingerprint') if provenance else None,
             first_cache_response_count=provenance.get('unique_cached_api_responses') if provenance else None,
             billing_of_failed_requests='unknown')
    if path.is_file():
        evaluation=json.loads(path.read_text())
        assert evaluation.get('complete') and not evaluation.get('expanded_eight_scan_goal_achieved',False)
        rows={item['profile']:item for item in evaluation['results'] if item.get('scene_id')==scene}
        expected_esam=baseline_by[scene]['metrics']
        assert 'ESAM' in rows
        assert all(abs(rows['ESAM']['metrics'][k]-expected_esam[k])<1e-12 for k in KEYS)
        row['evaluation_complete']=True
        row['evaluation_receipt_sha256']=sha(path)
        row['metrics']={name:{k:float(info['metrics'][k]) for k in KEYS}
                        for name,info in rows.items()}
        row['prediction_hashes']={name:info.get('prediction_sha256') for name,info in rows.items()}
    else:
        row['evaluation_complete']=False
        row['metrics']={}
    comparisons.append(row)

result=dict(complete=True,partial=True,full_eight_scan_goal_achieved=False,
    formal_default='v19',frozen_ESAM_weight_sha256=baseline_by[SCENES[0]]['checkpoint_sha256'],
    construction_sha256=registration['construction_sha256'],
    evaluator='unchanged pinned OpenMMLab class-agnostic point-mask AP on full official reconstructed mesh',
    mean_iou_range='.50-.90',GT_in_construction=False,training=False,
    existing_five_scan_ESAM_inference_rerun=False,all_new_scan_summaries=comparisons)
(WORK/'partial_scan_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print('PARTIAL_SCAN_COMPARISON_RECEIPT_WRITTEN',
      sum(row['evaluation_complete'] for row in comparisons),'of',len(comparisons),'scans evaluated')
