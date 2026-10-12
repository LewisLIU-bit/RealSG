"""Run the unmodified official evaluator on one completed registered scan."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from evaluate_scan200 import verify_evaluator, result_for, esam_result_for

WORK=Path(__file__).resolve().parent
registration=json.loads((WORK/'preregistration.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--scene',required=True);a=p.parse_args()
if a.scene not in registration['scenes']:
    raise ValueError('Scene is not preregistered')
record_path=WORK/(a.scene+'_construction_results.json')
while True:
    if record_path.is_file():
        record=json.loads(record_path.read_text())
        if record.get('complete'):break
    exit_path=WORK/(a.scene+'_construction.exit')
    if exit_path.is_file() and exit_path.read_text().strip()!='0':
        raise RuntimeError('Construction exited unsuccessfully; incomplete maps are not evaluated')
    time.sleep(5)
baseline=json.loads((WORK/'esam_results.json').read_text());assert baseline['complete']
ref=json.loads((WORK/'esam_only_evaluation.json').read_text());assert ref['complete']
verify_evaluator();rows=[]
for item in record['results']:
    result,_,_=result_for(item['scene'],Path(item['output']))
    result.update(profile=item['profile'],frames=item['frames'])
    rows.append(result)
esam_item=next(item for item in baseline['results'] if item['scene']==a.scene)
esam,_,_=esam_result_for(esam_item)
expected=next(item for item in ref['results'] if item['scene_id']==a.scene)['metrics']
for key in ('all_ap_25%','all_ap_50%','all_ap'):
    assert np.isclose(esam['metrics'][key],expected[key],rtol=0,atol=1e-12)
esam['frames']=esam_item['frames'];rows.append(esam)
out=dict(complete=True,single_scan_only=True,full_suite_complete=False,
    scene=a.scene,results=rows,official_evaluator_unchanged=True,GT_in_construction=False,
    ESAM_frozen_baseline_bitwise_protocol_match=True,training=False,new_API_calls=0)
(WORK/(a.scene+'_independent_evaluation.json')).write_text(json.dumps(out,indent=2)+'\n')
for row in rows:print('REGISTERED_SCAN_AP',a.scene,row['profile'],row['metrics'],flush=True)
