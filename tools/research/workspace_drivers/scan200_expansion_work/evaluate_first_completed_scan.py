"""Independent fixed-protocol comparison as the first scan finishes.

The evaluator itself is unchanged. A single completed scan is not the eight-scan
goal and this receipt never replaces the full-suite evaluation_results.json.
"""
import fcntl
import json
import time
from pathlib import Path
import numpy as np
from evaluate_scan200 import verify_evaluator, result_for, esam_result_for

WORK = Path(__file__).resolve().parent
SCENE = json.loads((WORK/'preregistration.json').read_text())['scenes'][0]
mutex = (WORK/'first_evaluation.lock').open('a')
fcntl.flock(mutex, fcntl.LOCK_EX)
record_path = WORK/(SCENE+'_construction_results.json')
while True:
    if record_path.exists():
        construction = json.loads(record_path.read_text())
        if construction.get('complete'):
            break
    failed = WORK/'first_construction.exit'
    if failed.exists() and failed.read_text().strip() != '0':
        raise RuntimeError('First construction failed; cannot evaluate incomplete maps')
    time.sleep(5)
verify_evaluator()
results = []
for item in construction['results']:
    record, _, _ = result_for(item['scene'], Path(item['output']))
    record.update(profile=item['profile'], frames=item['frames'])
    results.append(record)
baseline = json.loads((WORK/'esam_results.json').read_text())
assert baseline['complete']
item = next(item for item in baseline['results'] if item['scene'] == SCENE)
record, _, _ = esam_result_for(item)
reference = json.loads((WORK/'esam_only_evaluation.json').read_text())
expected = next(row for row in reference['results'] if row['scene_id'] == SCENE)['metrics']
assert all(np.isclose(record['metrics'][key], expected[key], rtol=0, atol=1e-12)
           for key in ('all_ap_25%', 'all_ap_50%', 'all_ap'))
results.append(record)
receipt = dict(complete=True, single_completed_scan_only=True,
               expanded_eight_scan_goal_achieved=False, full_suite_result_replaced=False,
               source_registration=construction['registration'],
               same_unmodified_evaluator=True, GT_in_construction=False, training=False,
               new_API_calls=0, results=results)
(WORK/'first_completed_scan_evaluation.json').write_text(json.dumps(receipt, indent=2)+'\n')
for row in results:
    print('FIRST_COMPLETED_SCAN_POINT_AP', row['scene_id'], row['profile'], row['metrics'], flush=True)
print('FIRST_COMPLETED_SCAN_INDEPENDENT_EVALUATION_COMPLETE', flush=True)
