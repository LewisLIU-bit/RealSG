"""Independent pinned evaluation of one completed native-anchor map/graph."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from evaluator_input_audit import audit_then_invoke, write_audit_receipt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCAN = ROOT / 'scan200_work'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--scene', choices=('scene0011_00','scene0015_00','scene0019_00'), default='scene0011_00')
parser.add_argument('--positive-anchor-receipt', type=Path)
args = parser.parse_args()
scene = args.scene
target = Path('/home/lewisliu/datasets/scannet-sg-processed/research_cycle/native_anchor_residual/scannet') / scene

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()

registration_path = SCAN / 'evaluation_results.json'
registration = json.loads(registration_path.read_text())
completion_path = target / 'research_completion.json'
completion = json.loads(completion_path.read_text())
if not (registration['complete'] and completion['complete']
        and completion['algorithm'] == 'native_anchor_residual'
        and completion['scene'] == scene and Path(completion['target']) == target
        and completion['full_pipeline_from_cached_masks']
        and completion['GT_in_construction'] is False and completion['new_API_calls'] == 0):
    raise ValueError('Incomplete or mismatched full-replay receipt')
for name, digest in completion['adapter_sources_sha256'].items():
    if sha(HERE/name) != digest:
        raise ValueError('Candidate code changed after completed replay: '+name)
info = json.loads((SCAN/(scene+'_input.json')).read_text())
if sha(info['manifest']) != info['manifest_sha256'] or completion['manifest_sha256'] != info['manifest_sha256']:
    raise ValueError('Candidate and frozen baseline input manifest differ')
graph_path = target/'topology_map.json'
graph = json.loads(graph_path.read_text())
cloud_name = graph['geometry_provenance']['source']
if Path(cloud_name).name != cloud_name:
    raise ValueError('Published geometry escaped the isolated scene')
if sha(graph_path) != completion['graph_sha256'] or sha(target/cloud_name) != completion['geometry_sha256']:
    raise ValueError('Final map or cloud changed after completion')
for record in json.loads((SCAN/'scannet_evaluator_source.json').read_text())['files']:
    if sha(SCAN/'reference'/record['path']) != record['sha256']:
        raise ValueError('Pinned official evaluator source changed')

# GT is first read only inside this callback, after the fixed wrapper and
# all effective/fallback score inputs have passed the separate signed audit.
def call_pinned_evaluator():
    spec = importlib.util.spec_from_file_location('native_eval', SCAN/'evaluate_scan200.py')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.verify_evaluator()
    return ref.result_for(scene, target)

score_reference = args.positive_anchor_receipt or (
    target.parents[2]/'native_anchor_evidence'/'scannet'/scene/'positive_anchor_receipt.json')
(row, pred, gt), score_audit = audit_then_invoke(
    target, SCAN/'evaluate_scan200.py', call_pinned_evaluator,
    positive_anchor_receipt=score_reference)
row['profile'] = 'native_anchor_residual'
row['baselines'] = {}
for profile in ('v19','ESAM'):
    baseline = next(r for r in registration['results'] if r['scene_id']==scene and r['profile']==profile)
    if baseline['GT_hashes'] != row['GT_hashes']:
        raise ValueError('Candidate GT differs from frozen '+profile)
    row['baselines'][profile] = baseline['metrics']
row['delta_percentage_points'] = {
    profile: {key:100*(row['metrics'][key]-metrics[key])
              for key in ('all_ap_25%','all_ap_50%','all_ap')}
    for profile, metrics in row['baselines'].items()
}
row['completion_sha256'] = sha(completion_path)
row['adapter_sources_sha256'] = completion['adapter_sources_sha256']
out = dict(complete=True,single_scan_only=True,full_three_scan_suite_complete=False,
           full_geometry_replay=True,scene=scene,cycle='native_anchor_residual',
           official_evaluator_unchanged=True,GT_in_construction=False,training=False,
           new_vision_API_calls=0,formal_default='v19',result=row,
           frozen_baseline_receipt_sha256=sha(registration_path),
           evaluator_wrapper_sha256=sha(SCAN/'evaluate_scan200.py'),
           score_inputs_sha256=score_audit['score_inputs_sha256'],
           validated_tracks_sha256=score_audit['validated_tracks_sha256'],
           score_audit_helper_sha256=sha(HERE/'evaluator_input_audit.py'),
           score_input_invocation_guard=score_audit['invocation_guard'])
write_audit_receipt(score_audit, HERE/(scene+'_evaluator_score_audit.json'))
path = HERE/(scene+'_independent_evaluation.json')
serialized = json.dumps(out,indent=2)+'\n'
if path.exists() and path.read_text()!=serialized:
    raise ValueError('Existing independent evaluation differs; preserve for audit')
if not path.exists():
    path.write_text(serialized)
print('NATIVE_ANCHOR_AP',scene,json.dumps(row['metrics']), 'DELTA',json.dumps(row['delta_percentage_points']),flush=True)
