"""GT-free read-only lineage of whole peer queries and published residuals."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parents[1]
SCENE = 'scene0011_00'
TARGET = Path('/home/lewisliu/datasets/scannet-sg-processed/research_cycle/native_anchor_residual/scannet')/SCENE
SAGE = TARGET.parents[2]/'sage_verified_core'/'scannet'/SCENE

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):
            digest.update(block)
    return digest.hexdigest()

evaluation=read(WORK/(SCENE+'_independent_evaluation.json'))
assert evaluation['complete'] and evaluation['full_geometry_replay']
completion=read(TARGET/'research_completion.json')
assert completion['complete'] and completion['graph_sha256']==evaluation['result']['graph_sha256']
audit=read(TARGET/'source_agreement_audit.json')
old_audit=read(SAGE/'source_agreement_audit.json')
assert audit['GT_in_construction'] is False and old_audit['GT_in_construction'] is False
item=next(row for row in read(ROOT/'v20_work/four_domain_confirmation_registration.json')['items'] if row['scene']==SCENE)
peer=Path(item['peer'])
assert sha(peer)==completion['peer_sha256']
with np.load(peer,allow_pickle=False) as saved:
    sizes=saved['masks'].sum(1)
    scores=saved['scores'].copy()
old_eval=next(row for row in read(ROOT/'v20_work/sage_verified_core_evaluation.json')['results'] if row['scene_id']==SCENE)
old_predictions={str(row['node_id']):row for row in old_eval['predictions']}
current_objects={str(row['node_id']):row for row in audit['objects']}
old_by_peer={row['source_index']:row for row in old_audit['objects'] if row['source']=='ESAM_geometric_peer'}
rows=[]
for prediction in sorted(evaluation['result']['predictions'],key=lambda row:-row['confidence']):
    origin=current_objects.get(str(prediction['node_id']))
    if origin is None or origin['source']!='ESAM_geometric_peer':
        continue
    index=int(origin['source_index'])
    old=old_by_peer.get(index)
    previous=old_predictions.get(str(old['node_id'])) if old else None
    rows.append(dict(node_id=str(prediction['node_id']),label=prediction['label'],
        original_peer_index=index,original_refined_peer_vertices=int(sizes[index]),
        original_model_score=float(scores[index]),published_mesh_points=int(origin['points']),
        evaluated_vertices=prediction['vertices'],published_score=prediction['confidence'],
        published_mesh_fraction_of_refined_peer=float(origin['points']/sizes[index]),
        current_name_evidence=origin['name_evidence'],
        same_query_previous_SAGE_prediction=previous,
        whole_query_score_reused_exactly=previous is not None and previous['confidence']==prediction['confidence']))
out=dict(complete=True,scene=SCENE,GT_read=False,scores_or_predictions_rewritten=False,
    source_audit_sha256=sha(TARGET/'source_agreement_audit.json'),
    previous_SAGE_audit_sha256=sha(SAGE/'source_agreement_audit.json'),
    refined_peer_sha256=sha(peer),evaluation_receipt_sha256=sha(WORK/(SCENE+'_independent_evaluation.json')),
    rows=rows,limits=['No GT overlap matrix or ignored-region FP assignment is computed.',
    'Published mesh fraction is a source-arbitration diagnostic, not a new AP or automatic score correction.'])
(HERE/'scene0011_residual_lineage.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(rows[:8],indent=2),flush=True)
