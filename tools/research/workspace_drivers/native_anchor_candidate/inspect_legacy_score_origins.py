"""GT-free diagnosis of score origins in one completed candidate."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = Path('/home/lewisliu/datasets/scannet-sg-processed/research_cycle/native_anchor_residual/scannet/scene0011_00')
REFERENCE = Path('/home/lewisliu/datasets/scannet-sg-processed/research_cycle/native_anchor_evidence/scannet/scene0011_00/positive_anchor_receipt.json')

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def nongemetric(node):
    return {key: value for key, value in node.items() if key not in ('position', 'shape')}

completion = read(TARGET/'research_completion.json')
assert completion['complete'] and sha(REFERENCE) == completion['anchor_receipt_sha256']
signature = read(REFERENCE)
for name in ('graph', 'tracks'):
    assert sha(signature['files'][name]['path']) == signature['files'][name]['sha256']
graph = read(TARGET/'topology_map.json')
assert sha(TARGET/'topology_map.json') == completion['graph_sha256']
tracks = read(TARGET/'validated_object_tracks.json')
prior_graph = read(signature['files']['graph']['path'])
prior_tracks = read(signature['files']['tracks']['path'])
missing = []
mismatches = []
for key, node in graph['object_nodes']['nodes'].items():
    track = tracks.get(key, {})
    if 'confidence' not in node:
        prior = prior_graph['object_nodes']['nodes'].get(key)
        missing.append(dict(node_id=key, label=node.get('name'),
            signed_native_key=key in signature['native_keys'],
            finite_track_confidence=isinstance(track.get('confidence'), (float,int))
                and not isinstance(track.get('confidence'),bool) and math.isfinite(track['confidence']),
            full_track_equal_signed_reference=track == prior_tracks.get(key),
            node_equal_signed_reference_except_position_shape=prior is not None
                and nongemetric(node) == nongemetric(prior)))
    elif track.get('confidence') != node['confidence']:
        mismatches.append(dict(node_id=key, label=node.get('name'),
                               graph_score=node['confidence'], track_score=track.get('confidence')))
out = dict(complete=True, GT_read=False, scores_rewritten=False,
    scene='scene0011_00', graph_sha256=completion['graph_sha256'],
    current_tracks_sha256=sha(TARGET/'validated_object_tracks.json'),
    anchor_reference_receipt_sha256=sha(REFERENCE),
    signed_reference_files={name:signature['files'][name] for name in ('graph','tracks')},
    graph_nodes=len(graph['object_nodes']['nodes']),
    missing_graph_confidence_nodes=missing, explicit_score_mismatches=mismatches)
(HERE/'legacy_score_origin_diagnosis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(graph_nodes=out['graph_nodes'], missing=len(missing),
    all_missing_have_signed_track_and_node_origin=all(
        row['signed_native_key'] and row['finite_track_confidence']
        and row['full_track_equal_signed_reference']
        and row['node_equal_signed_reference_except_position_shape'] for row in missing),
    explicit_score_mismatches=len(mismatches)),indent=2),flush=True)
