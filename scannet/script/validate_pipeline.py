"""Read existing RealSG scene graphs and validate native output consistency.

No generation, model calls, benchmark comparisons or parameter updates.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'script/include'))
from topology_map import TopologyMap


def validate_scene(scene):
    scene = Path(scene).expanduser().resolve()
    graph = json.loads((scene / 'topology_map.json').read_text())
    loader = TopologyMap()
    loader.read_from_json(json.dumps(graph))
    nodes = graph['object_nodes']['nodes'] or {}
    for key, node in nodes.items():
        if np.asarray(node['visual_embedding']).shape != (256,) or np.asarray(node['text_embedding']).shape != (384,):
            raise ValueError(f'Object feature interface changed: {key}')
    for key, part in (graph.get('part_nodes') or {}).items():
        geometry_only = part.get('semantic_feature_space') == 'geometry_only_no_visual_embedding'
        if geometry_only and (part['semantic_embedding'] is not None
                or len(set(part.get('observed_frames', []))) < 2):
            raise ValueError(f'Geometry-only part has invalid feature or frame evidence: {key}')
        if not geometry_only and np.asarray(part['semantic_embedding']).shape != (1024,):
            raise ValueError(f'Part feature space changed: {key}')
        if part['parent_id'] is not None and str(part['parent_id']) not in nodes:
            raise ValueError(f'Part references a removed parent: {key}')
        if loader.get_entity(key) is None:
            raise ValueError('Unified entity query lost a part')
    for edge in graph.get('part_relations') or []:
        part = graph['part_nodes'][edge['source_id']]
        geometry_only = part.get('semantic_feature_space') == 'geometry_only_no_visual_embedding'
        evidence = (min(len(set(part.get('observed_frames', []))), edge.get('evidence_frames', 0))
                    if geometry_only else part.get('parent_evidence_frames', 0))
        if part['status'] != 'confirmed' or part['parent_id'] != edge['target_id'] or evidence < 2:
            raise ValueError('Hierarchy edge lacks stable multi-view ownership')
        if edge not in graph['scene_graph']['edges']:
            raise ValueError('Hierarchy relation is only a visualization overlay')
    provenance = graph.get('geometry_provenance')
    if provenance:
        import open3d as o3d
        from scipy.spatial.transform import Rotation
        geometry = o3d.io.read_point_cloud(str(scene/provenance['source']))
        points = np.asarray(geometry.points)
        colors = np.rint(np.asarray(geometry.colors)*255).astype(int)
        encoded = colors[:, 0]+255*colors[:, 1]+255**2*colors[:, 2]
        if set(str(x) for x in np.unique(encoded) if x > 0) != set(nodes):
            raise ValueError('Published geometry and canonical object IDs disagree')
        for gid, node in nodes.items():
            shape = node['shape']
            rotation = Rotation.from_quat([shape['orientation'][k] for k in ['x', 'y', 'z', 'w']]).as_matrix()
            local = (points[encoded == int(gid)]-np.asarray(node['position'])) @ rotation
            extent = np.array([shape[k] for k in ['length','width','height']])
            if not np.all(np.abs(local) <= extent/2+1e-5):
                raise ValueError(f'Published box does not contain its geometry: {gid}')
        for hypothesis in (graph.get('edge_hypotheses') or {}).values():
            for edge in (hypothesis.get('edges') or {}).values():
                a, b = edge['source_id'], edge['target_id']
                delta = np.asarray(nodes[b]['position'])-nodes[a]['position']
                distance = np.linalg.norm(delta)
                if (not np.isclose(edge['distance'], distance, atol=1e-5)
                        or not np.allclose(edge['direction'], delta/distance, atol=1e-5)):
                    raise ValueError('Spatial edges do not describe current box centers')
    tracks_path = scene/'validated_object_tracks.json'
    if not tracks_path.exists():
        tracks_path = scene/'object_tracks.json'
    fusion_module = graph.get('pipeline_provenance', {}).get('fusion_module')
    if fusion_module and fusion_module != 'legacy_cpp' and not tracks_path.exists():
        raise FileNotFoundError('Default component graph is missing object track provenance')
    tracks = json.loads(tracks_path.read_text()) if tracks_path.exists() else {}
    for fid in tracks.values():
        frames = fid['observed_frames']
        if len(frames) != len(set(frames)) or len(frames) < 2:
            raise ValueError('Object confirmation does not use distinct frames')
    return {'message': '正式图接口验证通过', 'scene': str(scene), 'objects': len(nodes),
            'confirmed_parts': sum(p['status'] == 'confirmed' for p in loader.part_nodes.values()),
            'part_of_edges': len(loader.part_relations)}



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed-scene', action='append', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    scenes = [Path(scene).expanduser().resolve() for scene in args.processed_scene]
    if any(output == scene / 'topology_map.json' for scene in scenes):
        parser.error('Validation output cannot replace an input graph')
    records = []
    for scene in scenes:
        try:
            records.append({'status': 'passed', **validate_scene(scene)})
        except Exception as error:
            records.append({'status': 'failed', 'scene': str(scene),
                            'error_type': type(error).__name__, 'error': str(error)})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'records': records}, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(records, ensure_ascii=False), flush=True)
    sys.exit(1 if any(record['status'] == 'failed' for record in records) else 0)
