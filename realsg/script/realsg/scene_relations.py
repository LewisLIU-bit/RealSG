"""Relations over immutable final coarse/fine nodes; no identity propagation."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .gpt_vision import atomic_json
from .stage_evidence import asset

POLICY = {
    'schema': 'realsg_scene_relations_v1', 'max_dispatches': 4,
    'max_seconds': 900., 'runtime_fraction': .10, 'sample_points': 1536,
    'candidate_gap_m': .18, 'near_surface_m': .12,
    'max_support_candidates': 3, 'pairs_per_batch': 40,
    'min_visible_pixels': 40, 'max_ids_per_level_view': 32,
    'review_views': 2, 'max_review_side': 1280,
    'scope': 'independent coarse/fine; cross-level fine to coarse structure only',
    'surface_distance': 'deterministic sample minimum; upper bound on observed minimum',
}


def read(path):
    return json.loads(Path(path).read_text())


def final_roots(build):
    build = Path(build)
    hierarchy = build / 'hierarchy'
    coarse = (hierarchy / 'retained_coarse' if (hierarchy / 'outdoor_exclusion.json').exists()
              else build / 'final_object_refinement')
    return coarse, hierarchy


def load_scene(build):
    build = Path(build).resolve(strict=True)
    coarse, fine = final_roots(build)
    graphs = {'coarse': read(coarse / 'native/topology_map.json'),
              'fine': read(fine / 'topology_map_fine.json')}
    hierarchy = read(fine / 'hierarchy.json')
    source = read(coarse / 'final_source_manifest.json')
    geometry = coarse / 'final_source_geometry.npz'
    if not geometry.exists():
        geometry = coarse / 'source_geometry.npz'
    with np.load(geometry, allow_pickle=False) as z:
        points = z['points'].copy()
    with np.load(fine / 'hierarchy.npz', allow_pickle=False) as z:
        fine_owner = z['fine_owner'].copy()
        proposal_owner = z['coarse_owner'].copy()
    if len(points) != len(fine_owner) or len(points) != len(proposal_owner):
        raise ValueError('Relation source and final owner domains differ')
    mapping = {int(k): int(v) for k, v in hierarchy['parent_proposal_to_native'].items()}
    coarse_owner = np.zeros_like(proposal_owner)
    for key, value in mapping.items():
        coarse_owner[proposal_owner == key] = value
    supports = {}
    inputs = [asset(geometry), asset(fine / 'hierarchy.npz'), asset(fine / 'hierarchy.json'),
              asset(coarse / 'final_source_manifest.json')]
    for level, root in [('coarse', coarse), ('fine', fine)]:
        path = root / 'final_support/support_manifest.json'
        supports[level] = read(path)
        inputs.append(asset(path))
        inputs.append(asset(coarse / 'native/topology_map.json' if level == 'coarse'
                            else fine / 'topology_map_fine.json'))
    owners = {'coarse': coarse_owner, 'fine': fine_owner}
    for level, owner in owners.items():
        if {str(int(i)) for i in np.unique(owner) if i > 0} != set(graphs[level]['object_nodes']['nodes']):
            raise ValueError('Final relation node/point IDs disagree: ' + level)
    return {'build': build, 'coarse_root': coarse, 'fine_root': fine, 'source': source,
            'points': points, 'owners': owners, 'graphs': graphs, 'hierarchy': hierarchy,
            'supports': supports, 'mapping': mapping, 'inputs': inputs,
            'frames': {str(f['frame_id']): f for f in source['frames']}}


def summarize_nodes(scene, policy=POLICY):
    points = scene['points']
    nodes = {}
    for level, owner in scene['owners'].items():
        order = np.argsort(owner, kind='stable')
        labels, starts, counts = np.unique(owner[order], return_index=True, return_counts=True)
        for label, start, count in zip(labels, starts, counts):
            if label <= 0:
                continue
            node = scene['graphs'][level]['object_nodes']['nodes'][str(int(label))]
            rows = order[start:start + count]
            p = points[rows]
            indices = np.linspace(0, len(p) - 1, min(policy['sample_points'], len(p)), dtype=int)
            sample = p[indices].astype(float)
            uid = level + ':' + str(int(label))
            nodes[uid] = {'id': str(int(label)), 'level': level, 'name': node['name'],
                          'center': np.asarray(node['position'], float),
                          'lower': np.min(p, axis=0).astype(float),
                          'upper': np.max(p, axis=0).astype(float), 'sample': sample,
                          'count': int(count), 'tree': cKDTree(sample),
                          'structure': level == 'coarse' and str(int(label)) not in
                          {str(x) for x in scene['hierarchy']['child_to_parent'].values()}}
    return nodes


def estimate_up(scene, nodes):
    """Explicit vector, or independently checked floor plane; never assume world Z."""
    explicit = scene['source'].get('gravity_up')
    if explicit is not None:
        u = np.asarray(explicit, float)
        if u.shape != (3,) or not np.isfinite(u).all() or np.linalg.norm(u) < .5:
            raise ValueError('Invalid declared relation gravity')
        return u / np.linalg.norm(u), {'source': 'declared_gravity_up'}
    camera = np.asarray([np.loadtxt(f['pose'])[:3, 3] for f in scene['frames'].values()])
    fits = []
    for uid, n in nodes.items():
        if n['level'] != 'coarse' or n['name'].strip().lower() != 'floor':
            continue
        p = n['sample']
        if len(p) < 100:
            continue
        center = np.median(p, axis=0)
        _, singular, axes = np.linalg.svd(p - center, full_matrices=False)
        normal = axes[-1]
        residual = np.abs((p - center) @ normal)
        span = np.quantile((p - center) @ axes[0], .95) - np.quantile((p - center) @ axes[0], .05)
        if np.quantile(residual, .90) > .06 or span < 1. or singular[1] < .1:
            continue
        side = (camera - center) @ normal
        if np.median(side) < 0:
            normal = -normal
            side = -side
        if np.median(side) < .4 or np.mean(side > .2) < .8:
            continue
        fits.append((uid, normal, float(np.quantile(residual, .90))))
    if not fits or any(np.dot(fits[0][1], f[1]) < .98 for f in fits[1:]):
        return None, {'source': 'unavailable', 'reason': 'no consistent broad planar floor and camera-side evidence'}
    u = np.mean([f[1] for f in fits], axis=0)
    u /= np.linalg.norm(u)
    return u, {'source': 'estimated_from_final_floor_and_camera_centers',
               'floor_nodes': [f[0] for f in fits], 'plane_p90_residual_m': [f[2] for f in fits]}


def spatial_summaries(nodes, up):
    if up is None:
        return
    base = np.eye(3)[np.argmin(abs(up))]
    x = np.cross(up, base); x /= np.linalg.norm(x)
    y = np.cross(up, x)
    basis = np.column_stack((x, y, up))
    for n in nodes.values():
        p = n['sample'] @ basis
        n['gravity_lower'] = np.quantile(p, .01, axis=0)
        n['gravity_upper'] = np.quantile(p, .99, axis=0)


def pair_metrics(a, b, up):
    delta = b['center'] - a['center']
    distance = float(np.linalg.norm(delta))
    gap = float(np.min(b['tree'].query(a['sample'], k=1)[0]))
    metrics = {'center_delta_m': delta.tolist(), 'center_distance_m': distance,
               'observed_surface_gap_upper_bound_m': gap,
               'observed_extent_xyz_ratio': ((a['upper']-a['lower']) /
                                             np.maximum(b['upper']-b['lower'], .001)).tolist()}
    if up is not None:
        h = float(delta @ up)
        metrics.update(height_delta_m=h, horizontal_distance_m=float(np.linalg.norm(delta-h*up)))
    return {'distance': distance, 'direction': (delta / distance if distance > 1e-12 else np.zeros(3)).tolist(),
            'metrics': metrics}


def measure_relations(nodes, up, policy=POLICY):
    """Geometric facts and small support candidate sets, independent of parent IDs."""
    spatial_summaries(nodes, up)
    edges = {}; possible = {}; ids = sorted(nodes)
    for i, aid in enumerate(ids):
        a = nodes[aid]
        for bid in ids[i+1:]:
            b = nodes[bid]
            same = a['level'] == b['level']
            cross = ((a['level'] == 'fine' and b['structure']) or
                     (b['level'] == 'fine' and a['structure']))
            if not same and not cross:
                continue
            bound_gap = np.maximum(0, np.maximum(a['lower']-b['upper'], b['lower']-a['upper']))
            if np.linalg.norm(bound_gap) > policy['candidate_gap_m']:
                continue
            measured = pair_metrics(a, b, up)
            gap = measured['metrics']['observed_surface_gap_upper_bound_m']
            predicates = []
            if gap <= policy['near_surface_m']:
                predicates.append('surface_near')
            if a['name'].strip().lower() == b['name'].strip().lower() and a['name'].strip().lower() != 'unknown':
                predicates.append('same_predicted_category')
            if up is not None:
                lo_a, hi_a = a['gravity_lower'], a['gravity_upper']
                lo_b, hi_b = b['gravity_lower'], b['gravity_upper']
                overlap = np.maximum(0, np.minimum(hi_a[:2],hi_b[:2])-np.maximum(lo_a[:2],lo_b[:2]))
                area = float(np.prod(overlap))
                min_area = max(.0001, min(np.prod(hi_a[:2]-lo_a[:2]), np.prod(hi_b[:2]-lo_b[:2])))
                ratio = area / min_area
                measured['metrics']['horizontal_bounds_overlap_ratio'] = float(ratio)
                measured['metrics']['observed_height_ratio'] = float((hi_a[2]-lo_a[2])/max(hi_b[2]-lo_b[2],.001))
                if abs(measured['metrics']['height_delta_m']) > .10:
                    predicates.append('lower_center_than' if measured['metrics']['height_delta_m']>0 else 'higher_center_than')
                height_a=hi_a[2]-lo_a[2];height_b=hi_b[2]-lo_b[2]
                if height_a>height_b*1.2+.05:predicates.append('observed_taller_than')
                elif height_b>height_a*1.2+.05:predicates.append('observed_shorter_than')
                if ratio > .15 and lo_a[2] > hi_b[2] + .04:
                    predicates.append('above')
                elif ratio > .15 and lo_b[2] > hi_a[2] + .04:
                    predicates.append('below')
                # Broad support proposals: overlap and local proximity, not acceptance.
                for sid, tid, s, t in [(aid,bid,a,b),(bid,aid,b,a)]:
                    if s['structure'] or (not same and t['level'] != 'coarse'):
                        continue
                    sl, tl, th = s['gravity_lower'], t['gravity_lower'], t['gravity_upper']
                    if ratio > .05 and sl[2] >= tl[2]-.10 and sl[2] <= th[2]+.18:
                        possible.setdefault(sid, []).append((gap, tid))
            else:
                # Visual placement remains possible without trusted gravity.
                # Proximity proposes pairs; it never accepts support by itself.
                for sid,tid,s,t in [(aid,bid,a,b),(bid,aid,b,a)]:
                    if not s['structure'] and (same or t['level']=='coarse'):
                        possible.setdefault(sid,[]).append((gap,tid))
            key = aid+'__'+bid
            if predicates:
                edges[key] = {'source_id': aid, 'target_id': bid, **measured,
                              'relations': predicates, 'description': '; '.join(predicates)}
    candidates = []
    for sid, pairs in sorted(possible.items()):
        for rank, (_, tid) in enumerate(sorted(pairs)[:policy['max_support_candidates']]):
            candidates.append({'pair_id':sid+'__'+tid, 'source_id':sid, 'target_id':tid, 'rank':rank})
    return edges, candidates


def frame_counts(scene):
    """Counts from final first-surface masks; coarse proposal labels map to native IDs."""
    counts = {}
    for level, manifest in scene['supports'].items():
        for fid, frame in manifest['frames'].items():
            table = counts.setdefault(fid, {})
            for key, count in frame['region_pixel_counts'].items():
                i = int(key)
                if i <= 0:
                    continue
                label = scene['mapping'].get(i) if level == 'coarse' else i
                uid = level+':'+str(label)
                if str(label) in scene['graphs'][level]['object_nodes']['nodes']:
                    table[uid] = int(count)
    return counts


def plan_batches(scene, nodes, candidates, policy=POLICY):
    counts = frame_counts(scene)
    groups = scene['supports']['fine']['view_groups']['frame_to_group']
    byframe = {}; visible = {}
    for pair in candidates:
        sid, tid = pair['source_id'], pair['target_id']
        view = {fid: min(table.get(sid,0),table.get(tid,0)) for fid,table in counts.items()
                if min(table.get(sid,0),table.get(tid,0)) >= policy['min_visible_pixels']}
        visible[pair['pair_id']] = view
        for fid, weight in view.items():
            byframe.setdefault(fid, {})[pair['pair_id']] = weight
    lookup = {p['pair_id']:p for p in candidates}; pending = set(lookup); batches=[]
    for batch_id in range(policy['max_dispatches']):
        scored = [(sum(1/(1+lookup[k]['rank']) for k in values if k in pending),fid)
                  for fid,values in byframe.items()]
        if not scored or max(scored)[0] == 0:
            break
        fid = max(scored)[1]
        pool = sorted(pending & byframe[fid].keys(), key=lambda k:(lookup[k]['rank'],-byframe[fid][k],k))
        chosen=[]; level_ids={'coarse':set(),'fine':set()}
        for k in pool:
            p=lookup[k]; trial={level:set(ids) for level,ids in level_ids.items()}
            for uid in (p['source_id'],p['target_id']):
                trial[nodes[uid]['level']].add(uid)
            if any(len(ids)>policy['max_ids_per_level_view'] for ids in trial.values()):
                continue
            chosen.append(k);level_ids=trial
            if len(chosen)>=policy['pairs_per_batch']:
                break
        if not chosen:
            break
        alternatives = [(sum(min(byframe[fid].get(k,0),values.get(k,0)) for k in chosen),f)
                        for f,values in byframe.items() if groups.get(f,f)!=groups.get(fid,fid)]
        frames=[fid]
        if alternatives and max(alternatives)[0]>0:
            frames.append(max(alternatives)[1])
        batches.append({'batch_id':batch_id,'frame_ids':frames,
                        'pairs':[{**lookup[k], 'visible_frame_ids':[f for f in frames if f in visible[k]]}
                                 for k in chosen],
                        'objects':{uid:{'name':nodes[uid]['name'],'level':nodes[uid]['level']}
                                   for uid in sorted(set().union(*level_ids.values()))}})
        pending -= set(chosen)
    return batches, {'candidates':len(candidates),'planned_pairs':sum(len(b['pairs']) for b in batches),
                     'unreviewed_pairs':sorted(pending),'planned_calls':len(batches),
                     'selected_unique_frames':sorted({f for b in batches for f in b['frame_ids']}),
                     'candidate_visibility':{k:len(v) for k,v in visible.items()}}


def merge_support_edges(edges, candidates, decisions, nodes, up):
    edges=copy.deepcopy(edges); accepted=[]; audit=[]
    lookup={p['pair_id']:p for p in candidates}
    for decision in decisions:
        if decision['decision']!='accepted':
            continue
        p=lookup[decision['pair_id']]
        sid,tid=p['source_id'],p['target_id'];a,b=nodes[sid],nodes[tid]
        # A sampled large gap cannot prove separation. Only measured robust order
        # is used here as an explicit contradiction, not missing contact geometry.
        if up is not None and a['gravity_upper'][2] < b['gravity_lower'][2]-.08:
            audit.append({'pair_id':p['pair_id'],'reason':'clear_reverse_vertical_order'});continue
        accepted.append((sid,tid,decision))
    adjacency={}
    for sid,tid,_ in accepted:adjacency.setdefault(sid,set()).add(tid)
    def reaches(start,target,seen=None):
        seen=set() if seen is None else seen
        if start==target:return True
        if start in seen:return False
        seen.add(start)
        return any(reaches(n,target,seen) for n in adjacency.get(start,()))
    for sid,tid,decision in accepted:
        key=sid+'__'+tid
        if reaches(tid,sid):
            audit.append({'pair_id':key,'reason':'support_cycle'});continue
        if key not in edges:
            reverse=tid+'__'+sid
            # Keep oriented geometry facts separate if reverse direction exists.
            edges[key]={'source_id':sid,'target_id':tid,**pair_metrics(nodes[sid],nodes[tid],up),
                        'relations':[],'description':''}
        if 'rests_on' not in edges[key]['relations']:
            edges[key]['relations'].append('rests_on')
        edges[key]['evidence_frame_ids']=decision['evidence_frame_ids']
        edges[key]['description']='; '.join(edges[key]['relations'])
    return edges,audit


def validate_relations(bundle, graphs):
    known={level+':'+str(k) for level,g in graphs.items() for k in g['object_nodes']['nodes']}
    for key,e in bundle['edges'].items():
        if e['source_id'] not in known or e['target_id'] not in known or e['source_id']==e['target_id']:
            raise ValueError('Dangling/self relation endpoint: '+key)
        if not e['relations'] or len(e['relations'])!=len(set(e['relations'])) or 'method' in e:
            raise ValueError('Invalid public relation fields')
        if not np.isfinite(e['distance']) or e['distance']<0 or np.asarray(e['direction']).shape!=(3,):
            raise ValueError('Invalid relation geometry')
        if not np.isfinite(e['direction']).all():raise ValueError('Nonfinite edge direction')
        allowed={'surface_near','same_predicted_category','above','below','rests_on',
                 'lower_center_than','higher_center_than','observed_taller_than','observed_shorter_than'}
        if not set(e['relations'])<=allowed:raise ValueError('Unknown relation predicate')
        def finite(value):
            if isinstance(value,dict):return all(finite(v) for v in value.values())
            if isinstance(value,list):return all(finite(v) for v in value)
            return not isinstance(value,(int,float)) or np.isfinite(value)
        if not finite(e['metrics']):raise ValueError('Nonfinite relation metric')


def graph_with_relations(graph, bundle, level):
    graph=copy.deepcopy(graph); edges={}
    for e in bundle['edges'].values():
        if not all(e[k].startswith(level+':') for k in ('source_id','target_id')):
            continue
        row=copy.deepcopy(e)
        for k in ('source_id','target_id'):row[k]=row[k].split(':',1)[1]
        if row['source_id'] not in graph['object_nodes']['nodes'] or row['target_id'] not in graph['object_nodes']['nodes']:
            continue
        edges[row['source_id']+'_'+row['target_id']]=row
    graph['edge_hypotheses']={'default_hypothesis':{
        'id':'default_hypothesis','edges':edges,
        'confidence_status':'not_calibrated'}}
    graph['relation_metadata']={k:bundle[k] for k in ('schema','coordinate_frame','length_unit','gravity')}
    return graph


def export_relations(scene, out, nodes, up, gravity, edges, audit):
    out=Path(out)
    bundle={'schema':POLICY['schema'],'coordinate_frame':scene['source']['coordinate_frame'],
            'length_unit':'m','gravity':{'up':None if up is None else up.tolist(),**gravity},
            'direction_convention':'unit vector from source observed-point centroid to target observed-point centroid',
            'node_names':{k:n['name'] for k,n in nodes.items()},'edges':edges,
            'quality_independently_accepted':False}
    validate_relations(bundle,scene['graphs'])
    atomic_json(out/'scene_relations.json',bundle)
    for level in ('coarse','fine'):
        atomic_json(out/('topology_map_'+level+'.json'),graph_with_relations(scene['graphs'][level],bundle,level))
    object_root=(scene['fine_root']/'retained_coarse_objects' if (scene['fine_root']/'outdoor_exclusion.json').exists()
                 else scene['build']/'coarse_objects')
    object_graph=read(object_root/'topology_map_coarse_objects.json')
    atomic_json(out/'topology_map_coarse_objects.json',graph_with_relations(object_graph,bundle,'coarse'))
    atomic_json(out/'audit.json',audit)
    return bundle
