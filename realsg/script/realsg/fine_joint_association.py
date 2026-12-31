"""Fixed-K candidate inference from pair-conditioned features and metric position.

This module always returns a complete *proposal*. Confidence flags are not a
certificate that all proposed masks have been reviewed. No input geometry moves.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax
from scipy.sparse import diags
from .fine_mask_inventory import mask_key,rows_of,raw_rows_of,write_npz,is_excluded_fine_identity
from .fine_match_evidence import score_identity_views,measure_mask_links
from .frontend_contract import json_sha
from .stage_evidence import asset,nested_assets
from .mask_entities import read_masks
from .gpt_vision import atomic_json
from .runtime_profile import timed,PROFILE

POLICY={'schema':'joint_metric_veto_review_v3','hard_max_m':.30,
        'hard_near_m':.02,'hard_relative_m':.06,'hard_ratio':4.,
        'hard_point_near_m':.05,'bridge_min_rows':128,'bridge_min_score':.5,
        'bridge_radius_m':.02,'bridge_max_checks':4,'bridge_max_per_parent':2,
        'appearance_temperature':.05,
        'spatial_scale_m':.05,'spatial_weight':.5,'samples_per_mask':128,
        'alternative_graph_alpha':.8,'graph_iterations':100,
        'graph_overlap_fraction':.15,'review_gap':.15,'review_maximum_frames':20,
        'anchor_min_points':16,'anchor_min_fraction':.5,'anchor_dominance':.85,
        'same_frame_surface':.90,'same_frame_raw':.80,
        'surface_radius_m':.015,'surface_offset_m':.009,'surface_normal_cos':.60,
        'surface_samples':192,'surface_shared_floor':.12,'surface_coverage':.60,
        'group_min_points':24,'group_overlap':.70,'group_pair_floor':.40,
        'group_anchor_fraction':.25,'disputed_core_fraction':.15,
        'mixed_min_points':12,'mixed_min_fraction':.15,'quality_calibrated':False}

def pool_camera_views(tensor,frame_ids,groups):
    """Missing identities stay missing; repeated nearby cameras do not add votes."""
    bygroup={}
    for j,f in enumerate(frame_ids):
        g=str(groups.get(f,f));v=tensor[:,j,:]
        bygroup[g]=v.copy() if g not in bygroup else np.fmax(bygroup[g],v)
    values=np.stack(list(bygroup.values()),axis=1)
    values=np.sort(np.where(np.isfinite(values),values,-np.inf),axis=1)[:,::-1,:][:,:2,:]
    valid=np.isfinite(values);weights=np.array([1.,.5])[:values.shape[1]][None,:,None]
    scores=np.sum(np.where(valid,values,0)*weights,axis=1)/np.maximum(np.sum(valid*weights,axis=1),1e-12)
    return np.where(valid.any(axis=1),scores,np.nan)

def joint_distribution(appearance,distances,policy=None):
    p={**POLICY,**(policy or {})};a=np.asarray(appearance,float);d=np.asarray(distances,float)
    if a.shape!=d.shape or a.ndim!=2 or np.any(d<0):raise ValueError('Invalid joint evidence')
    finite=np.isfinite(a)
    # No appearance in a view is NOT negative identity evidence. In the absence
    # of descriptors, position still proposes a same-parent identity explicitly.
    baseline=np.min(np.where(finite,a,np.inf),axis=1,keepdims=True)
    baseline=np.where(np.isfinite(baseline),baseline,0.)
    a=np.where(finite,a,baseline)
    geo=-np.log1p(d/p['spatial_scale_m']);geo=np.where(np.isfinite(geo),geo,-20.)
    geo-=geo.max(axis=1,keepdims=True)
    return softmax(a/p['appearance_temperature']+p['spatial_weight']*geo,axis=1)


def spatial_veto(distance, policy=POLICY):
    """No appearance score can buy a physically incompatible association.

    A missing exclusive anchor is unknown, not zero distance. A row with
    no physically supported candidate must abstain, not pick the least bad.
    """
    d = np.asarray(distance, float)
    nearest = d.min(axis=1, keepdims=True)
    return (~np.isfinite(d) | (d > policy['hard_max_m']) |
            ((nearest < policy['hard_near_m']) & (d > policy['hard_relative_m']) &
             (d > policy['hard_ratio'] * nearest)))


def exclusive_trees(points, supports, index, anchors, entities):
    owner = np.full(len(points), -1, np.int32)
    for key, eid in anchors.items():
        rows = supports[index[key]]
        code = entities.index(eid)
        owner[rows] = np.where((owner[rows] == -1) | (owner[rows] == code), code, -2)
    return {code: cKDTree(points[owner == code]) for code in range(len(entities))
            if np.any(owner == code)}


def anchor_distances(points, samples, trees, count):
    distance = np.full((len(samples), count), np.inf)
    for i, rows in enumerate(samples):
        for code, tree in trees.items():
            distance[i, code] = np.median(tree.query(points[rows])[0])
    return distance


def direct_anchor_evidence(supports, indices, labels, entities, point_count, policy, supplemental=None):
    """Vote only with exact fused source rows claimed by one seed identity."""
    low=np.full(point_count,len(entities),np.int32);high=np.full(point_count,-1,np.int32)
    codes={eid:i for i,eid in enumerate(entities)}
    for key,eid in labels.items():
        rows=supports[indices[key]];code=codes[eid]
        low[rows]=np.minimum(low[rows],code);high[rows]=np.maximum(high[rows],code)
    anchors=np.where(low==high,high,-1)
    results=[]
    for row_index,rows in enumerate(supports):
        values=anchors[rows];counts=np.bincount(values[values>=0],minlength=len(entities));n=len(rows)
        mixed=np.count_nonzero((counts>=policy['mixed_min_points']) & (counts>=n*policy['mixed_min_fraction']))>=2
        best=int(counts.argmax());hits=int(counts[best])
        # A coarse body answer must not annex several separately observed
        # parts merely because none covers 15% of the whole broad mask.
        if supplemental and row_index in supplemental:
            chosen = counts[supplemental[row_index]]
            mixed |= (np.count_nonzero(counts >= max(24, .05*n)) >= 2 and
                      hits >= .10*n and hits >= 2*max(1, chosen))
        strong=(not mixed and hits>=policy['anchor_min_points'] and hits>=n*policy['anchor_min_fraction']
                and hits>=counts.sum()*policy['anchor_dominance'])
        results.append((entities[best] if strong else None,bool(mixed)))
    return results

def _nearby_coverage(incidence, points, normals, policy):
    """Fraction of each mask on a compatible surface of another mask.

    Sample queries only. Reference masks retain every measured point. The
    neighborhood is one hop, always inside the compact parent domain.
    """
    from scipy.sparse import csr_matrix, vstack
    xyz = np.asarray(points, dtype=np.float64)
    tree = cKDTree(xyz)
    normal = None
    if normals is not None:
        normal = np.asarray(normals, dtype=np.float64)
        normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    target = incidence.T.tocsr()
    queries = []
    for i in range(incidence.shape[0]):
        a, b = incidence.indptr[i:i+2]
        sample = np.linspace(a, b-1, min(b-a, policy['surface_samples']), dtype=int)
        queries.append(incidence.indices[sample])
    sizes = np.array(list(map(len, queries)))
    blocks = []
    for start in range(0, len(queries), 64):
        rows = np.concatenate(queries[start:start+64])
        distance, indices = tree.query(xyz[rows], k=12, distance_upper_bound=policy['surface_radius_m'])
        q, col = np.nonzero(np.isfinite(distance))
        src, dst = rows[q], indices[q, col]
        if normal is not None:
            u, v = normal[src], normal[dst]
            delta = xyz[src] - xyz[dst]
            aligned = np.abs(np.einsum('ij,ij->i', u, v)) >= policy['surface_normal_cos']
            offset = np.maximum(np.abs(np.einsum('ij,ij->i', u, delta)),
                                np.abs(np.einsum('ij,ij->i', v, delta)))
            keep = (src == dst) | (aligned & (offset <= policy['surface_offset_m']))
            q, dst = q[keep], dst[keep]
        neighbors = csr_matrix((np.ones(len(q), np.int32), (q, dst)), shape=(len(rows), len(xyz)))
        hits = neighbors @ target
        hits.data.fill(1)  # A dense patch cannot count more than once per query.
        lengths = sizes[start:start+64]
        pool = csr_matrix((np.ones(len(rows), np.int32), np.arange(len(rows)),
                           np.r_[0, lengths.cumsum()]), shape=(len(lengths), len(rows)))
        blocks.append(pool @ hits)
    coverage = diags(1 / np.maximum(sizes, 1)) @ vstack(blocks, format='csr')
    return coverage.minimum(coverage.T).tocsr()


def _surface_groups(supports, frames, policy, points=None, normals=None):
    """Require a strong pair or three mutually overlapping frames."""
    from scipy.sparse import csr_matrix
    sizes = np.array([len(r) for r in supports], dtype=np.int64)
    if len(sizes) < 2 or not sizes.any():
        return []
    rows = np.concatenate(supports)
    domain, local = np.unique(rows, return_inverse=True)
    incidence = csr_matrix((np.ones(len(rows), np.int32), local.ravel(), np.r_[0, sizes.cumsum()]),
                           shape=(len(sizes), len(domain)))
    incidence.sort_indices()
    near = None
    if points is not None and normals is not None:
        near = _nearby_coverage(incidence, points[domain], normals[domain], policy)
    transpose = incidence.T.tocsr()
    neighbors = [set() for _ in supports]
    edges = []
    for start in range(0, len(sizes), 256):
        shared = (incidence[start:start + 256] @ transpose).tocoo()
        a, b = shared.row + start, shared.col
        fraction = shared.data / np.maximum(sizes[a], sizes[b])
        # Nearby points supplement, never replace, an exact overlap witness.
        valid = (a < b) & (shared.data >= policy['group_min_points'])
        if near is not None:
            probe = valid & (fraction >= policy['surface_shared_floor']) & (fraction < policy['group_overlap'])
            if probe.any():
                coverage = np.asarray(near[a[probe], b[probe]]).ravel()
                fraction[probe] = np.where(coverage >= policy['surface_coverage'], coverage, fraction[probe])
        keep = valid & (fraction >= policy['group_pair_floor'])
        for i, j, overlap in zip(a[keep].tolist(), b[keep].tolist(), fraction[keep].tolist()):
            if frames[i] == frames[j]:
                continue
            neighbors[i].add(j)
            neighbors[j].add(i)
            edges.append((-overlap, i, j))
    # Intersect neighborhoods on every join: a large bridging mask cannot
    # make two disjoint surfaces members of the same group by transitivity.
    owner = list(range(len(sizes)))
    members = {i: {i} for i in owner}
    for overlap, i, j in sorted(edges):
        a, b = owner[i], owner[j]
        if a == b or not members[b] <= neighbors[a]:
            continue
        # A moderate pair needs a common third frame, never a chain.
        if -overlap < policy['group_overlap'] and len(members[a]) + len(members[b]) == 2:
            if not neighbors[a].intersection(neighbors[b]):
                continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        for k in members[b]:
            owner[k] = a
        members[a].update(members.pop(b))
        neighbors[a].intersection_update(neighbors[b])
    strong_pairs = {(i, j) for neg, i, j in edges if -neg >= policy['group_overlap']}
    return [sorted(group) for group in members.values() if len(group) >= 3 or
            (len(group) == 2 and tuple(sorted(group)) in strong_pairs)]


def _disputed_surface_vote(group, rows, frames, camera_groups, seed_owner, entities, proposed, policy):
    """Check a disputed core once per camera group, using exclusive seed rows only."""
    by_view = {}
    for i in group:
        by_view.setdefault(camera_groups.get(frames[i], frames[i]), []).append(rows[i])
    if len(by_view) < 2:
        return None
    observations = [np.unique(np.concatenate(parts)) if len(parts) > 1 else parts[0]
                    for parts in by_view.values()]
    surface, visits = np.unique(np.concatenate(observations), return_counts=True)
    core = surface[visits * 2 > len(observations)]
    if len(core) < policy['group_anchor_fraction'] * np.median(list(map(len, observations))):
        return None
    anchors = seed_owner[core]
    counts = np.bincount(anchors[anchors >= 0], minlength=len(entities))
    top = int(counts.argmax())
    if (entities[top] in proposed and counts[top] >= policy['group_min_points'] and
            counts[top] >= len(core) * policy['disputed_core_fraction'] and
            counts[top] >= counts.sum() * policy['anchor_dominance']):
        return entities[top]
    return None


def group_cross_frame_masks(records, supports, predictions, confidence, protected, entities,
                            raw_groups, withheld, camera_groups, policy, *, points=None, normals=None, seed_labels=None):
    """Reconcile proposals, never entity IDs. Work within one coarse parent."""
    if len({int(m['parent_id']) for m in records}) > 1:
        raise ValueError('Cross-parent mask grouping is forbidden')
    keys = [mask_key(m) for m in records]
    index = {k: i for i, k in enumerate(keys)}
    codes = {e: i for i, e in enumerate(entities)}
    # Treat same-frame raw duplicates as one unit even after reassociation.
    units = list(raw_groups)
    duplicated = {k for unit in units for k in unit}
    units.extend([k] for k in keys if k not in duplicated)
    units = [unit for unit in units if not withheld.intersection(unit)]
    reps = [max(unit, key=lambda k: (len(supports[index[k]]), k)) for unit in units]
    rows = [supports[index[k]] for k in reps]
    frames = [records[index[k]]['frame_id'] for k in reps]
    groups = _surface_groups(rows, frames, policy, points, normals)
    audit = {'groups': len(groups), 'resolved': 0, 'conflicts': 0, 'core_resolved': 0,
             'changed_masks': 0, 'anchor_conflicts': [], 'consensus_resolved': 0, 'abstained_masks': 0}
    if not groups:
        return audit
    # Count each measured source point once; contradictory anchors abstain.
    n = max((int(r.max()) + 1 for r in supports if len(r)), default=0)
    owner = np.full(n, -1, np.int32)
    for k, eid in protected.items():
        if k in withheld:
            continue
        sr = supports[index[k]]
        code = codes[eid]
        owner[sr] = np.where((owner[sr] == -1) | (owner[sr] == code), code, -2)
    seed_owner = np.full(n, -1, np.int32)
    for k, eid in (seed_labels or {}).items():
        sr = supports[index[k]]
        code = codes[eid]
        seed_owner[sr] = np.where((seed_owner[sr] == -1) | (seed_owner[sr] == code), code, -2)
    for gid, group in enumerate(groups):
        members = [k for i in group for k in units[i]]
        fixed = {protected[k] for k in members if k in protected}
        direct = {confidence[k]['direct_anchor_entity'] for k in members
                  if confidence.get(k, {}).get('direct_anchor_entity') is not None}
        votes = {}
        for i in group:
            view = camera_groups.get(frames[i], frames[i])
            # Archived scores are usable only in the current identity space.
            scores = confidence.get(reps[i], {}).get('identity_scores', [])
            if len(scores) == len(entities):
                votes.setdefault(view, []).append(scores)
        surface, frequency = np.unique(np.concatenate([rows[i] for i in group]), return_counts=True)
        hits = owner[surface]
        count = np.bincount(hits[hits >= 0], minlength=len(entities))
        best = int(count.argmax())
        mixed = np.count_nonzero((count >= policy['mixed_min_points']) &
                                 (count >= len(surface) * policy['mixed_min_fraction'])) > 1
        physical = set()
        if (count[best] >= policy['group_min_points'] and
                count[best] >= len(surface) * policy['group_anchor_fraction'] and
                count[best] >= count.sum() * policy['anchor_dominance']):
            physical.add(entities[best])
        choices = fixed | direct | physical
        conflict = mixed or len(choices) > 1
        winner = next(iter(choices)) if not conflict and choices else None
        # The union includes different border slivers in each view. Prefer
        # seed evidence on the repeatedly observed interior when the union
        # is inconclusive. Never reverse a protected or direct assignment.
        fixed_keys = [k for k in members if k in protected]
        single_review = (bool(seed_labels) and len(fixed) == 1 and not direct and not physical
                         and not any(k in seed_labels for k in fixed_keys)
                         and len({records[index[k]]['frame_id'] for k in fixed_keys}) == 1)
        if (not choices or single_review) and seed_labels and len(group) >= 3:
            core = surface[frequency * 2 > len(group)]
            evidence = seed_owner[core]
            counts = np.bincount(evidence[evidence >= 0], minlength=len(entities))
            top = int(counts.argmax())
            if (len(core) >= policy['group_anchor_fraction'] * np.median([len(rows[i]) for i in group])
                    and counts[top] >= max(policy['group_min_points'], len(core) * policy['group_anchor_fraction'])
                    and counts[top] >= counts.sum() * policy['anchor_dominance']):
                if single_review and entities[top] not in fixed:
                    # A single disputed review view is evidence for re-review,
                    # not a license to propagate through the entire group.
                    seed_ref = max((k for k,e in seed_labels.items() if e == entities[top]),
                                   key=lambda k: (len(np.intersect1d(core, supports[index[k]], assume_unique=True)), k))
                    reference = max(fixed_keys, key=lambda k: (len(supports[index[k]]), k))
                    withheld.update(k for k in members if records[index[k]]['frame_id'] == records[index[reference]]['frame_id'])
                    audit['anchor_conflicts'].append({'references': [seed_ref, reference],
                        'targets': sorted(k for k in members if k not in withheld)})
                if not single_review or entities[top] not in fixed:
                    winner = entities[top]
                    conflict = single_review
                    audit['core_resolved'] += 1
        if winner is None and not choices and not conflict and len(votes) >= 2:
            scores = np.mean([np.mean(v, axis=0) for v in votes.values()], axis=0)
            gap = np.sort(scores)[-1] - np.sort(scores)[-2]
            candidate = entities[int(scores.argmax())]
            if gap >= policy['review_gap'] and candidate in {predictions[k] for k in members}:
                winner = candidate
        proposed = {predictions[k] for k in members}
        if winner is None and len(proposed) > 1:
            if not choices and not conflict:
                winner = _disputed_surface_vote(group, rows, frames, camera_groups, seed_owner,
                                                 entities, proposed, policy)
                audit['consensus_resolved'] += int(winner is not None)
            if winner is None:
                conflict = True
                # Retain provisional labels for review, but do not let disputed
                # predictions lock contradictory votes into the same surface.
                pending = set(members).difference(protected)
                withheld.update(pending)
                audit['abstained_masks'] += len(pending)
        audit['conflicts'] += int(conflict)
        audit['resolved'] += int(winner is not None and not conflict)
        if len(fixed) > 1:
            refs = [max((k for k in members if protected.get(k) == e),
                        key=lambda k: (len(supports[index[k]]), k)) for e in sorted(fixed)]
            audit['anchor_conflicts'].append({'references': refs,
                'targets': sorted(k for k in members if k not in protected)})
        for k in members:
            if k in protected or k not in confidence:
                continue
            c = confidence[k]
            c['surface_group'] = gid
            if conflict:
                c['flags'].append('surface_group_conflict')
            if winner is not None and k not in withheld and predictions[k] != winner:
                predictions[k] = c['entity_id'] = winner
                c['flags'].append('surface_group_reassigned')
                audit['changed_masks'] += 1
    return audit


def appearance_binding(inventory, table, cache):
    binding = dict(inventory=inventory['inventory_sha'], table=json_sha(table), module=asset(__file__),
                   cache_code=asset(Path(__file__).with_name('pair_feature_cache.py')), model=cache.backend.binding)
    if getattr(cache, 'matcher', None) is not None:
        binding['match_head'] = cache.matcher.binding
    return binding


def verify_appearance(folder, inventory, table, pair_cache):
    binding = appearance_binding(inventory, table, pair_cache)
    receipt = folder/'appearance.json'
    path = folder/'appearance.npz'
    if not receipt.is_file():
        raise ValueError('Missing precomputed parent appearance; resume fine_match before review')
    saved = json.loads(receipt.read_text())
    from .cache_contract import completed_reuse
    if not completed_reuse(saved['binding'], binding):
        prior = getattr(pair_cache, 'prior', None)
        if not prior or not completed_reuse(saved['binding'], {**binding, 'model':prior['model']}):
            raise ValueError('Joint appearance data/model dependencies changed')
    if saved['arrays'] != asset(path):
        raise ValueError('Parent appearance integrity mismatch')
    return path


def _prefetch_width(info, free_vram, frame_bytes, decode_s, pair_s, *, local=False):
    """CPU producers needed to feed one measured GPU consumer."""
    from math import ceil
    from .execution_tuning import GIB
    # Workers own a decompressed frame, sampling scratch and one packed result.
    # Only the calling thread uses CUDA, so VRAM is a gate, not a per-thread cost.
    if free_vram < 2*GIB or frame_bytes <= 0 or pair_s <= 0 or decode_s <= 0:
        return 0
    room = max(0, info['available_bytes'] - 4*GIB)
    # Keep two CPU slots and scratch for the RGB readers when available.
    rgb = local and info['cpu_slots'] >= 4 and room >= 512*1024**2
    if rgb:
        room -= 256*1024**2
    limit = min(4 if local else 8, max(0, info['cpu_slots']-1-2*int(rgb)),
                room//(2*frame_bytes+64*1024**2))
    return min(limit, 4 if local else ceil(decode_s/pair_s))


def _read_mask_planes(path, shape, indices):
    """Pure CPU preparation. No model, LRU, SQLite or CUDA access on worker threads."""
    from time import perf_counter
    start = perf_counter()
    with np.load(path, allow_pickle=False) as data:
        masks = read_masks(data)
    if masks.shape[1:] != shape:
        raise ValueError('Frame mask shape changed')
    if masks.dtype != np.bool_ or not len(masks):
        return None
    h, w = indices.shape
    packed = np.empty((len(masks), h, (w+7)//8), dtype=np.uint8)
    plane = np.empty((h, w), dtype=np.uint8)
    for i in range(len(masks)):
        np.take(masks[i].view(np.uint8), indices, out=plane, mode='clip')
        packed[i] = np.packbits(plane, axis=1)
    return packed, perf_counter()-start


class _MaskPrefetch:
    """Bounded lookahead with ordered consumption and an unchanged pair batch."""
    def __init__(self, cache):
        self.cache = cache
        self.backend = cache.backend
        self.pending = {}
        self.pool = None
        self.rgb_pool = None
        self.rgb_enabled = False
        self.width = self.peak = self.loaded = self.fallbacks = 0
        self.decode_times = []
        self.candidates = iter(())
        self.disabled = not getattr(self.backend, 'cache_masks', False)
        if not self.disabled:
            size = self.backend.binding['preprocess']['resolution']
            self.disabled = not any(h*w > size*size for h,w in self.backend.frame_shapes.values())
        self.limit = max(getattr(self.backend, 'frame_costs', {}).values(), default=0)

    def close(self):
        self._close_rgb()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        self.pending.clear()

    def _close_rgb(self):
        if self.rgb_pool is not None:
            self.rgb_pool.shutdown(wait=True, cancel_futures=True)
            self.rgb_pool = None
            self.backend.rgb_pending.clear()

    def _prepare_rgb(self, pairs):
        """Only PIL and resize run off-thread. Cache and CUDA remain on the caller."""
        from concurrent.futures import ThreadPoolExecutor
        from .segmast3r_adapter import read_rgb
        backend = self.backend
        size = backend.binding['preprocess']['resolution']
        wanted = {}
        for pair in pairs:
            if pair in backend.probe_features:
                continue
            missing = {}
            for fid in pair:
                rgb = self.cache.inventory['frames'][fid]['rgb']
                key = (fid, rgb['sha256'])
                if key not in backend.tokens and key not in backend.token_index:
                    missing[key] = rgb['path']
            # Resume can contain whole pages of completed work. Never decode
            # their RGB just to read a receipt. Its digest is checked by get_many.
            if missing and (all(k in backend.rgb_pending or k in wanted for k in missing)
                            or not self.cache.has_receipt(*pair)):
                wanted.update(missing)
        pending = backend.rgb_pending
        for key in list(pending):
            if key not in wanted:
                pending.pop(key).cancel()
        try:
            for key, path in wanted.items():
                if key not in pending:
                    if self.rgb_pool is None:
                        self.rgb_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='match-rgb')
                    pending[key] = self.rgb_pool.submit(read_rgb, path, size)
        except (MemoryError, RuntimeError):
            backend.rgb_fallbacks += 1
            self._close_rgb()
            self.rgb_enabled = False

    def _resize(self):
        import torch
        from statistics import median
        from .execution_tuning import hardware
        if not torch.cuda.is_available() or not self.limit:
            self.width = 0
            self.disabled = True
            return
        free, total = torch.cuda.mem_get_info()
        info = hardware()
        timings = self.backend.timings
        # Legacy plans size their window from decode and inference timings.
        decode = median(self.decode_times) if self.decode_times else 1.
        calibrated = bool(timings) and len(self.decode_times) >= 3
        pair = median(t['seconds']/t['pairs'] for t in timings[-32:]) if calibrated else decode
        local = getattr(self.backend, 'descriptor_only', False)
        selected = _prefetch_width(info, free, self.limit, decode, pair, local=local)
        self.rgb_enabled = (local and info['cpu_slots'] >= 4 and info['available_bytes'] >= 4608*1024**2
                            and not self.backend.rgb_fallbacks)
        if not self.rgb_enabled:
            self._close_rgb()
        if selected != self.width:
            # Resize only the in-flight window. Running jobs finish in order.
            self.width = selected
            self.peak = max(self.peak, selected)
            print(json.dumps(dict(event='fine_match_prefetch', gpu=torch.cuda.get_device_name(),
                workers=selected, free_vram_bytes=free, total_vram_bytes=total,
                cpu_slots=info['cpu_slots'], frame_bytes=self.limit,
                decode_s=decode if self.decode_times else None,
                pair_s=pair if calibrated else None)), flush=True)

    def _source(self, fid):
        records = self.cache.byframe[fid]
        if not records:
            return None
        source = records[0]['mask_source']
        path = source['path']
        size = self.backend.binding['preprocess']['resolution']
        shape = self.backend.frame_shapes.get(path)
        if shape and shape[0]*shape[1] > size*size:
            return (path, source['sha256'], size, 'nearest'), shape
        return None

    def _candidates(self, page):
        for index, pair in enumerate(page):
            if pair in self.backend.probe_features:
                continue
            for fid in pair:
                item = self._source(fid)
                if not item:
                    continue
                key, shape = item
                if key in self.pending or key in self.backend.mask_planes:
                    continue
                if self.cache.has_receipt(*pair):
                    break
                yield index, key, shape

    def _fill(self, offset):
        from concurrent.futures import ThreadPoolExecutor
        while not self.disabled and len(self.pending) < self.width:
            task = next(self.candidates, None)
            if task is None:
                break
            index, key, shape = task
            if index < offset or key in self.pending or key in self.backend.mask_planes:
                continue
            indices = self.backend._nearest_indices(shape, key[2], 'cuda')
            try:
                if self.pool is None:
                    self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix='mask-decode')
                self.pending[key] = self.pool.submit(_read_mask_planes, key[0], shape, indices)
            except (MemoryError, RuntimeError):
                self._fallback()

    def _fallback(self):
        self.fallbacks += 1
        self.disabled = True
        self.close()

    def prepare(self, keys, page, offset):
        if self.disabled:
            return
        if offset == 0:
            self.candidates = self._candidates(page)
        if offset % 32 == 0 or (self.width == 1 and len(self.decode_times) == 3):
            self._resize()
        if not self.width:
            self.close()
            return
        if self.rgb_enabled and self.backend.descriptor_only and not self.backend.rgb_fallbacks:
            self._prepare_rgb(page[offset:offset+len(keys)+2])
        self._fill(offset)
        for fid in dict.fromkeys(fid for pair in keys for fid in pair):
            item = self._source(fid)
            if not item:
                continue
            key, _ = item
            future = self.pending.pop(key, None)
            if future is None:
                continue
            try:
                result = future.result()
            except MemoryError:
                result = None
            if result is None:
                self._fallback()
                return
            planes, elapsed = result
            self.decode_times.append(elapsed)
            del self.decode_times[:-16]
            if key not in self.backend.mask_planes and self.backend._admit(planes.nbytes):
                self.backend._store_planes(key, planes, key[2])
                self.loaded += 1
        self._fill(offset+len(keys))


def _match_batches(db, select, cache, prefetch):
    """Page read-only keys; only the original consumer scores and commits them."""
    from .execution_tuning import require_host_space
    after = ('', '')
    while True:
        page = db.execute('SELECT a,b'+select+'AND (a,b)>(?,?) GROUP BY a,b ORDER BY a,b LIMIT ?',
                          (*after, 128)).fetchall()
        if not page:
            return
        offset = 0
        while offset < len(page):
            keys = page[offset:offset+cache.backend.pair_batch]
            require_host_space(64*1024**2)
            if not prefetch.disabled:
                prefetch.prepare(keys, page, offset)
            yield keys, cache.get_many(keys)
            offset += len(keys)
        after = page[-1]


def prepare_appearances(out, inventory, tables, cache, phase_key):
    """One disk-backed work list per scene. Only the active batch and frame are dense."""
    import sqlite3, tempfile
    from contextlib import closing
    from .progress import report
    from .execution_tuning import require_host_space
    root = Path(out)/'joint_evidence'
    root.mkdir(parents=True, exist_ok=True)
    pending = {}
    for pid in inventory['parent_ids']:
        p = str(pid)
        if len(tables[p]['entities']) <= 1:
            continue
        if (root/p/'appearance.json').exists():
            verify_appearance(root/p, inventory, tables[p], cache)
        else:
            pending[p] = tables[p]
    if not pending:
        return dict(unique_pairs=0, scored_views=0, reused_views=0)
    # The journal survives interruptions, not a source of input for a different phase.
    journal = Path(out)/'runtime_match'/('scores_'+phase_key+'.sqlite')
    journal.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=journal.parent, prefix='frame_tokens_') as token_dir, \
            closing(sqlite3.connect(journal)) as db, closing(_MaskPrefetch(cache)) as prefetch:
        cache.backend.token_dir = Path(token_dir)
        db.executescript("""
            PRAGMA cache_size=-8192;
            PRAGMA temp_store=FILE;
            CREATE TABLE IF NOT EXISTS scores(
                a TEXT, b TEXT, parent TEXT, target TEXT, seed INTEGER, payload BLOB, digest TEXT,
                PRIMARY KEY(a,b,parent,target,seed)) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS by_target ON scores(parent,target,seed);
            CREATE TEMP TABLE active(parent TEXT PRIMARY KEY);
        """)
        with db:
            for p, table in pending.items():
                db.execute('INSERT INTO active VALUES(?)', (p,))
                frames = sorted({m['frame_id'] for m in inventory['masks'] if str(m['parent_id']) == p})
                db.executemany('INSERT OR IGNORE INTO scores(a,b,parent,target,seed) VALUES(?,?,?,?,?)',
                    ((*sorted((sf, fid)), p, fid, j) for fid in frames
                     for j, sf in enumerate(table['seed_frames']) if sf != fid))
        select = (' FROM scores JOIN active USING(parent) WHERE payload IS NULL ')
        total = db.execute('SELECT count(*) FROM (SELECT a,b'+select+'GROUP BY a,b)').fetchone()[0]
        resumed = db.execute('SELECT count(*) FROM scores JOIN active USING(parent) WHERE payload IS NOT NULL').fetchone()[0]
        done = scored = 0
        report(0, total, 'pairs', 'unique_frame_pairs')
        for keys, pairs in _match_batches(db, select, cache, prefetch):
            with db:
                for (a, b), pair in zip(keys, pairs, strict=True):
                    tasks = db.execute('SELECT parent,target,seed'+select+'AND a=? AND b=?', (a, b)).fetchall()
                    for p, fid, j in tasks:
                        # LGv2 updates the two sides sequentially. Reverse scores are
                        # not a transpose, and other parents must never compete here.
                        view = pair if fid == b else dict(frames=(b, a), masks_a=pair['masks_b'],
                            masks_b=pair['masks_a'], desc_a=pair['desc_b'], desc_b=pair['desc_a'])
                        table = pending[p]
                        entities = [e['entity_id'] for e in table['entities']]
                        rows = len(view['masks_a'])
                        cols = len(view['masks_b'])
                        worst = 64*rows*cols + 128*cols*len(entities)
                        if worst >= 32*1024**2:
                            cache.backend.guard_host(worst)
                        values = score_identity_views(view, int(p), table['labels'], entities, getattr(cache,'matcher',None))
                        payload = json.dumps(values, allow_nan=False, separators=(',', ':'))
                        digest = json_sha([phase_key, p, fid, j, payload])
                        db.execute('UPDATE scores SET payload=?,digest=? WHERE a=? AND b=? AND parent=? AND target=? AND seed=?',
                                   (payload, digest, a, b, p, fid, j))
                        scored += 1
            done += len(keys)
            report(done, total, 'pairs', 'unique_frame_pairs')
            del pairs
        prefetch.close()
        if done != total:
            raise ValueError('Incomplete frame-pair scoring')
        # Release token memory before geometry, support arrays or camera pooling.
        cache.backend.release_tokens()
        cache.backend.token_index.clear()
        cache.backend.token_dir = None
        groups = inventory.get('view_groups', {}).get('frame_to_group', {})
        for p, table in pending.items():
            records = [m for m in inventory['masks'] if str(m['parent_id']) == p]
            keys = [mask_key(m) for m in records]
            by_frame = {}
            for row, m in enumerate(records):
                by_frame.setdefault(m['frame_id'], []).append(row)
            seeds = table['seed_frames']
            width = len(table['entities'])
            require_host_space(len(keys)*width*8 + max(map(len, by_frame.values()))*len(seeds)*width*64)
            appearance = np.full((len(keys), width), np.nan)
            for fid, rows in by_frame.items():
                block = np.full((len(rows), len(seeds), width), np.nan)
                expected = {j for j, sf in enumerate(seeds) if sf != fid}
                for j, payload, digest in db.execute('SELECT seed,payload,digest FROM scores WHERE parent=? AND target=?', (p, fid)):
                    if j not in expected or not payload or digest != json_sha([phase_key, p, fid, j, payload]):
                        raise ValueError('Invalid frame score checkpoint')
                    expected.remove(j)
                    values = json.loads(payload)
                    block[:, j] = [[np.nan if v is None else v for v in values[keys[r]]] for r in rows]
                if expected:
                    raise ValueError('Missing seed view scores')
                appearance[rows] = pool_camera_views(block, seeds, groups)
            path = root/p/'appearance.npz'
            write_npz(path, keys=np.array(keys), appearance=appearance)
            atomic_json(path.with_suffix('.json'), dict(binding=appearance_binding(inventory, table, cache), arrays=asset(path)))
        return dict(unique_pairs=done, scored_views=scored, reused_views=resumed,
                    prefetch_workers_peak=prefetch.peak, prefetched_frames=prefetch.loaded,
                    prefetch_fallbacks=prefetch.fallbacks)


class ParentEvidence:
    def __init__(self,inventory,parent_id,table,pair_cache,out,points,policy=None,*,normals=None):
        self.pair_cache=pair_cache
        self.normals=normals
        self.inventory=inventory;self.pid=int(parent_id);self.table=table;self.policy={**POLICY,**(policy or {})}
        self.records=[m for m in inventory['masks'] if int(m['parent_id'])==self.pid]
        self.keys=[mask_key(m) for m in self.records];self.index={k:i for i,k in enumerate(self.keys)}
        self.entities=[e['entity_id'] for e in table['entities']];self.points=points
        from .execution_tuning import require_host_space
        # Reserve space for support indices, sampled world coordinates and sparse links.
        require_host_space(sum(int(m['source_count']) for m in self.records)*128
                           + len(self.records)*len(self.entities)*128)
        self.supports=[rows_of(m) for m in self.records];self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.samples=[r[np.unique(np.linspace(0,len(r)-1,min(self.policy['samples_per_mask'],len(r))).astype(int))] for r in self.supports]
        self.groups=inventory.get('view_groups',{}).get('frame_to_group',{})
        if len(self.entities)==1:self.appearance=np.ones((len(self.records),1));self.graph=None;return
        path = verify_appearance(self.out, inventory, table, pair_cache)
        with np.load(path, allow_pickle=False) as z:
            if list(z['keys']) != self.keys:
                raise ValueError('Joint mask order changed')
            self.appearance = z['appearance']
        self.graph=measure_mask_links(inventory,self.pid,table,self.out/'raw_links')

    def infer_reviewed(self,extra_labels,groups):
        """Reuse pair descriptors after a semantic alias; never recompute pairs."""
        import copy
        from .fine_mask_review import apply_identity_merges
        groups=[g for g in groups if int(g['parent_id'])==self.pid]
        if not groups:return self.infer(extra_labels)
        p=str(self.pid);dummy={p:{'labels':dict(self.table['labels'])}}
        tables,_,aliases=apply_identity_merges({p:self.table},dummy,groups)
        model=copy.copy(self);model.table=tables[p]
        model.entities=[e['entity_id'] for e in model.table['entities']]
        columns=[]
        for eid in model.entities:
            values=self.appearance[:,[i for i,e in enumerate(self.entities) if aliases.get(e,e)==eid]]
            columns.append(np.fmax.reduce(values,axis=1))
        model.appearance=np.column_stack(columns)
        return model.infer({k:aliases.get(e,e) for k,e in extra_labels.items()})

    def reviewed_bridges(self, extra, rejected, withheld, direct, distance):
        """One non-recursive extension of a reviewed planar part, never a seed rewrite.

        A separate camera must see the two reviewed pieces in ONE surface mask.
        Both links must be reciprocal under the official head. No transitive
        closure, no two weak guesses bootstrapping each other.
        """
        p = self.policy
        minimum = p['bridge_min_rows']
        radius = p['bridge_radius_m']
        eligible = {k for k in extra if k not in withheld and len(self.supports[self.index[k]]) >= minimum}
        result = {}
        indoor = {e['entity_id'] for e in self.table['entities'] if not is_excluded_fine_identity(e)}
        def group(i):
            f = self.records[i]['frame_id']
            return self.groups.get(f,f)
        def link(i,j):
            a,b = self.records[i],self.records[j]
            pair = self.pair_cache.get_or_compute(a['frame_id'],b['frame_id'])
            return self.pair_cache.backend.mutual_score(pair,a,b)
        def plane(i):
            x = self.points[self.supports[i]].astype(float)
            x -= x.mean(0)
            normal = np.linalg.eigh(x.T @ x)[1][:,0]
            return normal if np.quantile(np.abs(x @ normal),.9) <= .01 else None
        def coverage(tree,x):
            return np.isfinite(tree.query(x,distance_upper_bound=radius)[0])
        tasks = []
        for key in sorted(eligible.intersection(rejected)):
            i = self.index[key]
            eid = extra[key]
            # Relative conflicts, mixed surfaces and distant isolated objects
            # are not candidates for this repair.
            if eid not in indoor or distance[i].min() < .05 or direct[i][0] is not None:
                continue
            normal = plane(i)
            if normal is None:
                continue
            src = self.points[self.supports[i]]
            a = cKDTree(src)
            for ref in sorted(eligible.difference(rejected)):
                j = self.index[ref]
                if extra[ref] != eid or group(i) == group(j):
                    continue
                other = plane(j)
                if other is None or abs(normal @ other) < .98:
                    continue
                b = cKDTree(self.points[self.supports[j]])
                if np.median(b.query(src)[0]) > p['hard_max_m']:
                    continue
                for t, rows in enumerate(self.supports):
                    if (len(rows) < minimum or group(t) in (group(i), group(j)) or
                        self.keys[t] in extra or self.keys[t] in self.table['labels'] or
                        direct[t][1] or direct[t][0] not in (None, eid)):
                        continue
                    x = self.points[rows]
                    left = coverage(a,x)
                    if left.mean() < .2:
                        continue
                    right = coverage(b,x)
                    balance = min(left.mean(), right.mean())
                    if balance < .2 or (left | right).mean() < .85:
                        continue
                    middle = plane(t)
                    if middle is None or abs(normal @ middle) < .98:
                        continue
                    seen = coverage(cKDTree(x),src).mean()
                    if seen >= .8:
                        tasks.append((-balance,-seen,key,ref,t))
        for _,_,key,ref,t in sorted(tasks)[:p['bridge_max_checks']]:
            if key in result or len(result) >= p['bridge_max_per_parent']:
                continue
            first = link(self.index[key],t)
            if first < p['bridge_min_score']:
                continue
            second = link(t,self.index[ref])
            if second >= p['bridge_min_score']:
                result[key] = {'reference':ref,'via':self.keys[t], 'mutual_scores':[first,second]}
        return result

    @timed("local.fine_identity_inference")
    def infer(self,extra_labels=None):
        labels={**self.table['labels']};extra_labels=extra_labels or {}
        for k,e in extra_labels.items():
            if k not in self.index or e not in self.entities or (k in labels and labels[k]!=e):raise ValueError('Invalid supplemental anchor')
        labels.update(extra_labels);K=len(self.entities);n=len(self.records)
        if K==1:
            return {'labels':{k:self.entities[0] for k in self.keys},'confidence':{},'weak_keys':[],
                    'seed_keys':sorted(self.table['labels']),'review_keys':[],'candidates':{},'audit':{'single_identity':True},'proposal_only':True}
        direct=direct_anchor_evidence(self.supports,self.index,self.table['labels'],self.entities,len(self.points),self.policy,
            {self.index[k]:self.entities.index(e) for k,e in extra_labels.items()})
        withheld={k for k,(winner,mixed) in zip(self.keys,direct)
                  if k not in self.table['labels'] and (mixed or
                      (k in extra_labels and winner is not None and extra_labels[k]!=winner))}
        # A supplemental answer must pass against the original anchors BEFORE
        # adding its own measurements. Otherwise it certifies itself at zero m.
        seeds = self.table['labels']
        trees = exclusive_trees(self.points, self.supports, self.index, seeds, self.entities)
        distance = anchor_distances(self.points, self.samples, trees, K)
        veto = spatial_veto(distance, self.policy)
        rejected = {}
        for k, eid in extra_labels.items():
            if k not in seeds and veto[self.index[k], self.entities.index(eid)]:
                rejected[k] = eid
        bridges = self.reviewed_bridges(extra_labels,rejected,withheld,direct,distance) if rejected else {}
        for key in bridges:
            rejected.pop(key)
        withheld.update(rejected)
        graph_labels = {k:e for k,e in labels.items() if k not in withheld}
        if graph_labels != seeds:
            trees = exclusive_trees(self.points, self.supports, self.index, graph_labels, self.entities)
            distance = anchor_distances(self.points, self.samples, trees, K)
            # Only the measured footprint of a separately verified bridge may
            # extend the anchor surface. A close rival still retains its veto.
            for key,proof in bridges.items():
                code = self.entities.index(extra_labels[key])
                surface = np.union1d(self.supports[self.index[key]], self.supports[self.index[proof['via']]])
                tree = cKDTree(self.points[surface])
                for row in np.flatnonzero(veto[:,code] & (distance[:,code] < self.policy['bridge_radius_m'])):
                    coverage = tree.query(self.points[self.samples[row]])[0]
                    if np.mean(coverage < self.policy['bridge_radius_m']) >= .85:
                        veto[row,code] = False
            veto |= spatial_veto(distance, self.policy)
        q = joint_distribution(self.appearance, distance, self.policy)
        codes = {e:i for i,e in enumerate(self.entities)}
        for i,k in enumerate(self.keys):
            # Preserve the unconstrained proposal for diagnosis, but abstain
            # instead of renormalizing weak alternatives into certain votes.
            candidate = direct[i][0] or self.entities[int(q[i].argmax())]
            if k not in labels and veto[i, codes[candidate]]:
                rejected[k] = candidate
                withheld.add(k)
        for k,eid in graph_labels.items():
            veto[self.index[k], codes[eid]] = False
        evidence = np.where(veto, 0., q)
        inactive = np.array([k in withheld for k in self.keys], dtype=bool)
        evidence[inactive] = 0.
        graph=self.graph;w=diags(1/np.maximum(graph.sizes,1))@graph.counts;w=w.maximum(w.T).tocsr()
        w.data=np.minimum(w.data,1);w.data[w.data<self.policy['graph_overlap_fraction']]=0;w.eliminate_zeros()
        if inactive.any():
            active = diags((~inactive).astype(float))
            w = (active @ w @ active).tocsr()
        degree=np.asarray(w.sum(1)).ravel();P=diags(1/np.maximum(degree,1e-12))@w
        alpha=self.policy['alternative_graph_alpha'];alternative=evidence.copy()
        for _ in range(self.policy['graph_iterations']):
            new=(1-alpha)*evidence+alpha*(P@alternative);new[degree==0]=evidence[degree==0]
            new[veto]=0.
            for k,e in graph_labels.items():new[self.index[k]]=0;new[self.index[k],self.entities.index(e)]=1
            delta=np.max(np.abs(new-alternative));alternative=new
            if delta<1e-6:break
        # Only propagate an anchor over measured common-surface links. Nearby
        # objects without shared measurements never gain graph confidence.
        reach=np.zeros((n,K))
        for k,e in graph_labels.items():reach[self.index[k],self.entities.index(e)]=1
        anchor=reach.copy()
        for _ in range(self.policy['graph_iterations']):
            nxt=np.maximum(anchor,alpha*(P@reach));nxt[veto]=0.
            if np.max(np.abs(nxt-reach))<1e-6:reach=nxt;break
            reach=nxt
        strength=reach.max(axis=1);trust=np.minimum(.5,strength)[:,None]
        proposal=(1-trust)*evidence+trust*alternative
        proposal[inactive]=q[inactive]  # diagnostic labels only, never votes
        predictions={};confidence={}
        for i,k in enumerate(self.keys):
            best=int(proposal[i].argmax());order=np.sort(proposal[i]);gap=float(order[-1]-order[-2]);unstable=int(alternative[i].argmax())!=best
            winner,mixed=direct[i]
            predictions[k]=labels.get(k,winner or self.entities[best])
            if k in labels:continue
            score=float(proposal[i,best]);missing=not np.isfinite(self.appearance[i]).any()
            flags=[]
            if gap<self.policy['review_gap']:flags.append('small_joint_margin')
            if unstable:flags.append('raw_graph_alternative_disagrees')
            if missing:flags.append('no_neural_descriptor')
            if mixed:flags.append('mixed_anchor_support')
            if winner is not None and winner!=self.entities[best]:flags.append('direct_anchor_overrode_score')
            confidence[k]={'entity_id':predictions[k],'joint_score':score,'gap':gap,'flags':flags,
                'identity_scores':proposal[i].tolist(),'measured_anchor_strength':float(strength[i]),
                'direct_anchor_entity':winner,'joint_winner_entity':self.entities[best],'score_is_calibrated_probability':False,'distances_m':[float(x) if np.isfinite(x) else None for x in distance[i]]}
        anchors={key:direct[i][0] for i,key in enumerate(self.keys) if key not in labels and direct[i][0] is not None}
        groups=enforce_raw_equivalence(self.records,predictions,labels,confidence,self.entities,anchors,
            supports=self.supports,policy=self.policy)
        def check_spatial_winners():
            for k, eid in predictions.items():
                if k not in labels and veto[self.index[k], codes[eid]]:
                    rejected.setdefault(k, eid)
                    withheld.add(k)
        check_spatial_winners()
        for key,winner in anchors.items():
            if predictions[key]!=winner:
                withheld.add(key);confidence[key]['flags'].append('raw_equivalence_anchor_conflict')
        for equivalent in groups:
            if withheld.intersection(equivalent):
                withheld.update(set(equivalent)-self.table['labels'].keys())
        grouping = group_cross_frame_masks(self.records, self.supports, predictions, confidence,
            labels, self.entities, groups, withheld, self.groups, self.policy,
            points=self.points, normals=getattr(self, 'normals', None), seed_labels=self.table['labels'])
        check_spatial_winners()
        for k in rejected:
            if k in confidence:
                confidence[k]['flags'].append('spatial_veto')
        for equivalent in groups:
            if withheld.intersection(equivalent):
                withheld.update(set(equivalent) - seeds.keys())
        weak = sorted(k for k,c in confidence.items() if set(c['flags']) - {'surface_group_reassigned'})
        return {'labels':predictions,'confidence':confidence,'weak_keys':weak,'review_keys':[],
                'seed_keys':sorted(self.table['labels']),'supplemental_anchor_keys':sorted(extra_labels),
                'raw_equivalence_groups':groups,'withheld_point_masks':sorted(withheld),
                'spatial_rejections':rejected,'reviewed_bridges':bridges,
                'candidates':{},'audit':{'policy':self.policy,'fixed_K':K,'spatial_rejections':len(rejected),'surface_grouping':grouping,'unreviewed_weak_masks':len(weak)},'proposal_only':True}

def enforce_raw_equivalence(records,predictions,protected,confidence,entities,anchors=None,*,supports=None,policy=POLICY):
    """Same-frame near-identical measurements are one variable, not two votes."""
    byframe={};result=[];anchors=anchors or {}
    measured = {} if supports is None else {mask_key(m): r for m, r in zip(records, supports)}
    for m in records:byframe.setdefault((m['parent_id'],m['frame_id']),[]).append(m)
    for ms in byframe.values():
        root=list(range(len(ms)));raw=[np.unique(raw_rows_of(m)) for m in ms]
        keys=[mask_key(m) for m in ms]
        candidates=[];compatible=[set() for _ in ms]
        def find(i):
            while root[i]!=i:root[i]=root[root[i]];i=root[i]
            return i
        for i in range(len(ms)):
            for j in range(i):
                shared=len(np.intersect1d(raw[i],raw[j],assume_unique=True))
                ratio=shared/max(1,len(raw[i]),len(raw[j]))
                if ratio>=.97:
                    root[find(i)]=find(j)
                elif not measured or ratio < policy['same_frame_raw']:
                    continue
                else:
                    a,b=measured[keys[i]],measured[keys[j]]
                    common=len(np.intersect1d(a,b,assume_unique=True))
                    if common < max(policy['group_min_points'], policy['same_frame_surface']*max(len(a),len(b))):
                        continue
                    candidates.append((-ratio,i,j))
                compatible[i].add(j);compatible[j].add(i)
        # Preserve the strict raw contract. Broader surface matches must be
        # mutually compatible and cannot unite conflicting fixed evidence.
        for _,i,j in sorted(candidates):
            a,b=find(i),find(j)
            if a==b:continue
            left=[k for k in range(len(ms)) if find(k)==a]
            right=[k for k in range(len(ms)) if find(k)==b]
            if not all(y in compatible[x] for x in left for y in right):continue
            claims={source[keys[k]] for k in left+right for source in (protected,anchors) if keys[k] in source}
            if len(claims)<=1:root[a]=b
        groups={}
        for i,m in enumerate(ms):groups.setdefault(find(i),[]).append(mask_key(m))
        for keys in groups.values():
            if len(keys)<2:continue
            fixed={protected[k] for k in keys if k in protected}
            if len(fixed)>1:raise ValueError('Conflicting GPT anchors on equivalent raw masks')
            physical={anchors[k] for k in keys if k in anchors}
            if fixed:eid=next(iter(fixed))
            elif len(physical)==1:eid=next(iter(physical))
            else:
                cost=np.zeros(len(entities))
                for k in keys:
                    scores=confidence[k].get('identity_scores',[])
                    if len(scores)==len(entities):cost+=np.log(np.maximum(scores,1e-12))
                    else:cost[entities.index(predictions[k])]+=1
                eid=entities[int(cost.argmax())]
            changed=any(predictions[k]!=eid for k in keys)
            for k in keys:
                predictions[k]=eid
                if k in confidence:
                    confidence[k]['entity_id']=eid
                    if changed:confidence[k]['flags'].append('raw_equivalent_variable')
            result.append(keys)
    return result

@timed('local.fine_mask_review_selection')
def plan_supplemental_frames(inventory,tables,drafts,maximum_frames=12,excluded_keys=(),excluded_frames=()):
    """Select meaningful conflicting regions by marginal measured-surface gain."""
    bykey={mask_key(m):m for m in inventory['masks']};byframe={};regions={};scores={};excluded=set(excluded_keys)
    for pid,d in drafts.items():
        parent_size=sum(int(m.get('source_count',0)) for m in inventory['masks'] if str(m['parent_id'])==str(pid))
        frames=max(1,len({m['frame_id'] for m in inventory['masks'] if str(m['parent_id'])==str(pid)}))
        threshold=max(8,int(.002*parent_size/frames))
        # A fully seeded disagreement still needs a review witness. The seed
        # remains fixed unless the explicit identity-merge protocol succeeds.
        conflicts = d.get('audit', {}).get('surface_grouping', {}).get('anchor_conflicts', [])
        witnesses = {k for g in conflicts for k in (g['targets'] or g['references'][:1])}
        for k in sorted(set(d.get('weak_keys', [])) | witnesses):
            if k in excluded:continue
            rejected = k in d.get('spatial_rejections',{})
            if rejected:
                dist = d['confidence'].get(k,{}).get('distances_m',[])
                if (bykey[k].get('source_count',0) < POLICY['bridge_min_rows'] or
                        min((v for v in dist if v is not None),default=0.) < .05):
                    continue
            m=bykey[k];f=m['frame_id'];c=d['confidence'].get(k, {});flags=set(c.get('flags',[]));area=int(m.get('source_count',0))
            if k in witnesses or rejected:flags.add('surface_group_conflict')
            if f in excluded_frames or (area<threshold and k not in witnesses):continue
            conflict=bool(flags&{'raw_graph_alternative_disagrees','raw_equivalent_variable','mixed_anchor_support','raw_equivalence_anchor_conflict','surface_group_conflict'})
            # Descriptor absence alone or a comfortably separated proposal is no task.
            if not conflict and float(c['gap'])>=.10:continue
            byframe.setdefault(f,[]).append(k)
            regions[k]=rows_of(m) if m.get('support') else np.array([],np.int64)
            scores[k]=(1. if 'surface_group_conflict' in flags else 1-float(c['gap']))*np.sqrt(min(area,2000))*(1.5 if conflict else 1.)
    selected=[];tasks={};seen={};initial=None
    for k in excluded:
        if k not in bykey or not bykey[k].get('support'):continue
        p=str(bykey[k]['parent_id']);seen[p]=np.union1d(seen.get(p,np.array([],np.int64)),rows_of(bykey[k]))
    def gain(k):
        m=bykey[k];p=str(m['parent_id']);r=regions[k]
        if not len(r):return scores[k]
        novel=1-len(np.intersect1d(r,seen.get(p,np.array([],np.int64)),assume_unique=True))/len(r)
        return scores[k]*novel
    available=set(byframe)
    while available and len(selected)<maximum_frames:
        ranked={f:sorted(byframe[f],key=lambda k:(-gain(k),k))[:8] for f in available}
        values={f:sum(gain(k) for k in ks) for f,ks in ranked.items()}
        f=max(available,key=lambda f:(values[f],f));value=values[f]
        if initial is None:initial=value
        # A small residue is left to local inference; do not fill an allowance.
        if value<=0 or value<.15*initial:break
        ks=[k for k in ranked[f] if gain(k)>=.2*scores[k]]
        available.remove(f)
        if not ks:continue
        selected.append(f);tasks[f]=ks
        for k in ks:
            p=str(bykey[k]['parent_id']);seen[p]=np.union1d(seen.get(p,np.array([],np.int64)),regions[k])
    pending={p for p,d in drafts.items() if d.get('weak_keys')}
    covered={str(bykey[k]['parent_id']) for ks in tasks.values() for k in ks}
    return {'schema':'conditional_supplemental_anchor_plan','frames':selected,'tasks_by_frame':tasks,
        'total_weak_masks':sum(len(d.get('weak_keys',[])) for d in drafts.values()),
        'requested_masks':sum(map(len,tasks.values())),'complete_review_coverage':False,
        'quality_accepted':False,'parents_without_supplement':sorted(pending-covered,key=int)}

def point_vetoes(points, coarse, inventory, tables, metadata, policy=POLICY):
    """Sparse per-parent row gates. Do not turn a mixed mask into a blanket ban.

    Recheck individual points against independent seed surfaces. Where no
    surface is nearby, allow graph completion of a large object's unseen side.
    Original seed observations are protected (including disputed seed rows).
    """
    numeric = {v['entity_id']:int(k) for k,v in metadata.items()}
    vetoes = {}
    for pid, table in tables.items():
        entities = [e['entity_id'] for e in table['entities'] if not is_excluded_fine_identity(e)]
        if len(entities) < 2:
            continue
        eligible=set(entities)
        seed = {k:e for k,e in table['labels'].items() if e in eligible}
        masks = [m for m in inventory['masks'] if str(m['parent_id']) == pid and mask_key(m) in seed]
        support = [rows_of(m) for m in masks]
        index = {mask_key(m):i for i,m in enumerate(masks)}
        trees = exclusive_trees(points, support, index, seed, entities)
        rows = np.flatnonzero(coarse == int(pid))
        if not trees:
            continue
        rows = np.setdiff1d(rows, np.concatenate(support))
        # Only distances below the absolute cutoff matter. No dense N x K
        # scene-wide matrix is retained.
        near = np.full(len(rows), np.inf)
        # An exterior reference must never eliminate every indoor candidate
        # on an indoor surface near a window. Outdoor evidence is not an
        # admissible reason to discard indoor geometry.
        for code,tree in trees.items():
            if is_excluded_fine_identity(metadata[str(numeric[entities[code]])]):
                continue
            near = np.minimum(near, tree.query(points[rows], distance_upper_bound=policy['hard_point_near_m'])[0])
        valid = np.isfinite(near)
        near, rows = near[valid], rows[valid]
        for i,tree in trees.items():
            d = tree.query(points[rows], distance_upper_bound=policy['hard_max_m'] + 1e-8)[0]
            denied = spatial_veto(np.column_stack((near,d)), policy)[:,1]
            if denied.any():
                vetoes[numeric[entities[i]]] = rows[denied]
    return vetoes


def local_vetoes(rows, fixed_ids, vetoes):
    """Translate global source rows into the parent's local graph indices."""
    result = {}
    for eid in fixed_ids:
        if eid not in vetoes:
            continue
        ids = np.searchsorted(rows, vetoes[eid])
        if np.any(ids >= len(rows)) or np.any(rows[ids] != vetoes[eid]):
            raise ValueError('Point veto outside parent')
        result[eid] = ids
    return result


def allowed_fallback(xyz, locked, missing, vetoes):
    # Disconnected islands are still covered. An inadmissible nearest lock
    # is never used, even when the graph has no path to a legal identity.
    best = np.full(len(missing), np.inf)
    owner = np.zeros(len(missing), np.int32)
    for eid in np.unique(locked[locked > 0]):
        allowed = ~np.isin(missing, vetoes.get(eid, ()))
        if not allowed.any():
            continue
        d = cKDTree(xyz[locked == eid]).query(xyz[missing[allowed]])[0]
        better = d < best[allowed]
        update = np.flatnonzero(allowed)[better]
        best[update] = d[better]
        owner[update] = eid
    if np.any(owner == 0):
        raise ValueError('No admissible same-parent lock for point completion')
    return owner, best


@timed("local.fine_point_growth")
def complete_parent_points(points,normals,colors,rows,locked,fixed_ids,policy=None,return_diagnostics=False,*,vetoes=None):
    """Existing fixed-ID growth; disconnected support gets explicit spatial inference."""
    from .fine_point_growth import build_parent_point_graph,grow_points_fixed_ids
    rows=np.asarray(rows,np.int64);locked=np.asarray(locked,np.int32)
    if len(fixed_ids)==1:
        owner=np.full(len(rows),fixed_ids[0],np.int32);audit={'inferred_points':int(np.count_nonzero(locked==0)),
            'disconnected_fallback_points':0,'fallback_over_30cm':0,'low_confidence_points':0,'quality_accepted':False}
        diagnostics={'review_reason':np.zeros(len(rows),np.uint8),'runner_id':np.zeros(len(rows),np.int32)}
        return (owner,audit,diagnostics) if return_diagnostics else (owner,audit)
    denied = local_vetoes(rows, fixed_ids, vetoes or {})
    if any(np.any(locked[ids] == eid) for eid,ids in denied.items()):
        raise ValueError('Point lock contradicts spatial veto')
    graph=build_parent_point_graph(points,normals,colors,rows,policy)
    draft=grow_points_fixed_ids(graph,locked,fixed_ids,vetoes=denied);owner=draft['owner'];missing=np.flatnonzero(owner==0)
    gap=np.array([],float)
    if len(missing):
        # Work only inside this parent. RGB and normal penalties are already used
        # by graph growth; remaining components have no finite path to any root.
        owner[missing],gap=allowed_fallback(points[rows],locked,missing,denied)
    if any(np.any(owner[ids] == eid) for eid,ids in denied.items()):
        raise ValueError('Rejected identity returned through point completion')
    if np.any(owner[locked>0]!=locked[locked>0]) or np.any(owner<=0) or not set(owner)<=set(fixed_ids):raise ValueError('Invalid complete point proposal')
    reason=draft['review_reason'].copy();reason[missing]|=1
    # A distant, disconnected component has no supported mask match. Keep
    # its provisional full coverage, but make it eligible for bounded review.
    reason[missing[gap > POLICY['hard_max_m']]] |= 64
    audit={'inferred_points':int(np.count_nonzero(locked==0)),'disconnected_fallback_points':len(missing),
           'fallback_over_30cm':int(np.count_nonzero(gap>.30)),
           'maximum_fallback_m':float(gap.max(initial=0.)),
           'spatial_veto_pairs':sum(map(len,denied.values())),
           'low_confidence_points':int(np.count_nonzero(reason)),'quality_accepted':False}
    diagnostics={'review_reason':reason,'runner_id':draft['runner_id']}
    return (owner,audit,diagnostics) if return_diagnostics else (owner,audit)


@timed("local.fine_matching")
def match_joint_parents(out,inventory,tables,binding,backend,cache):
    from .stages.fine_mask_hierarchy import parent_checkpoint
    out=Path(out);drafts={}
    from .execution_tuning import require_host_space
    scoring = prepare_appearances(out, inventory, tables, cache, binding['key'])
    # No learned features are needed in the geometry/assignment pass.
    backend.unload()
    require_host_space(256*1024**2)
    with np.load(inventory['source_geometry']['path']) as z:
        points=z['points'];normals=z['normals'] if 'normals' in z else None
    from .progress import report
    for n,pid in enumerate(inventory['parent_ids']):
        require_host_space(128*1024**2)
        p=str(pid);key={'phase_key':binding['key'],'parent_id':pid,'table_sha':json_sha(tables[p]),'model':backend.binding}
        checkpoint = out/'parent_assignments'/(p+'.json')
        if cache.prior and checkpoint.exists():
            previous = json.loads((out/'match_restart.json').read_text())
            if json.loads(checkpoint.read_text())['binding']['phase_key'] == previous['key']:
                key = {**key, 'phase_key':previous['key'], 'model':cache.prior['model']}
        drafts[p]=parent_checkpoint(checkpoint,key,inventory,pid,tables[p],
            lambda:ParentEvidence(inventory,pid,tables[p],cache,out/'joint_evidence'/p,points,normals=normals).infer())
        report(n+1,len(inventory['parent_ids']),'parents','fine_joint_matching')
        atomic_json(out/'assignment_drafts.json',drafts)
    matcher=getattr(cache,'matcher',None)
    atomic_json(out/'matching_audit.json',{'status':'complete','association_mode':'joint_camera_metric',
        'match_head':matcher.binding['name'] if matcher else 'cosine',
        'lgv2_pairs_this_run':matcher.pairs if matcher else 0,
        'lgv2_reciprocal_this_run':matcher.reciprocal if matcher else 0,
        'unreviewed_weak_masks':sum(len(d['weak_keys']) for d in drafts.values()),'quality_accepted':False,
        'cache_new_pairs':cache.computes,'cache_hits':cache.hits,
        'frame_scoring':scoring,'segmast3r':backend.execution_report()})


def _add_group_references(batch, drafts, bykey, requested):
    """Show conflicting anchors in the same budgeted request as their target."""
    refs = set(batch['reference_frames'])
    tasks = set(batch['review_frames'])
    disputes = []
    for p in batch['parents']:
        draft = drafts[p]
        audit = draft.get('audit', {}).get('surface_grouping', {})
        for group in audit.get('anchor_conflicts', []):
            targets = requested.intersection(group['targets'] or group['references'][:1])
            if not targets:
                continue
            for k in group['references']:
                refs.add(bykey[k]['frame_id'])
                eid = draft['labels'][k]
                batch['context_labels'][k] = eid
                if k in requested:
                    batch['source_constraints'].setdefault(p, {})[k] = {
                        'must_agree_with_seed_entities': [eid], 'must_agree_with_mask_keys': []}
            disputes.append({'targets': sorted(targets), 'references': group['references']})
    if disputes:
        batch['reference_frames'] = sorted(refs - tasks)
        batch['surface_conflicts'] = disputes


def review_joint_parents(out,inventory,tables,drafts,settings,backend,cache):
    from .fine_review_plan import build_global_batches,check_joint_review_budget
    from .fine_seed_pages import parent_evidence, review_sibling_hints, PARENT_RULE, SIBLING_RULE
    from .fine_adaptive_review import POLICY as REVIEW_POLICY,allowance,dispatch,second_round_useful
    from .fine_mask_review import (render_frames,request_json,REVIEW_PROMPT,validate_review,apply_outdoor_review,
        validate_identity_merges,resolve_merge_decisions,apply_identity_merges)
    from .fine_mask_assignment import reconcile_source_claims
    from .progress import report
    out=Path(out);folder=out/'review';folder.mkdir(exist_ok=True);bykey={mask_key(m):m for m in inventory['masks']}
    ledger=json.loads((folder/'ledger.json').read_text()) if (folder/'ledger.json').exists() else {'frames':[],'requests':{}}
    original_tables=json.loads((out/'seed_tables.json').read_text())
    with np.load(inventory['source_geometry']['path']) as z:
        points=z['points'];normals=z['normals'] if 'normals' in z else None
    extra={p:{} for p in tables};reviews={};all_batches=[];all_plans=[];previous_useful=True;merge_groups=[]
    for round_id,cap in enumerate(REVIEW_POLICY['round_frame_limits'],1):
        if not previous_useful:break
        path=folder/('round_'+str(round_id)+'_plan.json')
        if path.exists():saved=json.loads(path.read_text());plan=saved['selection'];batches=saved['batches']
        else:
            maximum=min(cap,max(0,(len(inventory['frames'])-1)//5-len(ledger.get('frames',[]))))
            if round_id==1:plan=plan_supplemental_frames(inventory,tables,drafts,maximum)
            else:plan=plan_supplemental_frames(inventory,tables,drafts,maximum,
                excluded_keys={k for p in extra.values() for k in p},excluded_frames=set(ledger.get('task_frames',[])))
            batches=build_global_batches(inventory,tables,{'review_frames':plan['frames'],'tasks_by_frame':plan['tasks_by_frame'],
                'representation':{k:{'frame_id':f,'reference_mask_keys':[k],'direct':True} for f,ks in plan['tasks_by_frame'].items() for k in ks}},maximum_frames=3,maximum_masks=24)
            reserved=ledger;accepted=[]
            for batch in batches:
                batch['adaptive_round']=round_id
                requested={mask_key(m) for m in batch['masks']};constraints={}
                for p,d in drafts.items():
                    for equivalent in d.get('raw_equivalence_groups',[]):
                        relevant=set(equivalent)&requested
                        fixed={original_tables[p]['labels'][k] for k in equivalent if k in original_tables[p]['labels']}
                        fixed.update(extra[p][k] for k in equivalent if k in extra[p])
                        for k in sorted(relevant):constraints.setdefault(p,{})[k]={'must_agree_with_seed_entities':sorted(fixed),'must_agree_with_mask_keys':sorted(relevant-{k})}
                batch['source_constraints']=constraints
                _add_group_references(batch, drafts, bykey, requested)
                # Review uses global mask keys, not the seed sheet's per-frame numbers.
                # Always consult the full inventory, never just the rendered subset.
                context = parent_evidence(inventory,batch['masks'])
                if context:
                    batch = {**batch,'parent_ownership':[
                        {'parent_id':pid,'frame_id':fid,**evidence}
                        for (pid,fid),evidence in sorted(context.items())]}
                if not allowance(inventory,tables,reserved,batch)['accepted']:continue
                reserved=dispatch(reserved,batch,inventory,tables);accepted.append(batch)
            batches=accepted;atomic_json(path,{'selection':plan,'batches':batches})
        corrections=0;requested_count=0
        for n,batch in enumerate(batches):
            pictured={mask_key(m) for m in batch['masks']}
            pictured.update(k for g in batch.get('surface_conflicts', []) for k in g['references'])
            for p in batch['parents']:
                for f in batch['reference_frames']:
                    for e in tables[p]['entities']:
                        ms=[bykey[k] for k,v in tables[p]['labels'].items() if v==e['entity_id'] and bykey[k]['frame_id']==f]
                        if ms:pictured.add(mask_key(max(ms,key=lambda m:m['source_count'])))
            target=folder/('round_'+str(round_id))/str(n);display={**inventory,'masks':[bykey[k] for k in sorted(pictured)]}
            with PROFILE.span('local.fine_mask_review_render'):
                images,views=render_frames(display,batch['review_frames']+batch['reference_frames'],list(map(int,batch['parents'])),target/'images')
            ledger=dispatch(ledger,batch,inventory,tables);atomic_json(folder/'ledger.json',ledger)
            prompt = REVIEW_PROMPT + PARENT_RULE + (
                '\nIn parent_ownership, shared is keyed by mask_uid within parent_id and frame_id. '
                'Use existing same-parent candidates only. Do not output an object list. '
                '\nCheck each repeated part against the full stack and surrounding seams. '
                'Never renumber a stack after a part is cropped out. Compare complementary '
                'views of long surfaces; a similar color alone is not evidence. A broad '
                'target covering distinct moving parts is not a reason to merge them.')
            votes = review_sibling_hints(inventory, display['masks'])
            if votes:
                batch = {**batch, 'sibling_votes': votes}
                prompt += SIBLING_RULE + ('Each sibling_votes entry lists pairs using mask_uid within '
                                          'that parent and frame. Reference masks are not extra requests.\n')
            if batch.get('surface_conflicts'):
                prompt += ('\nCompare the exact masks in surface_conflicts across views. Shared '
                           '3D support is a clue, not a merge instruction. Check for a broad '
                           'mask spanning adjacent objects. Keep protected assignments unless '
                           'the explicit identity-merge protocol is satisfied.')
            req,res,obs=request_json(settings,batch,prompt,images,views,target,validate_review)
            labels=validate_review(req,res);apply_outdoor_review(tables,req,res)
            merge_groups+=validate_identity_merges(req,res)
            for k,e in labels.items():
                p=str(bykey[k]['parent_id'])
                if k in original_tables[p]['labels']:continue
                corrections+=int(drafts[p]['labels'][k]!=e);extra[p][k]=e
            requested_count+=len(labels);reviews[str(round_id)+'_'+str(n)]={'parent_ids':list(map(int,batch['parents'])),'observations':obs}
            report(n+1,len(batches),'batches','fine_supplemental_review_round_'+str(round_id))
        for pid in inventory['parent_ids']:
            p=str(pid)
            if extra[p] or any(str(g['parent_id']) == p for g in merge_groups):
                with PROFILE.span('local.fine_review_anchor_propagation',parent_id=pid):
                    drafts[p]=ParentEvidence(inventory,pid,original_tables[p],cache,out/'joint_evidence'/p,points,normals=normals).infer_reviewed(
                        extra[p],resolve_merge_decisions(merge_groups))
            reconcile_source_claims([bykey[k] for k in drafts[p]['labels']],drafts[p])
            if drafts[p]['review_keys']:raise ValueError('RAW_EQUIVALENCE_CONFLICT parent '+p)
        conflicts=sum(bool({'surface_group_conflict','raw_graph_alternative_disagrees'}.intersection(c.get('flags',[]))) for d in drafts.values() for k,c in d.get('confidence',{}).items() if k not in extra[str(bykey[k]['parent_id'])])
        previous_useful=second_round_useful(corrections,requested_count,conflicts)
        all_batches+=batches;all_plans.append({'round':round_id,'selection':plan,'corrections':corrections,'requested_masks':requested_count,'further_round_useful':previous_useful})
    accepted_merges=resolve_merge_decisions(merge_groups)
    if accepted_merges:
        merged_tables,merged_drafts,_=apply_identity_merges(tables,drafts,accepted_merges)
        tables.clear();tables.update(merged_tables);drafts.clear();drafts.update(merged_drafts)
    atomic_json(folder/'ledger.json',ledger);atomic_json(folder/'plan.json',all_batches);atomic_json(folder/'supplemental_plan.json',all_plans)
    atomic_json(folder/'audit.json',{'followup_budget':check_joint_review_budget(inventory['frames'],ledger),
        'adaptive_policy':REVIEW_POLICY,'rounds':all_plans,'remaining_unreviewed_weak_masks':sum(len(d['weak_keys']) for d in drafts.values()),
        'complete_review_coverage':False,'quality_accepted':False,
        'identity_merges':accepted_merges,'merge_proposals':merge_groups})
    return reviews


def _outdoor_parent_support(pid, rows, points, locked, receipt, records, table):
    """Carry measured outdoor tracks to final compaction without creating indoor locks."""
    from .fine_outdoor import plan_exclusion
    meta = {k: v for k, v in receipt['metadata'].items() if v['parent_id'] == pid}
    numeric = {v['entity_id']: int(k) for k, v in meta.items()}
    if (not meta or not len(rows) or np.any(locked) or len(numeric) != len(meta)
            or any(v.get('disposition') != 'exclude_outdoor' for v in meta.values())
            or {e['entity_id'] for e in table['entities'] if e.get('disposition') == 'exclude_outdoor'} != set(numeric)):
        raise ValueError(f'Parent {pid} has no eligible identities or verified outdoor partition')
    # Use only accepted same-parent mask support. Withheld masks never act as anchors.
    withheld = set(receipt.get('withheld_point_masks', ()))
    anchors = {}
    for mask in records:
        if mask['parent_id'] != pid:
            continue
        key = mask_key(mask)
        if key in withheld:
            continue
        value = numeric[receipt['labels'][key]]
        anchors.setdefault(value, []).append(rows_of(mask))
    owner = np.zeros(len(rows), np.int32)
    distances = np.full(len(rows), np.inf)
    for value, parts in sorted(anchors.items()):
        support = np.unique(np.concatenate(parts))
        if not np.isin(support, rows).all():
            raise ValueError('Outdoor support crosses parent boundary')
        d = cKDTree(points[support]).query(points[rows])[0]
        closer = d < distances
        owner[closer] = value
        distances[closer] = d[closer]
    # This parent has independent evidence that every fixed identity is
    # outdoor. Once that gate passes, all measured points in the parent belong
    # to the same typed exclusion domain. Do not impose an additional distance
    # cutoff on edge or sparsely supported points.
    if np.any(owner == 0):
        raise ValueError(f'Outdoor-only parent {pid} has no measured support')
    keep, _, _, _ = plan_exclusion(owner, np.full(len(rows), pid), meta, {str(pid): table})
    if keep.any():
        raise ValueError('Outdoor-only draft contains a retained point')
    audit = dict(outdoor_only=True, measured_outdoor_points=int(np.count_nonzero(distances == 0)),
                 inferred_points=int(np.count_nonzero(distances > 0)), maximum_fallback_m=float(distances.max()),
                 disconnected_fallback_points=0, fallback_over_30cm=0, low_confidence_points=0,
                 quality_accepted=False)
    return owner, audit, dict(review_reason=np.zeros(len(rows), np.uint8), runner_id=np.zeros_like(owner))


def grow_joint_points(out,coarse,inventory,tables,drafts,binding):
    from .fine_point_growth import freeze_mask_assignments,build_locked_support,restore_nested_mask_roots,missing_identity_seed_rows,ORIGIN,validate_completed_owner
    from .progress import report
    out=Path(out);coarse_owner=np.load(Path(coarse)/'final_owner.npy')
    receipt=freeze_mask_assignments(inventory,tables,drafts);atomic_json(out/'mask_assignment_receipt.json',receipt)
    protected={k:e for table in tables.values() for k,e in table['labels'].items()}
    with np.load(inventory['source_geometry']['path']) as z:
        points=z['points'].copy();colors=z['colors'].copy();normals=z['normals'].copy() if 'normals' in z else None
    vetoes=point_vetoes(points,coarse_owner,inventory,tables,receipt['metadata'])
    state=build_locked_support(receipt,inventory['masks'],coarse_owner,
        inventory.get('view_groups',{}).get('frame_to_group',{}),original_seed_keys=protected, vetoes=vetoes)
    for batch in json.loads((out/'review/plan.json').read_text()):
        for m in batch['masks']:
            k=mask_key(m);protected[k]=receipt['labels'][k]
    state=restore_nested_mask_roots(state,receipt,inventory['masks'],protected,coarse_owner,
                                    allow_contested_roots=True)
    root_review_rows=state.audit.get('missing_identity_root_review_rows',{})
    result=state.owner.copy();origin=state.origin.copy();audits={}
    root_review={int(k):np.asarray(v,np.int64) for k,v in state.audit.get('missing_identity_root_review_rows',{}).items()}
    reasons=np.zeros(len(result),np.uint8);runners=np.zeros(len(result),np.int32)
    for n,pid in enumerate(inventory['parent_ids']):
        rows=np.flatnonzero(coarse_owner==pid);fixed=[int(k) for k,v in receipt['metadata'].items()
            if v['parent_id']==pid and not is_excluded_fine_identity(v)]
        cp=out/'point_growth'/(str(pid)+'.json');arrays=cp.with_suffix('.npz')
        key={'phase_key':binding['key'],'parent_id':pid,'receipt_sha':receipt['receipt_sha']}
        if cp.exists():
            saved=json.loads(cp.read_text())
            if saved['binding']!=key:raise ValueError('Joint point checkpoint changed')
            nested_assets(saved['arrays'])
            with np.load(arrays) as z:
                if not np.array_equal(z['source_rows'],rows):raise ValueError('Joint point row domain changed')
                owner=z['owner'].copy();diagnostics={k:z[k].copy() for k in ('review_reason','runner_id')}
            detail=saved['audit']
        else:
            if fixed:
                owner,detail,diagnostics=complete_parent_points(points,normals,colors,rows,state.owner[rows],fixed,return_diagnostics=True,vetoes=vetoes)
            else:
                owner,detail,diagnostics=_outdoor_parent_support(
                    pid, rows, points, state.owner[rows], receipt, inventory['masks'], tables[str(pid)])
            diagnostics['review_reason'][np.isin(rows,state.conflict_rows)]|=32
            detail['low_confidence_points']=int(np.count_nonzero(diagnostics['review_reason']))
            write_npz(arrays,source_rows=rows,owner=owner,**diagnostics);atomic_json(cp,{'binding':key,'arrays':asset(arrays),'audit':detail})
        reasons[rows]=diagnostics['review_reason'];runners[rows]=diagnostics['runner_id']
        mandatory=np.concatenate([np.asarray(v,np.int64) for identity,v in root_review_rows.items()
            if int(receipt['metadata'][identity]['parent_id'])==int(pid)]) if any(
                int(receipt['metadata'][identity]['parent_id'])==int(pid) for identity in root_review_rows) else np.array([],np.int64)
        # A provisional geometric winner is not evidence for an identity that
        # lost every seed lock. Always send its uniquely supported root rows
        # to point review, even when geometry provisionally claimed them.
        reasons[mandatory]|=32
        result[rows]=owner;origin[rows[state.owner[rows]==0]]=ORIGIN['geometry'];audits[str(pid)]=detail
        report(n+1,len(inventory['parent_ids']),'parents','fine_point_grow')
    # Root-candidate identities are explicitly pending point-level GPT review;
    # every other fixed identity and the full source domain must already close.
    pending_root_ids={identity for identity,rows in root_review_rows.items() if len(rows)}
    provisional_metadata={k:v for k,v in receipt['metadata'].items() if k not in pending_root_ids}
    validate_completed_owner(result,state.owner,coarse_owner,provisional_metadata)
    # Bind sparse exclusions to the draft so GPT review/regrowth uses the
    # identical gates, not anchors rebuilt from its own answers.
    sparse = {'veto_'+str(e):idx for e,idx in vetoes.items()}
    write_npz(out/'point_growth_draft.npz',**sparse,owner=result,locked_owner=state.owner,assignment_origin=origin,review_rows=np.flatnonzero(reasons),review_reason=reasons,runner_id=runners)
    atomic_json(out/'point_growth_audit.json',{'parents':audits,'seed_audit':state.audit,
        'missing_identity_root_review_rows':root_review_rows,'quality_accepted':False,
        'low_confidence_points':sum(a['low_confidence_points'] for a in audits.values()),
        'disconnected_fallback_points':sum(a['disconnected_fallback_points'] for a in audits.values()),
        'fallback_over_30cm':sum(a.get('fallback_over_30cm',0) for a in audits.values()),
        'complete_review_coverage':False,'association_mode':'joint_camera_metric'})
