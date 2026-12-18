"""Cut immutable RGB masks using independent, depth-verified views, without a decoder."""
import time

import cv2
import numpy as np

from . import amg_surface as surface

POLICY = dict(method='bilateral_surface_consensus', max_guides=96, min_visible=.90,
              min_fraction=.12, min_connected=.85, min_view_fraction=.60,
              positive_margin=.60, negative_margin=.50, min_support=.67,
              min_bilateral=2, max_shared=.10, references='single_frame_parts')


def connected(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return stats[1:, -1].max(initial=0) / max(1, np.count_nonzero(mask))


def assess(scene, target, positive, negative, sources, refs):
    """Score both sides in the geometry grid. Missing observations are not votes."""
    part = target & positive
    rest = target & ~part
    a, b = np.count_nonzero(part), np.count_nonzero(rest)
    if not min(a, b):
        return None
    fraction = min(a, b) / (a+b)
    visible = np.count_nonzero(part | (target & negative)) / (a+b)
    if fraction < POLICY['min_fraction'] or visible < POLICY['min_visible']:
        return None
    if min(connected(part), connected(rest)) < POLICY['min_connected']:
        return None
    votes = []
    for other, dest, src in refs:
        if other not in sources:
            continue
        x, y = part.flat[dest], rest.flat[dest]
        if min(np.count_nonzero(x)/a, np.count_nonzero(y)/b) < POLICY['min_view_fraction']:
            continue
        masks = scene.reference_masks(other)
        if not len(masks):
            continue
        u, w = masks[:, src[x]].mean(1), masks[:, src[y]].mean(1)
        votes.append(dict(frame=scene.frames[other]['frame_id'], positive=float((u-w).max()),
                          negative=float((w-u).max()), shared=float(np.minimum(u, w).max())))
    good = [v for v in votes if v['positive'] >= POLICY['positive_margin']]
    bilateral = sum(v['negative'] >= POLICY['negative_margin'] for v in good)
    if bilateral < POLICY['min_bilateral'] or len(good) < POLICY['min_support'] * len(votes):
        return None
    score = float(np.mean([v['positive'] for v in good])) + .02*len(good) + .06*fraction
    return dict(score=score, votes=votes, fraction=fraction, visible=visible,
                max_shared=max(v['shared'] for v in votes))


def refine(scene, index, masks, recipe, input_count, timing):
    start = time.perf_counter()
    refs = scene.correspondences(index)
    guides = scene.guides(index, masks, refs, max_guides=POLICY['max_guides'])
    shape = scene.grid(index)
    best = {}
    for rank, (parent, pos, neg, sources) in enumerate(guides, 1):
        target = surface._resize(masks[parent], shape)
        info = assess(scene, target, pos, neg, sources, refs)
        if info is None or (parent in best and best[parent][0] >= info['score']):
            continue
        info.update(guide_rank=rank, reference_frames=[scene.frames[j]['frame_id'] for j in sources])
        best[parent] = (info['score'], parent, pos, info)
    timing['surface_consensus'] = time.perf_counter() - start
    start = time.perf_counter()
    limit = min(recipe['max_masks'], input_count + recipe['max_added'])
    minimum = recipe['min_component_px']
    # Resolve nesting/conflicts first. A veto must not promote a weaker alternative.
    proposals = [(score, parent, surface._resize(pos, masks.shape[1:]), info)
                 for score, parent, pos, info in sorted(best.values(), key=lambda p: p[3]['guide_rank'])]
    _, _, decisions = surface.split_masks(masks, proposals, limit, minimum)
    accepted, rejected = [], []
    for decision in decisions:
        if 'skip' in decision:
            rejected.append(decision)
            continue
        parent = decision['parent']
        score, _, pos, info = best[parent]
        if info['max_shared'] > POLICY['max_shared']:
            rejected.append(dict(parent=parent, skip='shared_mask', **info))
            continue
        child = surface._resize(pos, masks.shape[1:]) & masks[parent]
        accepted.append((score, parent, child, info))
    result, lineage, applied = surface.split_masks(masks, accepted, limit, minimum)
    audit = dict(method=POLICY['method'], reference_count=len(refs), guide_count=len(guides),
                 base_count=len(masks), lineage=lineage, decisions=applied, rejected=rejected,
                 sibling_votes=scene.sibling_votes(index, result, lineage, refs))
    timing['surface_split_vote'] = time.perf_counter() - start
    return result, audit
