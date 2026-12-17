"""Class-agnostic decomposition before the shared coarse/fine AMG archive.

Fragments are observations, not new object IDs. Never discard the complement
of a proposed part or erase a small original candidate.
"""
import heapq

import cv2
import numpy as np


POLICY = {
    'version': 'shared_parts_v1', 'min_component_px': 24,
    'min_parent_px': 128, 'containment': .98, 'max_child_fraction': .92,
    'prompt_min_fraction': .05, 'prompt_max_fraction': .60,
    'prompt_min_child': .12, 'prompt_score': .92, 'prompt_stability': .93,
    'prompt_components': 3, 'max_added': 48, 'max_masks': 255,
}


def _parts(mask, minimum, limit):
    """Split substantial islands; leave sub-threshold specks with the body."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    large = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= minimum) + 1
    if n <= 2 or len(large) < 2:
        return [mask]
    if len(large) > limit:
        return []
    large = sorted(large, key=lambda i: (-int(stats[i, cv2.CC_STAT_AREA]), i))
    rest = [labels == i for i in large[1:]]
    body = mask.copy()
    for part in rest:
        body[part] = False
    return [body, *rest]


def _interior(mask):
    # Padding keeps a clipped border from masquerading as the deepest point.
    return cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def _probe(mask, predictor, cfg):
    """Opposite interior points, not class names, boxes, time or scene IDs."""
    y, x = np.nonzero(mask)
    shape = mask.shape
    total = len(x)
    depth = _interior(mask)
    for axis, coords in enumerate((y, x)):
        if np.ptp(coords) < 12:
            continue
        half = np.arange(shape[axis]).reshape((-1, 1) if axis == 0 else (1, -1)) >= np.median(coords)
        points = []
        for region in (mask & half, mask & ~half):
            dt = _interior(region)
            quality = dt + .25 * np.minimum(depth, dt * 2)
            py, px = np.unravel_index(quality.argmax(), shape)
            if dt[py, px] < 3:
                break
            points.append((int(px), int(py)))
        if len(points) != 2:
            continue
        for pos, neg in (points, points[::-1]):
            logits, scores, _ = predictor.predict(
                point_coords=np.array([pos, neg]), point_labels=np.array([1, 0]),
                multimask_output=True, return_logits=True)
            for i in np.argsort(-scores, kind='stable'):
                score = float(scores[i])
                if not np.isfinite(score) or score < cfg['prompt_score']:
                    continue
                logit = logits[i]
                candidate = logit > 0
                if not candidate[pos[1], pos[0]] or candidate[neg[1], neg[0]]:
                    continue
                inside = mask & candidate
                area = int(inside.sum())
                if (min(area, total-area) < max(cfg['min_component_px'], total*cfg['prompt_min_child'])
                        or area < cfg['containment'] * candidate.sum()):
                    continue
                stable = np.count_nonzero(logit > 1) / max(1, np.count_nonzero(logit > -1))
                if stable >= cfg['prompt_stability']:
                    return inside, dict(score=score, stability=float(stable), positive=pos, negative=neg)
    return None


def decompose(image, anns, predictor, cfg=POLICY):
    """Keep original child masks once; replace broad parents with residuals.

    The union of output pixels equals the input union. Inherited scores are
    proposal quality hints, not predictions for newly carved residuals.
    """
    minimum = cfg['min_component_px']
    budget = min(cfg['max_added'], max(0, cfg['max_masks'] - len(anns)))
    audit = {'version': cfg['version'], 'input_count': len(anns), 'probed': 0,
             'splits': [], 'budget_skips': [], 'outputs': []}
    masks = [np.asarray(a['segmentation'], dtype=bool) for a in anns]
    areas = [int(m.sum()) for m in masks]
    jobs = []
    # Work largest first. If a parent is fully covered by smaller candidates,
    # their own decomposition must also conserve coverage (strictly smaller DAG).
    for i in sorted(range(len(masks)), key=lambda k: -areas[k]):
        source = masks[i]
        components = _parts(source, minimum, budget+1) if areas[i] >= 2*minimum else [source]
        if not components:
            audit['budget_skips'].append(i)
            components = [source]
        budget -= len(components)-1
        components_split = len(components) > 1
        for component in components:
            remaining = component
            area = int(component.sum())
            children = []
            if area >= cfg['min_parent_px']:
                for j, child_area in enumerate(areas):
                    if not 0 < child_area <= area * cfg['max_child_fraction']:
                        continue
                    hit = int(np.count_nonzero(component & masks[j]))
                    if hit >= cfg['containment'] * child_area:
                        if not children:
                            remaining = component.copy()
                        remaining[masks[j]] = False
                        children.append(j)
            if children or components_split:
                audit['splits'].append(dict(original_index=i, component_px=area,
                                            nested=children, remaining_px=int(remaining.sum())))
            if not remaining.any():
                continue
            pieces = _parts(remaining, minimum, budget+1) if children else [remaining]
            if not pieces:
                audit['budget_skips'].append(i)
                pieces = [remaining]
            budget -= len(pieces)-1
            for piece in pieces:
                jobs.append((i, piece, components_split, bool(children)))

    # One image embedding at most. Prioritize suspect multi-island proposals;
    # a small nested handle alone is not proof a whole door was separated.
    chosen = {}
    order = sorted(range(len(jobs)), key=lambda k: (not jobs[k][2], -int(jobs[k][1].sum())))
    try:
        for k in order:
            if predictor is None or budget <= 0 or audit['probed'] >= cfg['prompt_components']:
                break
            i, piece, split, residual = jobs[k]
            if not cfg['prompt_min_fraction'] <= piece.mean() <= cfg['prompt_max_fraction']:
                continue
            if residual and piece.sum() < areas[i]*.5:
                continue
            if not audit['probed']:
                predictor.set_image(image)
            audit['probed'] += 1
            result = _probe(piece, predictor, cfg)
            if result is None:
                continue
            inside, info = result
            positive = _parts(inside, minimum, budget)
            negative = _parts(piece & ~inside, minimum, budget+1-len(positive))
            if not positive or not negative:
                audit['budget_skips'].append(i)
                continue
            fragments = [(p, 'prompt') for p in positive]
            fragments.extend((p, 'complement') for p in negative)
            budget -= len(fragments)-1
            chosen[k] = (fragments, info)
    finally:
        if audit['probed']:
            predictor.reset_predictor()

    refined = []
    for k in sorted(range(len(jobs)), key=lambda k: jobs[k][0]):
        i, piece, split, residual = jobs[k]
        kind = 'residual' if residual else 'component' if split else 'original'
        fragments, info = chosen.get(k, ([(piece, kind)], None))
        for mask, method in fragments:
            score, stability = anns[i]['predicted_iou'], anns[i]['stability_score']
            if method == 'prompt':
                score, stability = info['score'], info['stability']
            refined.append(dict(segmentation=mask, area=int(mask.sum()),
                                predicted_iou=score, stability_score=stability))
            audit['outputs'].append(dict(original_index=i, kind=method, probe=info))
    # A split may expose new strict nesting not present in the input (e.g.
    # a detached handle). Keep the inner observation once, not the entire
    # enclosing mask: the fine leaf selector otherwise drops all of its rim.
    return _remove_containers(refined, audit, minimum, budget)


def _remove_containers(anns, audit, minimum, budget):
    kept = []
    outputs = audit['outputs']
    audit['removed_duplicates'] = []
    # Requeue each residual by its new (strictly smaller) area. It may itself
    # be nested in an earlier observation, so always test both directions.
    queue = [(a['area'], i, i, a, outputs[i]) for i, a in enumerate(anns)]
    heapq.heapify(queue)
    serial = len(queue)
    while queue:
        area, index, _, ann, record = heapq.heappop(queue)
        mask = ann['segmentation']
        for j, (other, other_record, other_index) in enumerate(kept):
            child = other['segmentation']
            overlap = np.count_nonzero(child & mask)
            if overlap != min(area, other['area']):
                continue
            if area == other['area']:
                audit['removed_duplicates'].append(record['original_index'])
                break
            if area < other['area']:
                kept.pop(j)
                # This smaller piece might also be inside another kept mask.
                heapq.heappush(queue, (area, index, serial, ann, record))
                serial += 1
                ann, record, index = other, other_record, other_index
            parts = _parts(mask ^ child, minimum, budget+1)
            if not parts:
                audit['budget_skips'].append(record['original_index'])
                parts = [mask ^ child]
            budget -= len(parts) - 1
            for part in parts:
                trimmed = {**ann, 'segmentation': part, 'area': int(part.sum())}
                heapq.heappush(queue, (trimmed['area'], index, serial, trimmed,
                                       {**record, 'trimmed': True}))
                serial += 1
            break
        else:
            kept.append((ann, record, index))
    kept.sort(key=lambda item: item[2])
    audit['outputs'] = [entry for _, entry, _ in kept]
    return [ann for ann, _, _ in kept], audit
