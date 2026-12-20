"""Class-agnostic decomposition before the shared coarse/fine AMG archive.

Fragments are observations, not new object IDs. Never discard the complement
of a proposed part or erase a small original candidate.
"""
import heapq

import cv2
import numpy as np


POLICY = {
    'version': 'adaptive_parts', 'min_component_px': 24,
    'min_parent_px': 128, 'containment': .98, 'max_child_fraction': .92,
    'max_added': 48, 'max_masks': 255,
}


def _mask_bbox(mask):
    """Return a half-open bounding box without changing mask semantics."""
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    return x, y, x+w, y+h


def _intersection_count(first, second, boxes):
    """Count an intersection in its exact ROI, preserving integer arithmetic."""
    x0, y0, x1, y1 = boxes[id(first)]
    u0, v0, u1, v1 = boxes[id(second)]
    left, top = max(x0, u0), max(y0, v0)
    right, bottom = min(x1, u1), min(y1, v1)
    if left >= right or top >= bottom:
        return 0
    return int(np.count_nonzero(first[top:bottom, left:right] &
                                second[top:bottom, left:right]))


def _parts(mask, minimum, limit):
    """Split substantial islands; leave sub-threshold specks with the body."""
    x, y, right, bottom = _mask_bbox(mask)
    if x == right or y == bottom:
        return [mask]
    # Leave the 2x2 scan grid aligned. In a tie the component label is
    # observable, so use the original full-frame labeling below.
    roi = np.s_[y-y%2:bottom, x-x%2:right]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask[roi].view(np.uint8), connectivity=8)
    large = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= minimum) + 1
    if n <= 2 or len(large) < 2:
        return [mask]
    if len(large) > limit:
        return []
    if len(set(stats[large, cv2.CC_STAT_AREA])) != len(large) and labels.shape != mask.shape:
        roi = np.s_[:, :]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=8)
        large = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= minimum) + 1
    large = sorted(large, key=lambda i: (-int(stats[i, cv2.CC_STAT_AREA]), i))
    rest = []
    body = mask.copy()
    for i in large[1:]:
        part = np.zeros_like(mask)
        part[roi] = labels == i
        body[roi][part[roi]] = False
        rest.append(part)
    return [body, *rest]


def decompose(anns, cfg=POLICY):
    """Keep original child masks once; replace broad parents with residuals.

    The union of output pixels equals the input union. Inherited scores are
    proposal quality hints, not predictions for newly carved residuals.
    """
    minimum = cfg['min_component_px']
    budget = min(cfg['max_added'], max(0, cfg['max_masks'] - len(anns)))
    audit = {'version': cfg['version'], 'input_count': len(anns),
             'splits': [], 'budget_skips': [], 'outputs': []}
    masks = [np.asarray(a['segmentation'], dtype=bool) for a in anns]
    areas = [int(np.count_nonzero(m)) for m in masks]
    boxes = {id(mask): _mask_bbox(mask) for mask in masks}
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
            area = int(np.count_nonzero(component))
            children = []
            component_box = _mask_bbox(component)
            boxes[id(component)] = component_box
            if area >= cfg['min_parent_px']:
                for j, child_area in enumerate(areas):
                    if not 0 < child_area <= area * cfg['max_child_fraction']:
                        continue
                    if (component_box[2] <= boxes[id(masks[j])][0] or
                            boxes[id(masks[j])][2] <= component_box[0] or
                            component_box[3] <= boxes[id(masks[j])][1] or
                            boxes[id(masks[j])][3] <= component_box[1]):
                        continue
                    # The ROI path is exact and the full-frame path remains
                    # the semantic reference for non-overlap.
                    hit = _intersection_count(component, masks[j], boxes)
                    if hit >= cfg['containment'] * child_area:
                        if not children:
                            remaining = component.copy()
                        remaining[masks[j]] = False
                        children.append(j)
            if children or components_split:
                audit['splits'].append(dict(original_index=i, component_px=area,
                                            nested=children, remaining_px=int(np.count_nonzero(remaining))))
            if not remaining.any():
                continue
            pieces = _parts(remaining, minimum, budget+1) if children else [remaining]
            if not pieces:
                audit['budget_skips'].append(i)
                pieces = [remaining]
            budget -= len(pieces)-1
            for piece in pieces:
                jobs.append((i, piece, components_split, bool(children)))

    refined = []
    for i, mask, split, residual in sorted(jobs, key=lambda job: job[0]):
        kind = 'residual' if residual else 'component' if split else 'original'
        refined.append(dict(segmentation=mask, area=int(np.count_nonzero(mask)),
                            predicted_iou=anns[i]['predicted_iou'], stability_score=anns[i]['stability_score']))
        audit['outputs'].append(dict(original_index=i, kind=kind))
    # A split may expose new strict nesting not present in the input (e.g.
    # a detached handle). Keep the inner observation once, not the entire
    # enclosing mask: the fine leaf selector otherwise drops all of its rim.
    return _remove_containers(refined, audit, minimum, budget)


def _remove_containers(anns, audit, minimum, budget):
    kept = []
    outputs = audit['outputs']
    audit['removed_duplicates'] = []
    boxes = {id(a['segmentation']): _mask_bbox(a['segmentation']) for a in anns}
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
            child_box = boxes[id(child)]
            mask_box = boxes[id(mask)]
            if (child_box[2] <= mask_box[0] or mask_box[2] <= child_box[0] or
                    child_box[3] <= mask_box[1] or mask_box[3] <= child_box[1]):
                overlap = 0
            else:
                overlap = _intersection_count(child, mask, boxes)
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
                trimmed = {**ann, 'segmentation': part, 'area': int(np.count_nonzero(part))}
                boxes[id(part)] = _mask_bbox(part)
                heapq.heappush(queue, (trimmed['area'], index, serial, trimmed,
                                       {**record, 'trimmed': True}))
                serial += 1
            break
        else:
            kept.append((ann, record, index))
    kept.sort(key=lambda item: item[2])
    audit['outputs'] = [entry for _, entry, _ in kept]
    return [ann for ann, _, _ in kept], audit
