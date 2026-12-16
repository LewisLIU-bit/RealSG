"""Bounded second-pass SAM2 proposals for broad full-image masks."""
import cv2
import numpy as np


LEGACY_POLICY = {
    'version': 'local_split_v1', 'min_image_fraction': .08, 'max_image_fraction': .35,
    'max_parents': 2, 'crop_padding_fraction': .0225, 'crop_grid': 16,
    'min_child_fraction': .035, 'max_child_fraction': .86,
    'min_containment': .97, 'min_partition_coverage': .95,
    'max_children': 4, 'max_residual_prompts': 3,
    'prompt_score': .85, 'prompt_stability': .93,
}

POLICY = {
    **LEGACY_POLICY,
    'version': 'local_split_v2', 'min_image_fraction': .05, 'max_image_fraction': .60,
    'max_parents': 4, 'min_child_fraction': .02, 'max_child_fraction': .92,
    'min_containment': .92, 'min_partition_coverage': .92,
    'target_partition_coverage': .95,
    'max_children': 6, 'max_residual_prompts': 4,
    'prompt_score': .82, 'prompt_stability': .91,
}


def _box(mask):
    y, x = np.nonzero(mask)
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def _partition(parent, anns, crop, predict, cfg):
    total = int(parent.sum())
    remaining = parent.copy()
    children = []
    target_coverage = cfg.get('target_partition_coverage', cfg['min_partition_coverage'])

    def add(mask, score, stability):
        if len(children) >= cfg['max_children']:
            return False
        area = int(mask.sum())
        clipped = mask & remaining
        count = int(clipped.sum())
        if (not area or count < total * cfg['min_child_fraction']
                or count > total * cfg['max_child_fraction']
                or count < area * cfg['min_containment']):
            return False
        children.append({'segmentation': clipped, 'predicted_iou': float(score),
                         'stability_score': float(stability)})
        remaining[clipped] = False
        return True

    for ann in sorted(anns, key=lambda a: -int(a['area'])):
        add(ann['segmentation'], ann['predicted_iou'], ann['stability_score'])
    if not children:
        return []
    if (int(remaining.sum()) > total * (1 - target_coverage)
            and len(children) < cfg['max_children']):
        predict.set_image(crop)
        try:
            for _ in range(cfg['max_residual_prompts']):
                if (int(remaining.sum()) <= total * (1 - target_coverage)
                        or len(children) >= cfg['max_children']):
                    break
                inside = cv2.distanceTransform(remaining.astype(np.uint8), cv2.DIST_L2, 5)
                py, px = np.unravel_index(inside.argmax(), parent.shape)
                if inside[py, px] < 3:
                    break
                used = cv2.distanceTransform((parent & ~remaining).astype(np.uint8), cv2.DIST_L2, 5)
                dy, dx = np.ogrid[-py:parent.shape[0]-py, -px:parent.shape[1]-px]
                ny, nx = np.unravel_index((used / (1 + .05*np.hypot(dx, dy))).argmax(), parent.shape)
                logits, scores, _ = predict.predict(point_coords=np.array([[px, py], [nx, ny]]),
                    point_labels=np.array([1, 0]), multimask_output=True, return_logits=True)
                accepted = False
                for i in np.argsort(-scores, kind='stable'):
                    mask = logits[i] > 0
                    stable = np.count_nonzero(logits[i] > 1) / max(1, np.count_nonzero(logits[i] > -1))
                    if (mask[py,px] and not mask[ny,nx] and scores[i] >= cfg['prompt_score']
                            and stable >= cfg['prompt_stability'] and add(mask, scores[i], stable)):
                        accepted = True
                        break
                if not accepted:
                    break
        finally:
            predict.reset_predictor()
    if len(children) < 2 or int(remaining.sum()) > total * (1 - cfg['min_partition_coverage']):
        return []
    return children


def refine_large_masks(image, anns, crop_amg, predictor, policy=POLICY):
    """Replace only masks with a validated multi-part decomposition."""
    height, width = image.shape[:2]
    proposed = [i for i, ann in enumerate(anns)
        if policy['min_image_fraction'] <= ann['area']/(height*width) <= policy['max_image_fraction']]
    proposed.sort(key=lambda i: (anns[i]['area'], i))
    if policy['version'] == POLICY['version']:
        # Keep the previous first two crops in the budget, then give larger masks a chance.
        first = [i for i in proposed if LEGACY_POLICY['min_image_fraction']
                 <= anns[i]['area'] / (height * width) <= LEGACY_POLICY['max_image_fraction']]
        first = first[:LEGACY_POLICY['max_parents']]
        proposed = first + sorted((i for i in proposed if i not in first),
                                  key=lambda i: (-anns[i]['area'], i))
    changes = {}
    for i in proposed[:policy['max_parents']]:
        mask = anns[i]['segmentation']
        x0, y0, x1, y1 = _box(mask)
        pad = max(16, round(policy['crop_padding_fraction'] * max(x1-x0, y1-y0)))
        x0, y0, x1, y1 = max(0,x0-pad), max(0,y0-pad), min(width,x1+pad), min(height,y1+pad)
        parent = mask[y0:y1,x0:x1]
        crop = np.ascontiguousarray(image[y0:y1,x0:x1])
        children = _partition(parent, crop_amg.generate(crop), crop, predictor, policy)
        if not children:
            continue
        covered = sum(np.count_nonzero(c['segmentation']) for c in children)
        for child in children:
            full = np.zeros(mask.shape, dtype=bool)
            full[y0:y1,x0:x1] = child['segmentation']
            child['segmentation'] = full
        changes[i] = (children, covered / int(parent.sum()))
    refined = [m for i,a in enumerate(anns) for m in (changes[i][0] if i in changes else [a])]
    audit = {'attempted': min(len(proposed), policy['max_parents']), 'splits': [
        {'original_index': i, 'children': len(children), 'coverage': coverage}
        for i,(children,coverage) in changes.items()]}
    return refined, audit
