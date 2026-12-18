"""Class-agnostic RGB-D guidance for the single shared AMG pool.

Only immutable, unrefined masks from other cameras can vote. No coarse owners,
manual regions, assigned identities or earlier refinements enter the reference set.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

import time
import cv2
import numpy as np

from .amg_parts import _interior

POLICY = dict(method='cross_view_surface', camera_cell_m=.20, baseline_m=.12,
              max_views=32, min_groups=2, min_input_px=240, max_guides=16,
              max_guides_per_mask=5, max_grid_side=512, min_iou=.53,
              min_score=.80, min_stability=.88, min_recall=.65, max_spill=.12,
              min_purity=.38, min_containment=.68, min_piece_fraction=.055,
              automatic_prompts=['positive', 'negative', 'dense', 'projected_box'])


def _count(mask):
    return int(np.count_nonzero(mask))


def _resize(mask, shape):
    if mask.shape == shape:
        return mask
    return cv2.resize(mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def _close(shape, pixels):
    image = np.zeros(shape, np.uint8)
    image.flat[pixels] = 1
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)


def _pixels(points, intrinsic, shape):
    projected = points @ intrinsic.T
    uv = projected[:, :2] / np.maximum(.01, projected[:, 2:])
    x, y = np.rint(uv).astype(np.int64).T
    valid = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0]) & (points[:, 2] > .2)
    return y * shape[1] + x, valid


class SurfaceViews:
    """Use axial depth and separate RGB/depth intrinsics; all mask indices are RGB."""
    def __init__(self, source, frames, base_rows):
        if (source['policy'].get('pose') != 'camera_to_world' or source['depth_type'] != 'axial_z'
                or source['length_unit'] != 'm' or source['camera_extrinsics'] != 'source metadata color/depth extrinsics both identity, explicitly checked'):
            raise ValueError('Unsupported calibration for cross-view AMG')
        self.frames = frames
        self.base_rows = base_rows
        self.scale = float(source['depth_scale'])
        self.depth_k = np.asarray(source['intrinsics_depth'], float)
        self.rgb_k = np.asarray(source['intrinsics_rgb'], float)
        self.poses = np.stack([np.loadtxt(f['pose']) for f in frames])
        if (self.poses.shape[1:] != (4, 4) or not np.isfinite(self.poses).all()
                or not 0 < self.scale < np.inf or any(k.shape != (3, 3) or not np.isfinite(k).all()
                or abs(np.linalg.det(k)) < 1e-12 for k in (self.depth_k, self.rgb_k))):
            raise ValueError('Invalid RGB-D camera calibration')
        self.inverse = np.linalg.inv(self.poses)
        self.centers = self.poses[:, :3, 3]
        self.cells = np.floor(self.centers / POLICY['camera_cell_m']).astype(np.int64)
        from ..execution_tuning import automatic, hardware, array_cache, cache_budget
        if automatic():
            budget = cache_budget(hardware()['available_bytes'])
            self.depth = array_cache(self._depth, budget//4)
            self.reference_masks = array_cache(self._reference_masks, budget*3//4)
        else:
            self.depth = lru_cache(maxsize=32)(self._depth)
            self.reference_masks = lru_cache(maxsize=16)(self._reference_masks)

    def _depth(self, index):
        frame = self.frames[index]
        data = cv2.imread(frame['depth'], cv2.IMREAD_UNCHANGED)
        if data is None or list(data.shape) != frame['depth_shape']:
            raise ValueError('Depth image missing or inconsistent with source manifest: '+frame['depth'])
        return data.astype(np.float32) / self.scale

    def grid(self, index):
        h, w = self.frames[index]['rgb_shape'][:2]
        scale = min(1., POLICY['max_grid_side'] / max(h, w))
        return max(1, round(h*scale)), max(1, round(w*scale))

    def grid_k(self, index):
        h, w = self.frames[index]['rgb_shape'][:2]
        gh, gw = self.grid(index)
        return np.diag([gw/w, gh/h, 1.]) @ self.rgb_k

    def _reference_masks(self, index):
        shape = self.grid(index)
        with np.load(self.base_rows[index]['mask_path'], allow_pickle=False) as data:
            masks = data['masks']
        if not len(masks):
            return np.empty((0, shape[0]*shape[1]), bool)
        if masks.shape[1:] != shape:
            masks = np.stack([_resize(m, shape) for m in masks])
        return masks.reshape(len(masks), -1)

    def correspondences(self, index):
        depth = self.depth(index)
        y, x = np.where((depth > .2) & (depth < 6.))
        rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(self.depth_k).T
        points = rays * depth[y, x, None]
        pixels, valid = _pixels(points, self.grid_k(index), self.grid(index))
        if not valid.any():
            return []
        # Keep the front sample for each target grid pixel. Preserve raster order.
        front = np.full(np.prod(self.grid(index)), np.inf)
        np.minimum.at(front, pixels[valid], points[valid, 2])
        keep = np.flatnonzero(valid)
        keep = keep[points[keep, 2] == front[pixels[keep]]]
        keep = keep[np.sort(np.unique(pixels[keep], return_index=True)[1])]
        pixels = pixels[keep]
        world = points[keep] @ self.poses[index, :3, :3].T + self.centers[index]
        candidates = ((np.linalg.norm(self.centers-self.centers[index], axis=1) > POLICY['baseline_m'])
                      & np.any(self.cells != self.cells[index], axis=1)
                      & ((self.poses[:, :3, 2] @ self.poses[index, :3, 2]) > .25))
        ranking = []
        for other in np.flatnonzero(candidates):
            transform = self.inverse[other]
            probe = world[::64] @ transform[:3, :3].T + transform[:3, 3]
            projected = probe @ self.depth_k.T
            u, v = (projected[:, :2] / np.maximum(.01, projected[:, 2:])).T
            h, w = self.frames[other]['depth_shape']
            visible = (u >= 0) & (v >= 0) & (u < w) & (v < h) & (projected[:, 2] > .2)
            if _count(visible) > 40:
                ranking.append((_count(visible), int(other)))
        refs, seen = [], set()
        for _, other in sorted(ranking, reverse=True):
            cell = tuple(self.cells[other])
            if cell in seen:
                continue
            transform = self.inverse[other]
            camera = world @ transform[:3, :3].T + transform[:3, 3]
            other_depth = self.depth(other)
            dep, inside = _pixels(camera, self.depth_k, other_depth.shape)
            rgb, on_image = _pixels(camera, self.grid_k(other), self.grid(other))
            rows = np.flatnonzero(inside & on_image)
            z = camera[rows, 2]
            error = np.abs(other_depth.flat[dep[rows]] - z)
            rows = rows[error < np.minimum(.055, .02 + .012*z)]
            if len(rows) < .045 * len(pixels):
                continue
            seen.add(cell)
            refs.append((other, pixels[rows].astype(np.int32), rgb[rows].astype(np.int32)))
            if len(refs) >= POLICY['max_views']:
                break
        return refs

    def guides(self, index, masks, refs, *, max_guides=None):
        shape = self.grid(index)
        targets = {i: _resize(mask, shape) for i, mask in enumerate(masks)
                   if _count(mask) >= POLICY['min_input_px']}
        areas = {i: _count(m) for i, m in targets.items()}
        pools = defaultdict(list)
        if not targets:
            return []
        for other, destination, source in refs:
            visible = _close(shape, destination)
            # Sample one reference mask at a time, not a K x H x W float volume.
            for mask in self.reference_masks(other):
                hit = mask[source]
                if _count(hit) <= 55:
                    continue
                region = _close(shape, destination[hit])
                size = _count(region)
                for i, target in targets.items():
                    area = areas[i]
                    if size < .09*area or size > 1.65*area:
                        continue
                    part = region & target
                    count = _count(part)
                    if (max(.075*area, 52) <= count <= .86*area and count > .42*size
                            and _count(visible & target) >= .50*area):
                        pools[i].append((other, part, visible, count))
        guides = []
        for i in targets:
            for positive, negative, sources in _consensus(pools[i], targets[i], areas[i]):
                guides.append((i, positive, negative, sources))
        guides.sort(key=lambda guide: -len(guide[3]))
        return guides[:POLICY['max_guides'] if max_guides is None else max_guides]

    def sibling_votes(self, index, masks, lineage, refs):
        groups = defaultdict(list)
        for i, parent in enumerate(lineage):
            groups[parent].append(i)
        votes = []
        for siblings in groups.values():
            if len(siblings) < 2:
                continue
            grid = {i: _resize(masks[i], self.grid(index)) for i in siblings}
            for left, right in combinations(siblings, 2):
                a, b = grid[left], grid[right]
                apart = together = unknown = 0
                for other, dest, src in refs:
                    x, y = a.flat[dest], b.flat[dest]
                    if _count(x) < max(24, .55*_count(a)) or _count(y) < max(24, .55*_count(b)):
                        continue
                    original = self.reference_masks(other)
                    u = original[:, src[x]].mean(1)
                    v = original[:, src[y]].mean(1)
                    if min((u-v).max(initial=0), (v-u).max(initial=0)) >= .55:
                        apart += 1
                    elif np.minimum(u, v).max(initial=0) >= .75:
                        together += 1
                    else:
                        unknown += 1
                votes.append(dict(indices=[left, right], together=together, apart=apart, unknown=unknown))
        return votes


def _consensus(items, target, area):
    """A single stable subregion suffices; require no matching complementary region."""
    ranked = []
    for index, (_, mask, _, size) in enumerate(items):
        best = {}
        for j, (frame, other, _, count) in enumerate(items):
            if .55*size <= count <= 1.82*size:
                intersection = _count(mask & other)
                score = intersection / (size + count - intersection)
                if score > POLICY['min_iou'] and score > best.get(frame, (0,))[0]:
                    best[frame] = (score, j)
        if len(best) >= POLICY['min_groups']:
            rank = len(best) + np.mean([score for score, _ in best.values()])
            ranked.append((rank, index, [j for _, j in best.values()]))
    chosen = []
    for _, _, members in sorted(ranked, reverse=True):
        votes = np.mean([items[j][1] for j in members], axis=0)
        seen = np.mean([items[j][2] for j in members], axis=0)
        positive = votes >= .5
        negative = target & (seen >= .5) & (votes <= .15)
        if _count(positive) < .075*area or _count(negative) < .08*area:
            continue
        if any(_count(positive & old) > .60*_count(positive | old) for old in chosen):
            continue
        chosen.append(positive)
        yield positive, negative, [items[j][0] for j in members]
        if len(chosen) >= POLICY['max_guides_per_mask']:
            break


def _sample(region, limit):
    distance = _interior(region)
    radius = max(5, int(np.sqrt(_count(region))*.29))
    points = []
    for _ in range(limit):
        y, x = np.unravel_index(distance.argmax(), region.shape)
        if distance[y, x] < 1.9:
            break
        points.append([int(x), int(y)])
        cv2.circle(distance, points[-1], radius, 0, -1)
    return points


def _guided_predictions(predictor, xy, labels, box, prior, combine):
    # A box and a no-box prompt have different token lengths. Keep both decoder
    # calls unchanged, but transfer their outputs together, without unused low-res masks.
    if not combine:
        for bounds in (box, None):
            logits, scores, _ = predictor.predict(point_coords=xy, point_labels=labels, box=bounds,
                mask_input=prior, multimask_output=True, return_logits=True)
            yield bounds, logits, scores
        return
    import torch
    results = []
    for bounds in (box, None):
        dense, coords, classes, boxes = predictor._prep_prompts(xy, labels, bounds, prior, True)
        logits, scores, _ = predictor._predict(coords, classes, boxes, dense, True, return_logits=True)
        results.append((logits.squeeze(0), scores.squeeze(0)))
    masks = torch.stack([r[0] for r in results]).float().cpu().numpy()
    scores = torch.stack([r[1] for r in results]).float().cpu().numpy()
    yield from zip((box, None), masks, scores)


def _decode(predictor, positive, negative, combine=False):
    distance = cv2.distanceTransform((~positive).astype(np.uint8), cv2.DIST_L2, 5)
    radius = np.clip(np.sqrt(_count(positive))*.7, 16, 50)
    foreground = _sample(positive, 3)
    background = _sample(negative & (distance > 2) & (distance < radius), 4)
    if not foreground or not background:
        return None
    xy = np.asarray(foreground + background)
    labels = np.array([1]*len(foreground) + [0]*len(background))
    h, w = positive.shape
    y, x = np.where(positive)
    x0, x1 = np.percentile(x, [1, 99])
    y0, y1 = np.percentile(y, [1, 99])
    box = np.array([max(0, x0-2), max(0, y0-2), min(w-1, x1+2), min(h-1, y1+2)])
    prior = positive.astype(np.float32) - negative.astype(np.float32)
    prior = 4*cv2.resize(cv2.GaussianBlur(prior, (5, 5), 1.2), (256, 256))[None]
    best = None
    for bounds, logits, scores in _guided_predictions(predictor, xy, labels, box, prior, combine):
        for logit, score in zip(logits, scores):
            if not np.isfinite(score) or score < POLICY['min_score'] or not np.isfinite(logit).all():
                continue
            mask = logit > 0
            if not np.array_equal(mask[xy[:, 1], xy[:, 0]], labels):
                continue
            stability = _count(logit > 1) / max(1, _count(logit > -1))
            overlap = _count(mask & positive)
            recall = overlap / _count(positive)
            spill = _count(mask & negative) / _count(mask)
            purity = overlap / _count(mask)
            if (recall < POLICY['min_recall'] or purity < POLICY['min_purity']
                    or spill > POLICY['max_spill'] or stability < POLICY['min_stability']):
                continue
            grade = float(.45*recall + .20*purity + .20*score + .15*stability - spill)
            if best is None or grade > best[0]:
                best = (grade, mask, dict(box=bounds is not None, score=float(score),
                        stability=stability, recall=recall, spill=spill, purity=purity))
    return best


def _nested(piece, others, replaced):
    size = _count(piece)
    return any(_count(piece & other) == min(size, _count(other))
               for j, other in enumerate(others) if j != replaced)


def split_masks(masks, proposals, limit, minimum):
    """Only subdivide one leaf at a time. Its complement always stays in the pool."""
    pieces = list(masks)
    lineage = list(range(len(masks)))
    decisions = []
    for _, parent, mask, evidence in sorted(proposals, key=lambda row: -row[0]):
        decision = dict(parent=parent, **evidence)
        decisions.append(decision)
        if len(pieces) >= limit:
            decision['skip'] = 'budget'
            continue
        inside = _count(mask & masks[parent])
        if not inside or inside < POLICY['min_containment'] * _count(mask):
            decision['skip'] = 'outside'
            continue
        hit, index = max((_count(mask & piece), i) for i, piece in enumerate(pieces) if lineage[i] == parent)
        if hit < .85*inside:
            decision['skip'] = 'crosses_siblings'
            continue
        before = pieces[index]
        child, rest = before & mask, before & ~mask
        if min(hit, _count(rest)) < max(minimum, POLICY['min_piece_fraction']*_count(before)):
            decision['skip'] = 'sliver'
            continue
        if _nested(child, pieces, index) or _nested(rest, pieces, index):
            decision['skip'] = 'nested'
            continue
        decision.update(split_index=index, rest_index=len(pieces), pixels=[hit, _count(rest)])
        pieces[index] = child
        pieces.append(rest)
        lineage.append(parent)
    for parent in set(lineage[len(masks):]):
        recovered = np.zeros(masks.shape[1:], bool)
        for i, origin in enumerate(lineage):
            if origin == parent:
                if np.any(recovered & pieces[i]):
                    raise ValueError('Overlapping AMG siblings')
                recovered |= pieces[i]
        if not np.array_equal(recovered, masks[parent]):
            raise ValueError('AMG split changed pixel coverage')
    return np.stack(pieces) if len(pieces) > len(masks) else masks, lineage, decisions


def refine(scene, index, masks, get_predictor, recipe, input_count, rotate=False, *, cached=None, timing=None):
    timing = {} if timing is None else timing
    start = time.perf_counter()
    limit = min(recipe['max_masks'], input_count + recipe['max_added'])
    refs, guides, proposals = [], [], []
    if len(masks) < limit and any(_count(m) >= POLICY['min_input_px'] for m in masks):
        refs = scene.correspondences(index)
        if len(refs) >= POLICY['min_groups']:
            guides = scene.guides(index, masks, refs)
    timing['surface_guides'] = time.perf_counter()-start
    start = time.perf_counter()
    if guides:
        predictor = get_predictor()
        try:
            if cached is None:
                image = cv2.cvtColor(cv2.imread(scene.frames[index]['rgb']), cv2.COLOR_BGR2RGB)
                predictor.set_image(np.rot90(image, -1).copy() if rotate else image)
            else:
                from .amg_stream import activate
                shape = masks.shape[1:][::-1] if rotate else masks.shape[1:]
                activate(predictor, shape, tuple(v.to(predictor.device) for v in cached))
            for parent, pos, neg, sources in guides:
                pos, neg = _resize(pos, masks.shape[1:]), _resize(neg, masks.shape[1:])
                if rotate:
                    pos, neg = np.rot90(pos, -1).copy(), np.rot90(neg, -1).copy()
                result = _decode(predictor, pos, neg, combine=cached is not None and pos.size <= 1024**2)
                if result is None:
                    continue
                grade, region, evidence = result
                if rotate:
                    region = np.rot90(region, 1).copy()
                evidence['reference_frames'] = [scene.frames[j]['frame_id'] for j in sources]
                proposals.append((grade + .02*min(8, len(sources)), parent, region, evidence))
        finally:
            predictor.reset_predictor()
    timing['surface_predict'] = time.perf_counter()-start
    start = time.perf_counter()
    result, lineage, decisions = split_masks(masks, proposals, limit, recipe['min_component_px'])
    audit = dict(method=POLICY['method'], reference_count=len(refs), guide_count=len(guides),
                 base_count=len(masks), lineage=lineage, decisions=decisions,
                 sibling_votes=scene.sibling_votes(index, result, lineage, refs))
    timing['surface_split_vote'] = time.perf_counter()-start
    return result, audit
