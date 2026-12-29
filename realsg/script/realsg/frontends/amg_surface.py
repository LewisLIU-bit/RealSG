"""Class-agnostic RGB-D guidance for the single shared AMG pool.

Only immutable, unrefined masks from other cameras can vote. No coarse owners,
manual regions, assigned identities or earlier refinements enter the reference set.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from zipfile import ZipFile
from ..mask_entities import mask_stream, read_mask_block, read_masks

import cv2
import numpy as np

POLICY = dict(camera_cell_m=.20, baseline_m=.12,
              max_views=32, min_groups=2, min_input_px=240,
              max_guides_per_mask=5, max_grid_side=512, min_iou=.53,
              min_containment=.68, min_piece_fraction=.055)


def _count(mask):
    return int(np.count_nonzero(mask))


def _resize(mask, shape):
    if mask.shape == shape:
        return mask
    return cv2.resize(mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def _close(shape, pixels):
    image = np.zeros(shape, np.uint8)
    image.reshape(-1)[pixels] = 1
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)


def _pixels(points, intrinsic, shape):
    projected = points @ intrinsic.T
    uv = projected[:, :2] / np.maximum(.01, projected[:, 2:])
    x, y = np.rint(uv).astype(np.int64).T
    valid = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0]) & (points[:, 2] > .2)
    return y * shape[1] + x, valid


def _stream_grid(path, shape, original):
    """Read C-order boolean masks one plane at a time at the exact OpenCV grid."""
    with ZipFile(path) as archive, mask_stream(archive) as (src, dims, fortran, dtype, packed):
        if fortran:
            return None
        if dims[1:] != original or dtype != np.bool_:
            raise ValueError('AMG reference mask shape or dtype mismatch')
        n, h, w = dims
        result = np.empty((n, *shape), np.uint8)
        for i in range(n):
            plane = read_mask_block(src, 1, h, w, dtype, packed)[0].view(np.uint8)
            cv2.resize(plane, shape[::-1], dst=result[i], interpolation=cv2.INTER_NEAREST)
            del plane
        return result.view(bool).reshape(n, shape[0]*shape[1])


class SurfaceViews:
    """Use axial depth and separate RGB/depth intrinsics; all mask indices are RGB."""
    def __init__(self, source, frames, base_rows, *, plan=None):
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
        from ..execution_tuning import automatic, hardware, array_cache, surface_plan
        if automatic():
            if plan is None:
                plan = surface_plan(hardware(), frames, base_rows, POLICY['max_grid_side'])
                plan['workers'] = 1
            self.depth = array_cache(self._depth, plan['depth_bytes']//plan['workers'])
            budget = plan['mask_bytes']//plan['workers']
            if plan.get('packed_refs', False):
                def packed(index):
                    return np.packbits(self._reference_masks(index), axis=1)
                cached = array_cache(packed, budget)

                def unpack(index):
                    h, w = self.grid(index)
                    return np.unpackbits(cached(index), axis=1, count=h*w).view(bool)
                self.reference_masks = unpack
            else:
                self.reference_masks = array_cache(self._reference_masks, budget)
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
        path = self.base_rows[index]['mask_path']
        original = tuple(self.frames[index]['rgb_shape'][:2])
        if original != shape:
            grid = _stream_grid(path, shape, original)
            if grid is not None:
                return grid
        with np.load(path, allow_pickle=False) as data:
            masks = read_masks(data)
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

    def guides(self, index, masks, refs, *, max_guides):
        shape = self.grid(index)
        targets = {i: _resize(mask, shape) for i, mask in enumerate(masks)
                   if _count(mask) >= POLICY['min_input_px']}
        areas = {i: _count(m) for i, m in targets.items()}
        pools = defaultdict(list)
        if not targets:
            return []
        for other, destination, source in refs:
            visible = _close(shape, destination)
            eligible = [(i, target, areas[i]) for i, target in targets.items()
                        if _count(visible & target) >= .50*areas[i]]
            if not eligible:
                continue
            # Convert once per camera instead of widening int32 indices on
            # every mask. Validate before using take's unbuffered output path.
            indices = np.asarray(source, dtype=np.intp)
            hit = np.empty(indices.shape, dtype=bool)
            planes = self.reference_masks(other)
            if indices.size and (indices.min() < 0 or indices.max() >= planes.shape[1]):
                raise ValueError('AMG reference projection outside mask grid')
            for mask in planes:
                np.take(mask, indices, out=hit, mode='clip')
                if _count(hit) <= 55:
                    continue
                region = _close(shape, destination[hit])
                size = _count(region)
                for i, target, area in eligible:
                    if size < .09*area or size > 1.65*area:
                        continue
                    part = region & target
                    count = _count(part)
                    if max(.075*area, 52) <= count <= .86*area and count > .42*size:
                        pools[i].append((other, part, visible, count))
            del planes
        guides = []
        for i in targets:
            for positive, negative, sources in _consensus(pools[i], targets[i], areas[i]):
                guides.append((i, positive, negative, sources))
        guides.sort(key=lambda guide: -len(guide[3]))
        return guides[:max_guides]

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
