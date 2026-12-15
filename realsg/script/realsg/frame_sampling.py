"""Select chronological RGB-D views using a sparse world-space coverage proxy."""
import heapq

import cv2
import numpy as np


SEED_COUNT = 500
MIN_BUILD = 600
DEFAULT_MAX_FRAMES = 1000
GRID = (32, 24)
DEPTH_RANGE = (0.2, 6.0)
VOXEL_M = 0.10
CAMERA_CELL_M = 0.25
TARGETS = (0.98, 0.95)


def _observations(frames, poses, intrinsics, scale, size):
    """One vote per visible voxel per frame, with bounded samples per image."""
    width, height = size
    def centers(length, bins):
        bins = min(length, bins)
        return ((2 * np.arange(bins) + 1) * length - 1) // (2 * bins)

    u, v = np.meshgrid(centers(width, GRID[0]), centers(height, GRID[1]))
    rays = np.column_stack((u.ravel(), v.ravel(), np.ones(u.size))) @ np.linalg.inv(intrinsics).T
    rows = []
    for (fid, row), pose in zip(frames, poses, strict=True):
        depth = cv2.imread(str(row['depth']), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16 or depth.shape != (height, width):
            raise ValueError(f'Depth must be calibrated uint16 PNG/PGM: {fid}')
        z = depth[v, u].ravel() / scale
        valid = (z > DEPTH_RANGE[0]) & (z < DEPTH_RANGE[1])
        xyz = (rays[valid] * z[valid, None]) @ pose[:3, :3].T + pose[:3, 3]
        # Pack three signed 21-bit world grid coordinates without aliasing.
        q = np.floor(xyz / VOXEL_M) + (1 << 20)
        if not np.all((q >= 0) & (q < (1 << 21))):
            raise ValueError(f'World coordinates outside coverage grid: {fid}')
        x, y, z = q.astype(np.int64).T
        rows.append(np.unique((x << 42) | (y << 21) | z))
    return rows


def _select(rows, centers, seeds, limit):
    """Lazy greedy selection. Cached gains are upper bounds as coverage grows."""
    minimum = min(MIN_BUILD, limit)
    offsets = np.cumsum([0] + [len(row) for row in rows])
    voxels, voxel_ids = np.unique(np.concatenate(rows), return_inverse=True)
    n_voxels = len(voxels)
    groups = np.unique(np.floor(centers / CAMERA_CELL_M), axis=0, return_inverse=True)[1].ravel()
    # A token represents a distinct (camera cell, voxel) observation.
    pairs = np.repeat(groups, np.diff(offsets)) * n_voxels + voxel_ids.ravel()
    tokens, indices = np.unique(pairs, return_inverse=True)
    del pairs, voxel_ids, voxels
    cell = tokens % n_voxels if n_voxels else tokens
    reliable = np.bincount(cell, minlength=n_voxels) >= 2
    total = int(reliable.sum())
    if not total:
        uniform = np.rint(np.linspace(0, len(rows) - 1, minimum)).astype(int).tolist()
        return uniform, {'reliable_voxels': 0, 'stop_reason': 'no_multiview_support'}

    seen = np.zeros(len(cell), dtype=bool)
    hits = np.zeros(n_voxels, dtype=np.uint8)
    selected = np.zeros(len(rows), dtype=bool)
    covered = supported = 0

    def add(i):
        nonlocal covered, supported
        selected[i] = True
        ids = indices[offsets[i]:offsets[i + 1]]
        fresh = ids[~seen[ids]]
        seen[fresh] = True
        cells = cell[fresh]
        cells = cells[reliable[cells] & (hits[cells] < 2)]
        first = np.count_nonzero(hits[cells] == 0)
        covered += first
        supported += len(cells) - first
        hits[cells] += 1

    for i in seeds:
        add(i)
    count = len(seeds)
    queue = None
    while True:
        if count >= minimum and covered / total >= TARGETS[0] and supported / total >= TARGETS[1]:
            reason = 'coverage_reached'
            break
        if count >= limit:
            reason = 'max_frames'
            break
        if queue is None:
            # First distinct location is worth two, the second one, later ones zero.
            weights = (2 - hits[cell]) * reliable[cell] * ~seen
            prefix = np.cumsum(weights[indices], dtype=np.int64)
            scores = np.diff(np.concatenate(([0], prefix))[offsets])
            queue = [(-int(scores[i]), int(i)) for i in np.flatnonzero(~selected & (scores > 0))]
            heapq.heapify(queue)
            del prefix, weights
        if not queue:
            # With no gain left, spread the remaining minimum over unused frames.
            if count < minimum:
                unused = np.flatnonzero(~selected)
                extra = np.rint(np.linspace(0, len(unused) - 1, minimum - count)).astype(int)
                selected[unused[extra]] = True
            reason = 'no_gain'
            break
        _, i = heapq.heappop(queue)
        ids = indices[offsets[i]:offsets[i + 1]]
        cells = cell[ids[~seen[ids]]]
        gain = int((2 - hits[cells[reliable[cells]]]).sum())
        if gain and (not queue or (-gain, i) <= queue[0]):
            add(i)
            count += 1
        elif gain:
            heapq.heappush(queue, (-gain, i))
    return np.flatnonzero(selected).tolist(), {
        'reliable_voxels': total, 'coverage_once': covered / total,
        'coverage_twice': supported / total, 'stop_reason': reason,
    }


def select_build_indices(frames, poses, intrinsics, scale, size, max_frames=None):
    n = len(frames)
    if not n:
        raise ValueError('No valid RGB-D-pose frames')
    if max_frames is None:
        max_frames = DEFAULT_MAX_FRAMES
    if max_frames < 2:
        raise ValueError('max_frames must be at least 2')
    limit = min(n, max_frames)
    seed_count = n if n == limit and n <= MIN_BUILD else min(limit, SEED_COUNT)
    seeds = np.rint(np.linspace(0, n - 1, seed_count)).astype(int).tolist()
    rule = {'max_frames': max_frames, 'minimum_build_frames': min(MIN_BUILD, limit), 'seed_count': len(seeds), 'depth_grid': GRID, 'depth_range_m': DEPTH_RANGE,
            'voxel_m': VOXEL_M, 'camera_cell_m': CAMERA_CELL_M,
            'target_once': TARGETS[0], 'target_twice': TARGETS[1],
            'depth_probed': len(seeds) < limit}
    if len(seeds) == limit:
        rule['stop_reason'] = 'all_frames' if n == limit else 'max_frames'
        return seeds, rule
    rows = _observations(frames, poses, intrinsics, scale, size)
    indices, stats = _select(rows, np.asarray(poses)[:, :3, 3], seeds, limit)
    return indices, {**rule, **stats}
