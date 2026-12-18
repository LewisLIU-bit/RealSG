"""Bounded RGB-D preparation and deterministic, frame-ordered voxel fusion."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
import json

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from realsg import execution_tuning as tuning
from realsg.progress import report


FIELDS = {'points': (np.float32, (3,)), 'colors': (np.uint8, (3,)),
          'frame_index': (np.int16, ()), 'depth_uv': (np.int16, (2,)),
          'rgb_uv': (np.int16, (2,)), 'raw_to_source': (np.int32, ())}


def fusion_plan(info, pixels, rgb_pixels, remaining, voxels=0):
    # Headroom is sampled again before each batch; previous allocations already
    # lower MemAvailable. Allow for simultaneous old/new global arrays, indexing,
    # per-frame reduction, decoder buffers and pending writes to mapped arrays.
    free = info['available_bytes']
    reserve = max(4*tuning.GIB, free//4)
    spare = max(0, free-reserve-128*voxels)
    per_worker = 16*1024**2 + 160*pixels + 12*rgb_pixels
    per_frame = 256*max(1, pixels)
    workers = max(1, min(remaining, info['cpu_slots']//2, spare//(per_worker+per_frame)))
    batch = max(1, min(remaining, workers*4, (spare-workers*per_worker)//per_frame))
    return min(workers, batch), batch


def _layout(job, kd, kc):
    depth = cv2.imread(str(job['depth']), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        raise ValueError(f"Invalid depth: {job['depth']}")
    # Read only the RGB header unless orientation can change the decoded shape.
    with Image.open(job['rgb']) as image:
        w, h = image.size
        if image.getexif().get(274, 1) != 1:
            h, w = cv2.imread(str(job['rgb'])).shape[:2]
    u = (np.arange(depth.shape[1])-kd[0, 2])*kc[0, 0]/kd[0, 0]+kc[0, 2]
    v = (np.arange(depth.shape[0])-kd[1, 2])*kc[1, 1]/kd[1, 1]+kc[1, 2]
    valid = (depth > 0) & ((u >= 0) & (u < w)) & ((v >= 0) & (v < h))[:, None]
    return int(valid.sum()), depth.size, w*h


def _prepare(fi, *, frames, kd, kc, scale, voxel_m, offsets, measurements, raw_keys, digest):
    job = frames[fi]
    rgb = cv2.cvtColor(cv2.imread(str(job['rgb'])), cv2.COLOR_BGR2RGB)
    dep = cv2.imread(str(job['depth']), cv2.IMREAD_UNCHANGED)
    pose = np.loadtxt(job['pose'])
    v, u = np.mgrid[:dep.shape[0], :dep.shape[1]]
    z = dep.astype(float)/scale
    ur = (u-kd[0, 2])*kc[0, 0]/kd[0, 0]+kc[0, 2]
    vr = (v-kd[1, 2])*kc[1, 1]/kd[1, 1]+kc[1, 2]
    valid = (z > 0) & (ur >= 0) & (vr >= 0) & (ur < rgb.shape[1]) & (vr < rgb.shape[0])
    camera = np.column_stack([(u[valid]-kd[0, 2])*z[valid]/kd[0, 0],
                              (v[valid]-kd[1, 2])*z[valid]/kd[1, 1], z[valid]])
    xyz = camera @ pose[:3, :3].T + pose[:3, 3]
    cu, cv = ur[valid].astype(int), vr[valid].astype(int)
    cols = rgb[cv, cu]
    offset = 1 << 20
    vox = np.floor(xyz/voxel_m).astype(np.int64)+offset
    if np.any(vox < 0) or np.any(vox >= 2*offset):
        raise ValueError('Voxel coordinates exceed signed 21-bit fusion domain')
    packed = (vox[:, 0] << 42) | (vox[:, 1] << 21) | vox[:, 2]
    local, inverse = np.unique(packed, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.column_stack([np.bincount(inverse, weights=xyz[:, k]) for k in range(3)])
    colors = np.column_stack([np.bincount(inverse, weights=cols[:, k]) for k in range(3)])
    # Each task owns exactly one disjoint interval in capture order.
    start, end = offsets[fi:fi+2]
    if end-start != len(xyz):
        raise ValueError('Source frame changed during fusion')
    rows = slice(start, end)
    measurements['points'][rows] = xyz
    measurements['colors'][rows] = cols
    measurements['frame_index'][rows] = fi
    measurements['depth_uv'][rows] = np.column_stack([u[valid], v[valid]])
    measurements['rgb_uv'][rows] = np.column_stack([cu, cv])
    raw_keys[rows] = packed
    assets = [{'path': str(job[k]), 'sha256': digest(job[k])} for k in ('rgb', 'depth', 'pose')]
    return local, counts, sums, colors, list(rgb.shape), list(dep.shape), assets


def _merge(keys, stats, batch, start):
    # Only coalesce keys. Reducing floating-point sums across a batch first
    # would change the association of additions, hence centroid rounding.
    merged = np.unique(np.concatenate([keys, *(row[0] for row in batch)]))
    old = np.searchsorted(merged, keys)
    for i, value in enumerate(stats):
        expanded = np.zeros((len(merged), *value.shape[1:]), value.dtype)
        expanded[old] = value
        stats[i] = expanded
    counts, sums, colors, observed, single = stats
    for fi, (local, lc, ls, cs, *_) in enumerate(batch, start):
        new = np.searchsorted(merged, local)
        counts[new] += lc
        sums[new] += ls
        colors[new] += cs
        observed[new] += 1
        single[new] = fi
    return merged


def fuse(frames, selected, kd, kc, scale, voxel_m, workspace, digest):
    auto = tuning.automatic()
    info = tuning.hardware() if auto else None
    layout = partial(_layout, kd=kd, kc=kc)
    first = layout(frames[0])
    slots = fusion_plan(info, *first[1:], len(frames))[0] if auto else 1
    # Avoid a nested machine-wide BLAS team per camera projection.
    with (threadpool_limits(limits=1, user_api='blas') if auto else nullcontext()), \
            ThreadPoolExecutor(max_workers=slots) as pool:
        layouts = [first, *pool.map(layout, frames[1:])]
        lengths, pixels, rgb_pixels = zip(*layouts)
        largest_depth, largest_rgb = max(pixels), max(rgb_pixels)
        offsets = np.cumsum([0, *lengths], dtype=np.int64)
        total = int(offsets[-1])
        if not total:
            raise ValueError('No valid source depth observations')
        budget = tuning.scratch_plan(tuning.hardware()['available_bytes'])[1] if auto else 0
        # Leave space for voxel growth, reliability surfaces and compaction.
        budget = max(0, budget - 4*sum(pixels) - 12*total)
        resident = 0

        def allocate(name, dtype, tail=()):
            nonlocal resident
            shape = (total, *tail)
            size = total*np.dtype(dtype).itemsize*(tail[0] if tail else 1)
            if size <= budget-resident:
                try:
                    result = np.empty(shape, dtype=dtype)
                except MemoryError:
                    pass
                else:
                    resident += size
                    return result
            return np.lib.format.open_memmap(workspace/(name+'.npy'), mode='w+', dtype=dtype, shape=shape)

        raw_keys = allocate('voxel_keys', np.int64)
        measurements = {k: allocate(k, *v) for k, v in FIELDS.items()}
        prepare = partial(_prepare, frames=frames, kd=kd, kc=kc, scale=scale, voxel_m=voxel_m,
                          offsets=offsets, measurements=measurements, raw_keys=raw_keys, digest=digest)
        records, assets = [], []
        keys = np.empty(0, np.int64)
        stats = [np.empty(0, np.int64), np.empty((0, 3)), np.empty((0, 3)),
                 np.empty(0, np.int32), np.empty(0, np.int32)]
        start = merges = 0
        # Reserve the not-yet-touched fraction of demand-paged arrays.
        mapping = measurements['raw_to_source']
        pending = sum(v.nbytes for v in (raw_keys, *measurements.values())
                      if not isinstance(v, np.memmap) and v is not mapping)
        previous = None
        while start < len(frames):
            report(start, len(frames), 'frames', 'depth_fusion')
            workers = width = 1
            if auto:
                live = tuning.hardware()
                live['available_bytes'] -= pending*(total-int(offsets[start]))//total
                if not isinstance(mapping, np.memmap):
                    live['available_bytes'] -= mapping.nbytes
                workers, width = fusion_plan(live, largest_depth, largest_rgb, len(frames)-start, len(keys))
                workers = min(slots, workers)
                width = min(width, workers*4)
                if previous != (workers, width):
                    print(json.dumps(dict(event='source_fusion_plan', workers=workers, batch=width,
                                          resident_bytes=resident, raw_rows=total)), flush=True)
                    previous = workers, width
            batch = []
            for i in range(start, start+width, workers):
                batch.extend(pool.map(prepare, range(i, min(i+workers, start+width))))
            keys = _merge(keys, stats, batch, start)
            merges += 1
            for fi, row in enumerate(batch, start):
                job = frames[fi]
                records.append(dict(frame_id=job['frame_id'], source_index=int(selected[fi]),
                                    rgb_shape=row[4], depth_shape=row[5],
                                    **{k: str(job[k]) for k in ('rgb', 'depth', 'pose')}))
                assets.extend(row[6])
            start += width
            del batch, row
        del prepare
    counts, sums, color_sums, observed, single = stats
    del stats
    points = (sums/counts[:, None]).astype(np.float32)
    cols = np.rint(color_sums/counts[:, None]).clip(0, 255).astype(np.uint8)
    del sums, color_sums
    for start in range(0, total, 262144):
        stop = min(start+262144, total)
        measurements['raw_to_source'][start:stop] = np.searchsorted(keys, raw_keys[start:stop])
    report(len(frames), len(frames), 'frames', 'depth_fusion', force=True)
    print(json.dumps(dict(fusion_frames=len(frames), total_frames=len(frames), source_voxels=len(keys),
                          global_merges=merges)), flush=True)
    return measurements, points, cols, counts, observed, single, records, assets
