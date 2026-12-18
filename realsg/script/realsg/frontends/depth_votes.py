"""Independent first-surface votes, with optional bounded CUDA projection."""
import json
import sys

import numpy as np

from realsg import execution_tuning as tuning
from realsg.progress import report


def cpu_votes(points, observed, single, surfaces, rotations, translations, K, absolute, relative, reference):
    # Columns: agreement, non-occluded, all evaluable including occluded,
    # strict-reference agreement, free-space conflict. Keep the last count
    # independent: the two comparisons can overlap at a rounding boundary.
    counts = np.zeros((len(points), 5), np.int16)
    for fi, surface in enumerate(surfaces):
        camera = (points-translations[fi]) @ rotations[fi]
        z = camera[:, 2]
        positive = z > 0
        # Reject out-of-view projections before converting to integers: near
        # the camera plane a valid positive z can project past int32 range.
        u = np.zeros(len(points), dtype=np.float64)
        v = np.zeros(len(points), dtype=np.float64)
        u[positive] = np.rint(K[0, 0]*camera[positive, 0]/z[positive]+K[0, 2])
        v[positive] = np.rint(K[1, 1]*camera[positive, 1]/z[positive]+K[1, 2])
        h, w = surface.shape
        valid = positive & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        valid &= (observed >= 2) | ((observed == 1) & (single != fi))
        rows = np.flatnonzero(valid)
        if not len(rows):
            continue
        depth = surface[v[rows].astype(np.intp), u[rows].astype(np.intp)]
        valid_depth = depth > 0
        rows = rows[valid_depth]
        depth = depth[valid_depth].astype(np.float64)
        residual = np.abs(depth-z[rows])
        tolerance = np.maximum(absolute, relative*z[rows])
        occluded = depth < z[rows]-tolerance
        agrees = residual <= tolerance
        counts[rows, 0] += agrees
        counts[rows, 1] += ~occluded
        counts[rows, 2] += 1
        if reference is not None:
            counts[rows, 3] += residual <= np.maximum(reference['absolute_depth_m'],
                                                      reference['relative_depth_m']*z[rows])
        counts[rows, 4] += ~occluded & ~agrees
    return counts


def tile_plan(free, pixels, frames, points):
    budget = tuning.device_budget(free)
    # Leave room for allocator rounding, cuBLAS workspace and masks. Do not
    # require every surface to fit; each camera tile is uploaded independently.
    cameras = min(frames, budget//(2*(4*pixels+128)))
    if not cameras:
        return 0, 0
    width = min(cameras, max(1, budget//(2*256*16384)))
    rows = min(points, budget//(2*256*width))
    return rows, width


def _project(torch, points, observed, single, surfaces, rotations, translations, K,
             absolute, relative, reference, rows, width):
    h, w = surfaces[0].shape
    result = np.zeros((len(points), 5), np.int16)
    uncertain = np.zeros(len(points), bool)
    for start in range(0, len(surfaces), width):
        stop = min(start+width, len(surfaces))
        image = torch.empty((stop-start, h*w), dtype=torch.float32, device='cuda')
        for j, surface in enumerate(surfaces[start:stop]):
            image[j].copy_(torch.from_numpy(surface.reshape(-1)), non_blocking=True)
        ids = torch.arange(start, stop, device='cuda')[:, None]
        rotation = torch.as_tensor(rotations[start:stop], device='cuda')
        origin = torch.as_tensor(translations[start:stop, None], device='cuda')
        for i in range(0, len(points), rows):
            sl = slice(i, i+rows)
            xyz = torch.as_tensor(points[sl], device='cuda')
            seen = torch.as_tensor(observed[sl], device='cuda')
            own = torch.as_tensor(single[sl], device='cuda')
            delta = xyz-origin
            camera = torch.bmm(delta, rotation)
            z = camera[:, :, 2]
            x = float(K[0, 0])*camera[:, :, 0]/z+float(K[0, 2])
            y = float(K[1, 1])*camera[:, :, 1]/z+float(K[1, 2])
            u, v = torch.round(x), torch.round(y)
            eligible = (seen >= 2) | ((seen == 1) & (own != ids))
            valid = eligible & (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            index = torch.where(valid, v*w+u, 0).long()
            depth = image.gather(1, index).double()
            valid &= depth > 0
            residual = (depth-z).abs()
            tol = (relative*z).clamp_min(absolute)
            agrees = residual <= tol
            visible = depth >= z-tol
            # CPU BLAS and GPU FMA may round a dot product differently.
            # Re-vote entire sensitive points on CPU, not just a calibration sample.
            eps = (delta.abs().sum(2)+1)*1e-12
            near = z.abs() <= eps
            on_screen = (z > eps) & (u >= -1) & (u <= w) & (v >= -1) & (v <= h)
            for coord, rounded, focal, center in ((x, u, K[0, 0], K[0, 2]), (y, v, K[1, 1], K[1, 2])):
                margin = eps*(abs(float(focal))+(coord-float(center)).abs()+1)/z.abs()
                near |= on_screen & ((coord-rounded).abs() >= 0.5-margin)
            near |= valid & ((residual-tol).abs() <= 4*eps)
            if reference is not None:
                strict = (reference['relative_depth_m']*z).clamp_min(reference['absolute_depth_m'])
                near |= valid & ((residual-strict).abs() <= 4*eps)
                ref = valid & (residual <= strict)
            else:
                ref = torch.zeros_like(valid)
            votes = (valid & agrees, valid & visible, valid, ref, valid & visible & ~agrees)
            result[sl] += torch.stack([a.sum(0, dtype=torch.int16) for a in votes], 1).cpu().numpy()
            uncertain[sl] |= (near & eligible).any(0).cpu().numpy()
            if width >= len(surfaces):
                report(min(i+rows, len(points)), len(points), 'points', 'depth_reliability')
        if width < len(surfaces):
            report(stop, len(surfaces), 'frames', 'depth_reliability')
        del image
    return result, uncertain


def _accelerate(torch, points, observed, single, args, cpu):
    surfaces = args[0]
    free = torch.cuda.mem_get_info()[0]
    rows, width = tile_plan(free, surfaces[0].size, len(surfaces), len(points))
    while rows and width:
        try:
            result, uncertain = _project(torch, points, observed, single, *args, rows, width)
        except RuntimeError as error:
            if not isinstance(error, torch.cuda.OutOfMemoryError) and 'CUBLAS_STATUS_ALLOC_FAILED' not in str(error):
                raise
            if rows > 1024:
                rows //= 2
            else:
                width //= 2
        else:
            # An independent cross-scene probe rejects unexpected backend drift.
            sample = np.linspace(0, len(points)-1, min(1024, len(points)), dtype=int)
            check = np.unique(np.concatenate((sample, np.flatnonzero(uncertain))))
            for start in range(0, len(check), 65536):
                idx = check[start:start+65536]
                expected = cpu(idx)
                stable = ~uncertain[idx]
                if not np.array_equal(result[idx[stable]], expected[stable]):
                    print(json.dumps(dict(event='depth_cuda_rejected', reason='vote_mismatch')), flush=True)
                    return None
                result[idx] = expected
            print(json.dumps(dict(event='depth_votes', backend='cuda', point_batch=rows,
                                  camera_batch=width, cpu_rechecked=len(check))), flush=True)
            return result
        # The failing stack must be gone before releasing cached CUDA blocks.
        torch.cuda.empty_cache()
        print(json.dumps(dict(event='depth_cuda_retry', point_batch=rows, camera_batch=width)), flush=True)
    return None


def depth_votes(points, observed, single, surfaces, rotations, translations, K, absolute, relative, reference):
    args = surfaces, rotations, translations, K, float(absolute), float(relative), reference

    def cpu(idx):
        return cpu_votes(points[idx], observed[idx], single[idx], *args)

    auto = tuning.automatic()
    # Do not initialize CUDA for small jobs. A prior mirror detector may
    # already have paid the first-context cost in this process.
    torch = sys.modules.get('torch')
    minimum = 64_000_000 if torch is not None and torch.cuda.is_initialized() else 256_000_000
    if (auto and len(points)*len(surfaces) >= minimum and len(surfaces) <= 32767
            and all(s.shape == surfaces[0].shape for s in surfaces)
            and tuning.hardware()['available_bytes'] > 2*tuning.GIB+len(points)*48):
        import torch
        if torch.cuda.is_available():
            try:
                result = _accelerate(torch, points, observed, single, args, cpu)
                if result is not None:
                    return result
            finally:
                # SpatialLM may run in a different process immediately afterwards.
                torch.cuda.empty_cache()
    rows = 65536
    if auto:
        spare = max(0, tuning.hardware()['available_bytes']-2*tuning.GIB)
        rows = max(4096, min(rows, spare//256))
    print(json.dumps(dict(event='depth_votes', backend='cpu', point_batch=rows)), flush=True)
    result = np.empty((len(points), 5), np.int16)
    for i in range(0, len(points), rows):
        report(i, len(points), 'points', 'depth_reliability')
        result[i:i+rows] = cpu(slice(i, i+rows))
    report(len(points), len(points), 'points', 'depth_reliability', force=True)
    return result
