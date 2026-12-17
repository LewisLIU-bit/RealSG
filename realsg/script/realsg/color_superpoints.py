"""Refine indivisible geometric superpoints along measured RGB boundaries.

This creates oversegmentation atoms, not object identities. MV3DIS still decides
which atoms belong together from all frame masks. Every point remains present.
FH: https://cs.brown.edu/people/pfelzens/papers/seg-ijcv.pdf
"""
from pathlib import Path
import ctypes
import hashlib
import os
import subprocess
import tempfile
import time
import numpy as np
from scipy.spatial import cKDTree
from realsg.execution_tuning import query_workers

POLICY = {'schema': 'realsg_color_superpoint_refinement_v1', 'k': 2.0,
          'min_points': 20, 'knn': 12, 'radius_m': .04,
          'original_min_points': 1000, 'color_scale': 'RGB/255 or RGB[0,1]',
          'meaning': 'oversegmentation atoms; different colors are not separate identities'}


def algorithm_identity():
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(__file__).with_suffix('.cpp'))}


def _library():
    source = Path(__file__).with_suffix('.cpp')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    import fcntl
    cache = Path(tempfile.gettempdir()) / ('realsg-native-' + str(os.getuid()))
    cache.mkdir(mode=0o700, exist_ok=True)
    target = cache / ('color_superpoints_' + digest + '.so')
    with (cache / 'compile.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            fd, name = tempfile.mkstemp(suffix='.so', dir=cache)
            os.close(fd)
            try:
                subprocess.run(['g++', '-O3', '-shared', '-fPIC', '-o', name, str(source)],
                               check=True, capture_output=True, text=True, timeout=60)
                os.replace(name, target)
            finally:
                Path(name).unlink(missing_ok=True)
    lib = ctypes.CDLL(str(target))
    lib.segment.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                           ctypes.c_int64, ctypes.c_int64, ctypes.c_double,
                           ctypes.c_int64, ctypes.c_void_p]
    lib.segment.restype = None
    return lib


def refine_color_superpoints(points, normals, colors, old_labels, *, policy=None):
    """Return dense atoms and an audit; atoms strictly refine old_labels."""
    start = time.monotonic()
    cfg = dict(POLICY)
    if policy is not None:
        cfg.update(policy)
    xyz = np.asarray(points, np.float32)
    normal = np.asarray(normals, np.float32)
    rgb = np.asarray(colors, np.float32)
    old = np.asarray(old_labels)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or normal.shape != xyz.shape
            or rgb.shape != xyz.shape or old.shape != (len(xyz),)
            or not np.issubdtype(old.dtype, np.integer) or np.any(old < 0)
            or not all(np.isfinite(v).all() for v in (xyz, normal, rgb))):
        raise ValueError('Invalid measured geometry/RGB/superpoint arrays')
    if (cfg['k'] <= 0 or cfg['radius_m'] <= 0 or cfg['knn'] < 1
            or cfg['min_points'] < 1 or cfg['original_min_points'] < 1):
        raise ValueError('Invalid color superpoint policy')
    if rgb.size and (rgb.min() < 0 or rgb.max() > 255):
        raise ValueError('Measured RGB must be in [0,1] or [0,255]')
    if rgb.size and rgb.max() > 1:
        rgb = rgb / 255
    _, old = np.unique(old, return_inverse=True)
    counts = np.bincount(old)
    rows = np.flatnonzero(counts[old] >= cfg['original_min_points'])
    labels = old.astype(np.int64).copy()
    edge_count = 0
    if len(rows) > 1:
        x, n, c = xyz[rows], normal[rows], rgb[rows]
        k = min(int(cfg['knn']), len(rows)-1)
        tree = cKDTree(x)
        dist, nn = tree.query(x, k=k+1, workers=query_workers(tree,x,k+1,'color_superpoints'))
        del tree
        a = np.repeat(np.arange(len(rows), dtype=np.int32), k)
        b = nn[:, 1:].reshape(-1).astype(np.int32)
        d = dist[:, 1:].reshape(-1)
        valid = ((a < b) & (d > 1e-7) & (d <= cfg['radius_m'])
                 & (old[rows[a]] == old[rows[b]]))
        a, b = a[valid], b[valid]
        dot = np.clip((n[a]*n[b]).sum(1), -1, 1)
        delta = x[b]-x[a]
        delta /= np.linalg.norm(delta, axis=1)[:, None]
        geometry = 1-dot
        geometry = np.where((n[b]*delta).sum(1) > 0, geometry*geometry, geometry)
        color = np.linalg.norm(c[a]-c[b], axis=1)/np.sqrt(3)
        weights = np.maximum(geometry, color).astype(np.float32)
        order = np.argsort(weights, kind='stable')
        a, b, weights = a[order], b[order], weights[order]
        roots = np.empty(len(rows), np.int64)
        _library().segment(a.ctypes.data, b.ctypes.data, weights.ctypes.data,
                           len(a), len(rows), cfg['k'], cfg['min_points'], roots.ctypes.data)
        _, local = np.unique(roots, return_inverse=True)
        labels[rows] = local+len(counts)
        edge_count = len(a)
    _, labels = np.unique(labels, return_inverse=True)
    labels = labels.astype(np.int32)
    if len(labels):
        order = np.argsort(labels, kind='stable')
        starts = np.r_[0, np.flatnonzero(np.diff(labels[order]))+1]
        if not np.array_equal(np.minimum.reduceat(old[order], starts),
                              np.maximum.reduceat(old[order], starts)):
            raise AssertionError('Color atoms crossed original superpoints')
    return labels, {'policy': cfg, 'algorithm_sha256': algorithm_identity(),
                    'original_superpoints': len(counts), 'refined_superpoints': len(np.unique(labels)),
                    'refined_source_points': len(rows), 'source_points': len(xyz),
                    'edges': edge_count, 'only_split': True, 'GT_used': False,
                    'elapsed_s': time.monotonic()-start}
