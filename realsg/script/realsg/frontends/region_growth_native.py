"""Deterministic native region growth with a Python fallback."""
from __future__ import annotations
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import sparse

SOURCE = Path(__file__).with_name('region_growth.cpp')
CALLBACK = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_int64),
                            ctypes.c_int64, ctypes.c_int64)


def identity():
    return {'source': str(SOURCE), 'sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()}


def _library():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    cache = Path(tempfile.gettempdir()) / ('realsg-native-' + str(os.getuid()))
    cache.mkdir(mode=0o700, exist_ok=True)
    target = cache / ('region_growth_' + digest + '.so')
    with (cache / 'compile.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not target.exists():
            fd, name = tempfile.mkstemp(suffix='.so', dir=cache)
            os.close(fd)
            try:
                subprocess.run(['g++', '-O3', '-fno-fast-math', '-ffp-contract=off',
                                '-shared', '-fPIC', '-std=c++17', '-o', name, str(SOURCE)],
                               check=True, capture_output=True, text=True, timeout=90)
                os.replace(name, target)
            finally:
                Path(name).unlink(missing_ok=True)
    library = ctypes.CDLL(str(target))
    library.realsg_region_growth.argtypes = [
        ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, CALLBACK, ctypes.c_int]
    library.realsg_region_growth.restype = ctypes.c_int
    return library


def run(adjacency, centroids, member_count, threshold, initial=None):
    """Run the measured CSR algorithm and return labels, sizes, counters."""
    matrix = sparse.csr_matrix(adjacency, dtype=np.float64, copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Region-growth adjacency must be square')
    n = int(matrix.shape[0])
    if n > 100000:
        raise ValueError('Native region-growth limit exceeded')
    ptr = np.ascontiguousarray(matrix.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(matrix.indices, dtype=np.int64)
    values = np.ascontiguousarray(matrix.data, dtype=np.float64)
    centers = np.ascontiguousarray(np.asarray(centroids, dtype=np.float64).reshape(n, 3))
    counts = np.ascontiguousarray(np.asarray(member_count, dtype=np.float64).reshape(n))
    seeds = None if initial is None else np.ascontiguousarray(np.asarray(initial, dtype=np.int64).reshape(n))
    labels = np.empty(n, dtype=np.int64)
    sizes = np.zeros(max(1, 10 * n), dtype=np.int64)
    counters = np.zeros(4, dtype=np.int64)
    callback_error = []
    csc = matrix.tocsc()

    @CALLBACK
    def exact(region_ptr, length, neighbor):
        try:
            region = np.ctypeslib.as_array(region_ptr, shape=(int(length),)).astype(np.int64, copy=False)
            delta = centers[region] - centers[int(neighbor)]
            distances = np.linalg.norm(delta, axis=1)
            distances[distances == 0] = .0001
            weights = counts[region] / distances
            denominator = weights.sum()
            if denominator == 0:
                return 0.0
            column = np.asarray(csc[:, int(neighbor)].toarray()).reshape(-1)
            return float(np.dot(column[region], weights) / denominator)
        except BaseException as error:
            callback_error.append(error)
            return float('nan')

    result = _library().realsg_region_growth(
        n, ptr.ctypes.data, indices.ctypes.data, values.ctypes.data,
        centers.ctypes.data, counts.ctypes.data,
        None if seeds is None else seeds.ctypes.data, float(threshold),
        labels.ctypes.data, sizes.ctypes.data, counters.ctypes.data, exact, 1)
    if callback_error:
        raise RuntimeError('Native region-growth exact fallback failed') from callback_error[0]
    if result != 0:
        raise RuntimeError('Native region-growth failed with status '+str(result))
    roots = np.unique(labels)
    split_sizes = np.zeros(int(labels.max()) + 1 if len(labels) else 1, dtype=np.int64)
    split_sizes[roots] = sizes[roots]
    return labels, split_sizes, counters
