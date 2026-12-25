"""Frame-independent registration from coarse matches. Coordinates are metres."""
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def rigid(x, y):
    a, b = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - a).T @ (y - b))
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, b - r @ a
    return t


def spread(points):
    # Reject collinear or tightly clustered anchors.
    return np.linalg.svd(points - points.mean(0), compute_uv=False)[1] > 0.12


def estimate(x, y, pairs, scores, tolerance=0.18):
    """Rank by pairwise distance consistency, fit triples, then refit consensus."""
    failed = {"status": "unknown", "matrix": None, "anchors": []}
    if len(pairs) < 4:
        return failed
    ii, jj = np.asarray(pairs).T
    a, b = x[ii], y[jj]
    weight = scores[ii, jj]
    compatible = np.abs(cdist(a, a) - cdist(b, b)) < 2 * tolerance
    best = (0, 0.0)
    order = np.argsort(-(compatible @ weight + weight))[:18]
    for triple in combinations(order, 3):
        k = list(triple)
        if not compatible[np.ix_(k, k)].all() or not spread(a[k]) or not spread(b[k]):
            continue
        t = rigid(a[k], b[k])
        d = np.linalg.norm(transform(a, t) - b, axis=1)
        ok = d <= tolerance
        rank = (int(ok.sum()), float((weight[ok] * (1 - (d[ok] / tolerance)**2)).sum()))
        if rank > best:
            best, mask = rank, ok
    if best[0] < 4:
        return failed
    for _ in range(8):
        if mask.sum() < 4 or not spread(a[mask]) or not spread(b[mask]):
            return failed
        t = rigid(a[mask], b[mask])
        d = np.linalg.norm(transform(a, t) - b, axis=1)
        if np.array_equal(mask, d <= tolerance):
            return dict(status="estimated", matrix=t.tolist(),
                        anchors=[pairs[i] for i in np.flatnonzero(mask)],
                        median_residual_m=float(np.median(d[mask])))
        mask = d <= tolerance
    return failed
