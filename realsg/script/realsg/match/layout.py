"""Order constraints on repeated components in an estimated shared frame."""
import re

import numpy as np


def ordered_pairs(values, cutoff):
    """Maximum surplus noncrossing assignment, allowing gaps on both sides."""
    n, m = values.shape
    best = np.zeros((n + 1, m + 1))
    prev = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [best[i-1, j], best[i, j-1],
                       best[i-1, j-1] + values[i-1, j-1] - cutoff]
            step = int(np.argmax(choices))
            best[i, j] = choices[step]
            prev[i, j] = step
    pairs = []
    while n and m:
        step = prev[n, m]
        if step == 2:
            pairs.append((n-1, m-1))
        n -= step != 1
        m -= step != 0
    return pairs[::-1]


def bank(name):
    words = name.lower().split()
    kind = re.search(r"\b(door|drawer)s?\b", name.lower())
    if not kind:
        return None
    row = next((w for w in ("upper", "lower") if w in words), "")
    return row, kind[1]


def constrain(score, x, y, mapping, projected, cutoff):
    """Only constrain near-linear arrays with the same known type on both sides."""
    order = np.zeros_like(score, dtype=bool)
    for a, b in mapping.items():
        left = np.flatnonzero(x.parent == a)
        right = np.flatnonzero(y.parent == b)
        for key in filter(None, {bank(x.names[i]) for i in left}):
            ii = np.array([i for i in left if bank(x.names[i]) == key], dtype=int)
            jj = np.array([j for j in right if bank(y.names[j]) == key], dtype=int)
            if min(len(ii), len(jj)) < 3:
                continue
            u = projected[ii] - projected[ii].mean(0)
            v = y.pos[jj] - y.pos[jj].mean(0)
            _, s, vt = np.linalg.svd(np.vstack((u, v)), full_matrices=False)
            if s[0] < .15 or s[1] > .32*s[0]:
                continue
            ii = ii[np.argsort(u @ vt[0])]
            jj = jj[np.argsort(v @ vt[0])]
            idx = np.ix_(ii, jj)
            order[idx] = True
            allowed = ordered_pairs(score[idx], cutoff)
            # Keep scores for the chosen subsequence only within this particular bank.
            for k, i in enumerate(ii):
                for l, j in enumerate(jj):
                    if (k, l) not in allowed:
                        score[i, j] = min(score[i, j], cutoff)
    return order
