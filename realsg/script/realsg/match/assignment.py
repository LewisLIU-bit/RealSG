"""Sparse two-sided set packing, with exact leave-one-support-out margins."""
from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import connected_components


def supports(nodes, members):
    return [f for k in members for f in nodes[k]["leaves"]]


def _solve_component(matrix, reward):
    """Integer micro-units match the serialized utility. Unused rows are free."""
    if len(reward) == 1:
        if reward[0] > 0:
            yield 0, reward[0]
        return
    constraint = LinearConstraint(matrix, 0., 1.)
    upper = np.ones(len(reward))

    def optimum():
        result = milp(-reward, integrality=1, bounds=Bounds(0., upper),
                      constraints=constraint, options={"mip_rel_gap": 0.})
        if not result.success:
            raise RuntimeError("Joint assignment failed: " + result.message)
        chosen = np.flatnonzero(result.x > .5)
        return chosen, reward[chosen].sum()

    chosen, best = optimum()
    for i in chosen:
        upper[i] = 0.
        _, alternative = optimum()
        upper[i] = 1.
        yield i, best - alternative


def select(candidates, catalogues):
    """Exclude all aliases of the same two supports when measuring a decision."""
    if not candidates:
        return []
    aliases = defaultdict(list)
    for idx, item in enumerate(candidates):
        key = []
        for side, nodes in zip(("source", "target"), catalogues):
            leaves = supports(nodes, item[side])
            if not leaves or len(leaves) != len(set(leaves)):
                raise ValueError("Empty or overlapping hierarchy support")
            key.extend((side, leaf) for leaf in sorted(leaves))
        aliases[tuple(key)].append(idx)

    indices, rows, cols, representatives = {}, [], [], []
    alias_gaps, alias_counts = [], []
    for col, (key, options) in enumerate(aliases.items()):
        ranked = sorted(options, key=lambda i: candidates[i]["utility"], reverse=True)
        representatives.append(ranked[0])
        alias_counts.append(len(ranked))
        alias_gaps.append(round(candidates[ranked[0]]["utility"] -
                                candidates[ranked[1]]["utility"], 6) if len(ranked)>1 else None)
        for leaf in key:
            rows.append(indices.setdefault(leaf, len(indices)))
            cols.append(col)
    matrix = csc_matrix((np.ones(len(rows)), (rows, cols)),
                        shape=(len(indices), len(representatives)))
    reward = np.rint([1e6*candidates[i]["utility"] for i in representatives]).astype(np.int64)
    # The objective and the exclusion cost separate over disconnected supports.
    _, labels = connected_components(matrix.T @ matrix, directed=False)
    blocks = defaultdict(list)
    for j, label in enumerate(labels):
        blocks[label].append(j)
    selected = []
    for block in blocks.values():
        sub = matrix[:, block]
        for local, gap in _solve_component(sub[np.unique(sub.indices), :], reward[block]):
            idx = representatives[block[local]]
            candidates[idx]["global_margin"] = int(gap) / 1e6
            candidates[idx]["representation_margin"] = alias_gaps[block[local]]
            candidates[idx]["representation_options"] = alias_counts[block[local]]
            selected.append(idx)
    return [candidates[i] for i in sorted(selected)]
