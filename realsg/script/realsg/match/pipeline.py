"""Pairwise matching. No original scan frame, dataset labels or network calls."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .candidates import fine_candidates
from .changes import annotate
from .granularity import enrich
from .geometry import estimate, transform
from .layout import constrain


@dataclass
class Layer:
    ids: list
    names: list
    pos: np.ndarray
    size: np.ndarray
    visual: np.ndarray
    text: np.ndarray
    parent: np.ndarray | None = None
    mass: np.ndarray | None = None


def read_scene(path):
    root = Path(path)
    hashes = {}

    def read(name):
        raw = (root / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        return json.loads(raw)

    def layer(name):
        rows = read("topology_map_" + name + ".json")["object_nodes"]["nodes"]
        ids = sorted(rows, key=int)
        if not ids or any(str(rows[i]["id"]) != i for i in ids):
            raise ValueError(f"{name}: empty or inconsistent node IDs")
        ns = [rows[i] for i in ids]

        def array(key):
            v = np.asarray([n[key] for n in ns], dtype=float)
            if v.ndim != 2 or not v.shape[1] or not np.isfinite(v).all():
                raise ValueError(f"Invalid {key} in {root}")
            return v

        def unit(key):
            v = array(key)
            return v / np.maximum(1e-12, np.linalg.norm(v, axis=1, keepdims=True))

        size = np.sort([[float(n["shape"][k]) for k in ("length", "width", "height")]
                        for n in ns], axis=1)
        pos = array("position")
        if not np.isfinite(size).all() or (size < 0).any() or pos.shape[1] != 3:
            raise ValueError(f"Invalid geometry in {root}")
        return Layer(ids, [n["name"] for n in ns], pos, size,
                     unit("visual_embedding"), unit("text_embedding")), ns

    product = read("product.json")
    coarse, _ = layer("coarse_objects")
    fine, nodes = layer("fine")
    fine.mass = np.array([max(1, int(n.get("point_count", 1))) for n in nodes], dtype=float)
    mapping = read("hierarchy.json")["child_to_parent"]
    lookup = {k: i for i, k in enumerate(coarse.ids)}
    if set(mapping) != set(fine.ids) or any(
        str(n["parent_id"]) != str(mapping[i]) for i, n in zip(fine.ids, nodes)
    ):
        raise ValueError(f"Hierarchy mismatch in {root}")
    fine.parent = np.array([lookup[str(mapping[k])] for k in fine.ids])
    hashes["construction/package.json"] = sha256((root / "construction/package.json").read_bytes()).hexdigest()
    return {"scan": product["scan_id"], "sha256": hashes}, coarse, fine


def assign(scores, cutoff):
    """Unit-capacity min-cost bipartite assignment with free abstention."""
    n = len(scores)
    reward = np.hstack((scores - cutoff, np.zeros((n, n))))
    rows, cols = linear_sum_assignment(-reward)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if reward[i, j] > 0]


def appearance(a, b):
    visual = np.clip(a.visual @ b.visual.T, -1, 1)
    text = np.clip(a.text @ b.text.T, -1, 1)
    shape = np.exp(-cdist(np.log(a.size + .03), np.log(b.size + .03), "cityblock") / 2.4)
    # DINO crop similarities can be high even across different object classes.
    v = np.clip((visual - .72) / .28, 0, 1)
    t = np.maximum(text, 0)
    return .42*v + .36*t + .22*shape, dict(visual=visual, text=text, shape=shape)


def parts(names):
    return np.array([bool(re.search(r"\b(doors?|drawer[s]?|panels?|casement[s]?)\b",
                                   name, re.I)) for name in names])


def feedback(x, y, base, distances, shape):
    """Only reciprocal, distinct, parent-blind child votes may boost an assembly."""
    votes = np.zeros(shape)
    na = np.bincount(x.parent, minlength=shape[0])
    nb = np.bincount(y.parent, minlength=shape[1])
    evidence = base if distances is None else .75*base + .25*np.exp(-distances/.16)
    reverse = evidence.argmax(0)
    for i, j in enumerate(evidence.argmax(1)):
        if reverse[j] == i and evidence[i, j] > .67:
            votes[x.parent[i], y.parent[j]] += 1
    return np.where(votes >= 2, votes / np.maximum(1, np.sqrt(np.outer(na, nb))), 0)


def margin(s, i, j, cutoff):
    alternatives = max(np.max(np.delete(s[i], j), initial=cutoff),
                       np.max(np.delete(s[:, j], i), initial=cutoff))
    return float(s[i, j] - alternatives)


def report(a, b, s, cutoff, features, parents=None):
    selected = dict(assign(s, cutoff))
    used = set(selected.values())

    def node(layer, i, side):
        result = dict(id=layer.ids[i], name=layer.names[i])
        if parents is not None:
            result["parent"] = parents[side].ids[layer.parent[i]]
        return result

    def option(i, j):
        return dict(target=node(b, j, 1), score=round(float(s[i, j]), 5),
                    **{k: round(float(v[i, j]), 5) for k, v in features.items()})

    rows = []
    for i in range(len(a.ids)):
        j = selected.get(i)
        row = dict(source=node(a, i, 0), match=None, status="unresolved",
                   alternatives=[option(i, int(k)) for k in np.argsort(-s[i], kind="stable")[:4]
                                 if k != j][:3])
        if j is not None:
            m = margin(s, i, j, cutoff)
            row.update(match=option(i, j), margin=round(m, 5),
                       status="review" if m < .035 else "proposed")
            if "same_parent" in features and not features["same_parent"][i, j]:
                row["status"] = "review"
        rows.append(row)
    return dict(cutoff=cutoff, assigned=len(used), rows=rows,
                unmatched_target=[node(b, j, 1) for j in range(len(b.ids)) if j not in used])


def match_pair(source, target, patch_cache=None, patch_views=16, patch_pairs=24):
    """Map source to target. All proposed links require independent validation."""
    ma, a, x = read_scene(source)
    mb, b, y = read_scene(target)
    if ma["scan"] == mb["scan"]:
        raise ValueError("Use two different scans")
    coarse, cf = appearance(a, b)
    fine, ff = appearance(x, y)
    affinities = dict(coarse=coarse.copy(), fine=fine)
    reg = estimate(a.pos, b.pos, assign(coarse, .58), coarse)
    d = None
    if reg["matrix"] is not None:
        t = np.asarray(reg["matrix"])
        reg["anchors"] = [[a.ids[i], b.ids[j]] for i, j in reg["anchors"]]
        dc = cdist(transform(a.pos, t), b.pos)
        cf["residual_m"] = dc
        coarse = .76*coarse + .24*np.exp(-dc/.30)
        d = cdist(transform(x.pos, t), y.pos)
        ff["residual_m"] = d
    cf["child_support"] = feedback(x, y, fine, d, coarse.shape)
    coarse = np.minimum(1, coarse + .08*cf["child_support"])
    coarse_cutoff = .56 if d is not None else .62
    parent_map = dict(assign(coarse, coarse_cutoff))
    same = np.array([parent_map.get(i, -1) for i in x.parent])[:, None] == y.parent
    ff["same_parent"] = same.astype(float)
    # The flat assignment uses appearance only. Expose residuals for change scoring.
    baseline = {k: v for k, v in ff.items() if k in ("visual", "text", "shape", "residual_m")}
    flat = report(x, y, fine, .64, baseline, (a, b))
    part_x, part_y = parts(x.names)[:, None], parts(y.names)[None, :]
    # Unrestricted route survives across parents. Local route uses a parent-relative offset.
    global_score = fine - .08
    if d is None:
        local = fine + .035
    else:
        rel = cdist((x.pos - a.pos[x.parent]) @ t[:3, :3].T, y.pos - b.pos[y.parent])
        ff["relative_m"] = rel
        scale = .07 + .13*np.minimum(x.size[:, None, -1], y.size[None, :, -1])
        near = np.exp(-d / scale)
        layout = np.exp(-rel / (scale + .05))
        global_score = np.maximum(global_score, .75*fine + .25*near)
        local = .65*fine + .22*near + .13*layout + .045
        # Attached parts cannot use the unconstrained appearance shortcut.
        fixed = part_x & part_y
        spatial = np.exp(-d / .32)
        attached = .40*fine + .42*spatial + .18*np.exp(-rel / .34) + .045
        global_score = np.where(fixed, .50*fine + .50*spatial, global_score)
        local = np.where(fixed, attached, local)
    score = np.maximum(global_score, np.where(same, local, -1))
    score -= .13*(part_x ^ part_y)
    score = np.clip(score, 0, 1)
    if d is not None:
        raw = score.copy()
        ordered = constrain(score, x, y, parent_map, transform(x.pos, t), .56)
        ff["before_order"] = raw
        ff["order_applied"] = ordered.astype(float)
    result = report(x, y, score, .56, ff, (a, b))
    for row in result["rows"]:
        m = row["match"]
        if m and (d is None or m.get("residual_m", 0) > .25 or m["text"] < .28 or m.get("residual_m", 0) > .12 and m.get("order_applied")):
            row["status"] = "review"
    coarse_result = report(a, b, coarse, coarse_cutoff, cf)
    for row in coarse_result["rows"]:
        m = row["match"]
        if m and (d is None or m["residual_m"] > .25 or m["text"] < .28):
            row["status"] = "review"
    data = dict(schema="realsg.match.pair.v5", source=ma, target=mb,
                registration=reg, coarse=coarse_result,
                fine=result, flat=flat, ground_truth=False)
    layers = [dict(coarse=a, fine=x), dict(coarse=b, fine=y)]
    annotate(data, source, target, layers, affinities)
    patch_evidence = None
    patch_meta = None
    if patch_cache is not None:
        from .patch import build
        patch_evidence, patch_meta = build(source, target, x, y, reg,
                                           patch_cache, view_limit=patch_views,
                                           pair_limit=patch_pairs)
        data["patch"] = patch_meta
    edges = fine_candidates(x, y, score, ff, result, patch_evidence)
    return enrich(data, source, target, layers, edges, patch_evidence, patch_meta)
