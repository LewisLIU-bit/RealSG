"""Predict observation granularity independently of physical change and identity."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .geometry import transform


def clouds(root, layers):
    """Bound memory and make the resampling independent of the other scan."""
    base = Path(root) / "construction/final"
    if not all((base / f).is_file() for f in ("source_geometry.npz", "hierarchy.npz")):
        return {}
    with np.load(base / "source_geometry.npz") as geom:
        points = geom["points"]
    output = {}
    with np.load(base / "hierarchy.npz") as owners:
        for level, layer in layers.items():
            labels = owners[level + "_owner"]
            if labels.shape != (len(points),):
                raise ValueError("Inconsistent point ownership")
            order = labels.argsort(kind="stable")
            sorted_ids = labels[order]
            result = {}
            for node in layer.ids:
                lo, hi = np.searchsorted(sorted_ids, [int(node), int(node) + 1])
                if hi - lo < 48:
                    continue
                rng = np.random.default_rng(int(node))
                index = rng.choice(hi-lo, min(4096, hi-lo), replace=False)
                pts = points[order[lo+index]]
                if np.isfinite(pts).all():
                    result[node] = pts
            output[level] = result
    return output


def coverage(left, right, radius):
    """Exclusive nearest ownership prevents counting a point in two target parts."""
    points = np.vstack(list(right.values()))
    owner = np.repeat(list(right), [len(pts) for pts in right.values()])
    tree = cKDTree(points)
    result = {}
    for i, pts in left.items():
        dist, idx = tree.query(pts, distance_upper_bound=radius)
        available = idx[np.isfinite(dist)]
        for j, n in Counter(owner[available].tolist()).items():
            if n >= 12:
                result[i, j] = n / len(pts)
    return result


def components(edges):
    adj = defaultdict(set)
    for i, j in edges:
        adj[0, i].add((1, j))
        adj[1, j].add((0, i))
    visited = set()
    for node in sorted(adj):
        if node in visited:
            continue
        stack = [node]
        group = [[], []]
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            group[u[0]].append(u[1])
            stack.extend(adj[u] - visited)
        yield tuple(sorted(nodes, key=int) for nodes in group)


def infer(left, right, radius):
    """Find compact many-to-many components with reciprocal coverage."""
    if not left or not right:
        return []
    ab = coverage(left, right, radius)
    ba = coverage(right, left, radius)
    edges = {}
    for (i, j), a in ab.items():
        b = ba.get((j, i), 0)
        if min(a, b) >= .15 and (max(a, b) >= .55 or min(a, b) >= .34):
            edges[i, j] = (a, b)
    groups = []
    for src, dst in components(edges):
        if max(len(src), len(dst)) > 6:
            continue
        links = [(i, j, *edges[i, j]) for i in src for j in dst if (i, j) in edges]
        support = [sum(a for i, j, a, b in links if i == k) for k in src]
        support += [sum(b for i, j, a, b in links if j == k) for k in dst]
        if min(support) < .55:
            continue
        if len(src) == len(dst) == 1:
            kind = "one_to_one"
        elif len(src) == 1:
            kind = "split"
        elif len(dst) == 1:
            kind = "merge"
        else:
            kind = "resegmented"
        groups.append(dict(
            kind=kind, source=src, target=dst,
            min_coverage=round(min(support), 4),
            links=[dict(source=i, target=j, source_coverage=round(a, 4),
                        target_coverage=round(b, 4)) for i, j, a, b in links]))
    return groups


def supported(left, right, radius, a, b):
    """Require the entire component to persist at a second spatial scale."""
    smaller = infer(left, right, radius * .80)
    small = {(tuple(g["source"]), tuple(g["target"])): g for g in smaller}
    ixs = [{k: i for i, k in enumerate(layer.ids)} for layer in (a, b)]
    accepted = []
    for group in infer(left, right, radius):
        repeat = small.get((tuple(group["source"]), tuple(group["target"])))
        if repeat is None:
            continue
        group["inner_coverage"] = repeat["min_coverage"]
        confidence = []
        for edge in group["links"]:
            i, j = ixs[0][edge["source"]], ixs[1][edge["target"]]
            edge["semantic"] = round(float(a.text[i] @ b.text[j]), 4)
            confidence.append(edge["semantic"])
        group["semantic_conflict"] = min(confidence) < .25
        if group["kind"] != "one_to_one" and max(confidence) < .35:
            continue
        accepted.append(group)
    return accepted


def stable(entry, group, noise):
    """A second automatic test for previously undecided, uniquely paired instances."""
    m = entry.get("match")
    if not m or group["kind"] != "one_to_one" or group["min_coverage"] < .70 or group["semantic_conflict"]:
        return False
    if entry["change_reason"] not in ("motion_deadband", "weak_identity", "weak_surface"):
        return False
    if (m["residual_m"] > min(.14, max(.08, 2.2*noise)) or m["visual"] < .80
            or m["text"] < .4 or m["shape"] < .50 or entry["margin"] < -.025
            or not m.get("same_parent", True)):
        return False
    ev = entry["change_evidence"]
    return all(ev[k] and ev[k]["surface"] >= .55 and ev[k]["clear"] <= .12
               for k in ("source_in_target", "target_in_source"))


def apply_groups(layer, groups, noise):
    """Keep the assignment immutable. Multiple fragments do not imply multiple IDs."""
    entries = {}
    for row in layer["rows"]:
        entries["source", row["source"]["id"]] = row
        if row["match"]:
            entries["target", row["match"]["target"]["id"]] = row
    for node in layer["unmatched_target"]:
        entries["target", node["id"]] = node
    for entry in entries.values():
        entry["granularity"] = "unresolved"
        entry["group_id"] = None
    accepted = []
    for group in groups:
        keys = [(side, k) for side in ("source", "target") for k in group[side]]
        # Avoid inferring one group over nodes already assigned outside that group.
        members = {id(entries[k]): entries[k] for k in keys}
        if any(id(entry) in members and k not in keys for k, entry in entries.items()):
            continue
        if group["kind"] == "one_to_one" and len(members) != 1:
            continue
        idx = len(accepted)
        accepted.append(group)
        for item in members.values():
            item["granularity"] = group["kind"]
            item["group_id"] = idx
            if item["change"] == "unknown" and stable(item, group, noise):
                item["prior_change"] = {"change": "unknown", "reason": item["change_reason"]}
                item.update(change="unchanged", change_reason="reciprocal_surface")
            elif group["kind"] != "one_to_one" and item["change"] in ("disappear", "appear"):
                item["prior_change"] = dict(change=item["change"], reason=item["change_reason"])
                item.update(change="unknown", change_reason="granularity_conflict")
    layer["groups"] = accepted
    return Counter(g["kind"] for g in accepted)


def enrich(data, source, target, layers, edges, patch_evidence=None, patch_meta=None):
    reg = data["registration"]
    noise = reg.get("median_residual_m", 0.)
    radius = float(np.clip(noise * 1.25, .035, .075))
    left, right = {}, {}
    if reg["matrix"] is not None and noise <= .10:
        left, right = clouds(source, layers[0]), clouds(target, layers[1])
    data["granularity"] = dict(radius_m=radius, counts={}, method="reciprocal_surface_v1")
    proposals = {}
    for level in ("coarse", "fine"):
        layer = data[level]
        aligned = {i: transform(v, np.asarray(reg["matrix"]))
                   for i, v in left.get(level, {}).items()}
        groups = supported(aligned, right.get(level, {}), radius, layers[0][level], layers[1][level])
        # Preserve groups before the diagnostic Hungarian assignment vetoes any.
        proposals[level] = groups
        counts = apply_groups(layer, groups, noise)
        data["granularity"]["counts"][level] = dict(counts)
        current = Counter(x["change"] for x in layer["rows"] + layer["unmatched_target"])
        base = data["changes"]["counts"][level]
        data["changes"]["counts"][level] = {k: current[k] for k in base}
    from .joint import joint
    data["joint"] = joint(data, layers, left, right, radius, edges, proposals,
                           patch_evidence, patch_meta)
    return data
