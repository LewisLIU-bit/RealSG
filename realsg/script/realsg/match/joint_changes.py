"""Re-evaluate selected supports using depth votes from the original two scans."""
from collections import Counter

import numpy as np

from .changes import paired, unreliable
from .geometry import transform
from .granularity import stable


def cardinality(a, b):
    if len(a) == 1:
        return "one_to_one" if len(b) == 1 else "split"
    return "merge" if len(b) == 1 else "resegmented"


def _observations(data):
    left, right, rows = {}, {}, {}
    for row in data["fine"]["rows"]:
        i = "F"+row["source"]["id"]
        left[i] = row["change_evidence"]["source_in_target"]
        if row["match"]:
            j = "F"+row["match"]["target"]["id"]
            right[j] = row["change_evidence"]["target_in_source"]
            rows[i, j] = row
    for node in data["fine"]["unmatched_target"]:
        right["F"+node["id"]] = node["change_evidence"]["target_in_source"]
    return (left, right), rows


def _union(keys, nodes, fine, observations):
    ids = [nodes[k]["index"] for k in keys]
    weights = fine.mass[ids]
    center = np.average(fine.pos[ids], weights=weights, axis=0)
    evidence = [observations.get(k) for k in keys]
    if not all(evidence):
        return center, None
    stats = {k: round(float(np.average([v[k] for v in evidence], weights=weights)), 5)
             for k in ("observed", "surface", "clear", "occluded")}
    stats.update(min_surface=min(v["surface"] for v in evidence),
                 max_clear=max(v["clear"] for v in evidence),
                 min_observed=min(v["observed"] for v in evidence))
    return center, stats


def _group(event, leaves, nodes, layers, observations, reg):
    # Surface union candidates are generated only around the static room transform.
    # They can establish stability, never motion of an individual component.
    (a, l), (b, r) = [_union(keys, cat, layer["fine"], obs)
                      for keys, cat, layer, obs in zip(leaves, nodes, layers, observations)]
    residual = float(np.linalg.norm(transform(a, np.asarray(reg["matrix"])) - b))
    event["change_evidence"] = dict(source_in_target=l, target_in_source=r,
                                    residual_m=round(residual, 5))
    if not l or not r or min(l["min_observed"], r["min_observed"]) < .25:
        return "unknown", "insufficient_views"
    if event["global_margin"] < .015 or event["text"] < .40 or event["visual"] < .80:
        return "unknown", "weak_identity"
    if event["coverage"] < .70 or event["inner_coverage"] < .55:
        return "unknown", "weak_surface"
    if residual > min(.14, max(.08, 2.2*reg["median_residual_m"])):
        return "unknown", "unconfirmed_displacement"
    if max(l["max_clear"], r["max_clear"]) >= .40 or max(l["clear"], r["clear"]) >= .20:
        return "unknown", "conflicting_geometry"
    if min(l["min_surface"], r["min_surface"]) < .25 or min(l["surface"], r["surface"]) < .50:
        return "unknown", "weak_surface"
    return "unchanged", "stable_union"


def annotate_selected(data, selected, catalogues, layers):
    observations, prior = _observations(data)
    reg = data["registration"]
    noise = reg.get("median_residual_m", 0.)
    for e in selected:
        a, b = leaves = e["support"]["source"], e["support"]["target"]
        names = [cat[k]["name"] for side, cat in zip(("source", "target"), catalogues)
                 for k in e[side]+e["support"][side]]
        if reg["matrix"] is None or noise > .10:
            label, reason = "unknown", "no_alignment"
        elif unreliable(names):
            label, reason = "unknown", "unreliable_depth"
        elif e["evidence"] == "surface_union":
            label, reason = _group(e, leaves, catalogues, layers, observations, reg)
        else:
            i, j = a[0], b[0]
            l, r = observations[0].get(i), observations[1].get(j)
            e["change_evidence"] = dict(source_in_target=l, target_in_source=r)
            size = min(layer["fine"].size[cat[k]["index"], -1]
                       for layer, cat, k in zip(layers, catalogues, (i, j)))
            features = dict(e.get("features", {}))
            patch = e.get("patch") or {}
            features.setdefault("text", patch.get("quality", 0.0))
            features.setdefault("visual", patch.get("quality", 0.0))
            features.setdefault("shape", 0.0)
            check = dict(match=features, margin=e["global_margin"],
                         change_evidence=e["change_evidence"])
            label, reason = paired(check, l, r, noise, size)
            # Reuse the baseline reciprocal test only on the identical pair.
            row = prior.get((i, j))
            if (label == "unknown" and row and row["group_id"] is not None
                    and e["global_margin"] >= .015):
                group = data["fine"]["groups"][row["group_id"]]
                if stable(dict(check, change_reason=reason), group, noise):
                    label, reason = "unchanged", "reciprocal_surface"
        e.update(change=label, change_reason=reason)
    return dict(Counter(e["change"] for e in selected))
