"""Changes are directional predictions, orthogonal to association review status."""
from collections import Counter
import re
import numpy as np

from .visibility import observe, samples

STATES = ("unchanged", "appear", "disappear", "moved", "unknown")


def unreliable(names):
    return any(re.search(r"\b(mirrors?|glazing|glass panels?|windows?)\b", n, re.I)
               for n in names)


def one_sided(evidence, candidate, side):
    if not evidence or evidence["observed"] < .50:
        return "unknown", "insufficient_views"
    if evidence["occluded"] >= .35:
        return "unknown", "occluded"
    if evidence["surface"] >= .15:
        return "unknown", "surface_remains"
    if evidence["clear"] < .60:
        return "unknown", "weak_free_space"
    if candidate >= .58:
        return "unknown", "possible_counterpart"
    return ("disappear" if side == "source" else "appear"), "verified_free_space"


def paired(row, left, right, noise, size):
    """Require reliable identity and a displacement beyond alignment / sampling error."""
    link = row["match"]
    if row["margin"] < .015 or link["text"] < .28 or link["visual"] < .75:
        return "unknown", "weak_identity"
    displacement = link.get("residual_m")
    if displacement is None:
        return "unknown", "no_alignment"
    still = max(.055, 1.6*noise, min(.14, .10*size))
    moved = max(.15, 2.8*noise, .20*size)
    if not left or not right or min(left["observed"], right["observed"]) < .25:
        return "unknown", "insufficient_views"
    if displacement <= still:
        if max(left["clear"], right["clear"]) >= .40:
            return "unknown", "conflicting_geometry"
        if min(left["surface"], right["surface"]) >= .25:
            return "unchanged", "stable_surface"
        return "unknown", "weak_surface"
    if displacement >= moved:
        if link["visual"] < .82 or link["text"] < .5 or link["shape"] < .40:
            return "unknown", "weak_identity"
        if max(left["clear"], right["clear"]) >= .35 and min(left["surface"], right["surface"]) < .40:
            return "moved", "displaced_and_vacated"
        return "unknown", "unconfirmed_displacement"
    return "unknown", "motion_deadband"


def annotate(data, source, target, layers, affinities):
    reg = data["registration"]
    noise = reg.get("median_residual_m", 0.)
    tolerance = max(.07, 1.8*noise)
    valid = reg["matrix"] is not None and noise <= .10
    left, right = {}, {}
    if valid:
        matrix = np.asarray(reg["matrix"])
        left = observe(samples(source, layers[0]), target, matrix, tolerance)
        right = observe(samples(target, layers[1]), source, np.linalg.inv(matrix), tolerance)
    summary = {}
    for level in ("coarse", "fine", "flat"):
        key = "fine" if level == "flat" else level
        a, b = layers[0][key], layers[1][key]
        scores = affinities[key]
        indices = [{v: i for i, v in enumerate(layer.ids)} for layer in (a, b)]
        counts = Counter()
        block = data[level]

        def record(entry, src, dst):
            l, r = left.get((key, src)), right.get((key, dst))
            candidate = None
            if not valid:
                label, reason = "unknown", "no_alignment"
            elif src is not None and dst is not None:
                size = min(a.size[indices[0][src], -1], b.size[indices[1][dst], -1])
                label, reason = paired(entry, l, r, noise, size)
            else:
                is_source = src is not None
                candidates = scores[indices[0][src]] if is_source else scores[:, indices[1][dst]]
                candidate = round(float(candidates.max()), 5)
                label, reason = one_sided(l if is_source else r, candidate,
                                          "source" if is_source else "target")
            # Transmissive / reflective surfaces may show spurious depth behind them.
            names = [entry.get("source", entry)["name"]]
            if entry.get("match"):
                names.append(entry["match"]["target"]["name"])
            if label != "unknown" and unreliable(names):
                label, reason = "unknown", "unreliable_depth"
            entry.update(change=label, change_reason=reason,
                         change_evidence=dict(source_in_target=l, target_in_source=r,
                                              best_opposite_affinity=candidate))
            counts[label] += 1

        for row in block["rows"]:
            link = row["match"]
            record(row, row["source"]["id"], link["target"]["id"] if link else None)
        for node in block["unmatched_target"]:
            record(node, None, node["id"])
        summary[level] = {k: counts[k] for k in STATES}
    data["changes"] = dict(direction="source_to_target", counts=summary,
                           depth_tolerance_m=tolerance, method="bidirectional_rgbd_v1")
    return data


def change_index(data):
    """Attach a single event to both local IDs and preserve one-sided observations."""
    out = dict(schema="realsg.changes.v3", source=data["source"]["scan"],
               target=data["target"]["scan"], ground_truth=False,
               direction=data["changes"]["direction"], levels={})
    for key in ("coarse", "fine", "flat"):
        layer = data[key]
        events = []
        by_side = {"source": {}, "target": {}}
        for entry in layer["rows"] + layer["unmatched_target"]:
            if "source" in entry:
                src = entry["source"]
                dst = entry["match"]["target"] if entry["match"] else None
            else:
                src, dst = None, entry
            event = dict(change=entry["change"], reason=entry["change_reason"],
                         evidence=entry["change_evidence"])
            if "granularity" in entry:
                event.update(granularity=entry["granularity"], group_id=entry["group_id"])
                if "prior_change" in entry:
                    event["prior_change"] = entry["prior_change"]
            for side, node in (("source", src), ("target", dst)):
                event[side] = node["id"] if node else None
                if node:
                    by_side[side][node["id"]] = dict(event=len(events), change=entry["change"])
                    if "granularity" in event:
                        by_side[side][node["id"]].update(granularity=event["granularity"], group_id=event["group_id"])
            events.append(event)
        out["levels"][key] = dict(events=events, by_id=by_side,
                                  counts=data["changes"]["counts"][key], groups=layer.get("groups", []))
    out["joint"] = data["joint"]
    return out
