"""Select disjoint cross-resolution correspondences over fine-node supports."""
from collections import Counter, defaultdict

import numpy as np

from .assignment import select, supports
from .candidates import TOP_K
from .joint_changes import annotate_selected, cardinality
from .geometry import transform
from .granularity import coverage

SIDES = ("source", "target")


def catalogue(layers):
    coarse, fine = layers["coarse"], layers["fine"]
    nodes = {}
    for key, layer in layers.items():
        for i, node in enumerate(layer.ids):
            k = key[0].upper() + node
            nodes[k] = dict(name=layer.names[i], leaves=[], index=i, level=key)
    for i, fid in enumerate(fine.ids):
        kid = "F" + fid
        pid = "C" + coarse.ids[fine.parent[i]]
        nodes[kid].update(leaves=[kid], parent=pid)
        nodes[pid]["leaves"].append(kid)
    return nodes


def surfaces(a, b, radius):
    if not a or not b:
        return {}
    return {("F"+i, "F"+j): v for (i, j), v in coverage(a, b, radius).items()}


def propose(ab, ba, catalogues, layers):
    """Build stars whose arms may be a whole assembly or individual parts."""
    choices = set()
    for reverse in (False, True):
        left, right = catalogues[::(-1 if reverse else 1)]
        forward, backward = (ba, ab) if reverse else (ab, ba)
        right_parts = defaultdict(set)
        for i, j in forward:
            if (j, i) in backward:
                right_parts[i].update((j, right[j]["parent"]))
        for k, node in left.items():
            src = node["leaves"]
            if not src or len(src) > 12 or (k.startswith("C") and len(src) == 1):
                continue
            candidates = set().union(*(right_parts[i] for i in src))
            masses = {i: layers[int(reverse)]["fine"].mass[left[i]["index"]] for i in src}
            total = sum(masses.values())
            arms = []
            for j in sorted(candidates):
                dst = right[j]["leaves"]
                if not dst or len(dst) > 12 or (j.startswith("C") and len(dst) == 1):
                    continue
                contribution = sum(masses[i]*sum(forward.get((i, f), 0) for f in dst)
                                   for i in src) / total
                precision = min(sum(backward.get((f, i), 0) for i in src) for f in dst)
                if precision < .53 or contribution < .10:
                    continue
                arms.append((j, contribution, precision))
                if contribution >= .52:
                    choices.add(((j,), (k,)) if reverse else ((k,), (j,)))
            # Explore both compact parent representations and fully expanded parts.
            for compact in (True, False):
                used, group = set(), []
                for j, _, _ in sorted(arms, key=lambda x: (x[0][0] != ("C" if compact else "F"), -x[1])):
                    leaves = set(right[j]["leaves"])
                    if not used.intersection(leaves):
                        group.append(j)
                        used.update(leaves)
                if 2 <= len(group) <= 6:
                    group = tuple(sorted(group))
                    choices.add((group, (k,)) if reverse else ((k,), group))
    return choices


def joint(data, layers, left, right, radius, edges, proposals,
          patch_evidence=None, patch_meta=None):
    catalogues = list(map(catalogue, layers))
    sources, targets = catalogues
    candidates = {(tuple(e["source"]), tuple(e["target"])): e for e in edges}
    moving = {("F"+row["source"]["id"], "F"+row["match"]["target"]["id"])
              for row in data["fine"]["rows"] if row["match"] and row["change"] == "moved"}
    reg = data["registration"]
    active = bool(left.get("fine") and right.get("fine") and reg["matrix"] is not None)
    if active:
        a = {i: transform(x, np.asarray(reg["matrix"])) for i, x in left["fine"].items()}
        b = right["fine"]
        ab, ba = surfaces(a, b, radius), surfaces(b, a, radius)
        small_ab, small_ba = surfaces(a, b, .8*radius), surfaces(b, a, .8*radius)
        choices = propose(ab, ba, catalogues, layers)
        # Same-level many-to-many hypotheses compete in the same optimization.
        for prefix, level in (("C", "coarse"), ("F", "fine")):
            for g in proposals[level]:
                choices.add(tuple(tuple(prefix+i for i in g[side]) for side in SIDES))
        for src, dst in sorted(choices):
            x, y = supports(sources, src), supports(targets, dst)
            if not x or not y or len(x) > 12 or len(y) > 12:
                continue
            if len(src) == len(dst) == 1 and src[0][0] == dst[0][0] == "F":
                continue
            # Never swallow a credible moving child into a static aggregate.
            if any(i in x or j in y for i, j in moving):
                continue
            # Every covered child must independently support the proposed union.
            def minimum(fwd, rev):
                return min([sum(fwd.get((i, j), 0) for j in y) for i in x] +
                           [sum(rev.get((j, i), 0) for i in x) for j in y])
            outer, inner = minimum(ab, ba), minimum(small_ab, small_ba)
            if outer < .60 or inner < .48:
                continue
            # Do not count a parent with identical leaf support as a resolution change.
            if any(k.startswith("C") and len(nodes[k]["leaves"]) == 1
                   for nodes, ks in zip(catalogues, (src, dst)) for k in ks):
                continue
            def feature(i, j, key):
                l, r = sources[i], targets[j]
                return float(getattr(layers[0][l["level"]], key)[l["index"]] @
                             getattr(layers[1][r["level"]], key)[r["index"]])
            sim = np.array([[feature(i, j, "text") for j in dst] for i in src])
            text = float((sim.max(0).mean()+sim.max(1).mean())*.5)
            visual = max(feature(i, j, "visual") for i in src for j in dst)
            if text < .39 or visual < .78 or min(sim.max(0).min(), sim.max(1).min()) < .18:
                continue
            score = .45*outer + .20*inner + .25*text + .10*visual
            patch_item = patch_evidence.query(x, y) if patch_evidence is not None else None
            if patch_item and patch_item["support"] >= 2:
                # OASIS-Map's confidence/proportion pair is an additional
                # identity signal. Geometry remains the dominant gate.
                patch_strength = patch_item["quality"] * min(
                    1.0, 4.0 * min(patch_item["sigma_source"], patch_item["sigma_target"]))
                score += .12 * max(0.0, patch_strength - .35)
            if score < .65:
                continue
            kind = cardinality(src, dst)
            codes = {i[0] for i in src+dst}
            route = ("mixed" if len({i[0] for i in src}) > 1 or len({j[0] for j in dst}) > 1
                     else "cross" if len(codes) == 2 else "coarse" if "C" in codes else "fine")
            # Compare alternative groupings on identical leaf support. Prefer
            # detailed links when several strong ones explain the same surface.
            utility = (score-.56)*min(2., 1+.15*(len(x)+len(y)-2))
            candidates[src, dst] = dict(
                source=list(src), target=list(dst), kind=kind, route=route,
                score=round(score, 5), utility=round(utility, 6),
                change="unknown", evidence="surface_union",
                coverage=round(outer, 4), inner_coverage=round(inner, 4),
                text=round(text, 4), visual=round(visual, 4), patch=patch_item)
    for event in candidates.values():
        support = {side: sorted(supports(cat, event[side]))
                   for side, cat in zip(SIDES, catalogues)}
        event["support"] = support
        event["node_kind"] = event["kind"]
        event["kind"] = cardinality(support["source"], support["target"])
        event["support_kind"] = event["kind"]
        event["association"] = "group_only" if event["evidence"] == "surface_union" else "instance_candidate"
    selected = select(list(candidates.values()), catalogues)
    change_counts = annotate_selected(data, selected, catalogues, layers)
    index = {}
    for side, nodes in zip(SIDES, catalogues):
        used = {}
        for idx, item in enumerate(selected):
            for f in supports(nodes, item[side]):
                if f in used:
                    raise RuntimeError("Overlapping joint events")
                used[f] = idx
        index[side] = {}
        for k, node in nodes.items():
            hits = sorted({used[f] for f in node["leaves"] if f in used})
            direct = any(k in selected[i][side] for i in hits)
            index[side][k] = dict(name=node["name"], leaves=node["leaves"], events=hits,
                                  role="direct" if direct else "context" if hits else "unresolved")
    # Save the competing explanations and the actual selected edges blocking each.
    rejected = []
    chosen = {id(e) for e in selected}
    for candidate in candidates.values():
        if id(candidate) in chosen:
            continue
        blockers = {i for side in SIDES for k in candidate[side]
                    for i in index[side][k]["events"]}
        rejected.append(dict(candidate, conflicts=sorted(blockers)))
    return dict(schema="realsg.match.joint.v2", alternatives=rejected, ground_truth=False,
                source=data["source"]["scan"], target=data["target"]["scan"],
                mode="joint" if active else "fine_fallback", events=selected, by_id=index,
                top_k=TOP_K, change_counts=change_counts, patch=patch_meta,
                counts=dict(Counter(e["route"] for e in selected)),
                candidate_counts=dict(Counter(e["route"] for e in candidates.values())))
