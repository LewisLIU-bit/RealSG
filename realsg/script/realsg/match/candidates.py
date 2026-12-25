"""Preserve competing fine correspondences independently of the baseline winner."""
import numpy as np

MIN_PATCH_SCORE = 0.50


TOP_K = 8


def fine_candidates(x, y, scores, features, baseline, patch=None):
    cutoff = baseline["cutoff"]
    initial = {(row["source"]["id"], row["match"]["target"]["id"])
               for row in baseline["rows"] if row["match"]}
    # A sequence preference can temper but cannot erase a positive surplus.
    raw = features.get("before_order", scores)
    soft = .8 * raw + .2 * scores
    keep = np.zeros_like(soft, dtype=bool)
    for m, mask in ((soft, keep), (soft.T, keep.T)):
        order = np.argsort(-m, axis=1, kind="stable")[:, :TOP_K]
        np.put_along_axis(mask, order, True, axis=1)
    for i, j in zip(*np.nonzero(soft > cutoff)):
        old = (x.ids[i], y.ids[j]) in initial
        if not old and not keep[i, j]:
            continue
        utility = round(float(soft[i, j] - cutoff), 6)
        patch_item = patch.query([x.ids[i]], [y.ids[j]]) if patch is not None else None
        if patch_item and patch_item["support"] >= 2:
            utility = round(utility + .06 * max(0., patch_item["quality"] - .50)
                            + .04 * min(patch_item["sigma_source"], patch_item["sigma_target"]), 6)
        if utility <= 0:
            continue
        yield dict(source=["F"+x.ids[i]], target=["F"+y.ids[j]], route="fine",
                   kind="one_to_one", utility=utility, score=round(float(soft[i, j]), 6),
                   evidence="fine_assignment" if old else "fine_alternative",
                   features={k: round(float(v[i, j]), 5) for k, v in features.items()},
                   patch=patch_item,
                   change="unknown")

    if patch is not None:
        existing = set(initial)
        for source_id, target_id, item in patch.atomic_candidates(x.ids, y.ids):
            pair = (source_id.removeprefix("F"), target_id.removeprefix("F"))
            if pair in existing:
                continue
            if not item["strong"] or item["support"] < 6:
                continue
            i = x.ids.index(source_id.removeprefix("F"))
            j = y.ids.index(target_id.removeprefix("F"))
            utility = .04 * max(0., item["quality"] - MIN_PATCH_SCORE) \
                      + .04 * min(item["sigma_source"], item["sigma_target"])
            if utility <= 0:
                continue
            yield dict(source=[source_id], target=[target_id], route="fine",
                       kind="one_to_one", utility=round(utility, 6),
                       score=round(.50 + utility, 6), evidence="patch_alternative",
                       features={k: round(float(v[i, j]), 5) for k, v in features.items()},
                       patch=item, change="unknown")
