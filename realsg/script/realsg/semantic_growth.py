"""Compatibility module for filtering small region identities before coarse review."""
import numpy as np


def filter_identity(owner, semantics, *, minimum_points=300, minimum_unknown_points=500):
    """Revoke small identities into the ordinary owner=0 pool; preserve all rows."""
    owner = np.asarray(owner)
    if owner.ndim != 1 or owner.dtype.kind not in "iu" or np.any(owner < 0):
        raise ValueError("Expected nonnegative integer source ownership")
    if minimum_points < 1 or minimum_unknown_points < minimum_points:
        raise ValueError("Invalid minimum identity support")
    ids, counts = np.unique(owner[owner > 0], return_counts=True)
    if {str(int(i)) for i in ids} != set(semantics):
        raise ValueError("Semantics must cover exactly the positive owner IDs")
    result = owner.copy()
    for rid, count in zip(ids, counts):
        name = str(semantics[str(int(rid))].get("name") or "unknown").strip().casefold()
        unknown = name in {"unknown", "unresolved", "none", "null", ""}
        if count < minimum_points or (unknown and count < minimum_unknown_points):
            result[owner == rid] = 0
    return result
