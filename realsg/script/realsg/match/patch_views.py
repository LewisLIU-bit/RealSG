"""Read measured fine mask pixels and select complementary views without model calls."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class View:
    frame: str
    path: Path
    shape: tuple
    pose: np.ndarray
    grid: tuple
    owners: np.ndarray
    counts: Counter


def grid_shape(height, width):
    scale = min(1., 896. / max(height, width))
    return tuple(max(1, round(d*scale/16)) for d in (height, width))


def patch_owners(pixel, owners, shape, grid):
    """Assign an exclusive label only on a measured, sufficiently pure patch."""
    h, w = shape
    gh, gw = grid
    if (pixel.ndim != 1 or pixel.shape != owners.shape or pixel.dtype.kind not in 'iu'
            or owners.dtype.kind not in 'iu' or (pixel < 0).any() or (pixel >= h*w).any()):
        raise ValueError("Invalid fine mask pixels")
    y, x = np.divmod(pixel.astype(np.int64), w)
    cell = (y * gh // h) * gw + x * gw // w
    total = np.bincount(cell, minlength=gh*gw)
    keep = owners > 0
    # Count support per (leaf, patch), including residuals in the denominator.
    keys, votes = np.unique(owners[keep].astype(np.int64)*(gh*gw)+cell[keep],
                            return_counts=True)
    ids, bins = np.divmod(keys, gh*gw)
    good = (votes >= 3) & (votes >= .60*total[bins])
    result = np.zeros(gh*gw, dtype=np.int64)
    result[bins[good]] = ids[good]
    return result


def distinct(a, b):
    return (np.linalg.norm(a[:3, 3]-b[:3, 3]) >= .12 or a[:3, 2] @ b[:3, 2] <= .98)


def views(root, wanted, limit):
    """Subsample the trajectory, then favor nodes lacking a second independent view."""
    root = Path(root)
    base = root / "construction"
    final = base / "final"
    frames = json.loads((final/"source_manifest.json").read_bytes())["frames"]
    frame_index = {str(row["frame_id"]): i for i, row in enumerate(frames)}
    observation_indices = set()
    observations_path = final / "fine_observations.json"
    if observations_path.is_file():
        observations = json.loads(observations_path.read_bytes())
        for object_id in wanted:
            for item in observations.get(str(object_id), []):
                index = frame_index.get(str(item.get("frame_id")))
                if index is not None:
                    observation_indices.add(index)
    uniform = set(np.linspace(0, len(frames)-1, min(len(frames), 3*limit), dtype=int).tolist())
    candidate_indices = sorted(observation_indices | uniform)
    if len(candidate_indices) > max(6*limit, 48):
        candidate_indices = [candidate_indices[i] for i in np.linspace(
            0, len(candidate_indices)-1, max(6*limit, 48), dtype=int)]
    with np.load(final/"hierarchy.npz") as h:
        partition = h["fine_owner"]
    pool = []
    wanted = sorted(int(str(x).removeprefix("F")) for x in wanted)
    for idx in candidate_indices:
        frame = frames[idx]
        # Mask numbering is the manifest ordinal, not the RGB file's frame_id.
        path = base / "masks" / "fine" / f"frame_{idx:06d}.npz"
        if not path.is_file():
            continue
        shape = tuple(frame["rgb_shape"][:2])
        grid = grid_shape(*shape)
        with np.load(path) as a:
            ids, row = a["owner"], a["source_index"]
            valid = ids != -1
            if (ids.shape != row.shape or (row < 0).any() or (row >= len(partition)).any()
                    or not np.array_equal(partition[row[valid]], ids[valid])):
                raise ValueError(f"Fine mask does not match frozen ownership: {path}")
            owners = patch_owners(a["pixel_index"], ids, shape, grid)
        counts = Counter(owners[owners > 0].tolist())
        if not counts.keys() & set(wanted):
            continue
        pose = np.loadtxt(root / frame["pose"])
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Invalid patch view pose")
        pool.append(View(str(frame["frame_id"]), root/frame["rgb"], shape, pose,
                         grid, owners, counts))
    if not pool:
        return []
    size = np.array([[v.counts[i] for i in wanted] for v in pool], dtype=float)
    quality = np.sqrt(np.minimum(size, 64))
    quality /= np.maximum(quality.max(0), 1.)
    seen = np.zeros(len(wanted))
    selected = []
    for _ in range(min(limit, len(pool))):
        gain = quality @ (1. / (1. + seen)**2)
        i = int(gain.argmax())
        if gain[i] <= 0:
            break
        selected.append(pool[i])
        seen += quality[i]
        for j, v in enumerate(pool):
            if j == i or not distinct(pool[i].pose, v.pose):
                quality[j] = 0
    return selected


def pairs(a, b, matrix=None, limit=3):
    """Rank by mask footprint and viewpoint agreement, without a static-object gate."""
    def best(views, keys):
        ranked = []
        for i, view in enumerate(views):
            counts = [view.counts[k] for k in keys]
            if sum(counts) >= 2:
                footprint = min(sum(counts), 100) * np.count_nonzero(counts)/len(keys)
                ranked.append((footprint, i))
        return sorted(ranked, reverse=True)[:max(8, limit)]

    choices = []
    left = sorted(set(k for view in a for k in view.counts))
    right = sorted(set(k for view in b for k in view.counts))
    av, bv = best(a, left), best(b, right)
    for x, i in av:
        for y, j in bv:
            score = np.sqrt(x*y)
            if matrix is not None:
                p, q = matrix @ a[i].pose, b[j].pose
                distance = np.linalg.norm(p[:3, 3]-q[:3, 3])
                score *= (1.5 + p[:3, 2] @ q[:3, 2]) / (1. + distance)
            choices.append((score, i, j))
    result = []
    for _, i, j in sorted(choices, reverse=True):
        if all(i != u and j != v for u, v in result):
            result.append((i, j))
        if len(result) == limit:
            break
    return result
