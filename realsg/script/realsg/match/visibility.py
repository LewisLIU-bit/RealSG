"""Symmetric depth evidence at the location of each object in the other scan."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import transform

SAMPLES = 96
VIEWS = 80


def samples(root, layers):
    """Get a bounded, deterministic point sample for each coarse and fine instance."""
    base = Path(root) / "construction/final"
    if not all((base / f).is_file() for f in ("source_geometry.npz", "hierarchy.npz")):
        return {}
    rng = np.random.default_rng(0)
    result = {}
    with np.load(base / "source_geometry.npz") as geometry:
        points = geometry["points"]
    with np.load(base / "hierarchy.npz") as hierarchy:
        for level, layer in layers.items():
            owners = hierarchy[level + "_owner"]
            if owners.shape != (len(points),):
                raise ValueError("Point ownership length mismatch")
            order = owners.argsort(kind="stable")
            labels = owners[order]
            for node in layer.ids:
                lo, hi = np.searchsorted(labels, [int(node), int(node) + 1])
                if hi - lo >= 16:
                    idx = rng.choice(hi - lo, min(SAMPLES, hi - lo), replace=False)
                    xyz = points[order[lo + idx]]
                    if np.isfinite(xyz).all():
                        result[level, node] = xyz
    return result


def depth_vote(camera, intrinsic, depth, tolerance):
    """-1 missing, 0 occluded, 1 same depth, 2 ray continues behind former surface."""
    h, w = depth.shape
    z = camera[:, 2]
    uv = np.rint((camera @ intrinsic.T)[:, :2] / np.maximum(z[:, None], .01)).astype(int)
    x, y = uv.T
    inside = (z > .25) & (x >= 1) & (y >= 1) & (x < w - 1) & (y < h - 1)
    result = np.full(len(z), -1, dtype=np.int8)
    k = np.flatnonzero(inside)
    if len(k):
        # A boundary pixel alone is insufficient evidence of empty space.
        u, v = x[k], y[k]
        measured = depth[v, u]
        valid = np.isfinite(measured) & (measured > .20)
        diff = measured - z[k]
        behind = np.minimum.reduce([depth[v+1, u], depth[v-1, u],
                                     depth[v, u+1], depth[v, u-1]]) > z[k] + tolerance
        vote = np.where(diff < -tolerance, 0, np.where(diff > tolerance, 2, 1))
        result[k] = np.where(valid & ((vote != 2) | behind), vote, -1)
    return result


def observe(points, other, matrix, tolerance):
    """Return fractions over object samples, requiring independent observations."""
    root = Path(other)
    source = root / "construction/final/source_manifest.json"
    if not points or not source.exists():
        return {}
    meta = json.loads(source.read_bytes())
    frames = meta["frames"]
    if (meta.get("depth_type") != "axial_z" or meta.get("length_unit") != "m"
            or not frames or not float(meta.get("depth_scale", 0)) > 0):
        return {}
    k = np.asarray(meta["intrinsics_depth"], dtype=float)
    xyz = transform(np.vstack(list(points.values())), matrix)
    count = np.zeros((len(xyz), 3), dtype=np.int16)
    starts = np.cumsum([0] + [len(v) for v in points.values()])
    seen_poses = []
    for index in np.linspace(0, len(frames)-1, min(VIEWS, len(frames)), dtype=int):
        frame = frames[index]
        pose_file, depth_file = root / frame["pose"], root / frame["depth"]
        if not pose_file.is_file() or not depth_file.is_file():
            continue
        pose = np.loadtxt(pose_file)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            continue
        signature = np.r_[pose[:3, 3], .5*pose[:3, 2]]
        if seen_poses and np.min(np.linalg.norm(np.asarray(seen_poses)-signature, axis=1)) < .05:
            continue
        with Image.open(depth_file) as image:
            depth = np.asarray(image, dtype=float) / float(meta["depth_scale"])
        if list(depth.shape) != frame["depth_shape"][:2]:
            continue
        seen_poses.append(signature)
        camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
        vote = depth_vote(camera, k, depth, tolerance)
        count += vote[:, None] == np.arange(3)
    result = {}
    for key, start, end in zip(points, starts, starts[1:]):
        occ, same, free = count[start:end].T
        def fraction(mask):
            return round(float(np.mean(mask)), 4)
        result[key] = dict(views=len(seen_poses), samples=int(end-start),
                           observed=fraction(occ + same + free >= 2),
                           occluded=fraction((occ >= 2) & (same + free == 0)),
                           surface=fraction((same >= 2) & (same >= free)),
                           clear=fraction((free >= 3) & (free > 2*same)))
    return result
