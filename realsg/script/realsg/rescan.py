"""Read Princeton ReScan sensor streams. No reconstruction or label files."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import ctypes
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import cv2
import numpy as np

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from .deployment import installed_path
from .native_inputs import event, progress, valid_pose, write_frame, write_info

TABLE_SHA = 'a0b31d551278e9f5e9793b43dff1fca35ea57e90233ce00694588c4d6f9f8c9e'
CODE = Path(__file__).with_suffix('.cpp')


def sources(video):
    video = Path(video).resolve(strict=True)
    match = re.fullmatch(r'(scene_[a-m])_[0-9]+', video.stem)
    if (not match or video.suffix != '.h264' or video.parent.name != 'color'
            or video.parent.parent.name != match[1]):
        raise ValueError('Expected ReScan scene_X/color/scene_X_N.h264')
    depth = video.parent.parent / 'depth' / (video.stem + '.depth')
    if not depth.is_file():
        raise FileNotFoundError(depth)
    return video, depth


def _decoder():
    table = installed_path('rescan_shift_table', Path.home() / 'datasets/realsg_rescan/uplinksimple_shift2depth.h')
    data = table.read_bytes()
    if hashlib.sha256(data).hexdigest() != TABLE_SHA:
        raise ValueError('Expected the pinned ScanNet ScannerApp depth2pgm shift table')
    text = data.split(b'table[] = {', 1)[1].split(b'};', 1)[0]
    mm = np.array([int(x) for x in text.split(b',') if x.strip()], np.uint16)
    if len(mm) < 2 or mm[-1] != 9729:
        raise ValueError('Invalid shift lookup table')
    with tempfile.TemporaryDirectory(prefix='realsg_rescan_') as tmp:
        so = Path(tmp)/'depth.so'
        subprocess.run(['g++', '-std=c++11', '-O3', '-shared', '-fPIC', str(CODE), '-o', str(so)], check=True)
        fn = ctypes.CDLL(str(so)).unpack_shifts
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                       ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_int
    return fn, mm


class DepthStream:
    def __init__(self, path):
        self.fn, self.mm = _decoder()
        self.records = []
        self.stream = Path(path).open('rb')
        try:
            size = os.fstat(self.stream.fileno()).st_size
            while True:
                off = self.stream.tell()
                # The capture app appends two arrays of little-endian doubles.
                # Some public releases contain one timestamp pair more or less.
                remain = size - off
                if remain % 16 == 0 and abs(remain//16 - len(self.records)) <= 1:
                    break
                head = self.stream.read(4)
                if len(head) != 4:
                    raise ValueError('Missing ReScan depth timestamp trailer')
                length, = struct.unpack('<I', head)
                if not 0 < length <= min(640*480*2, remain-4):
                    raise ValueError('Invalid ReScan depth record length')
                self.records.append((off+4, length))
                self.stream.seek(length, 1)
            self.times = np.frombuffer(self.stream.read(), '<f8').reshape(2, -1)
            if (len(self.records) < 2 or not np.isfinite(self.times).all()
                    or not np.all(np.diff(self.times, axis=1) > 0)):
                raise ValueError('Invalid ReScan timestamps')
        except BaseException:
            self.stream.close()
            raise

    def close(self):
        self.stream.close()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        offset, n = self.records[index]
        self.stream.seek(offset)
        buf = self.stream.read(n)
        depth = np.empty((480, 640), dtype=np.uint16)
        if len(buf) != n or self.fn(buf, n, depth.ctypes.data, depth.size,
                                   self.mm.ctypes.data, self.mm.size) != 0:
            raise ValueError(f'Corrupt ReScan depth record {index}')
        return depth


def _frames(video, count, indices):
    """Read raw H.264 in display order. The video has no usable PTS."""
    cap = cv2.VideoCapture(str(video))
    selected = set(indices)
    try:
        for i in range(count):
            if not cap.grab():
                raise ValueError(f'ReScan RGB stream ended at {i}, expected {count}')
            if i in selected:
                ok, bgr = cap.retrieve()
                if not ok or bgr.shape != (968, 1296, 3):
                    raise ValueError(f'Invalid ReScan color frame {i}')
                yield i, bgr
        if cap.grab():
            raise ValueError('More ReScan color frames than depth records')
    finally:
        cap.release()


def _calibrate(video, depths, count):
    """Fit the projection of depth discontinuities to RGB edges, holding out entire frames."""
    rng = np.random.default_rng(42)
    fields, samples = [], []
    for i, bgr in _frames(video, len(depths), np.linspace(5, count-6, 68, dtype=int)):
        z = depths[i].astype(np.float32) / 1000
        near = cv2.erode(z, None)
        far = cv2.dilate(z, None)
        y, x = np.nonzero((z > .4) & (z < 5) & (far > z+.15) & (near >= z-.065))
        ok = (y > 15) & (y < 465) & (x > 15) & (x < 625)
        x, y = x[ok], y[ok]
        if len(x) < 30:
            continue
        pick = rng.choice(len(x), min(len(x), 380), replace=False)
        x, y = x[pick], y[pick]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.2), 32, 80)
        samples.append((np.full(len(x), len(fields)), x-319.5, y-239.5, 1./z[y, x].astype(float)))
        fields.append(cv2.distanceTransform(255-edges, cv2.DIST_L2, 5))
    if len(fields) < 25:
        raise ValueError('Insufficient ReScan depth edges for calibration')
    dist = np.stack(fields)
    del fields
    k, x, y, iz = map(np.concatenate, zip(*samples))
    train = k % 5 != 0

    def errors(v):
        a, b, ox, oy, dx, dy, roll, radial = v
        u, w = x*a-y*roll, y*b+x*roll
        s = 1 + radial*(u*u+w*w)/1170**2
        u = (u*s+ox+dx*iz+647.5).clip(0, 1294)
        w = (w*s+oy+dy*iz+483.5).clip(0, 966)
        ix, iy = u.astype(int), w.astype(int)
        fx, fy = u-ix, w-iy
        return ((1-fx)*((1-fy)*dist[k, iy, ix]+fy*dist[k, iy+1, ix])
                + fx*((1-fy)*dist[k, iy, ix+1]+fy*dist[k, iy+1, ix+1]))

    prior = np.array([2.05, 2.05, 0., 0., 0., 0., 0., .03])
    bounds = ([1.85, 1.85, -60, -60, -75, -40, -.07, -.15],
              [2.25, 2.25, 60, 60, 75, 40, .07, .15])
    candidates = []
    for dx in (0, 44, -44):
        initial = prior.copy()
        initial[4] = dx
        v = initial
        def residual(params):
            reg = (params-initial)/[.06, .06, 22, 22, 20, 12, .03, .04]
            return np.r_[errors(params)[train], reg*24]
        for scale in (20., 8., 4.):
            v = least_squares(residual, v, loss='cauchy', f_scale=scale, x_scale='jac',
                              max_nfev=50, bounds=bounds).x
        candidates.append(v)
    fit = min(candidates, key=lambda v: np.median(errors(v)[train]))
    before, after = [float(np.median(errors(v)[~train])) for v in (prior, fit)]
    if not (after < 7 and after < before*.8):
        raise ValueError(f'ReScan held-out edge alignment failed: {before:.2f} -> {after:.2f}px')
    # The edge fit determines relative magnification, not absolute focal length.
    # Use the device-family focal prior measured on the D0 RGB sequence.
    focal = 1170 / np.mean(fit[:2])
    K = np.array([[focal, 0., 319.5], [0., focal, 239.5], [0., 0., 1.]])
    report = dict(projection=dict(zip('a b ox oy dx dy roll radial'.split(), fit.tolist())),
                  rgb_focal_prior_px=1170, depth_focal_estimate_px=float(focal),
                  held_out_samples=int((~train).sum()), median_edge_before_px=before,
                  median_edge_after_px=after, shift_table_sha256=TABLE_SHA)
    return fit, K, report


class Registration:
    """Rectify color to a virtual pinhole and project depth to its optical center."""
    def __init__(self, fit):
        a, b, ox, oy, dx, dy, roll, radial = fit
        self.maps = {}
        for scale in (2, 1):
            y, x = np.indices((480*scale, 640*scale), dtype=np.float32)
            x, y = (x+.5)/scale-320, (y+.5)/scale-240
            u, v = a*x-roll*y, b*y+roll*x
            s = 1 + radial*(u*u+v*v)/1170**2
            self.maps[scale] = cv2.convertMaps((u*s+647.5+ox).astype('f'),
                                                (v*s+483.5+oy).astype('f'), cv2.CV_16SC2)
        # Invert the fitted RGB projection Jacobian at each depth pixel.
        # This accounts for the baseline shift in distorted sensor coordinates.
        r = 2*radial/1170**2
        q = r*(u*dx+v*dy)/(s+r*(u*u+v*v))
        du, dv = (dx-u*q)/s, (dy-v*q)/s
        self.tx = ((b*du+roll*dv)*1000/(a*b+roll**2)).astype('f')
        self.ty = ((a*dv-roll*du)*1000/(a*b+roll**2)).astype('f')
        self.y, self.x = np.indices((480, 640), dtype=np.int32)

    def color(self, bgr, scale):
        return cv2.remap(bgr, *self.maps[scale], cv2.INTER_LINEAR)

    def depth(self, z):
        inv = 1./np.maximum(z.astype('f'), 1.)
        x = self.x + np.rint(self.tx*inv).astype(np.int32)
        y = self.y + np.rint(self.ty*inv).astype(np.int32)
        keep = (z > 0) & (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
        out = np.full_like(z, 65535)
        np.minimum.at(out.ravel(), (y*640+x)[keep], z[keep])
        out[out == 65535] = 0
        return out


def _rgbd(o, gray, depth):
    color = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
    z = cv2.resize(depth, (320, 240), interpolation=cv2.INTER_NEAREST)
    z[z > 6000] = 0
    return o.t.geometry.RGBDImage(o.t.geometry.Image(cv2.cvtColor(color, cv2.COLOR_GRAY2RGB)),
                                  o.t.geometry.Image(z))


def _angle(t):
    return np.arccos(np.clip((np.trace(t[:3, :3])-1)*.5, -1., 1.))


def _motion(o, src, dst, intr, seed):
    try:
        result = o.t.pipelines.odometry.rgbd_odometry_multi_scale(
            src, dst, intr, init_source_to_target=o.core.Tensor(seed), depth_scale=1000., depth_max=6.)
    except RuntimeError as exc:
        if 'singular' in str(exc).lower():
            return None
        raise
    m = result.transformation.numpy().copy()
    if not valid_pose(m) or not np.isfinite([result.fitness, result.inlier_rmse]).all():
        return None
    return m, result.fitness, result.inlier_rmse


def _flow(src, dst, depth, K):
    """Estimate motion from forward/backward optical flow on measured 3-D points."""
    points = cv2.goodFeaturesToTrack(src, 320, .006, 9, mask=(depth > 0).astype('uint8'))
    if points is None or len(points) < 18:
        return None
    next_uv, good, _ = cv2.calcOpticalFlowPyrLK(src, dst, points, None)
    rev, back, _ = cv2.calcOpticalFlowPyrLK(dst, src, next_uv, None)
    valid = ((good & back).ravel() > 0) & (np.linalg.norm((rev-points)[:, 0], axis=1) < 1.)
    uv = points[valid, 0]
    tracked = next_uv[valid, 0].astype(float)
    if len(uv) < 18:
        return None
    x, y = uv.astype(int).T
    z = depth[y, x]*.001
    xyz = np.column_stack(((uv-K[:2, 2])/K[0, 0], np.ones(len(z)))) * z[:, None]
    ok, rot, trans, inliers = cv2.solvePnPRansac(xyz, tracked, K, None, iterationsCount=60,
                                                  reprojectionError=2., flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(inliers) < max(16, .45*len(xyz)):
        return None
    ids = inliers.ravel()
    rot, trans = cv2.solvePnPRefineLM(xyz[ids], tracked[ids], K, None, rot, trans)
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(rot)[0]
    pose[:3, 3] = trans.ravel()
    if _angle(pose) > .18 or np.linalg.norm(trans) > .22:
        return None
    def residual(m):
        proj = (xyz[ids] @ m[:3, :3].T + m[:3, 3]) @ K.T
        return np.median(np.linalg.norm(proj[:, :2]/proj[:, 2:] - tracked[ids], axis=1))
    return pose, residual


class TrackingLost(ValueError):
    pass


def _track(o, video, depths, count, reg, intr, step):
    K = intr.numpy().copy()
    K[:2] *= 2
    K[:2, 2] += .5
    poses, keys, scores = [], {}, []
    flow_used = 0
    prev = np.eye(4)
    ids = list(range(0, count, step))
    last = None
    for j, (i, bgr) in enumerate(_frames(video, len(depths), ids)):
        depth = reg.depth(depths[i])
        gray = cv2.cvtColor(reg.color(bgr, 1), cv2.COLOR_BGR2GRAY)
        current = _rgbd(o, gray, depth)
        if last is None:
            poses.append(np.eye(4))  # scan-local origin
        else:
            flow = _flow(last_gray, gray, last_depth, K)
            for seed in (flow[0] if flow else prev, np.eye(4)):
                result = _motion(o, last, current, intr, seed)
                if result is not None:
                    m, fitness, error = result
                    if (fitness >= .18 and error < .012 and _angle(m) < .18
                            and np.linalg.norm(m[:3, 3]) < .22):
                        break
            else:
                if flow is None or flow[1](flow[0]) > 1.:
                    raise TrackingLost(f'ReScan tracking lost at raw frame {i}: {result}')
                m, fitness = flow[0], 0.
            if flow is not None and (fitness == 0 or flow[1](m) > flow[1](flow[0]) + .65):
                m = flow[0]
                flow_used += 1
            prev = m
            poses.append(poses[-1] @ np.linalg.inv(m))
            scores.append(fitness)
        if i % 24 == 0 or j == len(ids)-1:
            keys[j] = (gray, depth, current)
        last, last_gray, last_depth = current, gray, depth
        if j % 250 == 0:
            event('tracking', raw_index=i, total=count, stride=step)
    if np.median(scores) < .42:
        raise TrackingLost('Low median odometry fitness')
    return ids, np.stack(poses), keys, dict(stride=step, flow_used=flow_used, median_fitness=float(np.median(scores)),
                                          min_fitness=float(min(scores)), tracked=len(poses))


def _features(sift, gray, depth, K):
    kp, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        return None
    uv = np.array([p.pt for p in kp])
    x, y = np.rint(uv).astype(int).T
    z = depth[y, x]*.001
    keep = (z > .35) & (z < 5.5)
    if keep.sum() < 12:
        return None
    xyz = np.column_stack(((uv-K[:2, 2])/K[0, 0], np.ones(len(z)))) * z[:, None]
    desc = desc[keep]
    desc = np.sqrt(desc / np.maximum(1., desc.sum(axis=1, keepdims=True)))
    return uv[keep], xyz[keep], desc


def _retrieval(features):
    """Retrieve non-adjacent views with a scan-local visual word dictionary."""
    desc = [None if f is None else f[2] for f in features]
    if not any(v is not None for v in desc):
        raise TrackingLost('No depth-supported visual features')
    rng = np.random.default_rng(0)
    d = np.vstack([v for v in desc if v is not None])
    dictionary = d[rng.choice(len(d), min(len(d), 8192), replace=False)]
    quant = cv2.flann_Index(dictionary, dict(algorithm=1, trees=4))
    words = np.zeros((len(desc), len(dictionary)), np.float32)
    for i, v in enumerate(desc):
        if v is not None:
            ids, _ = quant.knnSearch(v, 1, params=dict(checks=24))
            words[i, ids.ravel()] = 1.
    words *= np.log((len(desc)+1)/(words.sum(axis=0)+1))
    words /= np.maximum(1., np.linalg.norm(words, axis=1, keepdims=True))
    scores = words @ words.T
    for j in range(12, len(desc)):
        for i in np.argsort(-scores[j, :j-11])[:12]:
            yield int(i), j


def _constraint(first, second, K, extended):
    """Ratio test, metric PnP RANSAC, then independent target-depth verification."""
    if first is None or second is None:
        return None
    _, xyz, a = first
    uv, dst, b = second
    ratio = .80 if extended else .74
    pairs = [(m.queryIdx, m.trainIdx) for m, n in cv2.BFMatcher().knnMatch(a, b, k=2)
             if m.distance < ratio*n.distance]
    if len(pairs) < 12:
        return None
    i, j = np.array(pairs).T
    ok, r, t, mask = cv2.solvePnPRansac(xyz[i], uv[j], K, None, iterationsCount=200 if extended else 100,
                                        reprojectionError=4. if extended else 3., flags=cv2.SOLVEPNP_EPNP)
    minimum, fraction, spread = (8, .16, 20) if extended else (12, .45, 26)
    if not ok or len(mask) < minimum:
        return None
    m = np.eye(4)
    m[:3, :3] = cv2.Rodrigues(r)[0]
    m[:3, 3] = t.ravel()
    error = np.linalg.norm(xyz[i] @ m[:3, :3].T + m[:3, 3] - dst[j], axis=1)
    keep = mask.ravel()[error[mask.ravel()] < .06]
    if len(keep) < max(minimum, fraction*len(i)) or np.min(np.std(uv[j[keep]], axis=0)) < spread:
        return None
    return m, xyz[i[keep]], dst[j[keep]]


def _candidates(poses, frames, extended):
    # Include appearance neighbors even if the initial trajectory has drifted.
    thumbs = np.stack([cv2.resize(gray, (16, 12), interpolation=cv2.INTER_AREA).ravel()
                       for gray, _, _ in frames]).astype(float)
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    thumbs /= np.maximum(1., np.linalg.norm(thumbs, axis=1, keepdims=True))
    similarity = thumbs @ thumbs.T
    centers = poses[:, :3, 3] + 1.5*poses[:, :3, 2]
    skip = 0 if extended else 3
    for j in range(skip+1, len(frames)):
        d = np.linalg.norm(centers[:j-skip]-centers[j], axis=1)
        neighbors = set(np.argsort(d)[:5 if extended else 6]) | set(np.argsort(-similarity[j, :j-skip])[:6])
        if extended:
            neighbors.add(j-1)
        for i in sorted(neighbors):
            yield int(i), j


def _optimize(o, poses, keys, K, intr, extended):
    p = o.pipelines.registration
    graph = p.PoseGraph()
    indices = list(keys)
    initial = poses[indices]
    frames = list(keys.values())
    sift = cv2.SIFT_create(nfeatures=1250 if extended else 550, contrastThreshold=.012 if extended else .02)
    features = [_features(sift, g, d, K) for g, d, _ in frames]
    info = np.diag([3., 3., 3., 1., 1., 1.])
    for j, pose in enumerate(initial):
        graph.nodes.append(p.PoseGraphNode(pose))
        if j:
            rel = np.linalg.inv(pose) @ initial[j-1]
            graph.edges.append(p.PoseGraphEdge(j-1, j, rel, info, uncertain=False))
    loops = []
    candidates = set(_candidates(initial, frames, extended))
    if extended:
        candidates.update(_retrieval(features))

    def match(pair):
        i, j = pair
        return i, j, _constraint(features[i], features[j], K, extended)

    with ThreadPoolExecutor(max_workers=4) as pool:
        matches = list(pool.map(match, sorted(candidates)))
    for i, j, constraint in matches:
        if constraint is None:
            continue
        seed, a, b = constraint
        refined = _motion(o, frames[i][2], frames[j][2], intr, seed)
        if refined is None:
            continue
        m, fitness, error = refined
        delta = m @ np.linalg.inv(seed)
        if (fitness < (.15 if extended else .28) or error > .012 or _angle(delta) > .06
                or np.linalg.norm(delta[:3, 3]) > .10
                or np.median(np.linalg.norm(a @ m[:3, :3].T + m[:3, 3] - b, axis=1)) > .035):
            continue
        loops.append((i, j, a, b))
        graph.edges.append(p.PoseGraphEdge(i, j, m, info*min(3., len(a)/18), uncertain=True))
    distant = [(i, j, a, b) for i, j, a, b in loops if j-i >= 12]
    if len(distant) < 3:
        raise TrackingLost(f'Insufficient long-range matches: {len(distant)}')
    # First allow accumulated drift, then prune inconsistent links tightly.
    for radius in (1.5, .15):
        p.global_optimization(graph, p.GlobalOptimizationLevenbergMarquardt(),
                              p.GlobalOptimizationConvergenceCriteria(),
                              p.GlobalOptimizationOption(max_correspondence_distance=radius,
                                                         edge_prune_threshold=.2, reference_node=0))
    optimized = np.stack([n.pose for n in graph.nodes])

    def score(path):
        errors = []
        for i, j, a, b in distant:
            t = np.linalg.inv(path[j]) @ path[i]
            errors.append(np.median(np.linalg.norm(a @ t[:3, :3].T + t[:3, 3] - b, axis=1)))
        return np.quantile(errors, [.5, .9]).tolist()

    before, after = score(initial), score(optimized)
    report = dict(extended_retrieval=extended, keyframes=len(keys), constraints=len(loops), long_range=len(distant),
                  retained=len(graph.edges)-len(keys)+1, loop_error_before_m=before,
                  loop_error_after_m=after)
    event('loop_alignment', **report)
    retained_long = sum(e.target_node_id - e.source_node_id >= 12 for e in graph.edges)
    report['retained_long_range'] = retained_long
    if after[0] > .055 or after[1] > .12 or retained_long < 3:
        raise TrackingLost(f'Inconsistent ReScan loop geometry: {report}')
    # Apply smooth corrections to measured odometry; never fill missing poses.
    correction = optimized @ np.linalg.inv(initial)
    times = np.arange(len(poses))
    rot = Slerp(indices, Rotation.from_matrix(correction[:, :3, :3]))(times).as_matrix()
    shift = np.stack([np.interp(times, indices, v) for v in correction[:, :3, 3].T], axis=1)
    result = poses.copy()
    result[:, :3, :3] = rot @ poses[:, :3, :3]
    result[:, :3, 3] = (rot @ poses[:, :3, 3:4]).squeeze(-1) + shift
    return result, report


def _trajectory(o, odometry, keys, K, intr):
    for extended in (False, True):
        try:
            poses, loops = _optimize(o, odometry, keys, K, intr, extended)
            poses, level = _level(poses, keys, K)
            verification = _verify(poses, keys, K)
            span = float(np.ptp(poses[:, 2, 3]))
            verification['camera_height_range_m'] = span
            # In a single room a large vertical excursion can indicate pitch drift.
            if span > 1.5 or (not extended and loops['retained_long_range'] < 5):
                raise TrackingLost(f"Check trajectory: {span:.2f}m vertical range, "
                                   f"{loops['retained_long_range']} distant constraints")
            return poses, loops, level, verification
        except TrackingLost as error:
            if extended:
                raise
            event('extended_retrieval', reason=str(error))


def _verify(poses, keys, K):
    """Check dense depth consistency between consecutive graph nodes, outside SIFT fits."""
    y, x = np.mgrid[5:480:8, 5:640:8]
    rays = np.stack(((x-319.5)/K[0, 0], (y-239.5)/K[1, 1], np.ones_like(x)), axis=-1)
    errors = []
    indices = list(keys)
    for i, j in zip(indices, indices[1:]):
        z = keys[i][1][y, x]*.001
        valid = (z > .3) & (z < 6.)
        m = np.linalg.inv(poses[j]) @ poses[i]
        target = (rays[valid]*z[valid, None]) @ m[:3, :3].T + m[:3, 3]
        proj = target @ K.T
        u, v = np.rint(proj[:, :2]/np.maximum(proj[:, 2:], .01)).astype(int).T
        keep = (u >= 0) & (v >= 0) & (u < 640) & (v < 480) & (target[:, 2] > .3)
        other = keys[j][1][v[keep], u[keep]]*.001
        valid = (other > .3) & (other < 6.)
        if valid.sum() >= 100:
            errors.append(np.median(abs(target[keep, 2][valid]-other[valid])))
    if len(errors) < .8*(len(keys)-1):
        raise TrackingLost('Too few comparable depth views')
    median, p90 = np.quantile(errors, [.5, .9]).tolist()
    if median > .04 or p90 > .1:
        raise TrackingLost(f'Inconsistent cross-view depth: median {median} m, p90 {p90} m')
    return dict(depth_pairs=len(errors), median_depth_error_m=median, p90_depth_error_m=p90)


def _level(poses, keys, K):
    """Find the dominant horizontal plane normal near the mean camera up axis."""
    y, x = np.mgrid[6:474:12, 6:634:12]
    rays = np.stack(((x-319.5)/K[0, 0], (y-239.5)/K[1, 1], np.ones_like(x)), axis=-1)
    normals = []
    for j, (_, depth, _) in keys.items():
        z = depth[y, x]*.001
        points = rays*z[..., None]
        a = points[1:-1, 2:] - points[1:-1, :-2]
        b = points[2:, 1:-1] - points[:-2, 1:-1]
        n = np.cross(a, b)
        length = np.linalg.norm(n, axis=2)
        valid = ((length > 1e-5) & (np.linalg.norm(a, axis=2) < .35)
                 & (np.linalg.norm(b, axis=2) < .35) & (z[1:-1, 1:-1] > .3))
        normals.append((n[valid]/length[valid, None]) @ poses[j, :3, :3].T)
    normals = np.concatenate(normals)
    up = -poses[:, :3, 1].mean(axis=0)
    if np.linalg.norm(up) < .5 or len(normals) < 1000:
        raise TrackingLost('Ambiguous ReScan up direction')
    up /= np.linalg.norm(up)
    for angle in (35, 25, 18, 12, 10, 10):
        dots = normals @ up
        mask = abs(dots) > np.cos(np.deg2rad(angle))
        if mask.mean() < .035:
            raise TrackingLost('Insufficient ReScan horizontal plane support')
        up = (normals[mask] * np.sign(dots[mask, None])).mean(axis=0)
        up /= np.linalg.norm(up)
    rot = Rotation.align_vectors([[0., 0., 1.]], up[None])[0].as_matrix()
    result = poses.copy()
    result[:, :3, :] = rot @ poses[:, :3, :]
    return result, dict(horizontal_fraction=float(mask.mean()), up_before_rotation=up.tolist())


def _write(video, depths, ids, poses, reg, K, output):
    kc = K.copy()
    kc[:2] *= 2
    kc[:2, 2] += .5
    write_info(output, (1280, 960), (640, 480), kc, K, 1000., 'Princeton ReScan estimated RGB-D')
    def save(index, bgr, depth, pose):
        write_frame(output, index, reg.color(bgr, 2), reg.depth(depth), pose)
    # Bound queued image buffers even when writing to slow external disks.
    pending = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, (i, bgr) in enumerate(_frames(video, len(depths), ids)):
            pending.append(pool.submit(save, i, bgr, depths[i], poses[j]))
            if len(pending) >= 8:
                pending.pop(0).result()
                progress(j+1-len(pending), len(ids))
        for task in pending:
            task.result()
    progress(len(ids), len(ids))


def decode(source, output, scratch):
    """Reconstruct a scan-local RGB-D stream using only this capture's two files."""
    import open3d as o
    video, path = sources(source)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with closing(DepthStream(path)) as depths:
            count = min(len(depths), depths.times.shape[1])
            gap = float(np.max(np.abs(depths.times[0, :count]-depths.times[1, :count])))
            if count < 100 or gap > .005:
                raise ValueError(f'Invalid ReScan synchronization: {count} frames, gap {gap}s')
            fit, K, calibration = _calibrate(video, depths, count)
            event('calibrated', **calibration)
            reg = Registration(fit)
            half = K.copy()
            half[:2] *= .5
            half[:2, 2] -= .25
            intr = o.core.Tensor(half)
            ids, poses, keys, tracking = _track(o, video, depths, count, reg, intr, 3)
            poses, loops, level, verification = _trajectory(o, poses, keys, K, intr)
            del keys
            report = dict(method='estimated RGB-D odometry, optical flow PnP, verified pose graph, plane leveling',
                          sensor_frames=len(depths), timestamp_pairs=depths.times.shape[1],
                          synchronized=count, max_skew_ms=gap*1000, calibration=calibration,
                          tracking=tracking, pose_graph=loops, leveling=level, verification=verification)
            event('aligned', **level)
            _write(video, depths, ids, poses, reg, K, output)
            return dict(frames=len(ids), rejected=len(depths)-count, subsampled_out=count-len(ids),
                        world_frame='rescan_estimated_scan_local_z_up', estimated_rgbd_geometry=report,
                        rectification='virtual pinhole RGB; depth baseline shift with nearest z buffer')
    finally:
        cv2.setNumThreads(threads)
