"""SpatialLM layout coordinates, strict architecture parsing and line geometry.

Layout is a prediction sidecar. This module never changes source membership.
"""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')


def alignment(points, normals, up_axis='+z'):
    axes = {'+x': [1, 0, 0], '-x': [-1, 0, 0], '+y': [0, 1, 0],
            '-y': [0, -1, 0], '+z': [0, 0, 1], '-z': [0, 0, -1]}
    up = np.asarray(axes[up_axis], float)
    seed = np.array([1., 0., 0.]) if abs(up[0]) < .9 else np.array([0., 1., 0.])
    right = seed - up * np.dot(seed, up)
    right /= np.linalg.norm(right)
    base = np.stack((right, np.cross(up, right), up))
    n = np.asarray(normals, float) @ base.T
    horizontal = np.isfinite(n).all(axis=1) & (np.abs(n[:, 2]) < .2)
    angles = np.arctan2(n[horizontal, 1], n[horizontal, 0])
    # A single yaw alignment changes coordinates only; diagonal walls remain diagonal.
    hist, edges = np.histogram(np.mod(angles, np.pi / 2), bins=180, range=(0, np.pi / 2))
    yaw = float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2) if len(angles) else 0.
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) @ base
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) > .999999
    return rotation, {'up_axis': up_axis, 'up_source': 'frozen caller convention; not inferred from layout',
                      'yaw_radians': yaw, 'yaw_method': 'dominant horizontal normal modulo pi/2',
                      'horizontal_normal_count': int(horizontal.sum()),
                      'dominant_bin_count': int(hist.max()) if len(angles) else 0,
                      'translation': [0., 0., 0.], 'metric_scale': 1.}


def parse_architecture(text, *, num_bins, min_extent, rotation):
    entities, errors, identifiers = [], [], set()
    pattern = re.compile(r'^(wall|door|window)_(\d+)\s*=\s*(Wall|Door|Window)\(([^()]*)\)\s*$')
    offset = np.asarray(min_extent, float)
    R = np.asarray(rotation, float)
    walls = {}
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        match = pattern.fullmatch(line)
        if not match:
            errors.append({'line': line_no, 'reason': 'invalid_entity_syntax', 'text': line})
            continue
        kind, number, constructor, body = match.groups()
        uid = f'{kind}_{number}'
        tokens = [p.strip() for p in body.split(',')]
        try:
            if constructor.lower() != kind or uid in identifiers:
                raise ValueError('constructor mismatch / duplicate entity id')
            expected = 8 if kind == 'wall' else 6
            if len(tokens) != expected:
                raise ValueError('wrong parameter count')
            numeric = tokens if kind == 'wall' else tokens[1:]
            if any(not re.fullmatch(r'\d+', x) for x in numeric):
                raise ValueError('expected discretized unsigned integers')
            values = np.asarray([int(x) for x in numeric], float)
            if not np.isfinite(values).all() or (values < 0).any() or (values >= num_bins).any():
                raise ValueError('token out of coordinate vocabulary')
            row = {'id': uid, 'kind': kind, 'prediction_only': True, 'crop_approved': False}
            if kind == 'wall':
                a = values[:3] * (32. / num_bins) + offset
                b = values[3:6] * (32. / num_bins) + offset
                height, thickness = values[6:] * (25.6 / num_bins)
                if np.linalg.norm((b-a)[:2]) < .025 or height <= 0:
                    raise ValueError('degenerate wall geometry')
                row.update(a_aligned=a.tolist(), b_aligned=b.tolist(),
                           a_world=(a @ R).tolist(), b_world=(b @ R).tolist(),
                           up_world=(np.array([0., 0., 1.]) @ R).tolist(),
                           height_m=float(height), thickness_m=float(thickness))
                walls[uid] = row
            else:
                parent = tokens[0]
                if parent not in walls:
                    raise ValueError('missing / not previously declared wall_id')
                center = values[:3] * (32. / num_bins) + offset
                width, height = values[3:] * (25.6 / num_bins)
                if width <= 0 or height <= 0:
                    raise ValueError('nonpositive opening size')
                row.update(wall_id=parent, center_aligned=center.tolist(),
                           center_world=(center @ R).tolist(), width_m=float(width), height_m=float(height))
            entities.append(row)
            identifiers.add(uid)
        except ValueError as exc:
            errors.append({'line': line_no, 'reason': str(exc), 'text': line})
    return entities, errors


def line_geometry(entities, rotation):
    """World-space rectangle edges; wall thickness deliberately not visualized."""
    R = np.asarray(rotation, float)
    walls = {x['id']: x for x in entities if x['kind'] == 'wall'}
    points, lines, colors = [], [], []
    palette = {'wall': [0., .52, 1.], 'door': [.85, .15, .8], 'window': [.05, .9, .3]}
    for row in entities:
        if row['kind'] == 'wall':
            a, b = np.array(row['a_aligned']), np.array(row['b_aligned'])
            h = np.array([0., 0., row['height_m']])
            corners = np.stack((a, b, b+h, a+h))
        else:
            wall = walls[row['wall_id']]
            t = np.array(wall['b_aligned']) - np.array(wall['a_aligned'])
            t[2] = 0
            t /= np.linalg.norm(t)
            c = np.array(row['center_aligned'])
            u = t * row['width_m'] / 2
            v = np.array([0., 0., row['height_m'] / 2])
            corners = np.stack((c-u-v, c+u-v, c+u+v, c-u+v))
        start = len(points)
        points.extend((corners @ R).tolist())
        lines.extend([[start+i, start+(i+1)%4] for i in range(4)])
        colors.extend([palette[row['kind']]] * 4)
    return {'points': points, 'lines': lines, 'colors': colors}

