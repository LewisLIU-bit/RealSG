"""Read-only graph filtering for the interactive viewer; no rendering dependencies."""
from __future__ import annotations

from dataclasses import dataclass, field
import math


GROUPS = {
    'center': {'higher_center_than', 'lower_center_than'},
    'surface': {'surface_near', 'above', 'below'},
    'placement': {'rests_on'},
    'other': {'observed_taller_than', 'observed_shorter_than', 'same_predicted_category'},
}
COLORS = {'center': (.50, .54, .59), 'surface': (.0, .65, .72),
          'placement': (1., .42, .05), 'other': (.62, .36, .77)}
LABELS = {'surface_near': 'Surface proximity', 'above': 'Above', 'below': 'Below',
          'higher_center_than': 'Higher centroid', 'lower_center_than': 'Lower centroid',
          'observed_taller_than': 'Greater observed height', 'observed_shorter_than': 'Smaller observed height',
          'same_predicted_category': 'Same predicted category', 'rests_on': 'Rests on'}


def edge_groups(edge):
    relations = set(edge.get('relations', []))
    groups = {name for name, predicates in GROUPS.items() if relations & predicates}
    metrics = edge.get('metrics') or {}
    if 'center_distance_m' in metrics or 'distance' in edge or 'direction' in edge:
        groups.add('center')
    return groups


def grouped_edges(edges, nodes, enabled, selected=None, global_scope=False):
    """One visible segment per unordered pair; preserve directed records for details."""
    if not enabled or (selected is None and not global_scope):
        return []
    pairs = {}
    rows = edges.values() if isinstance(edges, dict) else edges
    for edge in rows:
        source, target = str(edge['source_id']), str(edge['target_id'])
        if source == target or source not in nodes or target not in nodes:
            continue
        if not global_scope and selected not in (source, target):
            continue
        groups = edge_groups(edge) & enabled
        if not groups:
            continue
        key = tuple(sorted((source, target)))
        row = pairs.setdefault(key, {'nodes': key, 'groups': set(), 'records': []})
        row['groups'].update(groups)
        row['records'].append(edge)
    result = []
    for key in sorted(pairs):
        row = pairs[key]
        row['color_group'] = next(g for g in ('placement', 'surface', 'other', 'center')
                                  if g in row['groups'])
        result.append(row)
    return result


@dataclass
class ViewState:
    boxes: bool = False
    centers: bool = False
    center_mode: str = "centroid"
    enabled: set = field(default_factory=set)
    selected: str | None = None
    global_scope: bool = False
    cross_level: bool = False
    radius: float = .02

    def resize_nodes(self, radius):
        value = float(radius)
        if not math.isfinite(value):
            raise ValueError('Node radius must be finite')
        self.radius = max(.003, min(.15, value))

    def key(self, key):
        if key == '1': self.boxes = not self.boxes
        elif key == '2': self.centers = not self.centers
        elif key == '7':
            modes = ('centroid', 'box', 'both')
            self.center_mode = modes[(modes.index(self.center_mode) + 1) % len(modes)]
            self.centers = True
        elif key in ('3', '4', '5', '6'):
            group = {'3': 'center', '4': 'surface', '5': 'placement', '6': 'other'}[key]
            self.enabled.symmetric_difference_update({group})
        elif key == '0':
            self.boxes = self.centers = False
            self.enabled.clear()
            self.selected = None
        elif key == 'G': self.global_scope = not self.global_scope
        elif key == 'X': self.cross_level = not self.cross_level
        elif key == 'ESC': self.selected = None
        else: return False
        return True

    def snapshot(self):
        return {'boxes': self.boxes, 'centers': self.centers, 'center_mode': self.center_mode, 'enabled': sorted(self.enabled),
                'selected': self.selected, 'global_scope': self.global_scope,
                'cross_level': self.cross_level, 'node_radius_m': self.radius}


def node_center_markers(node, mode):
    """Display choices never change canonical node.position used by edges."""
    if mode not in {'centroid', 'box', 'both'}:
        raise ValueError('Unknown node center display mode')
    centroid = node['position']
    box = node.get('box_center')
    if box is None:
        offset = node.get('shape', {}).get('center_offset', [0., 0., 0.])
        box = [x + y for x, y in zip(centroid, offset)]
    markers = []
    if mode in {'centroid', 'both'}:
        markers.append(('centroid', centroid, [0., .12, 1.]))
    if mode in {'box', 'both'}:
        markers.append(('box', box, [.05, .75, .2]))
    return markers
