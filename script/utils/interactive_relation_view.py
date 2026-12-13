"""Interactive graph overlays on the established legacy Open3D renderer."""
from __future__ import annotations

import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np
import open3d as o3d

from utils.relation_view_state import COLORS, LABELS, ViewState, grouped_edges, node_center_markers


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _display_node(node, bias):
    row = dict(node)
    markers = node_center_markers(node, 'both')
    row['position'] = (np.asarray(markers[0][1], dtype=float) + [bias, 0, 0]).tolist()
    row['box_center'] = (np.asarray(markers[1][1], dtype=float) + [bias, 0, 0]).tolist()
    return row


def _edges(graph):
    return graph.get('edge_hypotheses', {}).get('default_hypothesis', {}).get('edges', {})


def load_level(map_path, cloud_path, *, cloud=None, point_ids=None, selected_ids=None, bias=0., name=None):
    """Only display arrays are changed; product files and ownership stay read-only."""
    graph = _read(map_path)
    nodes = {}
    level = 'fine' if 'fine' in Path(map_path).stem else 'coarse'
    for key, node in graph['object_nodes']['nodes'].items():
        if selected_ids is not None and int(key) not in selected_ids:
            continue
        row = _display_node(node, bias)
        nodes[level + ':' + str(key)] = row
    if cloud is None:
        from utils.result_visualization import generate_instance_colors
        from utils.scene_inspection import inspection_colors, inspection_selection
        cloud = o3d.io.read_point_cloud(str(cloud_path))
        if not len(cloud.points):
            raise ValueError('Empty instance PLY: ' + str(cloud_path))
        points = np.asarray(cloud.points).copy()
        points[:, 0] += bias
        cloud.points = o3d.utility.Vector3dVector(points)
        encoded = np.rint(np.asarray(cloud.colors) * 255).astype(np.int64)
        ids = encoded @ np.array([1, 255, 255**2])
        point_ids = ids
        palette = generate_instance_colors(0, 255, use_colormap=True)
        colors = palette[ids % len(palette)] / 255.
        colors[ids == 0] = .4
        _, roles = inspection_selection(map_path)
        cloud.colors = o3d.utility.Vector3dVector(inspection_colors(ids, colors * .8 + .1, None, roles))
        cloud.estimate_normals()
    edges = {}
    for key, edge in _edges(graph).items():
        row = dict(edge)
        row['source_id'] = level + ':' + str(edge['source_id'])
        row['target_id'] = level + ':' + str(edge['target_id'])
        edges[key] = row
    if point_ids is None:
        raw_cloud = o3d.io.read_point_cloud(str(cloud_path))
        encoded = np.rint(np.asarray(raw_cloud.colors) * 255).astype(np.int64)
        point_ids = encoded @ np.array([1, 255, 255**2])
    return {'name': name or level, 'level': level, 'nodes': nodes, 'edges': edges,
            'cloud': cloud, 'point_ids': point_ids if len(point_ids) == len(cloud.points) else None,
            'map_path': Path(map_path), 'cloud_path': Path(cloud_path)}


class RelationController:
    def __init__(self, vis, rgb_vis, map_path, cloud_path, cloud, *, node_radius=.02,
                 show_bboxes=False, show_nodes=False, show_edges=False,
                 selected_ids=None, point_ids=None, bias=0., allow_levels=True):
        self.vis, self.rgb_vis = vis, rgb_vis
        self.root_path = Path(map_path).parent
        self.bias = bias
        self.state = ViewState(boxes=show_bboxes, centers=show_nodes,
                               enabled={'center', 'surface', 'placement'} if show_edges else set(),
                               radius=node_radius)
        self.state.resize_nodes(node_radius)
        first = load_level(map_path, cloud_path, cloud=cloud, point_ids=point_ids, selected_ids=selected_ids, bias=bias)
        if 'coarse_objects' in Path(map_path).stem:
            first['name'] = 'coarse_objects'
        self.current = first
        self.cache = {first['name']: first}
        self.level_paths = {first['name']: (Path(map_path), Path(cloud_path))}
        if allow_levels:
            for name in ('coarse', 'coarse_objects', 'fine'):
                mp, cp = self.root_path / ('topology_map_' + name + '.json'), self.root_path / ('instance_cloud_' + name + '.ply')
                if mp.is_file() and cp.is_file():
                    self.level_paths[name] = (mp, cp)
        relation_path = self.root_path / 'scene_relations.json'
        self.scene_edges = _read(relation_path).get('edges', {}) if relation_path.is_file() else {}
        self.external_nodes = {}
        self.overlays = []
        self.rows = []
        self.box_cache = {}
        self.highlight_cache = {}
        self.panel = None
        self.host = None
        self.status = 'Press 2 to show node markers, then Shift+left-click to select; or use the object list.'
        self.on_update = None
        self._click = None
        self.initial_camera = vis.get_view_status()

    def nodes_and_edges(self):
        nodes = dict(self.current['nodes'])
        edges = dict(self.current['edges'])
        if self.state.cross_level and self.scene_edges:
            for name in ('coarse', 'fine'):
                if name not in self.external_nodes:
                    path = self.root_path / ('topology_map_' + name + '.json')
                    if path.is_file():
                        self.external_nodes[name] = {
                            name + ':' + str(key): _display_node(node, self.bias)
                            for key, node in _read(path)['object_nodes']['nodes'].items()}
            for key, edge in self.scene_edges.items():
                a, b = edge['source_id'], edge['target_id']
                if a.split(':')[0] == b.split(':')[0]:
                    continue
                # Only edges incident to an actually displayed level node.
                if a not in self.current['nodes'] and b not in self.current['nodes']:
                    continue
                for uid in (a, b):
                    node = self.external_nodes.get(uid.split(':')[0], {}).get(uid)
                    if node is not None: nodes[uid] = node
                if a in nodes and b in nodes: edges['cross:' + key] = edge
        return nodes, edges

    def apply(self):
        from utils.result_visualization import create_bbox_from_shape
        from include.topology_map import ObjectNode
        nodes, edges = self.nodes_and_edges()
        self.rows = grouped_edges(edges, nodes, self.state.enabled, self.state.selected, self.state.global_scope)
        for geometry in self.overlays:
            self.vis.remove_geometry(geometry, reset_bounding_box=False)
        self.overlays = []
        centers = o3d.geometry.TriangleMesh()
        if self.state.centers:
            for uid, node in self.current['nodes'].items():
                for _kind, position, color in node_center_markers(node, self.state.center_mode):
                    sphere = o3d.geometry.TriangleMesh.create_sphere(self.state.radius, resolution=8)
                    sphere.translate(position)
                    sphere.paint_uniform_color(color)
                    centers += sphere
        if self.state.selected in nodes:
            for _kind, position, _color in node_center_markers(nodes[self.state.selected], self.state.center_mode):
                sphere = o3d.geometry.TriangleMesh.create_sphere(self.state.radius * 1.25, resolution=8)
                sphere.translate(position)
                sphere.paint_uniform_color([1., .15, .1])
                centers += sphere
            if self.state.selected in self.current['nodes'] and self.current['point_ids'] is not None:
                if self.state.selected not in self.highlight_cache:
                    rows = np.flatnonzero(self.current['point_ids'] == int(self.state.selected.split(':')[1]))
                    highlight = self.current['cloud'].select_by_index(rows.tolist())
                    highlight.paint_uniform_color([1., .65, .08])
                    self.highlight_cache[self.state.selected] = highlight
                self.overlays.append(self.highlight_cache[self.state.selected])
        # Cross-level targets are outlined anchors, never extra scene instances.
        ghost_ids = {uid for row in self.rows for uid in row['nodes'] if uid not in self.current['nodes']}
        points, lines, colors = [], [], []
        def segment(a, b, color):
            n = len(points)
            points.extend((a, b)); lines.append((n, n + 1)); colors.append(color)
        for uid in ghost_ids:
            p = np.asarray(nodes[uid]['position']); r = self.state.radius * 1.5
            for axis in np.eye(3): segment(p - axis * r, p + axis * r, [.45, .45, .45])
        for row in self.rows:
            a, b = (np.asarray(nodes[k]['position']) for k in row['nodes'])
            color = COLORS[row['color_group']]
            segment(a, b, color)
            if 'placement' in row['groups']:
                for edge in row['records']:
                    if 'rests_on' not in edge.get('relations', []): continue
                    start, end = (np.asarray(nodes[edge[k]]['position']) for k in ('source_id', 'target_id'))
                    delta = end - start; length = np.linalg.norm(delta)
                    if length < 1e-8: continue
                    axis = delta / length
                    side = np.cross(axis, [0., 0., 1.])
                    if np.linalg.norm(side) < .01: side = np.cross(axis, [0., 1., 0.])
                    side /= np.linalg.norm(side)
                    size = min(.10, length * .22)
                    for sign in (-1, 1):
                        segment(end, end - axis * size + side * size * .4 * sign, COLORS['placement'])
        if len(centers.vertices):
            centers.compute_vertex_normals(); self.overlays.append(centers)
        if points:
            wire = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points), o3d.utility.Vector2iVector(lines))
            wire.colors = o3d.utility.Vector3dVector(colors); self.overlays.append(wire)
        if self.state.boxes:
            for uid, node in self.current['nodes'].items():
                if uid not in self.box_cache:
                    parsed = ObjectNode.from_dict(node)
                    self.box_cache[uid] = create_bbox_from_shape(parsed.shape, np.asarray(node['position']))
                box = self.box_cache[uid]
                if box is not None: self.overlays.append(box)
        for geometry in self.overlays:
            self.vis.add_geometry(geometry, reset_bounding_box=False)
        self.vis.update_renderer()
        self.refresh_panel()
        if self.on_update: self.on_update(self.state.snapshot())

    def register_keys(self, views):
        def callback(key):
            def on_key(_vis, action, mods):
                if action == 1: self.handle_key(key)
                return False  # Never upload the unchanged point cloud on a key event.
            return on_key
        for index, vis in enumerate(views):
            for key in ('0', '1', '2', '3', '4', '5', '6', '7', 'G', 'X', 'R', 'H'):
                vis.register_key_action_callback(ord(key), callback(key))
            vis.register_key_action_callback(256, callback('ESC'))
            def scroll(v, _x, y, pane=index):
                pointer = self.host.pointer(pane) if self.host else None
                if pointer and pointer[2] & 4:
                    self.state.resize_nodes(self.state.radius * (1.12 ** y))
                    self.apply()
                else:
                    v.get_view_control().scale(y)
                return False
            vis.register_mouse_scroll_callback(scroll)

    def handle_key(self, key):
        if key == 'R':
            self.vis.set_view_status(self.initial_camera)
            if self.rgb_vis: self.rgb_vis.set_view_status(self.initial_camera)
        elif key == 'H' and self.host:
            self.host.toggle_panel()
        elif self.state.key(key):
            if key == '0': self.status = 'Overlays cleared.'
            elif key == 'ESC': self.status = 'Selection cleared.'
            self.apply()

    def poll_pointer(self):
        if not self.host: return
        pointer = self.host.pointer(len(self.host.windows) - 1)
        if pointer is None: return
        x, y, mask = pointer
        if mask & 256:
            if self._click is None:
                self._click = (x, y, bool(mask & 1))
        elif self._click is not None:
            old_x, old_y, shift = self._click; self._click = None
            if shift and (x - old_x)**2 + (y - old_y)**2 <= 36:
                self.pick(x, y)

    def pick(self, x, y):
        if not self.state.centers:
            self.status = 'Press 2 to show node markers, or select an object from the right panel.'
            self.refresh_panel(); return
        camera = self.vis.get_view_control().convert_to_pinhole_camera_parameters()
        displayed = [(uid, marker[1]) for uid, node in self.current['nodes'].items()
                     for marker in node_center_markers(node, self.state.center_mode)]
        ids = [uid for uid, _position in displayed]
        positions = np.asarray([position for _uid, position in displayed])
        cam = positions @ camera.extrinsic[:3, :3].T + camera.extrinsic[:3, 3]
        uvw = cam @ camera.intrinsic.intrinsic_matrix.T
        screen = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-12)
        distances = np.linalg.norm(screen - [x, y], axis=1)
        tolerance = np.maximum(12., camera.intrinsic.intrinsic_matrix[0, 0] * self.state.radius / np.maximum(cam[:, 2], 1e-9))
        candidates = np.flatnonzero((cam[:, 2] > 0) & (distances <= tolerance))
        if len(candidates):
            depth = np.asarray(self.vis.capture_depth_float_buffer(do_render=True))
            visible = []
            for index in candidates:
                px, py = np.rint(screen[index]).astype(int)
                if not (0 <= py < depth.shape[0] and 0 <= px < depth.shape[1]): continue
                observed = depth[py, px]
                if observed <= 0 or cam[index, 2] <= observed + self.state.radius * 2.5 + .02:
                    visible.append(index)
            if visible:
                index = min(visible, key=lambda i: (distances[i], cam[i, 2]))
                self.select(ids[index]); return
        self.status = 'No visible node marker here; use the object list to select.'
        self.refresh_panel()

    def select(self, uid):
        self.state.selected = uid
        self.status = 'Selected ' + uid
        self.apply()

    def set_level(self, name):
        if name == self.current['name']: return
        if name not in self.cache:
            self.status = 'Loading ' + name
            self.refresh_panel()
            if self.panel: self.panel.update_idletasks()
            self.cache[name] = load_level(*self.level_paths[name], bias=self.bias, name=name)
        for geometry in self.overlays:
            self.vis.remove_geometry(geometry, reset_bounding_box=False)
        self.overlays = []
        self.vis.remove_geometry(self.current['cloud'], reset_bounding_box=False)
        self.current = self.cache[name]
        self.vis.add_geometry(self.current['cloud'], reset_bounding_box=False)
        self.state.selected = None
        self.box_cache.clear()
        self.highlight_cache.clear()
        self.status = 'Level switched; camera view preserved.'
        self.rebuild_nodes()
        self.apply()

    def attach_panel(self, host):
        self.host = host
        frame = host.panel
        self.panel = frame
        ttk.Label(frame, text='RealSG · Nodes and relations', font=('', 13, 'bold')).pack(anchor='w', padx=8, pady=6)
        level = ttk.Combobox(frame, values=list(self.level_paths), state='readonly')
        level.set(self.current['name']); level.pack(fill='x', padx=8)
        level.bind('<<ComboboxSelected>>', lambda _e: self.set_level(level.get()))
        self.flag_vars = {}
        for key, label, attr in [('1', 'Bounding boxes', 'boxes'), ('2', 'Centers: blue centroid / green box', 'centers'),
                                 ('3', 'Center relations · gray', 'center'), ('4', 'Surface relations · cyan', 'surface'),
                                 ('5', 'Placement · orange arrows', 'placement'), ('6', 'Size / category · purple', 'other'),
                                 ('G', 'Scene-wide (default: selected node)', 'global_scope'),
                                 ('X', 'Cross-level: gray = other level', 'cross_level')]:
            variable = tk.BooleanVar()
            self.flag_vars[attr] = variable
            ttk.Checkbutton(frame, text=key + '  ' + label, variable=variable,
                            command=lambda k=key: self.handle_key(k)).pack(anchor='w', padx=8)
        ttk.Label(frame, text='7 Centers: centroid / box / both').pack(anchor='w', padx=8)
        self.center_modes = {'Centroid': 'centroid', 'Box center': 'box', 'Both': 'both'}
        self.center_mode_var = tk.StringVar(value='Centroid')
        center_choice = ttk.Combobox(frame, textvariable=self.center_mode_var, values=list(self.center_modes), state='readonly')
        center_choice.pack(fill='x', padx=8)
        center_choice.bind('<<ComboboxSelected>>', self._center_mode_change)
        ttk.Label(frame, text='Node radius · Ctrl+scroll').pack(anchor='w', padx=8)
        self.radius_var = tk.DoubleVar(value=self.state.radius)
        ttk.Scale(frame, from_=.003, to=.15, variable=self.radius_var,
                  command=self._radius_change).pack(fill='x', padx=8)
        ttk.Label(frame, text='Point-cloud point size').pack(anchor='w', padx=8)
        self.point_size_var = tk.DoubleVar(value=self.vis.get_render_option().point_size)
        ttk.Scale(frame, from_=1., to=8., variable=self.point_size_var,
                  command=self._point_size).pack(fill='x', padx=8)
        ttk.Label(frame, text='Objects (select with markers hidden)').pack(anchor='w', padx=8)
        self.node_combo = ttk.Combobox(frame, state='readonly')
        self.node_combo.pack(fill='x', padx=8)
        self.node_combo.bind('<<ComboboxSelected>>', lambda _e: self.select(self.node_choices[self.node_combo.current()]))
        self.rebuild_nodes()
        self.summary_var = tk.StringVar()
        ttk.Label(frame, textvariable=self.summary_var, wraplength=300).pack(fill='x', padx=8, pady=5)
        self.relation_list = tk.Listbox(frame, height=8, exportselection=False)
        self.relation_list.pack(fill='both', expand=True, padx=8)
        self.relation_list.bind('<<ListboxSelect>>', self._relation_select)
        self.details = tk.Text(frame, height=10, width=36, wrap='word', state='disabled')
        self.details.pack(fill='both', padx=8, pady=4)
        self.evidence_button = ttk.Button(frame, text='View relation evidence frames', command=self.open_evidence, state='disabled')
        self.evidence_button.pack(fill='x', padx=8)
        ttk.Label(frame, text='Shift+left-click: select a node\n0: clear overlays  Esc: clear selection\nR: reset view  H: toggle panel',
                  wraplength=300).pack(anchor='w', padx=8, pady=6)
        self.refresh_panel()

    def rebuild_nodes(self):
        if not self.panel: return
        self.node_choices = list(self.current['nodes'])
        self.node_combo['values'] = [uid + ' · ' + self.current['nodes'][uid]['name'] for uid in self.node_choices]
        self.node_combo.set('')

    def _center_mode_change(self, _event=None):
        self.state.center_mode = self.center_modes[self.center_mode_var.get()]
        self.state.centers = True
        self.apply()

    def _radius_change(self, value):
        value = float(value)
        if abs(value - self.state.radius) < 1e-6: return
        self.state.resize_nodes(value); self.apply()

    def _point_size(self, value):
        for vis in (self.vis, self.rgb_vis):
            if vis:
                vis.get_render_option().point_size = float(value)
                vis.update_renderer()

    def refresh_panel(self):
        if not self.panel or not hasattr(self, 'relation_list'): return
        for key, var in self.flag_vars.items():
            var.set(key in self.state.enabled if key in ('center', 'surface', 'placement', 'other') else getattr(self.state, key))
        self.radius_var.set(self.state.radius)
        self.center_mode_var.set(next(label for label, mode in self.center_modes.items() if mode == self.state.center_mode))
        nodes, _ = self.nodes_and_edges()
        selected = self.state.selected
        if selected in self.node_choices:
            self.node_combo.current(self.node_choices.index(selected))
        else:
            self.node_combo.set('')
        text = (selected + ' · ' + nodes[selected]['name']) if selected in nodes else 'No object selected'
        text += '\nRadius %.3f m · %s · %d relation pairs' % (self.state.radius, 'Whole scene' if self.state.global_scope else 'Local', len(self.rows))
        if not selected and self.state.enabled and not self.state.global_scope:
            text += '\nSelect an object, or press G for the whole scene.'
        self.summary_var.set(text + '\n' + self.status)
        self.relation_list.delete(0, 'end')
        for row in self.rows:
            a, b = row['nodes']
            other = b if a == selected else a
            title = other + ' ' + nodes[other]['name'] if selected else a + ' ↔ ' + b
            self.relation_list.insert('end', title)
        self.details.configure(state='normal'); self.details.delete('1.0', 'end')
        if selected in nodes:
            n = nodes[selected]
            self.details.insert('end', 'Centroid: ' + ', '.join('%.3f' % x for x in n['position']) + '\nBox center: ' + ', '.join('%.3f' % x for x in n['box_center']) + '\n')
        self.details.insert('end', 'Edges use centroids. Select a relation to inspect direction, distance, and review evidence.\nSurface endpoints have not been computed.')
        self.details.configure(state='disabled'); self.evidence_button.configure(state='disabled')
        self.active_frames = []

    def _relation_select(self, _event=None):
        selected = self.relation_list.curselection()
        if not selected: return
        row = self.rows[selected[0]]
        nodes, _ = self.nodes_and_edges()
        text, frames = [], set()
        for edge in row['records']:
            a, b = edge['source_id'], edge['target_id']
            text.append(f"{a} {nodes[a]['name']} → {b} {nodes[b]['name']}")
            text.append(', '.join(LABELS.get(r, r) for r in edge.get('relations', [])) or edge.get('description', ''))
            metrics = edge.get('metrics') or {}
            distance = metrics.get('center_distance_m', edge.get('distance'))
            if distance is not None: text.append('Centroid distance: %.3f m' % distance)
            if 'observed_surface_gap_upper_bound_m' in metrics:
                text.append('Sampled surface-distance upper bound: %.3f m' % metrics['observed_surface_gap_upper_bound_m'])
            direction = metrics.get('direction', edge.get('direction'))
            if direction is not None: text.append('Source-to-target direction: ' + ', '.join('%.3f' % v for v in direction))
            frames.update(str(f) for f in edge.get('evidence_frame_ids', []))
            text.append('')
        self.active_frames = sorted(frames)
        text.append('Evidence frames: ' + (', '.join(self.active_frames) or 'No visual review frames (geometric relation)'))
        self.details.configure(state='normal'); self.details.delete('1.0', 'end')
        self.details.insert('end', '\n'.join(text)); self.details.configure(state='disabled')
        self.evidence_button.configure(state='normal' if frames else 'disabled')

    def open_evidence(self):
        from PIL import Image, ImageTk
        path = self.root_path / 'construction/final/source_manifest.json'
        if not path.is_file():
            path = self.root_path / 'construction/raw/capture_manifest.json'
        if not path.is_file():
            self.status = 'The product has no camera-frame index; source images cannot be located.'; self.summary_var.set(self.status); return
        frames = {str(f['frame_id']): f for f in _read(path)['frames']}
        window = tk.Toplevel(self.panel); window.title('Relation evidence frames')
        notebook = ttk.Notebook(window); notebook.pack(fill='both', expand=True)
        window.images = []
        for fid in self.active_frames:
            tab = ttk.Frame(notebook); notebook.add(tab, text=fid)
            frame = frames.get(fid)
            source = (self.root_path / frame['rgb']).resolve() if frame else None
            if source and source.is_relative_to(self.root_path.resolve()) and source.is_file():
                with Image.open(source) as im:
                    im = im.convert('RGB'); im.thumbnail((1000, 750))
                    photo = ImageTk.PhotoImage(im)
                window.images.append(photo); ttk.Label(tab, image=photo).pack()
            else: ttk.Label(tab, text='Missing product evidence image: ' + fid).pack(padx=20, pady=20)


def visualize_relations(cloud, rgb, map_path, cloud_path, *, node_radius=.02,
                        show_bboxes=False, show_nodes=False, show_edges=False,
                        selected_ids=None, point_ids=None, bias=0., focused=False, allow_levels=True,
                        screenshot_path=None, view_front=None, view_lookat=None, view_zoom=None,
                        sync_log_path=None):
    """Single/dual native views share exactly the same controls and overlay state."""
    from utils.legacy_rgb_view import (_X11Host, configure_legacy_view,
                                       initial_legacy_camera, synchronize_views)
    import os
    import time
    if screenshot_path and (Path(screenshot_path).exists() or Path(str(screenshot_path) + '.json').exists()):
        raise FileExistsError('Choose a new screenshot path')
    if sync_log_path and Path(sync_log_path).exists():
        raise FileExistsError('Choose a new camera log path')
    host = _X11Host(panes=2 if rgb is not None else 1, controls=True)
    views, log = [], None
    try:
        clouds = [rgb, cloud] if rgb is not None else [cloud]
        titles = ['RealSG interactive %d %d' % (os.getpid(), i) for i in range(len(clouds))]
        for title, geometry in zip(titles, clouds):
            vis = o3d.visualization.VisualizerWithKeyCallback(); views.append(vis)
            if not vis.create_window(title, 700 if rgb is not None else 1000, 900, visible=False):
                raise RuntimeError('Cannot create Open3D viewer')
            vis.add_geometry(geometry); configure_legacy_view(vis, focused=focused)
        target = views[-1]
        initial_legacy_camera(target, cloud, screenshot_path, view_front, view_lookat, view_zoom)
        host.attach(titles)
        controller = RelationController(target, views[0] if rgb is not None else None, map_path, cloud_path,
                                        cloud, node_radius=node_radius, show_bboxes=show_bboxes,
                                        show_nodes=show_nodes, show_edges=show_edges,
                                        selected_ids=selected_ids, point_ids=point_ids, bias=bias, allow_levels=allow_levels)
        controller.attach_panel(host); controller.register_keys(views); controller.apply()
        host.root.bind('<KeyPress>', lambda e: controller.handle_key({'Escape': 'ESC'}.get(e.keysym, e.char.upper()))
                               if e.widget is host.root else None)
        previous = None
        syncs = 0
        log = open(sync_log_path, 'x', encoding='utf-8') if sync_log_path else None
        print('Interactive viewer: 1 boxes, 2 centers, 3 center edges, 4 surface, 5 placement, '
              '6 size/category, 7 centroid/box/both, G global, X cross-level, Ctrl+wheel radius, Shift+click select, '
              '0 clear, Esc deselect, R reset, H panel.', flush=True)
        def tick():
            nonlocal previous, syncs
            host.root.update()
            if host.closed: return False
            resized = host.resize()
            for vis in views:
                if not vis.poll_events(): return False
            if len(views) == 2:
                if resized: previous = None
                previous, source = synchronize_views(views, previous)
                if source is not None:
                    syncs += 1
                    if log:
                        log.write(json.dumps({'source': source, 'view_status': json.loads(previous[source])}) + '\n'); log.flush()
            controller.poll_pointer()
            return True
        if screenshot_path:
            for _ in range(12):
                if not tick(): raise RuntimeError('Viewer closed before capture')
            from PIL import Image
            images = [Image.fromarray(np.rint(np.clip(np.asarray(v.capture_screen_float_buffer(True)), 0, 1) * 255).astype(np.uint8)) for v in views]
            canvas = Image.new('RGB', (sum(im.width for im in images), max(im.height for im in images)), 'white')
            offset = 0
            for im in images: canvas.paste(im, (offset, 0)); offset += im.width
            canvas.save(screenshot_path)
            Path(str(screenshot_path) + '.json').write_text(json.dumps({
                'schema': 'realsg_interactive_relations_v1', 'state': controller.state.snapshot(),
                'point_counts': [len(c.points) for c in clouds],
                'camera_syncs': syncs, 'camera_states_equal': len(views) == 1 or previous[0] == previous[1],
                'surface_endpoints_computed': False}, indent=2) + '\n')
        else:
            while tick(): time.sleep(.012)
    finally:
        if log: log.close()
        for vis in reversed(views): vis.destroy_window()
        host.destroy()
