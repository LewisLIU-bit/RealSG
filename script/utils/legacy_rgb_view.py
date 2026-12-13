"""Linked RGB pane and optional controls around the native Open3D renderer.

The X11 host lays out GLFW windows and exposes pointer state for overlay controls.
It never uploads geometry or replaces the camera controller on movement.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import time
from pathlib import Path

import numpy as np
import open3d as o3d


class _X11Host:
    def __init__(self, panes=2, controls=False):
        import tkinter as tk
        if not os.environ.get("DISPLAY"):
            raise RuntimeError("Linked legacy RGB view requires X11 DISPLAY")
        library = ctypes.util.find_library("X11")
        if not library:
            raise RuntimeError("Linked legacy RGB view requires libX11")
        self.x = ctypes.CDLL(library)
        pointer, window = ctypes.c_void_p, ctypes.c_ulong
        signatures = {
            "XOpenDisplay": ([ctypes.c_char_p], pointer),
            "XDefaultRootWindow": ([pointer], window),
            "XQueryTree": ([pointer, window, ctypes.POINTER(window), ctypes.POINTER(window),
                            ctypes.POINTER(ctypes.POINTER(window)), ctypes.POINTER(ctypes.c_uint)], ctypes.c_int),
            "XFetchName": ([pointer, window, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int),
            "XFree": ([pointer], ctypes.c_int),
            "XReparentWindow": ([pointer, window, window, ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "XMoveResizeWindow": ([pointer, window, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint], ctypes.c_int),
            "XMapWindow": ([pointer, window], ctypes.c_int),
            "XFlush": ([pointer], ctypes.c_int),
            "XCloseDisplay": ([pointer], ctypes.c_int),
            "XQueryPointer": ([pointer, window, ctypes.POINTER(window), ctypes.POINTER(window),
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(ctypes.c_uint)], ctypes.c_int),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.x, name)
            function.argtypes, function.restype = args, result
        self.display = self.x.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError("Could not open X11 display for linked RGB view")
        self.root = tk.Tk()
        if controls:
            from utils.viewer_runtime import configure_panel_fonts
            configure_panel_fonts(self.root)
        self.root.title("RealSG | RGB + segmentation" if panes == 2 else "RealSG | segmentation")
        self.root.geometry("1720x900" if controls else "1400x900")
        self.closed = False
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.controls = controls
        self.panel_visible = controls
        self.panel = tk.Frame(self.root, width=330) if controls else None
        self.frames = [tk.Frame(self.root, background="white", borderwidth=0) for _ in range(panes)]
        for i, frame in enumerate(self.frames):
            frame.place(relx=i / panes, rely=0, relwidth=1 / panes, relheight=1)
        if controls:
            self.root.bind('<Configure>', self._layout, add='+')
            self._layout()
        self.root.update()
        self.windows = []
        self.sizes = None

    def _layout(self, _event=None):
        if _event is not None and _event.widget is not self.root: return
        width, height = max(1, self.root.winfo_width()), max(1, self.root.winfo_height())
        panel_width = min(330, max(250, width // 3)) if self.panel_visible else 0
        available = max(1, width - panel_width)
        for i, frame in enumerate(self.frames):
            left, right = available * i // len(self.frames), available * (i + 1) // len(self.frames)
            frame.place(relx=0, rely=0, relwidth=0, relheight=0,
                        x=left, y=0, width=right-left, height=height)
        if self.panel_visible:
            self.panel.place(x=available, y=0, width=panel_width, height=height)
        elif self.panel:
            self.panel.place_forget()

    def toggle_panel(self):
        if self.controls:
            self.panel_visible = not self.panel_visible
            self._layout()

    def pointer(self, index):
        if not 0 <= index < len(self.windows): return None
        root, child = ctypes.c_ulong(), ctypes.c_ulong()
        rx, ry, x, y, mask = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_uint()
        if not self.x.XQueryPointer(self.display, self.windows[index], ctypes.byref(root), ctypes.byref(child),
                                    ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(x), ctypes.byref(y), ctypes.byref(mask)):
            return None
        width, height = self.sizes[index]
        if not (0 <= x.value < width and 0 <= y.value < height): return None
        return x.value, y.value, mask.value

    def find(self, title):
        root = self.x.XDefaultRootWindow(self.display)
        pending = [root]
        while pending:
            current = pending.pop()
            name = ctypes.c_char_p()
            if self.x.XFetchName(self.display, current, ctypes.byref(name)) and name:
                value = name.value.decode("utf-8", errors="replace")
                self.x.XFree(ctypes.cast(name, ctypes.c_void_p))
                if value == title:
                    return current
            root_out, parent = ctypes.c_ulong(), ctypes.c_ulong()
            children = ctypes.POINTER(ctypes.c_ulong)()
            count = ctypes.c_uint()
            if self.x.XQueryTree(self.display, current, ctypes.byref(root_out), ctypes.byref(parent),
                                 ctypes.byref(children), ctypes.byref(count)):
                if children:
                    pending.extend(children[i] for i in range(count.value))
                    self.x.XFree(children)
        raise RuntimeError("Could not locate the native Open3D window: " + title)

    def attach(self, titles):
        self.windows = [self.find(title) for title in titles]
        for window, frame in zip(self.windows, self.frames):
            self.x.XReparentWindow(self.display, window, frame.winfo_id(), 0, 0)
            self.x.XMapWindow(self.display, window)
        self.resize()
        self.x.XFlush(self.display)

    def resize(self):
        sizes = [(max(1, f.winfo_width()), max(1, f.winfo_height())) for f in self.frames]
        if sizes == self.sizes:
            return False
        self.sizes = sizes
        for window, (width, height) in zip(self.windows, sizes):
            self.x.XMoveResizeWindow(self.display, window, 0, 0, width, height)
        self.x.XFlush(self.display)
        return True

    def close(self):
        self.closed = True

    def destroy(self):
        self.root.destroy()
        self.x.XCloseDisplay(self.display)


def configure_legacy_view(vis, focused=False):
    """Exact render options used by the single-pane, non-picking viewer."""
    options = vis.get_render_option()
    options.point_size = 1.5
    options.background_color = np.array([1., 1., 1.])
    options.mesh_show_back_face = True
    if focused:
        options.light_on = False


def initial_legacy_camera(vis, map_cloud, screenshot_path, front, lookat, zoom):
    if screenshot_path or front is not None or lookat is not None or zoom is not None:
        camera = vis.get_view_control()
        camera.set_lookat(map_cloud.get_center() if lookat is None else lookat)
        camera.set_front([.15, -.85, .5] if front is None else front)
        camera.set_up([0, 0, 1])
        camera.set_zoom(.65 if zoom is None else zoom)


def synchronize_views(views, previous, preferred=1):
    current = [view.get_view_status() for view in views]
    changed = [i for i in range(2) if previous is None or current[i] != previous[i]]
    if not changed:
        return current, None
    source = preferred if preferred in changed else changed[0]
    target = 1 - source
    views[target].set_view_status(current[source])
    # Only redraw; never update_geometry (which re-uploads the full point cloud).
    views[target].update_renderer()
    return [view.get_view_status() for view in views], source


def visualize_legacy_rgb(rgb_cloud, map_cloud, geometries, screenshot_path,
                         view_front, view_lookat, view_zoom, sync_log_path, *, focused=False):
    if screenshot_path and (Path(screenshot_path).exists() or Path(str(screenshot_path) + ".json").exists()):
        raise FileExistsError("Screenshot/receipt already exists; choose a new output path")
    if sync_log_path and Path(sync_log_path).exists():
        raise FileExistsError("Camera log already exists; choose a new output path")
    host = _X11Host()
    views = []
    log = None
    syncs = 0
    try:
        titles = [f"RealSG RGB {os.getpid()}", f"RealSG segmentation {os.getpid()}"]
        for i, title in enumerate(titles):
            vis = o3d.visualization.VisualizerWithKeyCallback()
            views.append(vis)
            if not vis.create_window(window_name=title, width=700, height=900, visible=False):
                raise RuntimeError("Could not create the legacy Open3D view")
            for geometry in ([rgb_cloud] if i == 0 else geometries):
                vis.add_geometry(geometry)
            configure_legacy_view(vis, focused=focused)
        initial_legacy_camera(views[1], map_cloud, screenshot_path, view_front, view_lookat, view_zoom)
        host.attach(titles)
        previous, _ = synchronize_views(views, None)
        log = open(sync_log_path, "x", encoding="utf-8") if sync_log_path else None
        print("RGB + segmentation: original Open3D mouse and keyboard controls in both panes.", flush=True)
        def tick():
            nonlocal previous, syncs
            host.root.update()
            if host.closed:
                return False
            resized = host.resize()
            for vis in views:
                if not vis.poll_events():
                    return False
            if resized:
                previous = None
            previous, source = synchronize_views(views, previous)
            if source is not None:
                syncs += 1
                if log:
                    log.write(json.dumps({"time_unix": time.time(), "source": "left" if source == 0 else "right",
                                          "view_status": json.loads(previous[source])}) + "\n")
                    log.flush()
            return True
        if screenshot_path:
            for _ in range(10):
                if not tick():
                    raise RuntimeError("Viewer closed before screenshot")
                time.sleep(.01)
            from PIL import Image
            images = [np.asarray(vis.capture_screen_float_buffer(do_render=True)) for vis in views]
            images = [Image.fromarray(np.rint(np.clip(arr, 0, 1) * 255).astype(np.uint8)) for arr in images]
            image = Image.new("RGB", (sum(im.width for im in images), max(im.height for im in images)), "white")
            offset = 0
            for im in images:
                image.paste(im, (offset, 0)); offset += im.width
            image.save(screenshot_path)
            Path(str(screenshot_path) + ".json").write_text(json.dumps({
                "schema": "realsg_legacy_linked_rgb_v1", "renderer": "VisualizerWithKeyCallback",
                "picking": False, "point_size": 1.5, "focused": focused,
                "point_counts": {"rgb": len(rgb_cloud.points), "instances": len(map_cloud.points)},
                "camera_states_equal": previous[0] == previous[1], "camera_syncs": syncs,
                "view_status": json.loads(previous[1]), "viewport_sizes": host.sizes,
            }, indent=2) + "\n")
        else:
            while tick():
                time.sleep(.008)
    finally:
        if log:
            log.close()
        for vis in reversed(views):
            vis.destroy_window()
        host.destroy()
