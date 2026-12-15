# Interactive viewer

Use `script/visualize_map.py`. Products are read-only; the viewer does not rebuild nodes, call GPT, or infer contact endpoints.

```bash
python script/visualize_map.py --product /absolute/path/to/product --level fine --show_rgb
```

Levels are `coarse`, `coarse_objects`, and `fine`. Alternatively, provide both `--map_ply_path` and `--topology_map_path`. No bundled sample scene is selected automatically.

For the current Windows/WSL environment:

```powershell
wsl -d Ubuntu-D -- env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true /home/lewisliu/miniconda3/envs/scannet-sg/bin/python /home/lewisliu/RealSG/script/visualize_map.py --product /mnt/e/RealSG/scannet-sg-processed/SCENE --level fine --show_rgb
```

Replace SCENE with the product name.

| Control | Action |
| --- | --- |
| 1 / 2 | Toggle boxes / node markers |
| 3 / 4 / 5 / 6 | Center / surface / placement / size and category relations |
| 7 | Cycle centroid, box center, or both; blue is centroid and green is box center |
| Shift+left-click | Select a visible node marker; the object list also supports selection |
| Ctrl+scroll | Adjust node radius: default 0.02 m, range 0.003–0.15 m |
| Scroll and drag | Existing camera zoom, rotation, and translation |
| G | Toggle local / scene-wide relations; local mode requires a selected object |
| X | Toggle cross-level relations; gray crosses mark anchors from another level |
| 0 / Esc | Clear overlays / selection |
| R / H | Reset view / toggle the panel |

Keyboard shortcuts apply while a 3D viewport has focus; panel controls offer equivalent actions. Node radius and point-cloud point size are independent. Selected points are yellow with a red center marker. Switching levels preserves the camera and clears selection. Explicit node/parent/size filters disable whole-level switching.

Each object pair has one visible connection; details retain directed predicates, centroid distance, sampled surface-distance upper bounds, direction, and evidence frame IDs. Placement arrows point from an object to its support. Link endpoints are centroids, not contact locations. Evidence images are available only for relations with recorded review frames. Color priority is placement orange, surface cyan, size/category purple, then center gray.

`--show_nodes`, `--show_bboxes`, and `--show_edges` select initial overlays. `--static_view` retains the static renderer. `--show_rgb` adds a synchronized source RGB pane.

## Local Tk runtime

If the installed conda Tk lacks scalable fonts, the entry point uses the private Xft-enabled runtime under `~/.cache/realsg-viewer/tk`. It does not replace system or conda libraries. Setup prepares this runtime automatically, including for virtual environments based on Conda. To prepare or verify it separately, run these commands from the repository root:

```bash
realsg/.runtime/main/bin/python -B script/prepare_viewer_runtime.py
realsg/.runtime/main/bin/python -B script/prepare_viewer_runtime.py --check
```

Preparation downloads Ubuntu Tcl/Tk packages only when needed. Set `REALSG_VIEWER_TK_RUNTIME` to use a custom cache directory. The check loads Tk and verifies the panel font when DISPLAY is set. Normal viewer startup does not download software. Screenshots capture the point-cloud viewports, with state and camera synchronization JSON saved separately.
