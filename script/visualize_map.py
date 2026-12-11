import os
import sys
sys.dont_write_bytecode = True
import argparse
from pathlib import Path

file_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(file_path))

if __name__ == '__main__' and not any(arg in sys.argv for arg in ('--static_view', '--check_only', '--help', '-h')):
    from utils.viewer_runtime import ensure_tk_runtime
    ensure_tk_runtime()

from utils.result_visualization import visualize_map_with_nodes



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--product", help="Packaged scene directory; resolves portable level assets")
    parser.add_argument("--level", choices=("coarse", "coarse_objects", "fine"), default="coarse")
    parser.add_argument("--map_ply_path", type=str, help="Instance point cloud; use with --topology_map_path")
    parser.add_argument("--topology_map_path", type=str, help="Topology map; use with --map_ply_path")
    parser.add_argument("--show_rgb", action="store_true",
                        help="Opt in to a linked left RGB pane; default stays the original single view")
    parser.add_argument("--compare_rgb_path", default=None,
                        help="RGB PLY override for --show_rgb; otherwise source_rgb.ply beside the instance PLY")
    parser.add_argument("--sync_log_path", default=None,
                        help="Write a new JSONL log of linked camera updates (never overwrites)")
    parser.add_argument("--node_radius", type=float, default=0.02)
    parser.add_argument("--show_bboxes", action="store_true")
    parser.add_argument("--show_edges", action="store_true")
    parser.add_argument("--show_nodes", action="store_true", help="Initially show blue node centers (key 2)")
    parser.add_argument("--static_view", action="store_true", help="Use the previous static viewer without the interaction panel")
    parser.add_argument("--node_ids",nargs='+',type=int,default=None,
                        help="Inspect only these node IDs; use --show_context_points for gray surroundings")
    parser.add_argument("--parent_id",type=int,default=None,
                        help="Inspect all fine children of this coarse node using hierarchy.json")
    parser.add_argument("--max_object_points", type=int, default=None,
                        help="Display only objects with fewer than this many PLY points; filters instance geometry; RGB pane keeps the complete source")
    parser.add_argument("--show_context_points", action="store_true",
                        help="Keep the full scene point clouds while filtering object nodes and boxes")
    parser.add_argument("--enable_picking", action="store_true",
                        help="Legacy static-view picking; interactive mode already supports Shift+left click and a node list")
    parser.add_argument("--check_only", action="store_true")
    parser.add_argument("--screenshot", default=None, help="Save a preview and close (linked mode briefly opens a window)")
    parser.add_argument('--view-front', nargs=3, type=float, default=None)
    parser.add_argument('--view-lookat', nargs=3, type=float, default=None)
    parser.add_argument('--view-zoom', type=float, default=None)
    args = parser.parse_args()
    if args.product:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realsg/script"))
        from realsg.product_format import product_view_paths
        try:
            selected = product_view_paths(args.product, args.level)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        args.map_ply_path = selected['map_ply_path']
        args.topology_map_path = selected['topology_map_path']
        if args.show_rgb and args.compare_rgb_path is None:
            args.compare_rgb_path = selected['compare_rgb_path']
    if not args.map_ply_path or not args.topology_map_path:
        parser.error("Provide --product SCENE, or both --map_ply_path and --topology_map_path")
    if args.max_object_points is not None and args.max_object_points <= 0:
        parser.error("--max_object_points must be positive")
    if args.show_context_points and args.max_object_points is None and args.node_ids is None and args.parent_id is None:
        parser.error("--show_context_points requires --max_object_points, --node_ids or --parent_id")
    if args.compare_rgb_path and not args.show_rgb:
        parser.error("--compare_rgb_path requires --show_rgb")
    if args.sync_log_path and not args.show_rgb:
        parser.error("--sync_log_path requires --show_rgb")
    comparison_rgb = (args.compare_rgb_path or str(Path(args.map_ply_path).with_name("source_rgb.ply"))) if args.show_rgb else None

    example_map_ply_path = args.map_ply_path
    example_topology_map_path = args.topology_map_path

    # Check if example files exist before running
    if os.path.exists(example_map_ply_path) and os.path.exists(example_topology_map_path):
        try:
            tracking_colors = visualize_map_with_nodes(
                map_ply_path=example_map_ply_path,
                topology_map_path=example_topology_map_path,
                node_radius=args.node_radius,
                show_bboxes=args.show_bboxes,
                show_edges=args.show_edges,
                enable_picking=args.enable_picking,
                check_only=args.check_only,
                screenshot_path=args.screenshot,
                view_front=args.view_front,
                view_lookat=args.view_lookat,
                view_zoom=args.view_zoom,
                compare_rgb_path=comparison_rgb,
                sync_log_path=args.sync_log_path,
                max_object_points=args.max_object_points,
                show_context_points=args.show_context_points,
                node_ids=args.node_ids, parent_id=args.parent_id,
                interactive=not args.static_view,
                show_nodes=args.show_nodes,
            )
            print(f"Successfully visualized map with {len(tracking_colors) if tracking_colors else 0} tracking IDs")
        except Exception as e:
            print(f"Error during map visualization: {e}",file=sys.stderr)
            sys.exit(1)
    else:
        parser.error("Point cloud or topology map not found; check the supplied product or file paths")
        print(f"Map PLY path: {example_map_ply_path}")
        print(f"Topology map path: {example_topology_map_path}")
    
    print("\nVisualization complete!")
