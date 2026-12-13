"""Public product index and private package inventory, with legacy readers."""
from pathlib import Path
import json

PACKAGE_INDEX = 'construction/package.json'


def package_manifest(root, public=None):
    root = Path(root)
    if public is None:
        public = json.loads((root / 'product.json').read_text())
    if 'construction' in public:
        if public['construction'] != PACKAGE_INDEX:
            raise ValueError('Invalid construction index')
        path = root / PACKAGE_INDEX
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Unsafe construction index')
        package = json.loads(path.read_text())
        if isinstance(package.get('files'), dict):
            package = {**{k: v for k, v in public.items() if k != 'construction'},
                       'status': 'packaged', 'scene_file_closure_complete': True,
                       'files': [{'path': k, 'sha256': v} for k, v in package['files'].items()]}
    else:
        package = public  # Existing frozen products remain readable.
    if package.get('status') != 'packaged' or package.get('scene_file_closure_complete') is not True:
        raise ValueError('Product packaging is incomplete')
    rows = package.get('files')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Empty product inventory')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('path'), str) or not row.get('sha256'):
            raise ValueError('Invalid product inventory entry')
        relative = Path(row['path'])
        if (relative.is_absolute() or not (root / relative).resolve().is_relative_to(root.resolve())
                or row['path'] in seen):
            raise ValueError('Unsafe or duplicate product inventory path')
        seen.add(row['path'])
    if 'construction' in public and ('product.json' not in seen or PACKAGE_INDEX in seen):
        raise ValueError('Invalid public index binding')
    return package


def published_product(root, public=None):
    """Small metadata read for dashboards; never hash scene assets."""
    try:
        root=Path(root)
        if public is None:public=json.loads((root/'product.json').read_text())
        if public.get('construction') == PACKAGE_INDEX:
            # Dashboard status must not resolve thousands of E-drive assets.
            # Verification belongs to the publisher and data consumers.
            index=root/PACKAGE_INDEX
            if index.is_symlink():return False
            value=json.loads(index.read_text())
            rows=value.get('files')
            if isinstance(rows,dict):
                return ('product.json' in rows and PACKAGE_INDEX not in rows
                        and all(isinstance(k,str) and isinstance(v,str) and bool(v)
                                for k,v in rows.items()))
        package_manifest(root, public)
        return True
    except (OSError, ValueError, TypeError):
        return False


def public_graph(graph):
    result = {key: value for key, value in graph.items()
              if key in {'object_nodes', 'edge_hypotheses'}}
    # Retain actual legacy data, but never publish the unused empty placeholder.
    free = graph.get('free_space_nodes')
    if free and free.get('nodes'):
        result['free_space_nodes'] = free
    result['geometry_provenance'] = {key: value for key, value in graph.get('geometry_provenance', {}).items()
                                     if key in {'source', 'coordinate_frame', 'length_unit', 'row_mapping'}}
    if 'relation_metadata' in graph:
        result['relation_metadata'] = public_relations(graph['relation_metadata'])
    # This label describes a calibration process, not an edge property.
    result['edge_hypotheses'] = {
        key: {k: v for k, v in hypothesis.items() if k != 'confidence_status'}
        for key, hypothesis in graph.get('edge_hypotheses', {}).items()}
    return result


def public_relations(bundle):
    result = {key: value for key, value in bundle.items() if key in {
        'coordinate_frame', 'length_unit', 'gravity', 'direction_convention', 'node_names', 'edges'}}
    if 'gravity' in result:
        result['gravity'] = {'up': result['gravity'].get('up')}
    return result


def public_hierarchy(hierarchy):
    result = {key: value for key, value in hierarchy.items() if key in {
        'child_to_parent', 'arrays', 'coarse_nodes', 'fine_nodes', 'structure_points', 'fixed_identity_counts'}}
    result['arrays'] = {'path': hierarchy['arrays']['path']}
    return result


def portable_visualization(config):
    """Describe views using assets relative to the scene directory."""
    levels = config['levels']
    views = {
        'graph': {'level': 'coarse', 'show_rgb': False},
        'linked_rgb_and_graph': {'level': 'coarse', 'show_rgb': True},
        'coarse_objects': {'level': 'coarse_objects', 'show_rgb': False},
    }
    if 'fine' in levels:
        views['fine'] = {'level': 'fine', 'show_rgb': True}
    result = {k: config[k] for k in ('point_count', 'object_count', 'assets',
        'instance_color_semantics', 'interactive_overlays') if k in config}
    result.update(levels=levels, views=views)
    fence = chr(96) * 3
    instructions = (
        '# RealSG product visualization\n\n'
        'Run from the repository root in an environment with RealSG installed; replace SCENE with the product directory. '
        'Moving a product does not require configuration changes.\n\n'
        + fence + 'bash\npython script/visualize_map.py --product SCENE --level coarse --show_rgb\n'
        'python script/visualize_map.py --product SCENE --level coarse_objects\n'
        + ('python script/visualize_map.py --product SCENE --level fine --show_rgb\n' if 'fine' in levels else '')
        + fence + '\n\n'
        '1: boxes; 2: centers; 3: center relations; 4: surface relations; 5: placement; 6: size/category; 7: centroid/box center/both.\n'
        'Shift+left-click: select a node; Ctrl+scroll: adjust radius; G: global/local; X: cross-level; 0: clear overlays; '
        'Esc: clear selection; R: reset view; H: toggle panel.\n'
        'Blue marks centroids and green marks box centers. Edge values and links always use centroids. Surface distances appear in the details; link endpoints do not indicate contact locations.\n')
    return result, instructions


def product_view_paths(root, level):
    """Resolve view assets without loading geometry or starting a GUI."""
    root = Path(root).expanduser().resolve(strict=True)
    public = json.loads((root / 'product.json').read_text())
    levels = public.get('levels', {})
    if level not in levels:
        raise ValueError('Unknown product level: ' + level)
    def asset(relative):
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError('Invalid viewer asset')
        path = root / relative
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError('Unsafe or missing viewer asset: ' + relative)
        return str(path)
    return {'map_ply_path': asset(levels[level]['ply']),
            'topology_map_path': asset(levels[level]['map']),
            'compare_rgb_path': asset(public['source_rgb'])}


def validate_public_data(value):
    """Reject machine-specific/runtime metadata after final data projection."""
    from pathlib import PureWindowsPath
    forbidden = {'schema', 'schema_version', 'pipeline_provenance', 'frontend',
        'run_id', 'exporter', 'GT_used', 'GT_used_for_generation',
        'quality_independently_accepted', 'status', 'sha256', 'bytes', 'role',
        'original_path', 'confidence_status', 'publish_directory'}
    def walk(item):
        if isinstance(item, dict):
            rejected = forbidden.intersection(item)
            if rejected:
                raise ValueError('Runtime metadata in delivered data: ' + ', '.join(sorted(rejected)))
            for child in item.values():
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
        elif isinstance(item, str) and (Path(item).is_absolute() or PureWindowsPath(item).is_absolute()):
            raise ValueError('Machine path in delivered data: ' + item)
    walk(value)
