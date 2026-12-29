"""Final data projection; construction history lives outside scene products."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tarfile
import tempfile

from . import mask_source
from .graph_contract import load_json, sha256_file


FINAL_FILES = {
    'source_manifest.json', 'source_geometry.npz', 'ownership.npz', 'coarse_objects.npz',
    'hierarchy.npz', 'features.json', 'fine_features.json', 'semantics.json',
    'fine_semantics.json', 'observations.json', 'fine_observations.json',
    'semantic_manifest.json', 'fine_semantic_manifest.json',
}
PUBLIC_TOP_LEVEL={'product.json','VISUALIZE.md','visualization_config.json','source_rgb.ply',
    'hierarchy.json','scene_relations.json','instance_cloud.ply','topology_map.json',
    *{'instance_cloud_'+level+'.ply' for level in ('coarse','coarse_objects','fine')},
    *{'topology_map_'+level+'.json' for level in ('coarse','coarse_objects','fine')}}
CODE_SUFFIXES={'.py','.pyc','.pyo','.sh','.bash','.ps1','.bat','.cmd','.js','.mjs','.cjs',
               '.cpp','.cc','.c','.h','.hpp','.exe','.dll','.so'}
CODE_FIELDS={'implementation','joint_implementation','protocol_code','code_assets',
             'source_assets','worker','worker_path','runner','exporter','builder'}


def validate_delivery_tree(root,files):
    """No source, executables or unindexed files may enter final products."""
    root=Path(root).resolve();expected=set(files)
    actual=set()
    for path in root.rglob('*'):
        if path.is_symlink():raise ValueError('Symlink in delivered product: '+str(path))
        if not path.is_file():continue
        rel=path.relative_to(root).as_posix();actual.add(rel)
        if path.suffix.lower() in CODE_SUFFIXES:raise ValueError('Code in delivered product: '+rel)
        if len(path.relative_to(root).parts)==1 and rel not in PUBLIC_TOP_LEVEL:
            raise ValueError('Unexpected top-level product file: '+rel)
    if actual!=expected:raise ValueError('Unindexed or missing product files: '+str(sorted(actual^expected)))
    def walk(value):
        if isinstance(value,dict):
            if CODE_FIELDS.intersection(value):raise ValueError('Code metadata in delivered product')
            for child in value.values():walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
        elif isinstance(value,str) and Path(value).suffix.lower() in CODE_SUFFIXES:
            raise ValueError('Source reference in delivered product: '+value)
    for rel in expected:
        if rel.endswith('.json'):walk(load_json(root/rel))


def data_only(value):
    """References need a relative path; integrity is stored once in the index."""
    if isinstance(value, dict):
        return {k: data_only(v) for k, v in value.items() if k not in {
            'schema', 'schema_version', 'sha256', 'bytes', 'role', 'original_path',
            'owner_partition_sha256', 'GT_used', 'GT_used_for_generation'}}
    if isinstance(value, list):
        return [data_only(v) for v in value]
    return value


def feature_space_identity(space):
    # Keep the exact old identity digest: it binds weights AND preprocessing.
    # Only our old display prefix changes; official model names remain intact.
    prefix, sep, digest = space.partition(':')
    if prefix == 'sbert_name_or_description384_v1' and sep:
        return 'MiniLM:' + digest
    return space


def observations(rows):
    result = {}
    for key, items in rows.items():
        unique = {}
        for row in items:
            if 'frame_id' not in row:
                continue
            item = {k: row[k] for k in ('frame_id', 'group_id', 'bbox_xyxy') if k in row}
            unique[json.dumps(item, sort_keys=True)] = item
        result[key] = list(unique.values())
    return result


def features(rows):
    result = {}
    for key, kinds in rows.items():
        result[key] = {}
        for kind, row in kinds.items():
            item = {k: row[k] for k in ('valid', 'values', 'dimensions', 'dimension',
                                      'visible_view_groups') if k in row}
            if row.get('feature_space_id'):
                item['feature_space_id'] = feature_space_identity(row['feature_space_id'])
            result[key][kind] = data_only(item)
    return result


def feature_registry(manifest):
    spaces = {}
    for key, spec in manifest.get('feature_spaces', {}).items():
        # Model/checkpoint identity is necessary for comparing embeddings.
        spaces[feature_space_identity(key)] = {k: v for k, v in spec.items()
            if k not in {'feature_space_id', 'schema'}}
    return {'feature_spaces': spaces}


def semantics(rows):
    import re
    result={key: {k: v for k, v in row.items() if k in {
        'name', 'description', 'node_role', 'parent_point_fraction', 'entity_type'}}
        for key, row in rows.items()}
    for row in result.values():
        if isinstance(row.get('description'),str):
            row['description']=re.sub(r'\bin v([0-9]+)\b',r'in view \1',row['description'])
    return result


def source_manifest(source):
    return data_only({k: v for k, v in source.items() if k in {
        'dataset', 'scan_id', 'length_unit', 'coordinate_frame', 'source_geometry',
        'frames', 'intrinsics_depth', 'intrinsics_rgb', 'depth_scale', 'depth_type',
        'camera_extrinsics', 'mapping_semantics', 'estimated_rgbd_geometry'}})


def methods(config, has_hierarchy, has_relations):
    p = config.get('execution_policy.json', {})
    gpt = config.get('gpt_public_settings.json', {})
    result = {
        'geometry': {'method': 'RGB-D back-projection and voxel fusion',
                     'voxel_size_m': p.get('source_voxel_m'),
                     'depth_filter': 'independent-view first-surface agreement',
                     'outlier_filter': 'statistical nearest-neighbor distance',
                     'node_position': 'equal-weight centroid of retained observed 3D points',
                     'box_center': 'box_center; also node position plus shape.center_offset in world axes'},
        'coarse_nodes': {'mask_model': ('UnSAMv2+ adaptive masks with RGB-D consensus'
                                       if p.get('mask_source') == mask_source.DEFAULT else p.get('mask_source', 'automatic mask generation')),
                         'association': 'MV3DIS geometry region growth',
                         'region_affinity_threshold': p.get('mv3dis_region_growth_threshold'),
                         'semantic_merging': 'multi-view object recognition and merge review'},
        'recognition': {'model': gpt.get('model')},
        'embeddings': 'construction/final/semantic_manifest.json',
    }
    if p.get('mirror_detection', {}).get('enabled'):
        result['geometry']['mirror_filter'] = 'DAM masks and multi-view finite mirror plane'
    if p.get('spatial_boundary', {}).get('enabled'):
        result['geometry']['room_boundary'] = 'SpatialLM layout with conservative depth crop'
    if has_hierarchy:
        result['fine_nodes'] = {
            'identities': 'multi-view recognition fixes the identity set in each coarse parent',
            'association': ('SegMASt3R pair features and camera-metric spatial association'
                            if p.get('hierarchy', {}).get('route') == 'fixed_identity_segmast3r'
                            else 'AMG source-point correspondence and same-parent identity grouping'),
            'completion': 'review remaining masks, then assign points to existing same-parent identities',
            'feature_registry': 'construction/final/fine_semantic_manifest.json',
        }
    if has_relations:
        result['relations'] = {'geometry': 'observed-point centroids, sampled observed-surface distances and observed extents',
                               'placement': 'shared coarse/fine multi-view visual review'}
    def present(v):
        if isinstance(v, dict):return {k: present(x) for k, x in v.items() if x is not None}
        return v
    return present(result)


def compact_product(product, *, scene_id, has_hierarchy, has_relations, configuration):
    """Archive rich originals before deleting any staged construction history.

    Called only after native geometry and all old references have been checked.
    A failure leaves the caller's build and paid caches intact.
    """
    root = product.output
    keep = set()
    replacements = {}
    for rel, row in product.files.items():
        path = Path(rel)
        if rel in PUBLIC_TOP_LEVEL or (path.parent.as_posix() == 'construction/final' and path.name in FINAL_FILES):
            if path.suffix.lower() not in CODE_SUFFIXES:keep.add(rel)
        elif row['role'] in {'build_rgb', 'build_depth', 'build_pose', 'camera_calibration',
                             'mirror_effective_depth', 'final_owner_projected_mask',
                             'final_fine_mask', 'final_owner_regions', 'final_mask_index',
                             'final_fine_mask_index'}:
            if path.suffix.lower() not in CODE_SUFFIXES:keep.add(rel)
    for rel in sorted(keep):
        if not rel.endswith('.json'):
            continue
        value = load_json(root / rel)
        name = Path(rel).name
        if name in {'observations.json', 'fine_observations.json'}:
            value = observations(value)
        elif name in {'features.json', 'fine_features.json'}:
            value = features(value)
        elif name in {'semantic_manifest.json', 'fine_semantic_manifest.json'}:
            value = feature_registry(value)
        elif name in {'semantics.json', 'fine_semantics.json'}:
            value = semantics(value)
        elif name == 'source_manifest.json':
            value = source_manifest(value)
        elif name.startswith('topology_map'):
            value = copy.deepcopy(value)
            for node in value.get('object_nodes', {}).get('nodes', {}).values():
                for key in ('name_status', 'source_uid', 'support_group_count'):
                    node.pop(key, None)
        value = data_only(value)
        replacements[rel] = value
    replacements['construction/methods.json'] = methods(configuration, has_hierarchy, has_relations)
    # Descriptions are node data, rather than a hidden history of naming calls.
    for suffix, semantic in [('coarse', 'semantics.json'), ('coarse_objects', 'semantics.json'),
                              ('fine', 'fine_semantics.json')]:
        graph = replacements.get('topology_map_' + suffix + '.json')
        sem = replacements.get('construction/final/' + semantic, {})
        if graph:
            for key, node in graph.get('object_nodes', {}).get('nodes', {}).items():
                if sem.get(key, {}).get('description'):
                    node['description'] = sem[key]['description']
    history = set(product.files) - keep
    changed = {rel for rel, value in replacements.items() if rel in product.files
               and value != load_json(root / rel)}
    records_root = Path(os.environ.get('REALSG_PRODUCT_RECORDS_ROOT',
        str(Path.home() / 'datasets/research_records/product_delivery')))
    records_root.mkdir(parents=True, exist_ok=True)
    record = Path(tempfile.mkdtemp(prefix=str(scene_id) + '_', dir=records_root))
    archive = record / 'construction_history.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=1) as tar:
        for rel in sorted(history | changed):
            tar.add(root / rel, arcname=rel, recursive=False)
    receipt = {'scene_id': scene_id, 'archive': archive.name,
               'sha256': sha256_file(archive), 'files': sorted(history | changed),
               'published_product': load_json(root / 'visualization_config.json').get('publish_directory'),
               'shared_product_assets': {rel: product.files[rel]['sha256']
                                         for rel in sorted(keep - changed)},
               'removed_bytes': sum(product.files[rel]['bytes'] for rel in history)}
    (record / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    # The archive is durable before work-cache cleanup can occur.
    for p in (archive, record / 'receipt.json'):
        with p.open('rb') as stream:os.fsync(stream.fileno())
    fd=os.open(record, os.O_RDONLY | os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    for rel in history:
        (root / rel).unlink()
    for rel, value in replacements.items():
        p = root / rel;p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        keep.add(rel)
    for p in sorted(root.rglob('*'), key=lambda x: len(x.parts), reverse=True):
        if p.is_dir() and not any(p.iterdir()):p.rmdir()
    # Rebuild the internal lookup after changing JSON content. No stale digests.
    old = product.files
    product.files = {};product.content = {}
    for rel in sorted(keep):
        p = root / rel
        product.files[rel] = {'path': rel, 'sha256': sha256_file(p), 'bytes': p.stat().st_size,
                              'role': old.get(rel, {}).get('role', 'construction_method')}
    # Every final path reference must resolve within the closed product.
    def check_paths(value):
        if isinstance(value,dict):
            if isinstance(value.get('path'),str):
                ref=Path(value['path'])
                if ref.is_absolute() or not (root/ref).resolve().is_relative_to(root.resolve()) or value['path'] not in keep:
                    raise ValueError('Invalid delivered data reference: '+str(ref))
            for child in value.values():check_paths(child)
        elif isinstance(value,list):
            for child in value:check_paths(child)
    from .product_format import validate_public_data
    for value in replacements.values():
        check_paths(value)
        validate_public_data(value)
    validate_delivery_tree(root,keep)
    print(json.dumps({'status': 'product_history_archived', 'scene': scene_id,
                      'research_record': str(record), 'history_files': len(history),
                      'product_files': len(keep)}), flush=True)
    return record
