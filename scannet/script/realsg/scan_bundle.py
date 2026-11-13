"""Import native single-scan graph assets without changing source results.

Only scalar binary-little-endian PLY vertices are indexed in this first
adapter. Indices are original asset rows, not reconstructed RGB-D pixels.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import math
import os
import tempfile

from .graph_contract import (AssetRef, ContractError, SCHEMA_VERSION, ScanBundle,
                             load_json, pointer, source_uid)


def _scene_asset(scene: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ContractError('An asset must have a nonempty relative path')
    candidate = (scene / relative).resolve(strict=True)
    if not candidate.is_relative_to(scene) or not candidate.is_file():
        raise ContractError(f'Asset escapes source scene: {relative}')
    return candidate


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ContractError(f'{name} must be a JSON object')
    return value


def _vector(value, dimensions, name):
    if not isinstance(value, list) or len(value) != dimensions:
        raise ContractError(f'{name} must have {dimensions} entries')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in value):
        raise ContractError(f'{name} must contain finite numbers')


def _feature(node, field, location, declared_space=None):
    values = node.get(field)
    result = {'source_pointer': location, 'field': field,
              'declared_feature_space': declared_space,
              'weights_sha256': None, 'preprocessing': None,
              'compatibility_status': 'unverified_source_metadata',
              'values_modified': False}
    if values is None or values == []:
        return {**result, 'status': 'missing', 'dimensions': None}
    if not isinstance(values, list):
        raise ContractError(f'Feature is not a vector: {location}')
    _vector(values, len(values), location)
    return {**result, 'status': 'source_zero_vector' if not any(values) else 'available',
            'dimensions': len(values)}


def _runs(indices):
    """Lossless half-open ranges in the immutable PLY row order."""
    if not len(indices):
        return []
    import numpy as np
    cuts = np.flatnonzero(np.diff(indices) != 1) + 1
    return [[int(group[0]), int(group[-1])+1] for group in np.split(indices, cuts)]


def index_native_ply(path: Path, expected_ids: set[str]) -> tuple[dict, dict]:
    import numpy as np
    types = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
             'short': '<i2', 'int16': '<i2', 'ushort': '<u2', 'uint16': '<u2',
             'int': '<i4', 'int32': '<i4', 'uint': '<u4', 'uint32': '<u4',
             'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8'}
    properties = []
    count = None
    current = None
    fmt = None
    with Path(path).open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ContractError('Not a PLY asset')
        for _ in range(4096):
            line = stream.readline()
            if not line or len(line) > 65536:
                raise ContractError('Invalid PLY header')
            tokens = line.decode('ascii').strip().split()
            if not tokens:
                continue
            if tokens[0] == 'format':
                if len(tokens) != 3:
                    raise ContractError('Malformed PLY format declaration')
                fmt = tokens[1]
            elif tokens[0] == 'element':
                if len(tokens) != 3:
                    raise ContractError('Malformed PLY element declaration')
                if count is None and tokens[1] != 'vertex' and int(tokens[2]) != 0:
                    raise ContractError('First populated PLY element must be vertex')
                current = tokens[1]
                if current == 'vertex':
                    if count is not None:
                        raise ContractError('Repeated PLY vertex element')
                    count = int(tokens[2])
            elif tokens[0] == 'property' and current == 'vertex':
                if len(tokens) != 3 or tokens[1] not in types:
                    raise ContractError('Unsupported PLY vertex property (lists are not indexed)')
                properties.append((tokens[2], types[tokens[1]]))
            elif tokens[0] == 'end_header':
                offset = stream.tell()
                break
        else:
            raise ContractError('PLY header too large')
    if fmt != 'binary_little_endian' or count is None or count < 0:
        raise ContractError('First importer requires binary_little_endian scalar PLY vertices')
    names = [name for name, _ in properties]
    if len(names) != len(set(names)) or not set(('x', 'y', 'z', 'red', 'green', 'blue')) <= set(names):
        raise ContractError('PLY needs unique x/y/z/red/green/blue properties')
    dtype = np.dtype(properties)
    if offset+count*dtype.itemsize > path.stat().st_size:
        raise ContractError('Truncated PLY vertices')
    data = (np.memmap(path, mode='r', offset=offset, dtype=dtype, shape=(count,))
            if count else np.empty(0, dtype=dtype))
    if any(dtype.fields[c][0] != np.dtype('u1') for c in ('red', 'green', 'blue')):
        raise ContractError('Instance PLY RGB must be uint8 base-255 digits')
    for c in ('x', 'y', 'z'):
        if not np.isfinite(data[c]).all():
            raise ContractError('Nonfinite PLY coordinates')
    if any(np.any(data[c] == 255) for c in ('red', 'green', 'blue')):
        raise ContractError('Noncanonical base-255 RGB digit 255')
    encoded = (data['red'].astype(np.int64) + 255*data['green'].astype(np.int64)
               + 255**2*data['blue'].astype(np.int64))
    for key in expected_ids:
        if not key.isdecimal() or str(int(key)) != key or not 0 < int(key) < 255**3:
            raise ContractError(f'Object ID cannot be canonically encoded: {key}')
    actual = {str(int(i)) for i in np.unique(encoded) if i != 0}
    if actual != expected_ids:
        raise ContractError(f'Geometry ID mismatch: missing={sorted(expected_ids-actual)}, '
                            f'unknown={sorted(actual-expected_ids)}')
    supports = {key: {'domain': 'artifact_row', 'row_count': int(np.count_nonzero(encoded == int(key))),
                      'row_ranges': _runs(np.flatnonzero(encoded == int(key)))}
                for key in sorted(expected_ids)}
    return {'vertex_count': count, 'background_row_count': int(np.count_nonzero(encoded == 0)),
            'format': fmt, 'row_order_preserved': True,
            'color_semantics': 'base255_instance_id_not_rgb_appearance'}, supports


def load_scan_bundle(scene, *, dataset: str, scan_id: str, source_namespace: str,
                     geometry_variant_id: str = 'source_published',
                     manifest=None, environment_id=None, grouping_source=None) -> ScanBundle:
    scene = Path(scene).expanduser().resolve(strict=True)
    for label, value in [('dataset', dataset), ('scan_id', scan_id),
                         ('source_namespace', source_namespace), ('geometry_variant_id', geometry_variant_id)]:
        if not isinstance(value, str) or not value.strip():
            raise ContractError(f'{label} must be explicit and nonempty')
    if any(value is not None and (not isinstance(value, str) or not value.strip())
           for value in (environment_id, grouping_source)):
        raise ContractError('Environment membership and its source must be nonempty strings')
    if (environment_id is None) != (grouping_source is None):
        raise ContractError('Environment ID and grouping source must be supplied together')
    graph_ref = AssetRef.capture(_scene_asset(scene, 'topology_map.json'), 'source_graph')
    graph = _mapping(load_json(Path(graph_ref.path)), 'source graph')
    objects = _mapping(_mapping(graph.get('object_nodes'), 'object_nodes').get('nodes'), 'object nodes')
    free = _mapping(_mapping(graph.get('free_space_nodes'), 'free_space_nodes').get('nodes'), 'free space nodes')
    if set(objects) & set(free):
        raise ContractError('Object/free-space native IDs collide')
    parts = _mapping(graph.get('part_nodes', {}), 'part_nodes')
    pipeline = _mapping(graph.get('pipeline_provenance', {}), 'pipeline provenance')
    provenance_key = ('partaware_provenance'
                      if 'partaware_provenance' in graph and 'realsg_provenance' not in graph
                      else 'realsg_provenance')  # Legacy graphs remain readable.
    graph_provenance = _mapping(graph.get(provenance_key, {}), 'graph provenance')
    assets = []
    limitations = ['No persistent identity, common coordinate frame, or state equivalence inferred.',
                   'Asset row support is not a raw RGB-D pixel/voxel inverse map.',
                   'Imported source confirmation/confidence is not independently audited truth.']
    for source in (graph_provenance, pipeline.get('recognition', {})):
        if not isinstance(source, dict):
            continue
        for key, expected in [('dataset', dataset), ('scene_id', scan_id)]:
            if source.get(key) is not None and str(source[key]) != expected:
                raise ContractError(f'Declared {key} disagrees with graph provenance')
    for name in ['run_receipt.json', 'v19_restoration_receipt.json', 'recognition_provenance.json',
                 'frontend_provenance.json']:
        if (scene/name).exists():
            assets.append(AssetRef.capture(_scene_asset(scene, name), name))
    manifest = manifest or pipeline.get('input_manifest') or graph_provenance.get('manifest')
    conventions = {'length_unit': 'unknown', 'pose_convention': 'unknown',
                   'world_frame': 'unknown', 'depth_type': 'unknown',
                   'depth_scale': None, 'input_mode': 'unknown',
                   'evidence_status': 'missing_manifest', 'raw_frame_assets_verified': False}
    if manifest:
        path = Path(manifest).expanduser()
        path = path if path.is_absolute() else scene/path
        if path.is_file():
            ref = AssetRef.capture(path, 'input_manifest')
            capture = _mapping(load_json(path), 'input manifest')
            if str(capture.get('dataset')) != dataset or str(capture.get('scene_id')) != scan_id:
                raise ContractError('Manifest identity does not match requested scan')
            frames = capture.get('frames', [])
            if not isinstance(frames, list) or any(not isinstance(f, dict) for f in frames):
                raise ContractError('Manifest frames must be object records')
            frame_ids = [str(f['frame_id']) for f in frames]
            if len(frame_ids) != len(set(frame_ids)):
                raise ContractError('Duplicate frame IDs')
            mode = ('source_declared_sensor_rgbd' if capture.get('source_sensor') and frames
                    and all(f.get('rgb') and f.get('depth') and f.get('pose') for f in frames)
                    else 'unknown')
            conventions.update({key: capture.get(key, conventions[key]) for key in
                                ('length_unit', 'pose_convention', 'world_frame', 'depth_type', 'depth_scale')})
            conventions.update({'input_mode': mode, 'evidence_status': 'source_manifest_declared',
                                'manifest_path': ref.path, 'frame_ids': frame_ids,
                                'declaration_is_measurement_validation': False,
                                'depth_source_declaration': capture.get('source_sensor')})
            assets.append(ref)
        else:
            limitations.append(f'Referenced input manifest unavailable: {path}')
    else:
        limitations.append('No input manifest reference; coordinates/units remain unknown.')
    geom = _mapping(graph.get('geometry_provenance', {}), 'geometry provenance')
    if not geom.get('source'):
        raise ContractError('No authoritative geometry_provenance.source; refuse filename guessing')
    geometry_path = _scene_asset(scene, geom['source'])
    geometry_ref = AssetRef.capture(geometry_path, 'object_instance_geometry')
    assets.append(geometry_ref)
    geometry_info, supports = index_native_ply(geometry_path, set(objects))
    geometry_info.update({'asset': geometry_ref.path, 'asset_sha256': geometry_ref.sha256,
                          'support_domain': 'artifact_row', 'raw_measurement_mapping': 'unavailable',
                          'physical_source': 'source_declared_not_revalidated',
                          'source_declaration_pointer': '/geometry_provenance'})
    nodes = []
    uid_by_kind = {}
    namespaces = {'object': source_namespace+'/native_objects',
                  'part': source_namespace+'/part_nodes', 'free_space': source_namespace+'/free_space_nodes'}
    for kind, collection in [('object', objects), ('part', parts), ('free_space', free)]:
        for key, node in sorted(collection.items()):
            _mapping(node, f'{kind} {key}')
            if str(node.get('id')) != key:
                raise ContractError(f'{kind} key/id mismatch: {key}')
            _vector(node.get('position'), 3, f'{kind} {key} position')
            namespace = namespaces[kind]
            uid = source_uid(dataset, scan_id, namespace, key)
            uid_by_kind[kind, key] = uid
            path = pointer('object_nodes', 'nodes', key) if kind == 'object' else (
                pointer('part_nodes', key) if kind == 'part' else pointer('free_space_nodes', 'nodes', key))
            features = []
            support = {'domain': 'unavailable', 'reason': 'No exact geometry mapping recorded'}
            if kind == 'object':
                features = [_feature(node, field, path+'/'+field) for field in
                            ('visual_embedding', 'text_embedding')]
                support = {**supports[key], 'asset_sha256': geometry_ref.sha256, 'asset_path': geometry_ref.path}
            elif kind == 'part':
                features = [_feature(node, 'semantic_embedding', path+'/semantic_embedding',
                                     node.get('semantic_feature_space'))]
                parent = node.get('parent_id')
                if parent is not None and str(parent) not in objects:
                    raise ContractError(f'Dangling part parent: {key}')
                part_file = scene/'parts'/f'{key}.points.npy'
                # Only accept path components, never arbitrary IDs as filenames.
                if Path(key).name == key and part_file.is_file():
                    import numpy as np
                    part_file = _scene_asset(scene, str(part_file.relative_to(scene)))
                    ref = AssetRef.capture(part_file, 'part_geometry')
                    points = np.load(part_file, mmap_mode='r', allow_pickle=False)
                    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                        raise ContractError(f'Invalid part geometry: {key}')
                    if node.get('point_count') is not None and node['point_count'] != len(points):
                        raise ContractError(f'Part point count disagrees with asset: {key}')
                    assets.append(ref)
                    support = {'domain': 'artifact_row', 'asset_path': ref.path,
                               'asset_sha256': ref.sha256, 'row_count': len(points),
                               'row_ranges': [[0, len(points)]] if len(points) else [],
                               'parent_support_mapping': 'unavailable'}
            nodes.append({'uid': uid, 'source_namespace': namespace, 'source_record_id': key,
                          'source_pointer': path, 'source_kind': kind,
                          'source_declared_node_type': node.get('node_type', kind),
                          'source_name': node.get('name'), 'entity_id': None, 'state_id': None,
                          'features': features, 'support': support,
                          'source_status': node.get('status'),
                          'source_parent_id': node.get('parent_id') if kind == 'part' else None})
    relations = []
    hypotheses = _mapping(graph.get('edge_hypotheses'), 'edge hypotheses')
    for hypothesis, value in sorted(hypotheses.items()):
        _mapping(value, 'edge hypothesis')
        for key, edge in sorted(_mapping(value.get('edges'), 'hypothesis edges').items()):
            _mapping(edge, 'native edge')
            a, b = str(edge.get('source_id')), str(edge.get('target_id'))
            def native_uid(local):
                if local in objects and local in free:
                    raise ContractError(f'Ambiguous native endpoint: {local}')
                if local in objects: return uid_by_kind['object', local]
                if local in free: return uid_by_kind['free_space', local]
                raise ContractError(f'Dangling native endpoint: {local}')
            if not isinstance(edge.get('distance'), (int, float)) or not math.isfinite(edge['distance']):
                raise ContractError('Nonfinite/missing edge distance')
            _vector(edge.get('direction'), 3, 'edge direction')
            relations.append({'uid': source_uid(dataset, scan_id, source_namespace+'/edge_hypotheses',
                                                  pointer(hypothesis, key)),
                              'source_uid': native_uid(a), 'target_uid': native_uid(b),
                              'source_pointer': pointer('edge_hypotheses', hypothesis, 'edges', key),
                              'source_hypothesis': hypothesis, 'relation_kind': 'legacy_native',
                              'description': edge.get('description'), 'scan_scope': [scan_id]})
    part_relations = graph.get('part_relations', [])
    if not isinstance(part_relations, list):
        raise ContractError('part_relations must be a list')
    for index, edge in enumerate(part_relations):
        _mapping(edge, 'part relation')
        a, b = str(edge.get('source_id')), str(edge.get('target_id'))
        if ('part', a) not in uid_by_kind or ('object', b) not in uid_by_kind:
            raise ContractError('Dangling native part relation')
        if str(parts[a].get('parent_id')) != b:
            raise ContractError('Part relation disagrees with source parent_id')
        relations.append({'uid': source_uid(dataset, scan_id, source_namespace+'/part_relations', str(index)),
                          'source_uid': uid_by_kind['part', a], 'target_uid': uid_by_kind['object', b],
                          'source_pointer': pointer('part_relations', str(index)),
                          'relation_kind': 'source_part_relation', 'description': edge.get('description'),
                          'scan_scope': [scan_id], 'source_status': parts[a].get('status')})
    counts = Counter(n['source_kind'] for n in nodes)
    bundle = ScanBundle(SCHEMA_VERSION, dataset, scan_id, source_namespace, geometry_variant_id,
                        environment_id, {'status': 'explicit_user_declaration' if environment_id else 'unassigned',
                                         'source': grouping_source},
                        graph_ref, tuple(assets), conventions, tuple(nodes), tuple(relations), geometry_info,
                        {'source_pipeline_version': pipeline.get('version'),
                         'source_basis': pipeline.get('source_basis'),
                         'semantic_provider': pipeline.get('recognition', {}).get('provider'),
                         'source_graph_provenance_pointers': ['/pipeline_provenance', '/' + provenance_key],
                         'extended_scene_graph': 'preserved_by_source_reference_not_double_imported',
                         'counts': dict(counts)},
                        {'native_graph_readback': 'source_reference',
                         'asset_row_support': True, 'raw_pixel_support': False,
                         'cross_scan_identity': False, 'state_equivalence': False,
                         'physical_parent_inference': False, 'new_semantic_inference': False,
                         'new_direction_contact': False, 'dense_patch_features': False},
                        tuple(limitations))
    # Detect any source mutation during indexing before returning a usable record.
    verify_bundle_sources(bundle)
    return ScanBundle.from_dict(bundle.to_dict())


def verify_bundle_sources(bundle: ScanBundle) -> None:
    for asset in (bundle.source_graph, *bundle.source_assets):
        asset.verify()


def write_scan_bundle(bundle: ScanBundle, output) -> Path:
    """Publish a fresh sidecar atomically; never overwrite a source or old run."""
    output = Path(output).expanduser().resolve()
    source_scene = Path(bundle.source_graph.path).parent
    if output == source_scene or output.is_relative_to(source_scene):
        raise ContractError('Output must be outside the source scene')
    if output in {Path(a.path) for a in (bundle.source_graph, *bundle.source_assets)}:
        raise ContractError('Output aliases a source asset')
    verify_bundle_sources(bundle)
    payload = json.dumps(bundle.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.scan-bundle-', dir=output.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link publication is atomic and refuses an existing destination.
        os.link(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return output


def read_scan_bundle(path, *, verify_sources=True) -> ScanBundle:
    """Read and certify sources/indices by default; False is parse-only."""
    bundle = ScanBundle.from_dict(load_json(Path(path)))
    if verify_sources:
        verify_bundle_sources(bundle)
        # A valid source hash alone does not certify edited sidecar row ranges,
        # feature pointers or counts. Rebuild deterministically and compare.
        manifest = next((a.path for a in bundle.source_assets if a.role == 'input_manifest'), None)
        rebuilt = load_scan_bundle(Path(bundle.source_graph.path).parent,
                                   dataset=bundle.dataset, scan_id=bundle.scan_id,
                                   source_namespace=bundle.source_namespace,
                                   geometry_variant_id=bundle.geometry_variant_id,
                                   manifest=manifest, environment_id=bundle.environment_id,
                                   grouping_source=bundle.environment_grouping.get('source'))
        if rebuilt.to_dict() != bundle.to_dict():
            raise ContractError('Bundle index differs from a deterministic import of its sources')
    return bundle
