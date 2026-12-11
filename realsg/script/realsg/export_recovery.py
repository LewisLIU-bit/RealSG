"""Recover a validated native export whose directory publication failed."""
from pathlib import Path
import json
import numpy as np

from .frontend_contract import json_sha, verify_assets
from .frontend_export import validate_frontend_export, _publish_no_replace
from .stage_evidence import asset


def recover_final_publication(command, record_directory):
    """Run in a cancellable worker under the final-refinement lease and build lock."""
    from .stages import final_object_refinement as worker
    from .coarse_assemblies import final_coarse_lineage
    from .graph_state import load_state
    from types import SimpleNamespace
    def argument(name):
        return command[command.index('--' + name) + 1]
    output = Path(argument('output'))
    if (output / 'completion.json').exists():
        return False
    native = output / 'native'
    candidates = sorted(output.glob('native.stage-*'))
    if native.exists():
        return False
    if len(candidates) != 1:
        return False
    stage = candidates[0]
    if stage.is_symlink() or stage.resolve().parent != output.resolve():
        raise ValueError('Unsafe unpublished native recovery directory')
    receipt_path = stage / 'completion_receipt.json'
    failure_path = stage / 'failure_receipt.json'
    if not receipt_path.is_file() or not failure_path.is_file():
        return False
    failure = json.loads(failure_path.read_text())
    if (failure.get('exception') != 'OSError'
            or '[Errno 22] Invalid argument' not in failure.get('reason', '')
            or str(native) not in failure.get('reason', '')):
        return False
    records = Path(record_directory)
    preflight = json.loads((records / 'final_object_refinement_preflight.json').read_text())
    binding = preflight['binding']
    verify_assets([binding['worker'], *binding['inputs'], binding['policy']])
    source_path = Path(argument('source-manifest'))
    semantic_state = Path(argument('semantic-state'))
    args = SimpleNamespace(minimum_object_points=int(argument('minimum-object-points')),
                           minimum_unknown_points=int(argument('minimum-unknown-points')))
    bound = worker.verify_or_create_binding(output, source_path, semantic_state,
                                            argument('gpt-config'), args)
    proposals = json.loads((output / 'final_proposals.json').read_text())
    provenance = json.loads((stage / 'frontend_provenance.json').read_text())
    if provenance['input_manifest_sha256'] != json_sha(proposals):
        raise ValueError('Saved native export belongs to different final proposals')
    for key in ('features', 'semantics', 'observations'):
        if provenance['sidecar_input_sha256'][key] != json_sha(json.loads((output / ('final_' + key + '.json')).read_text())):
            raise ValueError('Saved native sidecar differs: ' + key)
    # Verify all receipt files and source inputs, then the actual 3-D rows,
    # ownership, boxes, names, features and both native readers again.
    validate_frontend_export(stage, native_readers=True)
    manifest_path = output / 'final_semantic_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    verify_assets(manifest['assets'])
    previous = load_state(semantic_state)
    old_owner = previous['owner'].astype(np.int64)
    expected = old_owner.copy()
    for rid in np.unique(old_owner):
        if rid <= 0:
            continue
        minimum = args.minimum_unknown_points if previous['semantics'][str(rid)].get('name', 'unknown') == 'unknown' else args.minimum_object_points
        if np.count_nonzero(old_owner == rid) < minimum:
            expected[old_owner == rid] = 0
    ids = sorted(int(x) for x in np.unique(expected) if x > 0)
    mapping = {old: new for new, old in enumerate(ids, 1)}
    final_owner = np.load(output / 'final_owner.npy', allow_pickle=False)
    for old, new in mapping.items():
        expected[old_owner == old] = new
    if not np.array_equal(expected, final_owner):
        raise ValueError('Saved final owner differs from frozen coarse state')
    rows = np.load(output / 'final_to_input_source_rows.npy', allow_pickle=False)
    removed = np.load(output / 'removed_source_rows.npy', allow_pickle=False)
    if len(removed) or not np.array_equal(rows, np.arange(len(final_owner))):
        raise ValueError('Unexpected physical source removal in final recovery')
    id_map = json.loads((stage / 'id_map.json').read_text())['proposal_to_native_id']
    native_owner = np.zeros(len(final_owner), dtype=np.int64)
    for proposal, native_id in id_map.items():
        native_owner[final_owner == int(proposal)] = int(native_id)
    with np.load(stage / 'ownership.npz', allow_pickle=False) as data:
        if not np.array_equal(data['owner'], native_owner):
            raise ValueError('Saved native/final owners differ')
    # Preserve the worker's final sidecar checks even when only publication
    # is retried. Native readback alone does not validate observation linkage.
    semantics = json.loads((output / 'final_semantics.json').read_text())
    features = json.loads((output / 'final_features.json').read_text())
    observations = json.loads((output / 'final_observations.json').read_text())
    expected_ids = {f'{rid:08d}' for rid in mapping.values()}
    if not (set(semantics) == set(features) == set(observations) == expected_ids):
        raise ValueError('Saved final sidecar keys differ from owner IDs')
    all_refs = set()
    for pid, rows in observations.items():
        refs = [row.get('observation_id') for row in rows]
        if (any(not isinstance(ref, str) or not ref for ref in refs)
                or len(refs) != len(set(refs)) or all_refs.intersection(refs)):
            raise ValueError('Saved final observation IDs are invalid or duplicated')
        own_refs = set(refs)
        all_refs.update(own_refs)
        if not set(semantics[pid].get('evidence_refs', [])) <= own_refs:
            raise ValueError('Saved final semantic evidence is detached')
        for modality in ('visual', 'text'):
            record = features[pid][modality]
            values = record.get('values', [])
            refs = record.get('source_observations', [])
            if (not record.get('valid') or len(values) != 384
                    or not np.isfinite(values).all() or not refs
                    or not set(refs) <= own_refs):
                raise ValueError('Saved final feature is missing or detached')
    # Record the failure and validated assets before publication; never rewrite
    # geometry, feature values, masks or paid responses during this recovery.
    audit = {'schema': 'realsg_native_publication_recovery_v1',
             'reason': failure, 'validated_receipt': asset(receipt_path),
             'saved_input_binding': asset(output / 'input_binding.json'),
             'graph_data_recomputed': False, 'gpt_requests': 0}
    worker.write_json(records / 'final_native_publication_recovery.json', audit)
    archived_failure = records / 'final_native_publication_failure.json'
    if archived_failure.exists() and archived_failure.read_bytes() != failure_path.read_bytes():
        raise ValueError('Publication failure archive changed')
    if not archived_failure.exists():
        archived_failure.write_bytes(failure_path.read_bytes())
    _publish_no_replace(stage, native)
    (native / 'failure_receipt.json').unlink()
    worker.bind_native_semantic_manifest(native, manifest_path)
    plan = json.loads((semantic_state / 'merge_plan.json').read_text())
    worker.write_json(output / 'coarse_lineage.json', final_coarse_lineage(plan, mapping))
    worker.write_json(output / 'completion.json', {
        'status': 'complete', 'final_node_count': len(ids),
        'source_point_count': len(final_owner), 'gpt_requests': 0,
        'visual_values_reused': not (output / 'visual_features/visual_manifest.json').is_file(), 'text_values_reused': True,
        'node_isolation_applied_after_small_node_composition': False,
        'isolation': {'algorithm': 'disabled_after_source_depth_reliability',
            'applied': False, 'converged': True, 'iterations': [],
            'physical_node_rows_removed': 0, 'physical_residual_rows_removed': 0,
            'physical_removed_source_rows': [], 'minimum_centroid_distance_m': None,
            'empty_angle_degrees': None},
        'final_masks_are_from_final_owner': True,
        'input_binding_sha256': bound['binding_sha256'], 'native': str(native),
        'publication_recovered': True})
    print(json.dumps({'stage': 'final_object_refinement',
        'status': 'recovered_validated_native_publication', 'gpt_requests': 0,
        'nodes': len(ids)}), flush=True)
    return True


def main():
    import argparse
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-directory', required=True)
    parser.add_argument('--command-json', required=True)
    args = parser.parse_args()
    command = json.loads(args.command_json)
    if not recover_final_publication(command, args.record_directory):
        os.execv(command[0], command)


if __name__ == '__main__':
    main()
