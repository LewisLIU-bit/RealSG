"""Coarse ownership changes are derived outputs, never edits to frozen inputs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from realsg.stage_evidence import asset
from realsg.structure_reconciliation import (
    final_coarse_roots, materialize_reconciliation, reconcile_structure_nodes,
    update_structure_audit,
)
from realsg.scene_relations import final_roots


class StructureReconciliationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.build = Path(tmp.name)
        self.out = self.build / 'hierarchy'
        self.out.mkdir()
        self.original = self.build / 'final_object_refinement'
        self.native = self.original / 'native'
        self.native.mkdir(parents=True)
        self.points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [4., 4., 4.]])
        self.owner = np.array([21, 42, 42, 33], dtype=np.int64)
        self.fine = np.array([0, 11, 11, 19], dtype=np.int32)
        self.mapping = {'00000021': '1', '00000042': '2', '00000033': '3'}
        self.meta = {'11': {'name': 'wall', 'parent_id': 42}, '19': {'name': 'wall clock', 'parent_id': 33}}
        self.graph = {'object_nodes': {'nodes': {'1': {'name': 'wall'},
                                                '2': {'name': 'cabinet'}, '3': {'name': 'wall clock'}}}}

    def reconcile(self):
        return reconcile_structure_nodes(self.fine, self.owner, self.meta, {}, self.points,
                                         self.graph, self.mapping)

    def test_same_class_routing_preserves_original_and_nonstructural_rows(self):
        for kind in ('wall', 'floor', 'ceiling'):
            self.meta['11']['name'] = kind + ' made of wood'
            self.graph['object_nodes']['nodes']['1']['name'] = kind + ' with trim'
            fine, coarse, metadata, _, removed, audit = self.reconcile()
            np.testing.assert_array_equal(fine, [0, 0, 0, 19])
            np.testing.assert_array_equal(coarse, [21, 21, 21, 33])
            np.testing.assert_array_equal(self.owner, [21, 42, 42, 33])
            np.testing.assert_array_equal(self.fine, [0, 11, 11, 19])
            self.assertEqual(set(metadata), {'19'})
            self.assertEqual(removed, ['11'])
            self.assertEqual(audit[0]['point_count'], 2)
            self.assertEqual(audit[0]['target_coarse_native_id'], 1)
        self.meta['11']['name'] = 'floor'
        self.assertEqual(self.reconcile()[-1], [])

    def test_unsealed_or_stale_folder_does_not_redirect_readers(self):
        (self.out / 'reconciled').mkdir()
        self.assertEqual(final_coarse_roots(self.build), (self.original, self.build/'coarse_objects'))
        (self.out/'outdoor_exclusion.json').write_text('{}')
        self.assertEqual(final_coarse_roots(self.build),
                         (self.out/'retained_coarse', self.out/'retained_coarse_objects'))

    def write_fixture(self):
        from realsg.frontend_export import _write_ply
        colors = np.zeros((4, 3), dtype=np.uint8)
        np.save(self.original/'final_owner.npy', self.owner)
        for name in ('final_to_input_source_rows.npy', 'removed_source_rows.npy'):
            np.save(self.original/name, np.arange(4))
        (self.original/'final_source_manifest.json').write_text('{}')
        np.savez(self.original/'final_source_geometry.npz', points=self.points, colors=colors)
        np.savez(self.native/'source_geometry.npz', points=self.points, colors=colors)
        _write_ply(self.native/'source_rgb.ply', self.points, colors)
        self.graph['geometry_provenance'] = {}
        records = self.graph['object_nodes']['nodes']
        for name, value in [('id_map', {'proposal_to_native_id': self.mapping,
                                        'native_id_to_uid': {k: k for k in records}}),
                            ('topology_map', self.graph), ('semantics', records), ('features', records),
                            ('observations', records), ('semantic_manifest', {}), ('frontend_provenance', {})]:
            (self.native/(name+'.json')).write_text(json.dumps(value))
        (self.native/'instance_cloud.ply').write_bytes(b'original')
        (self.build/'coarse_objects').mkdir()
        (self.build/'coarse_objects/domain.json').write_text('{}')

    @patch('realsg.visualization_bundle.write_native_visualization')
    @patch('realsg.frontend_export.validate_frontend_export', return_value={'status': 'passed'})
    @patch('realsg.entity_incidence.build_measurement_support')
    def test_frozen_files_survive_failure_retry_and_native_id_removal(self, support, validate, viewer):
        self.write_fixture()
        frozen = {p: asset(p) for p in self.build.rglob('*') if p.is_file()}
        _, owner, _, _, removed, audit = self.reconcile()
        update_structure_audit(self.out/'structure_reconciliation.json', audit=audit,
                               removed=removed, implementation=__file__)
        args = self.out, self.original, owner, self.points, self.mapping
        support.side_effect = RuntimeError('simulated interruption')
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            materialize_reconciliation(*args)
        self.assertEqual(final_roots(self.build)[0], self.original)
        support.side_effect = None
        coarse = materialize_reconciliation(*args)
        self.assertEqual(frozen, {p: asset(p) for p in frozen})
        np.testing.assert_array_equal(support.call_args.args[1], owner)
        np.testing.assert_array_equal(np.load(coarse/'final_owner.npy'), owner)
        with np.load(coarse/'native/ownership.npz') as z:
            np.testing.assert_array_equal(z['owner'], [1, 1, 1, 3])
        for name in ('features', 'semantics', 'observations'):
            self.assertEqual(set(json.loads((coarse/'native'/(name+'.json')).read_text())), {'1', '3'})
        ref = asset(self.out/'reconciled/completion.json')
        (self.out/'completion.json').write_text(json.dumps({'status': 'complete', 'reconciled_coarse': ref}))
        self.assertEqual(final_roots(self.build)[0], coarse)
        objects = final_coarse_roots(self.build)[1]
        with np.load(objects/'coarse_objects.npz') as z:
            np.testing.assert_array_equal(z['export_to_source_row'], [3])
        (coarse/'native/id_map.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'HASH_MISMATCH'):
            final_roots(self.build)
