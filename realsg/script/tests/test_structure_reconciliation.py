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

    @patch('realsg.structure_reconciliation._refresh_final_visuals')
    @patch('realsg.visualization_bundle.write_native_visualization')
    @patch('realsg.frontend_export.validate_frontend_export', return_value={'status': 'passed'})
    @patch('realsg.entity_incidence.build_measurement_support')
    def test_frozen_files_survive_failure_retry_and_native_id_removal(self, support, validate, viewer, refresh):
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
        refresh.assert_called_once_with(coarse, self.original)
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


class FinalVisualTests(unittest.TestCase):
    """Proposals 21/42 map to native 1/3; masks, not ID or point count, decide reuse."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.native = self.base/'native'
        self.native.mkdir()
        (self.base/'visual_features').mkdir()
        (self.base/'visual_features/completion.json').write_text('{}')
        self.policy = {'feature_space_id':'dino', 'model':'vits', 'weights_sha256':'weights',
                       'pooling':'visible', 'preprocessing':'rgb'}
        self.vectors, self.evidence = {}, {}
        features, obs, nodes, semantics = {}, {}, {}, {}
        for rid, nid in [('21', '1'), ('42', '3')]:
            ref = 'gpt_' + nid
            text = {'valid':True, 'values':[0.25]*384, 'source_observations':[ref]}
            old = [] if nid == '3' else [0.5]*384
            features[nid] = {'text':text, 'visual':{'valid':bool(old),'values':old}}
            nodes[nid] = {'text_embedding':text['values'], 'visual_embedding':old}
            obs[nid] = [{'observation_id':ref, 'kind':'paid'},
                        {'observation_id':'old_'+nid,'kind':'dinov3_visible_owner_mask_feature'}]
            semantics[nid] = {'evidence_refs':[ref, 'old_'+nid]}
            self.vectors[rid] = {'valid':True, 'values':[float(rid)]*384, 'feature_space_id':'dino',
                                 'provenance':self.policy.copy(), 'source_observations':['raw_'+rid]}
            self.evidence[rid] = [{'observation_id':'raw_'+rid, 'proposal_id':rid,
                                   'kind':'dinov3_visible_owner_mask_feature'}]
        self.text = text
        for name, data in [('features',features),('observations',obs),('semantics',semantics),
                           ('id_map',{'proposal_to_native_id':{'00000021':'1','00000042':'3'}}),
                           ('semantic_manifest',{'feature_spaces':{'dino':{**self.policy,'modality':'visual'}}}),
                           ('topology_map',{'object_nodes':{'nodes':nodes}})]:
            (self.native/(name+'.json')).write_text(json.dumps(data))

    def bind(self):
        from realsg.structure_reconciliation import _bind_final_visuals
        _bind_final_visuals(self.native, self.vectors, self.evidence, self.policy, [])

    def test_refresh_both_invalid_and_previously_valid_nodes(self):
        self.bind()
        read = lambda name: json.loads((self.native/(name+'.json')).read_text())
        for nid, rid in [('1','21'), ('3','42')]:
            feature = read('features')[nid]
            node = read('topology_map')['object_nodes']['nodes'][nid]
            self.assertEqual(feature['visual']['values'], self.vectors[rid]['values'])
            self.assertEqual(node['visual_embedding'], feature['visual']['values'])
            rows = read('observations')[nid]
            self.assertEqual(rows[0], {'observation_id':'gpt_'+nid, 'kind':'paid'})
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]['proposal_id'], rid.zfill(8))
            self.assertEqual(feature['visual']['source_observations'], [rows[1]['observation_id']])
            self.assertEqual(read('semantics')[nid]['evidence_refs'], [o['observation_id'] for o in rows])
        self.assertEqual(read('features')['3']['text'], self.text)

    def test_missing_feature_cannot_be_sealed(self):
        del self.vectors['42']
        with self.assertRaisesRegex(ValueError, 'IDs differ'):
            self.bind()

    def test_nonfinite_or_detached_visual_rejected_before_writing(self):
        before = {p:asset(p) for p in self.native.iterdir()}
        self.vectors['42']['values'][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Invalid final coarse visual'):
            self.bind()
        self.vectors['42']['values'][0] = 42.
        self.vectors['42']['source_observations'] = ['raw_21']
        with self.assertRaisesRegex(ValueError, 'Detached final DINO'):
            self.bind()
        self.assertEqual(before, {p:asset(p) for p in self.native.iterdir()})

    def test_unbound_cache_is_not_passed_to_worker(self):
        from realsg.structure_reconciliation import _refresh_final_visuals
        prior = self.base/'visual_features/visual_manifest.json'
        prior.write_text('{}')
        with patch('subprocess.run', side_effect=RuntimeError('stop')) as call:
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                _refresh_final_visuals(self.base, self.base)
            self.assertNotIn('--reuse-visual', call.call_args.args[0])
            (self.native/'semantic_manifest.json').write_text(json.dumps({'assets':[asset(prior)]}))
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                _refresh_final_visuals(self.base, self.base)
            self.assertEqual(call.call_args.args[0][-2:], ['--reuse-visual', str(prior)])
            prior.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'ASSET_HASH_MISMATCH'):
                _refresh_final_visuals(self.base, self.base)
            self.assertEqual(call.call_count, 2)


class OutdoorOnlyTests(unittest.TestCase):
    def test_outdoor_only_must_refresh_before_fine_export(self):
        from realsg.stages.fine_mask_hierarchy import export_partition
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'hierarchy'
            parent = out/'retained_coarse'
            for name in ('retained_coarse/native','review','point_review','retained'):
                (out/name).mkdir(parents=True)
            for name in ('outdoor_exclusion.json','review/reviews.json','point_review/reviews.json'):
                (out/name).write_text('{}')
            (out/'retained/mask_assignment_receipt.json').write_text('{"metadata":{}}')
            np.savez(out/'retained/completed_point_owner.npz', owner=[0], locked_owner=[0],
                     assignment_origin=[0])
            np.save(parent/'final_owner.npy', [21])
            np.save(parent/'original_to_retained_source_rows.npy', [0,-1])
            np.savez(parent/'geometry.npz', points=[[1.,2.,3.]])
            (parent/'final_source_manifest.json').write_text(json.dumps({
                'source_geometry':{'path':str(parent/'geometry.npz')}}))
            (parent/'native/topology_map.json').write_text('{"object_nodes":{"nodes":{"1":{"name":"floor"}}}}')
            (parent/'native/id_map.json').write_text('{"proposal_to_native_id":{"00000021":"1"}}')
            with patch('realsg.fine_outdoor.prepare_exclusion_domain', return_value=(parent,{},{},{})), \
                 patch('realsg.structure_reconciliation.materialize_reconciliation',
                       side_effect=RuntimeError('before seal')) as derive:
                with self.assertRaisesRegex(RuntimeError, 'before seal'):
                    export_partition(out, Path(tmp)/'final_object_refinement', {}, {}, {})
            self.assertEqual(json.loads((out/'structure_reconciliation.json').read_text())['assignments'], [])
            self.assertEqual(derive.call_args.args[1], parent)
            self.assertFalse((out/'completion.json').exists())
