"""Offline checks for exact nearest mask sampling and frozen scalar restarts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from realsg import segmast3r_adapter as adapter
from realsg.execution_tuning import stage_environment
from realsg.pair_feature_cache import PairFeatureCache
from realsg.stage_evidence import asset


class MaskPoolingTests(unittest.TestCase):
    def backend(self):
        with patch.object(adapter, 'model_binding', return_value={}), patch.object(adapter, 'automatic', return_value=True):
            return adapter.SegMASt3RAdapter(16, 1, True)

    def test_worker_setting(self):
        env = {}
        for phase in ('fine_match', 'fine_review'):
            self.assertEqual(stage_environment(phase, env)['NUMPY_MADVISE_HUGEPAGE'], '0')
            self.assertEqual(stage_environment(phase, {'NUMPY_MADVISE_HUGEPAGE':'1'})['NUMPY_MADVISE_HUGEPAGE'], '1')
        self.assertNotIn('NUMPY_MADVISE_HUGEPAGE', stage_environment('fine_seeds', env))
        self.assertFalse(env)

    def test_scalar_plan(self):
        base = dict(association_mode='joint_camera_metric')
        options = dict(pool_batch=64, pair_batch=1, reuse_tokens=True)
        self.assertEqual(adapter.scalar_restart_options(base), {})
        self.assertEqual(adapter.scalar_restart_options({**base, **options}), options)
        for bad in (dict(pair_batch=2), dict(pool_batch=23), dict(prior_match={}),
                    dict(reuse_tokens=1), dict(association_mode='other')):
            with self.assertRaises(ValueError):
                adapter.scalar_restart_options({**base, **options, **bad})

    def test_sampling_and_cache(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            for shape in ((237, 371), (192, 256), (1440, 1920), (968, 1296)):
                with self.subTest(shape=shape, device=device):
                    self.check_frame(shape, device)

    def check_frame(self, shape, device):
        backend = self.backend()
        size = 65 if shape[0] != 192 else 256
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'m.npz'
            raw = np.random.default_rng(17).integers(0, 2, (4,*shape),dtype=np.uint8).view(bool)
            raw[0] = False
            np.savez_compressed(path, masks=raw)
            source = asset(path)
            ids = [1, 0, 3, 1, 2]*4
            records = [dict(frame_id='0', mask_uid=str(i), parent_id=1, mask_source=source,
                            amg_index=j) for i,j in enumerate(ids)]
            PairFeatureCache(Path(tmp)/'cache', dict(frames={'0':dict(rgb_shape=list(shape))}, masks=records), backend)
            collected = []
            def pool(features, masks):
                collected.append(masks[0].clone())
                return torch.ones((1,24,masks.shape[1]),device=device)
            backend.pool = pool
            features = torch.empty(0,device=device)
            expected = torch.nn.functional.interpolate(
                torch.from_numpy(raw).to(device).float()[:,None], size=(size,size), mode='nearest')[:,0][ids]
            def run():
                collected.clear()
                actual = backend._pool_masks(features, records, size)
                self.assertTrue(torch.equal(torch.cat(collected), expected))
                np.testing.assert_array_equal(np.isnan(actual).all(1), np.array(ids)==0)
            run()
            buf = backend._pool_buffer
            if device == 'cuda' and shape[0]*shape[1]>adapter.REFERENCE_MASK_PIXELS:
                with patch.object(backend, '_pool_planes', side_effect=AssertionError):
                    run()
                backend.gpu_mask_cache.popitem()
                run()
            backend.gpu_mask_cache.clear()
            backend.gpu_mask_cache_bytes = 0
            run()
            self.assertIs(backend._pool_buffer, buf)
            backend.release_tokens()
            self.assertIsNone(backend._pool_buffer)
            self.assertEqual(backend.resident_bytes, 0)
            with patch.object(backend, '_admit', return_value=False), patch.object(backend, '_refresh_budget', return_value=2*1024**3):
                run()
            self.assertEqual(backend.mask_bytes, 0)

    def test_import_preserves_calibrated_descriptor_binding(self):
        import json
        from realsg.frontend_contract import json_sha
        from realsg.fine_mask_inventory import write_npz
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend = self.backend()
            backend.cache_masks = False
            backend.binding.update(pooling='original_masked_average_pooling_chunk64',
                                   pair_batch=1, reuse_tokens=True, adapter={'sha256':'new'})
            inventory = dict(masks=[], frames={'a':{'rgb':'A'}, 'b':{'rgb':'B'}},
                             source={'sha256':'scan'})
            cache = PairFeatureCache(root, inventory, backend)
            previous = [{'path':name, 'sha256':'old'} for name in
                        ('segmast3r_adapter.py', 'pair_feature_cache.py')]
            plan = dict(implementation=previous, association_mode='joint_camera_metric',
                        pool_batch=64, pair_batch=1, reuse_tokens=True)
            cache.import_completed_pairs(dict(inputs=plan))
            old = cache._binding('a','b')
            old['adapter'] = previous[1]
            old['model'] = dict(old['model'], adapter=previous[0])
            key = json_sha(old)
            data = root/(key+'.npz')
            empty = np.empty((0,24), np.float32)
            write_npz(data, desc_a=empty, desc_b=empty)
            (root/(key+'.json')).write_text(json.dumps(dict(binding=old, data=asset(data))))
            self.assertEqual(cache.get_or_compute('b','a')['pair_key'], key)
            self.assertEqual((cache.hits, cache.computes), (1,0))
            with data.open('ab') as f:
                f.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'integrity'):
                cache.get_or_compute('a','b')
            backend.binding['pooling'] = 'original_masked_average_pooling_chunk16'
            cache.import_completed_pairs(dict(inputs=plan))
            self.assertFalse(cache.has_receipt('a','b'))
