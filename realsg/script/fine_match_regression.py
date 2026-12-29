"""Offline regression tests for the calibrated joint match path."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from realsg.fine_joint_association import _MaskPrefetch, _prefetch_width
from realsg.segmast3r_adapter import (DESCRIPTOR_PATH, GIB, SegMASt3RAdapter,
                                       _local_features, scalar_restart_options)


class DescriptorPathTest(unittest.TestCase):
    def setUp(self):
        with patch('realsg.segmast3r_adapter.model_binding',
                   return_value={'preprocess': {'resolution': 512}}):
            self.backend = SegMASt3RAdapter()

    def test_frozen_plan_and_legacy_namespace(self):
        b = self.backend
        legacy = b.binding.copy()
        self.assertNotIn('descriptor_path', legacy)
        b.configure_pairs(4, True, DESCRIPTOR_PATH)
        self.assertEqual(b.binding['descriptor_path'], DESCRIPTOR_PATH)
        for args in ((8, True, DESCRIPTOR_PATH), (1, False, DESCRIPTOR_PATH), (1, True, 'other')):
            with self.assertRaises(ValueError):
                b.configure_pairs(*args)
        b.configure_pairs(1, False)
        self.assertEqual(legacy, b.binding)
        inputs = dict(association_mode='joint_camera_metric', reuse_tokens=True,
                      pair_batch=1, descriptor_path=DESCRIPTOR_PATH)
        self.assertEqual(scalar_restart_options(inputs)['descriptor_path'], DESCRIPTOR_PATH)
        with self.assertRaises(ValueError):
            scalar_restart_options(dict(inputs, pair_batch=4))

    def test_local_branch_layout(self):
        # Synthetic 2x2 patches with distinct values in all confidence channels.
        head = SimpleNamespace(patch_size=2, head_local_features=lambda x: x)
        x = torch.arange(4*4*100).reshape(4, 4, 100).float()
        sides = [(t[:, :, :40], t[:, :, 40:]) for t in x.split(1)]
        expected = torch.nn.functional.pixel_shuffle(x.transpose(1, 2).reshape(4, 100, 2, 2), 2)
        self.assertTrue(torch.equal(_local_features(head, sides, 4), expected[:, :24]))

    def test_prefetch_budget(self):
        def width(cpu, ram, gpu):
            return _prefetch_width(dict(cpu_slots=cpu, available_bytes=ram*GIB),
                                   gpu*GIB, 160*1024**2, .02, .05, local=True)
        self.assertEqual(width(24, 16, 8), 4)
        self.assertEqual(width(1, 16, 8), 0)
        self.assertEqual(width(24, 4, 8), 0)
        self.assertEqual(width(24, 16, 1), 0)
        self.assertLess(width(24, 5, 8), 4)

    def test_rgb_window_avoids_probes_tokens_and_receipts(self):
        b = self.backend
        b.cache_masks = False
        b.probe_features[('a', 'b')] = object()
        b.tokens['c', 'c'] = object()
        frames = {k: dict(rgb=dict(path=k, sha256=k)) for k in 'abcdef'}
        cache = SimpleNamespace(backend=b, inventory=dict(frames=frames),
                                has_receipt=lambda a, z: (a, z) == ('e', 'f'))
        pf = _MaskPrefetch(cache)
        with patch('realsg.segmast3r_adapter.read_rgb', return_value='ready') as read:
            try:
                pf._prepare_rgb([('a', 'b'), ('c', 'd'), ('d', 'c'), ('e', 'f')])
                self.assertEqual(set(b.rgb_pending), {('d', 'd')})
                self.assertEqual(b.rgb_pending['d', 'd'].result(), 'ready')
                read.assert_called_once_with('d', 512)
            finally:
                pf.close()
        self.assertFalse(b.rgb_pending)

    def test_oom_retries_once_in_scalar_order_and_keeps_binding(self):
        b = self.backend
        b.configure_pairs(4, True, DESCRIPTOR_PATH)
        frozen = b.binding.copy()
        def infer(group):
            if b.descriptor_only:
                raise torch.cuda.OutOfMemoryError('simulated')
            self.assertEqual(len(group), 1)
            return group
        with patch.object(b, '_load'), patch.object(b, '_supports_local_features', return_value=True), \
                patch.object(b, 'guard_host', return_value=12*GIB), patch.object(b, 'infer_pairs', side_effect=infer), \
                patch.object(torch.cuda, 'mem_get_info', return_value=(12*GIB, 16*GIB)), \
                patch.object(torch.cuda, 'empty_cache'):
            self.assertEqual(b.run_pairs([1, 2, 3, 4]), [1, 2, 3, 4])
        self.assertEqual((b.pair_batch, b.descriptor_only, b.fallbacks), (1, False, 1))
        self.assertEqual(b.binding, frozen)

    def test_changed_probe_is_rejected_even_if_fast(self):
        b = self.backend
        b.cache_masks = True
        b._refresh_budget = lambda: setattr(b, 'cache_limit', GIB)
        requests = [(dict(frame_id=str(i)), dict(frame_id='z'), [], []) for i in range(4)]
        clock = [0.]
        def infer(group):
            b.timings.append(dict(peak_bytes=GIB))
            clock[0] += 0.01 if b.descriptor_only else (1. if b.reuse_tokens else 2.)
            return [(np.array([float(b.descriptor_only)]), np.array([np.nan])) for _ in group]
        with patch.object(b, 'infer_pairs', side_effect=infer), patch.object(b, 'guard_host', return_value=12*GIB), \
                patch.object(b, '_supports_local_features', return_value=True), \
                patch.object(torch.cuda, 'mem_get_info', return_value=(12*GIB, 16*GIB)), \
                patch.object(torch.cuda, 'empty_cache'), patch('time.perf_counter', side_effect=lambda: clock[0]):
            self.assertEqual(b.calibrate(requests, 4), (1, True))
        self.assertFalse(b.descriptor_only)
        self.assertEqual(len(b.probe_features), 4)
        self.assertTrue(all(x[0][0] == 0 for x in b.probe_features.values()))


if __name__ == '__main__':
    unittest.main()
