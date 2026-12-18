"""Resource limits, calibration safety and bounded publication; no dataset or model required."""
import os
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from realsg import execution_tuning as tuning, segmast3r_adapter as adapter
from realsg.execution_tuning import GIB
from realsg.frontends import adaptive_decode, amg_parts, granular_masks, mask_archive
from realsg.stage_evidence import asset


class ResourceTests(unittest.TestCase):
    def test_memory_plans(self):
        self.assertEqual(tuning.scratch_plan(40*GIB), (10*GIB, 21*GIB))
        self.assertEqual(tuning.scratch_plan(14*GIB), (5*GIB, 9*GIB//2))
        self.assertEqual(tuning.device_budget(14*GIB), 9*GIB)
        self.assertEqual(tuning.gpu_plan(14*GIB, 40*GIB)['max_pairs'], 8)
        for available, expected in [(0, 0), (6, 0), (14, 7), (40, 30), (112, 84), (240, 180)]:
            self.assertEqual(tuning.match_cache_limit(available*GIB), expected*GIB)
        self.assertEqual(tuning.match_cache_limit(20*GIB, 20*GIB, 2*GIB), 28*GIB)
        self.assertEqual(tuning.match_cache_limit(30*GIB, 30*GIB, physical=32*GIB), 24*GIB)
        self.assertEqual(tuning.gpu_plan(28*GIB, 112*GIB)['max_pairs'], 16)
        self.assertEqual(tuning.gpu_plan(28*GIB, 112*GIB)['pool_masks'], 128)
        self.assertEqual(tuning.gpu_plan(60*GIB, 240*GIB)['max_pairs'], 32)
        self.assertEqual(tuning.gpu_plan(28*GIB, 6*GIB)['max_pairs'], 1)
        frames = [dict(rgb_shape=[968, 1296], depth_shape=[480, 640])]*1000
        for available in (3, 8, 14, 40, 128):
            plan = tuning.surface_plan(dict(available_bytes=available*GIB, cpu_slots=24), frames,
                                       [dict(mask_count=160)]*len(frames))
            self.assertLessEqual(plan['depth_bytes']+plan['mask_bytes'], max(0, available-4)*GIB//3)
            self.assertTrue(1 <= plan['workers'] <= 8)
            if available <= 8:
                self.assertEqual(plan['workers'], 1)

    def test_reject_faster_batch_with_changed_detail(self):
        generator = Mock()
        def decode(g, points, shape, granularity, limit):
            wrong = granularity == .20 and g.points_per_batch == 64
            return [dict(segmentation=np.full(shape, wrong), predicted_iou=.8, stability_score=.9)]
        with patch.object(adaptive_decode.torch, 'cuda') as cuda, \
             patch.object(adaptive_decode, 'headroom', return_value=8*GIB), \
             patch.object(adaptive_decode, 'hardware', return_value={'available_bytes': 12*GIB}), \
             patch.object(adaptive_decode.time, 'perf_counter', side_effect=[0, 4, 5, 8, 9, 10]):
            cuda.memory_allocated.return_value = 0
            cuda.max_memory_allocated.return_value = 1024
            choice, trials = adaptive_decode.calibrate(generator, np.zeros((8, 8, 3)), decode, 32,
                                                       grid=np.zeros((128, 2)))
        self.assertEqual(choice, (32, True))
        self.assertEqual(trials[-1]['status'], 'changed')
        self.assertEqual(trials[-1]['granularity'], .20)
        self.assertEqual(generator.points_per_batch, 32)

    def test_binary_oom_before_reducing_batch(self):
        gen = Mock(binary_masks=True)
        retries = []
        with patch.object(granular_masks, 'proposals', side_effect=[torch.cuda.OutOfMemoryError(),
                          torch.cuda.OutOfMemoryError(), ([], [0]*4)]):
            _, audit = granular_masks.generate_frame(gen, np.zeros((8, 8, 3)), amg_parts.POLICY,
                                                     64, retries.append)
        self.assertEqual(retries, [64, 32])
        self.assertFalse(audit['binary_masks'])
        gen.predictor.set_image.assert_called_once()
        gen.predictor.reset_predictor.assert_called_once()

    def test_mask_lru_odd_width_and_pressure(self):
        with TemporaryDirectory() as folder, patch.object(adapter, 'model_binding', return_value={}), \
             patch.object(adapter, 'hardware', return_value={'available_bytes': 16*GIB}) as hw, \
             patch.object(adapter, 'automatic', return_value=True), \
             patch.object(adapter, 'match_cache_limit', return_value=3*9*3) as limit:
            backend = adapter.SegMASt3RAdapter()
            masks = np.random.default_rng(13).integers(0, 2, (3, 9, 19)).astype(bool)
            for index in (1, 2):
                path = Path(folder)/f'{index}.npz'
                np.savez_compressed(path, masks=masks)
                for _ in range(2):
                    with backend._frame_masks(asset(path)) as (packed, width):
                        np.testing.assert_array_equal(np.unpackbits(packed, axis=2, count=width), masks)
            self.assertEqual(backend.mask_hits, 2)
            self.assertEqual(len(backend.mask_planes), 1)
            hw.return_value['available_bytes'] = 2*GIB
            limit.return_value = 0
            backend.guard_host()
            self.assertEqual(backend.mask_bytes, 0)
            with backend._frame_masks(asset(path)) as (raw, width):
                self.assertIsNone(width)
                np.testing.assert_array_equal(raw, masks)

    def test_shared_pool_borrows_shrinks_and_grows(self):
        with patch.object(adapter, 'model_binding', return_value={}), \
             patch.object(adapter, 'automatic', return_value=True), \
             patch.object(adapter, 'hardware', return_value=dict(available_bytes=40*GIB, ram_bytes=48*GIB)) as hw:
            backend = adapter.SegMASt3RAdapter(reuse_tokens=True)
            self.assertEqual(backend.cache_limit, 30*GIB)
            # Tiny metadata stand-ins: no multi-GiB allocations on the test host.
            backend.mask_planes['cold'] = (SimpleNamespace(nbytes=23*GIB), None)
            backend.mask_bytes = 23*GIB
            hw.return_value['available_bytes'] = 17*GIB
            backend.guard_host()
            self.assertEqual(backend.cache_limit, 30*GIB)
            self.assertTrue(backend._admit(8*GIB, token=True))
            self.assertEqual(backend.mask_bytes, 0)
            token = torch.ones(128)
            backend._remember('frame', (token,))
            self.assertEqual(backend.token_bytes, 512)
            backend.guard_host()  # refresh without the temporary token-copy reservation
            self.assertFalse(backend._admit(backend.cache_limit))
            self.assertIn('frame', backend.tokens)
            hw.return_value['available_bytes'] = 2*GIB
            backend.guard_host()
            self.assertEqual(backend.resident_bytes, 0)
            hw.return_value.update(available_bytes=112*GIB, ram_bytes=128*GIB)
            backend.guard_host()
            self.assertEqual(backend.cache_limit, 84*GIB)
            backend.release_tokens()
            self.assertEqual(backend.resident_bytes, 0)

    def test_dense_and_hot_frame_promotion(self):
        with TemporaryDirectory() as folder, patch.object(adapter, 'model_binding', return_value={}), \
             patch.object(adapter, 'automatic', return_value=True), \
             patch.object(adapter, 'hardware', return_value=dict(available_bytes=40*GIB, ram_bytes=48*GIB)):
            masks = np.random.default_rng(52).integers(0, 2, (7, 41, 71)).astype(bool)
            path = Path(folder)/'planes.npz'
            np.savez_compressed(path, masks=masks)
            backend = adapter.SegMASt3RAdapter()
            backend.mask_working_set = 100*GIB
            with backend._frame_masks(asset(path)) as (packed, width):
                self.assertEqual(width, 71)
            with backend._frame_masks(asset(path)) as (dense, width):
                self.assertIsNone(width)
                np.testing.assert_array_equal(dense, masks)
            self.assertEqual(backend.mask_promotions, 1)
            self.assertEqual(backend.mask_bytes, masks.nbytes)
            backend.release_tokens()
            from realsg.pair_feature_cache import PairFeatureCache
            record = dict(frame_id='1', mask_source=asset(path), mask_uid='mask', parent_id=1)
            PairFeatureCache(Path(folder)/'pairs', dict(frames={'1': {}}, masks=[record, record]), backend)
            self.assertEqual(len(backend.frame_costs), 1)
            self.assertGreaterEqual(backend.mask_working_set, masks.nbytes)
            with patch('realsg.amg_backtracking.mapped_masks', side_effect=AssertionError), \
                 backend._frame_masks(asset(path)) as (dense, width):
                self.assertIsNone(width)
                np.testing.assert_array_equal(dense, masks)

    def test_extended_widths_and_scalar_fallback(self):
        with patch.object(adapter, 'model_binding', return_value={}), \
             patch.object(adapter, 'hardware', return_value=dict(available_bytes=112*GIB)), \
             patch.object(torch, 'cuda') as cuda:
            backend = adapter.SegMASt3RAdapter(128, 16, True)
            backend._load = Mock()
            backend.infer_pairs = Mock(side_effect=lambda reqs: reqs)
            cuda.mem_get_info.return_value = (4*GIB, 32*GIB)
            cuda.memory_reserved.return_value = cuda.memory_allocated.return_value = 0
            requests = list(range(16))
            self.assertEqual(backend.run_pairs(requests), requests)
            self.assertEqual(backend.pair_batch, 1)
            self.assertEqual(backend.infer_pairs.call_count, 16)
            with self.assertRaises(ValueError):
                backend.configure_pairs(17, True)

    def test_token_spill_restore_and_pressure_order(self):
        with TemporaryDirectory() as folder, patch.object(adapter, 'model_binding', return_value={}), \
             patch.object(adapter, 'automatic', return_value=True), \
             patch.object(adapter, 'hardware', return_value=dict(available_bytes=14*GIB)), \
             patch.object(adapter, 'match_cache_limit', return_value=256) as limit:
            backend = adapter.SegMASt3RAdapter(reuse_tokens=True)
            backend.token_dir = Path(folder)
            key = ('frame', 'digest')
            value = (torch.arange(64, dtype=torch.bfloat16),)
            backend._remember(key, value)
            backend._store_planes('mask', np.ones(128, bool), None)
            self.assertEqual(backend.resident_bytes, 256)
            limit.return_value = 128
            backend.guard_host()
            self.assertIn(key, backend.tokens)
            self.assertEqual(backend.mask_bytes, 0)
            limit.return_value = 0
            backend.guard_host()
            self.assertEqual(backend.resident_bytes, 0)
            self.assertEqual(backend.spills, 1)
            limit.return_value = 256
            self.assertTrue(torch.equal(backend._restore(key)[0], value[0]))
            self.assertEqual(backend.disk_hits, 1)
            self.assertEqual(backend.execution_report()['shared_payload_peak'], 256)

    def test_spawned_targets_and_reuse(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, REALSG_EXECUTION='auto'):
            out = Path(folder)
            base = out/'base'
            base.mkdir()
            pose = out/'pose.txt'
            np.savetxt(pose, np.eye(4))
            image = out/'depth.png'
            cv2.imwrite(str(image), np.full((16, 16), 1000, np.uint16))
            source = dict(policy={'pose': 'camera_to_world'}, depth_type='axial_z', length_unit='m',
                          camera_extrinsics='source metadata color/depth extrinsics both identity, explicitly checked',
                          depth_scale=1000, intrinsics_depth=np.eye(3).tolist(), intrinsics_rgb=np.eye(3).tolist())
            frames, rows = [], []
            parts, audit = amg_parts.decompose([dict(segmentation=np.ones((16, 16), bool),
                                                    predicted_iou=.8, stability_score=.9)])
            for i in range(4):
                frame = dict(frame_id=str(i), rgb=str(image), depth=str(image), pose=str(pose),
                             rgb_shape=[16, 16, 3], depth_shape=[16, 16])
                frames.append(frame)
                rows.append(mask_archive.save_base(frame, base, False, (16, 16, 3), parts, audit, {}, (0, 0)))
            streams = Mock(written=0)
            policy = dict(shared_parts=amg_parts.POLICY, observations='test')
            args = source, frames, rows, out, policy, streams
            with patch.object(tuning, 'surface_plan', return_value=dict(workers=2, task_bytes=0,
                                                                        depth_bytes=1024, mask_bytes=4096)):
                first = mask_archive.publish_refined(*args)
            self.assertEqual([r['frame_id'] for r in first], ['0', '1', '2', '3'])
            self.assertEqual(mask_archive.publish_refined(*args), first)
            self.assertEqual(streams.written, 4)
