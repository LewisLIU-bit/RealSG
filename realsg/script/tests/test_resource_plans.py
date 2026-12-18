"""Resource limits, calibration safety and bounded publication; no dataset or model required."""
import os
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
        self.assertEqual(tuning.token_cache_limit(0), 0)
        self.assertEqual(tuning.token_cache_limit(40*GIB), 47*GIB//4)
        frames = [dict(rgb_shape=[968, 1296], depth_shape=[480, 640])]*1000
        for available in (3, 8, 14, 40, 128):
            plan = tuning.surface_plan(dict(available_bytes=available*GIB, cpu_slots=24), frames,
                                       [dict(mask_count=160)]*len(frames))
            self.assertLessEqual(plan['depth_bytes']+plan['mask_bytes'], max(0, available-4)*GIB//3)
            self.assertTrue(1 <= plan['workers'] <= 6)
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
             patch.object(adapter, 'hardware', return_value={'available_bytes': 16*GIB}) as hw:
            backend = adapter.SegMASt3RAdapter()
            masks = np.random.default_rng(13).integers(0, 2, (3, 9, 19)).astype(bool)
            backend.mask_budget = 3*9*3
            for index in (1, 2):
                path = Path(folder)/f'{index}.npz'
                np.savez_compressed(path, masks=masks)
                for _ in range(2):
                    with backend._frame_masks(asset(path)) as (packed, width):
                        np.testing.assert_array_equal(np.unpackbits(packed, axis=2, count=width), masks)
            self.assertEqual(backend.mask_hits, 2)
            self.assertEqual(len(backend.mask_planes), 1)
            hw.return_value['available_bytes'] = 2*GIB
            backend.guard_host()
            self.assertEqual(backend.mask_bytes, 0)
            backend.mask_budget = 0
            with backend._frame_masks(asset(path)) as (raw, width):
                self.assertIsNone(width)
                np.testing.assert_array_equal(raw, masks)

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
