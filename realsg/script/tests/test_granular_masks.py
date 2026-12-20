"""CPU regressions for the shared mask pool. No model weights or API calls."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from realsg import mask_source
from realsg.frontends import amg_parts, granular_masks as worker, surface_consensus as consensus
from realsg.fine_mask_inventory import sibling_evidence


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        self.scene = Mock()
        self.scene.frames = [{'frame_id': str(i)} for i in range(3)]
        self.scene.grid.return_value = (10, 20)
        self.parent = np.ones((1, 30, 60), bool)
        self.left = np.indices((10, 20))[1] < 10
        self.views = np.stack([self.left, ~self.left]).reshape(2, -1)
        self.scene.reference_masks.return_value = self.views
        self.scene.correspondences.return_value = [(i, np.arange(200), np.arange(200)) for i in (1, 2)]
        self.scene.guides.return_value = [(0, self.left, ~self.left, [1, 2])]
        self.scene.sibling_votes.return_value = [dict(indices=[0, 1], together=0, apart=2, unknown=0)]

    def refine(self):
        return consensus.refine(self.scene, 0, self.parent, amg_parts.POLICY, 1, {})

    def test_bilateral_split_in_rgb_pixels(self):
        out, audit = self.refine()
        self.assertEqual(out.shape, (2, 30, 60))
        np.testing.assert_array_equal(out.sum(0), self.parent[0])
        self.assertTrue(out[0, :, :30].all())
        self.assertEqual(sibling_evidence({'surface_refinement': audit}, ['a', 'b']), [['a', 'b', 0, 2, 0]])

    def test_shared_mask_veto_in_one_view(self):
        for count, expected in [(10, 2), (11, 1)]:
            shared = self.views[0].copy()
            shared[np.flatnonzero(self.views[1])[:count]] = True
            self.scene.reference_masks.side_effect = lambda i: np.vstack([self.views, shared]) if i == 1 else self.views
            out, audit = self.refine()
            self.assertEqual(len(out), expected)
            if expected == 1:
                self.assertEqual(audit['rejected'][0]['skip'], 'shared_mask')

    def test_missing_or_one_sided_evidence(self):
        for views in (self.views[:1], self.views[:0]):
            self.scene.reference_masks.return_value = views
            np.testing.assert_array_equal(self.refine()[0], self.parent)
        self.scene.reference_masks.return_value = self.views
        self.scene.correspondences.return_value.pop()
        np.testing.assert_array_equal(self.refine()[0], self.parent)
        self.scene.correspondences.return_value.clear()
        np.testing.assert_array_equal(self.refine()[0], self.parent)


class GeneratorTests(unittest.TestCase):
    def test_parallel_worker_plan_requires_gpu_and_host_headroom(self):
        plan = worker.parallel_worker_plan(
            automatic_mode=True, free_vram_bytes=16 * 1024**3,
            model_allocated_bytes=3 * 1024**3,
            measured_peak_bytes=7 * 1024**3,
            free_ram_bytes=64 * 1024**3,
            frame_shape=(1440, 1920, 3), max_masks=255)
        self.assertEqual(plan['workers'], 2)
        # Two independent 7 GiB working sets, less 3 GiB already
        # resident, plus 2 GiB reserve need 13 GiB of additional room.
        for free in (5, 12):
            plan = worker.parallel_worker_plan(
                automatic_mode=True, free_vram_bytes=free * 1024**3,
                model_allocated_bytes=3 * 1024**3,
                measured_peak_bytes=7 * 1024**3,
                free_ram_bytes=64 * 1024**3,
                frame_shape=(1440, 1920, 3), max_masks=255)
            self.assertEqual(plan['workers'], 1)
            self.assertEqual(plan['reason'], 'insufficient_vram')
        plan = worker.parallel_worker_plan(
            automatic_mode=True, free_vram_bytes=16 * 1024**3,
            model_allocated_bytes=3 * 1024**3,
            measured_peak_bytes=7 * 1024**3,
            free_ram_bytes=64 * 1024**3,
            frame_shape=(192, 256, 3), max_masks=255)
        self.assertEqual(plan['workers'], 1)
        self.assertEqual(plan['reason'], 'small_frame_predictor_guard')

    def test_oom_reuses_embedding_and_records_retry(self):
        gen, record = Mock(), Mock()
        image = np.zeros((16, 16, 3), np.uint8)
        with patch.object(worker, 'proposals', side_effect=[torch.cuda.OutOfMemoryError(), ([], [0]*4)]):
            parts, audit = worker.generate_frame(gen, image, amg_parts.POLICY, 32, record)
        gen.predictor.set_image.assert_called_once_with(image)
        gen.predictor.reset_predictor.assert_called_once()
        self.assertEqual(parts, [])
        record.assert_called_once_with(16)
        self.assertEqual(audit['points_per_batch'], 16)

    def test_single_encoding_even_when_decoder_fails(self):
        gen = Mock()
        with patch.object(worker, 'proposals', side_effect=ValueError), self.assertRaises(ValueError):
            worker.generate_frame(gen, None, amg_parts.POLICY, 32, Mock())
        gen.predictor.reset_predictor.assert_called_once()

    def test_budget_and_provider(self):
        self.assertLessEqual(worker.GRID_LIMIT + worker.DETAIL_LIMIT + amg_parts.POLICY['max_added'], 255)
        self.assertEqual(mask_source.WORKER, 'granular_masks.py')
        legacy = dict(policy=dict(model='sam2.1_hiera_large'))
        with self.assertRaises(ValueError):
            mask_source.verify_manifest('SAM2.1_AMG_only', legacy)
        with self.assertRaises(ValueError):
            mask_source.verify_manifest(mask_source.DEFAULT, legacy)
