"""No scene, model weights, or remote services required."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from realsg import execution_tuning as tuning
from realsg.frontends import depth_votes as votes, source_fusion as fusion
from realsg.frontends import mv3dis_prepare_source as source


class SourceTests(unittest.TestCase):
    def test_headroom_limits(self):
        def plan(gib, slots=24):
            return fusion.fusion_plan(dict(available_bytes=gib*tuning.GIB, cpu_slots=slots),
                                      640*480, 1296*968, 1000, 5_000_000)
        self.assertEqual(plan(3), (1, 1))
        self.assertLess(plan(6)[1], plan(40)[1])
        self.assertLess(plan(40)[1], plan(112, 64)[1])
        self.assertEqual(plan(112, 1)[0], 1)
        tiles = [votes.tile_plan(g*tuning.GIB, 640*480, 1000, 10_000_000) for g in (1, 7, 14, 28)]
        self.assertEqual(tiles[0], (0, 0))
        work = [r*w for r, w in tiles]
        self.assertTrue(all(a < b for a, b in zip(work, work[1:])))

    def test_frame_order_and_storage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = []
            for i in range(11):
                job = dict(frame_id=str(i), rgb=root/f'{i}.png', depth=root/f'd{i}.png', pose=root/f'{i}.txt')
                pose = np.eye(4)
                pose[0, 3] = i*0.001
                np.savetxt(job['pose'], pose)
                cv2.imwrite(str(job['rgb']), np.full((6, 8, 3), i*10, np.uint8))
                cv2.imwrite(str(job['depth']), np.full((6, 8), 1000 if i != 4 else 0, np.uint16))
                frames.append(job)
            k = np.diag([300., 300., 1.])

            def run(mode, ram):
                path = root/str(ram)
                path.mkdir()
                with patch.dict(os.environ, REALSG_EXECUTION=mode), patch.object(
                        tuning, 'hardware', return_value=dict(cpu_slots=4, available_bytes=ram*tuning.GIB)):
                    return fusion.fuse(frames, np.arange(11), k, k, 1000., .01, path, source.sha)

            expected = run('fixed', 0)
            for ram in (2, 48):
                actual = run('auto', ram)
                for key, array in actual[0].items():
                    self.assertEqual(isinstance(array, np.memmap), ram == 2)
                    np.testing.assert_array_equal(array, expected[0][key])
                for a, b in zip(actual[1:6], expected[1:6]):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(actual[6:], expected[6:])
                self.assertEqual(int(actual[4].max()), 10)
                self.assertEqual(len(actual[0]['points']), 480)

    @patch.dict(os.environ, REALSG_EXECUTION='auto')
    def test_compaction_crosses_chunk_and_remaps_twice(self):
        with TemporaryDirectory() as tmp, patch.object(tuning, 'hardware', return_value={'available_bytes': 0}):
            root = Path(tmp)
            values = np.arange(600000, dtype=np.int32)
            current = {'raw_to_source': values % 4, 'points': values.copy()}
            expected = values
            for label, remap in [('first', [-1, 0, 1, 2]), ('second', [0, -1, 1])]:
                remap = np.array(remap, np.int32)
                rows = source.selected_rows(current['raw_to_source'], remap, root, label)
                self.assertIsInstance(rows, np.memmap)
                expected = expected[expected % 4 != (0 if label == 'first' else 2)]
                current = source.compact_measurements(current, rows, remap, root, label)
                np.testing.assert_array_equal(current['points'], expected)
            np.testing.assert_array_equal(current['raw_to_source'], (expected % 4 == 3).astype(np.int32))

    @staticmethod
    def inputs():
        depth = [np.array([[1, 0, 2]], np.float32), np.array([[.5, 1, 1]], np.float32),
                 np.array([[1.125, 2, 1]], np.float32)]
        points = np.array([[0., 0., 1.], [.5, 0., 1.], [1., 0., 1.], [2., 0., 1.], [0., 0., 0.]])
        return (points, np.array([2, 1, 2, 1, 1]), np.array([0, 1, 0, 2, 1]), depth,
                np.stack([np.eye(3)]*3), np.zeros((3, 3)), np.eye(3), .125, .05,
                dict(absolute_depth_m=.08, relative_depth_m=.03))

    def test_independent_occlusion_and_strict_votes(self):
        result = votes.cpu_votes(*self.inputs())
        np.testing.assert_array_equal(result, [[2, 2, 3, 1, 0], [2, 2, 2, 1, 0], [1, 2, 2, 1, 1],
                                               [1, 2, 2, 1, 1], [0, 0, 0, 0, 0]])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_real_cuda_camera_tail_and_rounding(self):
        args = self.inputs()
        result, sensitive = votes._project(torch, *args, 2, 2)
        np.testing.assert_array_equal(result, votes.cpu_votes(*args))
        self.assertTrue(sensitive[0] and sensitive[1] and sensitive[-1])

    def test_retry_and_reject_backend_drift(self):
        xyz, seen, single, *args = self.inputs()
        cpu = lambda idx: votes.cpu_votes(xyz[idx], seen[idx], single[idx], *args)
        expected = cpu(slice(None))
        with patch.object(torch.cuda, 'mem_get_info', return_value=(7*tuning.GIB, 8*tuning.GIB)), \
                patch.object(torch.cuda, 'empty_cache'), patch.object(votes, 'tile_plan', return_value=(4096, 2)), \
                patch.object(votes, '_project') as project:
            def run():
                return votes._accelerate(torch, xyz, seen, single, args, cpu)
            project.side_effect = [torch.cuda.OutOfMemoryError(), (expected.copy(), np.zeros(5, bool))]
            np.testing.assert_array_equal(run(), expected)
            self.assertEqual(project.call_args.args[-2:], (2048, 2))
            project.side_effect = [(expected+1, np.zeros(5, bool))]
            self.assertIsNone(run())
            project.side_effect = torch.cuda.OutOfMemoryError()
            self.assertIsNone(run())
