"""Offline equivalence checks for point, projection and support export paths."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from realsg import entity_incidence as ei
from realsg.frontends.aq3d_source_superpoints import point_edges
from realsg.frontends.mv3dis_orient_normals import observation_sums


class GeometryExecutionTest(unittest.TestCase):
    def test_edge_order_with_duplicates_ties_and_missing_neighbors(self):
        rng = np.random.default_rng(38)
        for points in (rng.uniform(size=(201, 3)), np.indices((4, 3, 2)).reshape(3, -1).T,
                       np.zeros((5, 3)), np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]])):
            points = np.ascontiguousarray(points, dtype=np.float32)
            for radius in (0., .25, 1.):
                reference = point_edges(points, 12, radius, packed=False, workers=1)
                actual = point_edges(points, 12, radius, packed=True, workers=1, block=7)
                self.assertEqual(actual.dtype, np.int64)
                self.assertTrue(actual.flags.c_contiguous)
                np.testing.assert_array_equal(actual, reference)

    def test_ray_order_across_blocks(self):
        rng = np.random.default_rng(7)
        centers = rng.normal(size=(8, 3))
        frames = rng.integers(8, size=1097, dtype=np.int16)
        rows = rng.integers(64, size=1097, dtype=np.int32)
        points = rng.normal(size=(1097, 3)).astype(np.float32)
        raw = dict(frame_index=frames, raw_to_source=rows, points=points)
        rays = centers[frames] - points.astype(float)
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        expected = np.column_stack([np.bincount(rows, weights=x, minlength=70) for x in rays.T])
        for block in (7, 64, 65536):
            self.assertEqual(expected.tobytes(), observation_sums(centers, raw, 70, block=block).tobytes())
        rows[5] = -1
        with self.assertRaises(ValueError):
            observation_sums(centers, raw, 70)

    def test_frame_runs_cover_gaps_and_unsorted_boundaries(self):
        across = np.ones(2**20+3, dtype=np.int16)
        across[2**20] = 0
        for index, n in [(across, 3), (np.array([0, 0, 2, 4, 4], np.int16), 6),
                         (np.array([0, 255], np.uint8), 258), (np.array([], np.int16), 3)]:
            for actual, expected in zip(ei._frame_members(index, n, True),
                                        ei._frame_members(index, n, False), strict=True):
                np.testing.assert_array_equal(actual, expected)

    def test_single_surface_and_tied_pixels_preserve_evidence(self):
        frame = dict(frame_id='0', rgb_shape=(2, 3, 3), depth_shape=(2, 3), depth='depth')
        depth = np.array([[1000, 1004, 1020], [0, 0, 0]], np.uint16)
        raw = dict(depth_uv=np.array([[0, 0], [1, 0], [2, 0], [1, 1]]),
                   raw_to_source=np.arange(4))
        with patch.object(ei.cv2, 'imread', return_value=depth):
            for pixels in ([0, 1, 2, 1], [2, 1, 0, 2], [0, 0, 0, 1], [-1, 4, -1, 2]):
                raw['rgb_uv'] = np.column_stack([pixels, np.zeros(4, dtype=int)])
                args = np.arange(4), raw, np.arange(1, 5), np.arange(4), frame, 1000., .005
                ref = ei._support_frame(*args)
                actual = ei._support_frame(*args, auto=True)
                for k in ref:
                    if isinstance(ref[k], np.ndarray):
                        self.assertEqual(actual[k].dtype, ref[k].dtype)
                        np.testing.assert_array_equal(actual[k], ref[k])
                    else:
                        self.assertEqual(actual[k], ref[k])
                if pixels[:3] == [0, 0, 0]:
                    self.assertEqual(actual['conflict_pixel_count'], 1)

    def test_owner_order_sparse_labels_and_pressure(self):
        owner = np.random.default_rng(18).integers(80, size=1200, dtype=np.int32)
        ids = [str(i) for i in reversed(range(90))]
        for free in (2**30, 10*2**30):
            with patch.dict(os.environ, REALSG_EXECUTION='auto'), \
                    patch('realsg.execution_tuning.hardware', return_value={'available_bytes': free}):
                for k, actual in zip(ids, ei.owner_rows(owner, ids), strict=True):
                    np.testing.assert_array_equal(actual, np.flatnonzero(owner == int(k)))

    def test_parallel_support_archive_and_failed_write(self):
        info = dict(cpu_slots=24, available_bytes=10*2**30)
        self.assertEqual(ei._support_writers(info, 50), 8)
        self.assertEqual(ei._support_writers(dict(info, available_bytes=4*2**30), 50), 1)
        table = {str(i): {k: np.arange(10)+i for k in ei._ARRAY_KEYS} for i in range(14)}
        support = dict(schema=ei.SUPPORT_SCHEMA, frames=table, regions={})
        with tempfile.TemporaryDirectory() as tmp, patch('realsg.execution_tuning.hardware', return_value=info):
            base = Path(tmp)
            for mode in ('auto', 'fixed'):
                with patch.dict(os.environ, REALSG_EXECUTION=mode):
                    ei.save_measurement_support(support, base/mode)
            for path in (base/'auto').iterdir():
                peer = base/'fixed'/path.name
                if path.suffix == '.npz':
                    self.assertEqual(path.read_bytes(), peer.read_bytes())
                else:
                    self.assertEqual(path.read_text().replace(str(path.parent), 'root'),
                                     peer.read_text().replace(str(peer.parent), 'root'))
            with patch.dict(os.environ, REALSG_EXECUTION='auto'), \
                    patch.object(ei.np, 'savez_compressed', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    ei.save_measurement_support(support, base/'failed')
                self.assertFalse((base/'failed').exists())


if __name__ == '__main__':
    unittest.main()
