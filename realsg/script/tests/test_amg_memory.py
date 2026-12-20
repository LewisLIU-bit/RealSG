"""Memory-bounded AMG execution must preserve native masks and archive geometry."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from realsg.execution_tuning import GIB, surface_plan
from realsg.frontends import amg_parts, amg_stream, amg_surface, granular_masks, mask_archive


class AMGMemoryTests(unittest.TestCase):
    def test_plans(self):
        def plan(gib, shape):
            info = dict(cpu_slots=24, available_bytes=gib*GIB)
            frames = [dict(rgb_shape=shape, depth_shape=(192, 256))]*1000
            return surface_plan(info, frames, [dict(mask_count=160)]*1000)
        low = plan(10, (1440, 1920))
        self.assertEqual(low['workers'], 1)
        self.assertTrue(low['packed_refs'])
        self.assertLessEqual(low['mask_bytes']+low['depth_bytes']+low['task_bytes'], 6*GIB)
        high = plan(40, (1440, 1920))
        self.assertGreater(high['workers'], 1)
        self.assertLessEqual(high['mask_bytes']+high['depth_bytes']+high['workers']*high['task_bytes'], 36*GIB)
        self.assertFalse(plan(40, (192, 256))['packed_refs'])
        mid = amg_stream.resources(dict(available_bytes=10*GIB, cpu_slots=24))
        self.assertEqual(mid['max_pending'], 1)
        self.assertGreater(mid['write_bytes'], 0)
        small = amg_stream.resources(dict(available_bytes=7*GIB, cpu_slots=24))
        self.assertEqual((small['post_jobs'], small['decoder_slots'], small['write_bytes']), (0, 1, 0))
        args = dict(automatic_mode=True, free_vram_bytes=12*GIB, model_allocated_bytes=GIB,
                    measured_peak_bytes=3*GIB, free_ram_bytes=10*GIB,
                    frame_shape=(1440, 1920), max_masks=255)
        self.assertEqual(granular_masks.parallel_worker_plan(**args)['workers'], 1)
        args.update(free_vram_bytes=5*GIB, free_ram_bytes=32*GIB)
        self.assertEqual(granular_masks.parallel_worker_plan(**args)['workers'], 1)
        args.update(free_vram_bytes=12*GIB)
        self.assertEqual(granular_masks.parallel_worker_plan(**args)['workers'], 2)

    def test_grid_exact(self):
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.npz'
            for orig in [(523, 763), (1301, 423), (513, 511)]:
                for n in [0, 3]:
                    masks = rng.random((n, *orig)) > .6
                    for a in (masks, np.asfortranarray(masks)):
                        np.savez_compressed(path, masks=a)
                        view = object.__new__(amg_surface.SurfaceViews)
                        view.base_rows = [dict(mask_path=path)]
                        view.frames = [dict(rgb_shape=orig)]
                        shape = view.grid(0)
                        ref = np.empty((n, *shape), bool)
                        for i, plane in enumerate(a):
                            ref[i] = amg_surface._resize(plane, shape)
                        got = view._reference_masks(0)
                        np.testing.assert_array_equal(got, ref.reshape(n, np.prod(shape)))
                        self.assertEqual(got.dtype, bool)
            np.savez_compressed(path, masks=masks.astype(np.uint8))
            with self.assertRaises(ValueError):
                view._reference_masks(0)

    def test_packed_cache_odd_grid(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, REALSG_EXECUTION='auto'):
            path = Path(tmp)
            np.savetxt(path/'pose', np.eye(4))
            frames = [dict(pose=path/'pose', rgb_shape=(11, 13))]
            source = dict(policy=dict(pose='camera_to_world'), depth_type='axial_z', length_unit='m',
                          camera_extrinsics='source metadata color/depth extrinsics both identity, explicitly checked',
                          depth_scale=1000, intrinsics_depth=np.eye(3), intrinsics_rgb=np.eye(3))
            masks = np.random.default_rng(1).random((7, 11, 13)) > .5
            np.savez_compressed(path/'m.npz', masks=masks)
            view = amg_surface.SurfaceViews(source, frames, [dict(mask_path=path/'m.npz')],
                                           plan=dict(workers=1, depth_bytes=0, mask_bytes=128, packed_refs=True))
            ref = masks.reshape(7, -1)
            np.testing.assert_array_equal(view.reference_masks(0), ref)
            (path/'m.npz').unlink()
            np.testing.assert_array_equal(view.reference_masks(0), ref)

    def test_native_boxes(self):
        masks = np.zeros((4, 17, 31), bool)
        masks[1, -1, -1] = True
        masks[2, 1:10, 3:11] = True
        masks[3] = True
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.npz'
            for a in (masks, np.rot90(masks, axes=(1, 2))):
                mask_archive.write_masks(path, a, np.ones(4), np.ones(4))
                with np.load(path) as data:
                    for mask, box in zip(a, data['boxes_xywh']):
                        y, x = np.nonzero(mask)
                        left, top, w, h = ((x.min(), y.min(), np.ptp(x)+1, np.ptp(y)+1)
                                           if len(x) else (0, 0, 0, 0))
                        np.testing.assert_array_equal(box, [left, top, w, h])
                        self.assertEqual(amg_parts._mask_bbox(mask), (left, top, left+w, top+h))

    def test_one_outstanding_write_and_ordered_results(self):
        info = dict(available_bytes=10*GIB, cpu_slots=16)
        queue = amg_stream.Streams(amg_stream.resources(info))
        rows = [None]*8
        with patch.object(amg_stream, 'hardware', return_value=info), \
                patch.object(amg_stream, 'require_host_space'):
            try:
                for i in range(8):
                    queue.submit(rows, i, 100, str, i)
                    self.assertLessEqual(len(queue.pending), 1)
                self.assertLessEqual(queue.peak, 100)
            finally:
                queue.close()
        self.assertEqual(rows, list(map(str, range(8))))

    def test_oversized_mask_header_fails_before_allocation(self):
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'broken.npz'
            with ZipFile(path, 'w') as archive, archive.open('masks.npy', 'w') as member:
                np.lib.format.write_array_header_1_0(member, dict(shape=(255, 1440, 1920),
                                                                  fortran_order=False, descr='|b1'))
            with self.assertRaisesRegex(ValueError, 'size mismatch'):
                amg_surface._stream_grid(path, (384, 512), (1440, 1920))
