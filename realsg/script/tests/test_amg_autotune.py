"""Automatic AMG selection, using CPU-only test doubles for GPU work."""
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from realsg.execution_tuning import GIB
from realsg.frontends import amg_parts, amg_stream, granular_masks as worker


class SelectionTests(unittest.TestCase):
    def test_speed_requires_exact_result(self):
        self.assertEqual(worker.speed_choice(3, 2, True)['workers'], 2)
        for t in (3, 4):
            self.assertEqual(worker.speed_choice(3, t, True)['workers'], 1)
        self.assertEqual(worker.speed_choice(3, 1, False)['reason'], 'outputs_changed')

    def test_budget_depends_on_image_and_mask_volume(self):
        info = dict(cpu_slots=24, available_bytes=10*GIB)
        for pixels, count, slots in [(1440*1920, 255, 1), (720*1280, 255, 2),
                                     (1440*1920, 64, 2)]:
            plan = amg_stream.resources(info, pixels, count)
            self.assertEqual(plan['decoder_slots'], slots)
            decode, post, _, _ = amg_stream.frame_costs(pixels, count)
            self.assertLessEqual(slots*decode+plan['post_jobs']*post+
                                 plan['read_bytes']+plan['write_bytes'], 6*GIB)

    def test_both_models_and_current_pressure(self):
        args = dict(automatic_mode=True, free_vram_bytes=8*GIB, model_allocated_bytes=GIB,
                    measured_peak_bytes=4*GIB, free_ram_bytes=32*GIB,
                    frame_shape=(1440, 1920), max_masks=255)
        self.assertEqual(worker.parallel_worker_plan(**args)['workers'], 1)
        args.update(free_vram_bytes=10*GIB)
        self.assertEqual(worker.parallel_worker_plan(**args)['workers'], 2)
        self.assertEqual(worker.parallel_worker_plan(**args, paired_peak_bytes=10*GIB)['workers'], 1)

    def test_component_order_and_coverage(self):
        # Two equally large islands, odd offsets and random foreground.
        rng = np.random.default_rng(22)
        sample = np.zeros((65, 87), bool)
        sample[3:10, 29:36] = sample[9:16, 3:10] = True
        for mask in [sample, sample.T, np.zeros_like(sample),
                     *[np.pad(rng.random((52, 61)) < .24, 5) for _ in range(60)]]:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            ids = sorted((i for i in range(1, n) if stats[i, -1] >= 6), key=lambda i: (-stats[i, -1], i))
            tail = [labels == i for i in ids[1:]]
            body = mask.copy()
            for part in tail:
                body[part] = False
            np.testing.assert_array_equal(amg_parts._parts(mask, 6, 256), [body, *tail])

    def run_fake(self, failure):
        info = dict(cpu_slots=24, available_bytes=40*GIB)
        frames = [dict(frame_id=str(i), rgb_shape=[720, 960]) for i in range(7)]
        policy = dict(shared_parts=amg_parts.POLICY, rotate_clockwise90_for_model=False,
                      points_per_batch=8, binary_masks=True, config='', checkpoint='')
        seen, writes, copies = [], [], []
        def factory(model, **kw):
            copies.append(model)
            return SimpleNamespace(model=model)
        def fake(gen, image, recipe, batch, retry, prepare=None, **kw):
            i = int(image[0, 0])
            parallel = threading.current_thread().name.startswith('amg-decode')
            if parallel:
                seen.append(i)
                if failure == 'retry' and i == 3:
                    retry(4)
                if failure == 'oom' and i == 1:
                    raise torch.cuda.OutOfMemoryError()
            value = (failure == 'change' and parallel)
            return [dict(segmentation=np.array([[value]], bool), predicted_iou=.9,
                         stability_score=.8)], [i], batch, True
        def write(frame, out, rotate, shape, parts, audit, timing, peak):
            writes.append(frame['frame_id'])
            return (frame['frame_id'], bool(parts[0]['segmentation'][0, 0]))
        original_choice = worker.speed_choice
        with ExitStack() as st:
            folder = Path(st.enter_context(TemporaryDirectory()))
            oom_type = torch.cuda.OutOfMemoryError
            cuda = st.enter_context(patch.object(torch, 'cuda'))
            cuda.OutOfMemoryError = oom_type
            cuda.mem_get_info.return_value = (14*GIB, 16*GIB)
            cuda.max_memory_allocated.return_value = 2*GIB
            cuda.max_memory_reserved.return_value = 3*GIB
            cuda.memory_reserved.return_value = GIB
            cuda.memory_allocated.return_value = GIB
            def mock(obj, name, fn):
                st.enter_context(patch.object(obj, name, fn))
            mock(torch, 'autocast', lambda *a, **kw: nullcontext())
            mock(worker, 'automatic', lambda: True)
            mock(worker, 'hardware', lambda: info)
            mock(amg_stream, 'hardware', lambda: info)
            mock(worker, 'require_host_space', lambda n: None)
            mock(amg_stream, 'require_host_space', lambda n: None)
            mock(worker, 'generate_frame', fake)
            mock(worker, '_finish_frame', lambda items, *a: (items, {}))
            mock(worker.mask_source, 'load_backend', lambda: (lambda *a, **kw: {}, factory))
            mock(worker.archive, 'base_checkpoint', lambda *a: None)
            mock(worker.archive, 'save_base', write)
            mock(amg_stream, 'read_rgb', lambda job: (job[0], np.full((720,960), job[0], np.uint8), .01))
            mock(worker, 'speed_choice', lambda a, b, equal: original_choice(4, 3, equal))
            streams = amg_stream.Streams(amg_stream.resources(info, 720*960))
            st.callback(streams.close)
            rows, profile = worker.generate_base(frames, folder, policy, streams)
            self.assertEqual(rows, [(str(i), False) for i in range(7)])
            self.assertEqual(sorted(writes), [str(i) for i in range(7)])
            self.assertFalse(list(folder.glob('*.batch.json')))
            self.assertIsNot(copies[0], copies[1])
            return sorted(seen), profile

    def test_trial_isolated_and_never_published(self):
        seen, profile = self.run_fake(None)
        self.assertEqual(seen, list(range(1, 7)))
        self.assertEqual(profile['workers'], 2)

    def test_trial_rejected(self):
        for failure in ('change', 'oom'):
            seen, profile = self.run_fake(failure)
            self.assertTrue(profile['disabled'])
            self.assertTrue(max(seen) <= 2)

    def test_production_retry_is_serial_and_does_not_mutate_batch(self):
        seen, profile = self.run_fake('retry')
        self.assertTrue(profile['disabled'])
        self.assertIn(3, seen)
        self.assertNotIn(5, seen)
