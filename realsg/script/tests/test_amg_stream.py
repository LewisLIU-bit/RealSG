"""Run with PYTHONPATH=realsg/script python -m unittest discover -s realsg/script/tests."""
import unittest
from unittest.mock import patch

import torch

from realsg.frontends import amg_stream as stream


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(cpu_slots=24, available_bytes=38*stream.GIB)
        self.plan = stream.resources(self.info)
        monitor = patch.object(stream, 'hardware', return_value=self.info)
        monitor.start()
        self.addCleanup(monitor.stop)

    def test_embedding_layout_and_pressure(self):
        feature = torch.randn(1, 32, 64, 64).to(memory_format=torch.channels_last)
        cache = stream.Embeddings(feature.numel()*feature.element_size())
        cache.store(1, [feature])
        cache.store(2, [feature])
        self.assertIsNone(cache.take(2))
        copy, = cache.take(1)
        self.assertTrue(torch.equal(copy, feature))
        self.assertEqual(copy.stride(), feature.stride())
        self.assertNotEqual(copy.data_ptr(), feature.data_ptr())
        cache.store(3, [feature])
        self.info['available_bytes'] = 3*stream.GIB
        cache.trim()
        self.assertEqual(cache.used, 0)

    def test_bounded_ordered_io(self):
        streams = stream.Streams(dict(self.plan, read_bytes=90, write_bytes=90))
        rows = [None]*10
        with patch.object(stream, 'require_host_space'):
            try:
                for j in streams.read(range(10), int, lambda _: 40):
                    streams.submit(rows, j, 40, str, j)
            finally:
                streams.close()
        self.assertEqual(rows, list(map(str, range(10))))
        self.assertLessEqual(streams.peak, 90)

    def test_background_errors_are_fatal(self):
        streams = stream.Streams(self.plan)
        with patch.object(stream, 'require_host_space'):
            streams.submit([None], 0, 40, int, 'invalid')
            with self.assertRaises(ValueError):
                streams.close()

    def test_encoder_oom_falls_back_without_losing_images(self):
        with patch.object(torch.cuda, 'mem_get_info', return_value=(10*stream.GIB, 16*stream.GIB)), \
             patch.object(stream, 'encode', side_effect=torch.cuda.OutOfMemoryError):
            pending, reduced = stream._batch_features(None, [1, 2])
        self.assertTrue(reduced)
        self.assertEqual(pending, [None, None])
