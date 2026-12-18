"""Run with PYTHONPATH=realsg/script python -m unittest discover -s realsg/script/tests."""
import unittest
from unittest.mock import patch


from realsg.frontends import amg_stream as stream


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(cpu_slots=24, available_bytes=38*stream.GIB)
        self.plan = stream.resources(self.info)
        monitor = patch.object(stream, 'hardware', return_value=self.info)
        monitor.start()
        self.addCleanup(monitor.stop)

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
