import json
import tempfile
import unittest
from pathlib import Path

from realsg.product_bundle import _completed_stage_summaries


class ProductBundleExecutionReceiptTests(unittest.TestCase):
    def test_ignores_empty_historical_failure_marker(self):
        with tempfile.TemporaryDirectory() as root:
            execution = Path(root)
            (execution / 'targets_failure.json').write_text('')
            (execution / 'targets.json').write_text(json.dumps({
                'exit_code': 0,
                'binding': {'worker': {'path': 'targets.py'}},
                'elapsed_s': 4.5,
                'finished_utc': '2026-12-29T00:00:00Z',
            }))

            self.assertEqual(_completed_stage_summaries(execution), [{
                'name': 'targets',
                'worker': {'path': 'targets.py'},
                'elapsed_s': 4.5,
                'finished_utc': '2026-12-29T00:00:00Z',
            }])

    def test_rejects_malformed_non_failure_stage_receipt(self):
        with tempfile.TemporaryDirectory() as root:
            execution = Path(root)
            (execution / 'targets.json').write_text('')
            with self.assertRaises(json.JSONDecodeError):
                _completed_stage_summaries(execution)


if __name__ == '__main__':
    unittest.main()
