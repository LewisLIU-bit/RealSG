import threading
import unittest
from types import SimpleNamespace

from run_realsg_queue import publish_ordered_completions
from realsg.resource_budget import ResourceBroker


class QueueOrderTests(unittest.TestCase):
    def test_finished_workers_publish_in_start_order(self):
        ready = {
            2: (0, {'status': 'complete', 'scene': 2}),
            1: (7, {'status': 'failed', 'scene': 1}),
            0: (0, {'status': 'complete', 'scene': 0}),
        }
        completed = set()
        events = []

        def publish(index, code, payload):
            events.append((index, code, payload['status']))

        next_index = publish_ordered_completions(ready, completed, 0, publish)
        self.assertEqual(next_index, 3)
        self.assertEqual(events, [(0, 0, 'complete'), (1, 7, 'failed'), (2, 0, 'complete')])
        self.assertEqual(completed, {0, 1, 2})
        self.assertEqual(ready, {})

    def test_throughput_overlap_is_amg_only(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0}
        broker.allow_heavy_overlap = True
        broker.budget = SimpleNamespace(leases={'lease': {'stage': 'amg'}})
        self.assertTrue(broker.can_overlap(0))
        broker.budget.leases['lease']['stage'] = 'segmentation'
        self.assertFalse(broker.can_overlap(0))

    def test_overlap_handoff_requires_targets_and_fine_seeds(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0}
        broker.allow_heavy_overlap = False
        broker.handoff_consumed = set()
        broker.completed_stage_history = {0: {'targets'}}
        self.assertFalse(broker.can_overlap(0))
        broker.mark_stage_complete(0, 'fine_seeds')
        self.assertTrue(broker.can_overlap(0))
        self.assertFalse(broker.can_overlap(0))


if __name__ == '__main__':
    unittest.main()
