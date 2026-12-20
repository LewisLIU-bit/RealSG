import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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

    def test_overlap_handoff_opens_when_targets_or_fine_seeds_starts(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0}
        broker.allow_heavy_overlap = False
        broker.completed_stage_history = {}
        broker.handoff_consumed = set()
        broker.started_stage_history = {0: {'targets'}}
        self.assertTrue(broker.can_overlap(0))
        self.assertTrue(broker.can_overlap(0))
        self.assertTrue(broker.consume_overlap(0))
        self.assertFalse(broker.can_overlap(0))

        broker.handoff_consumed = set()
        broker.started_stage_history = {0: {'fine_seeds'}}
        self.assertTrue(broker.can_overlap(0))
        self.assertTrue(broker.consume_overlap(0))

        broker.handoff_consumed = set()
        broker.started_stage_history = {0: set()}
        broker.completed_stage_history = {0: {'fine_seeds'}}
        self.assertTrue(broker.can_overlap(0))
        self.assertTrue(broker.consume_overlap(0))

    def test_elder_stage_preempts_when_no_budget_decision_is_available(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0, 1}
        broker.allow_heavy_overlap = False
        broker.completed_stage_history = {0: {'targets'}}
        broker.handoff_consumed = set()
        broker.preempted_scene_orders = set()
        younger = object()
        broker.clients = {younger: {'scene_order': 1}}
        broker.budget = SimpleNamespace(leases={younger: {'stage': 'segmentation', 'pid': 999, 'preempted': False}})
        with patch('realsg.resource_budget._signal_process_tree') as signal_tree:
            self.assertIsNone(broker._priority_wait({'scene_order': 0, 'stage': 'fine_match'}))
            self.assertTrue(broker.budget.leases[younger]['preempted'])
            signal_tree.assert_called_once()

    def test_elder_low_cost_stage_can_share_younger_heavy_stage(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0, 1}
        broker.allow_heavy_overlap = False
        broker.preempted_scene_orders = set()
        younger = object()
        broker.clients = {younger: {'scene_order': 1}}
        broker.budget = SimpleNamespace(leases={younger: {'stage': 'amg', 'pid': 999, 'preempted': False}})
        with patch('realsg.resource_budget._signal_process_tree') as signal_tree:
            self.assertIsNone(broker._priority_wait(
                {'scene_order': 0, 'stage': 'attributes'}, {'reason': None}))
            self.assertFalse(broker.budget.leases[younger]['preempted'])
            signal_tree.assert_not_called()

    def test_elder_stage_preempts_younger_when_budget_does_not_fit(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0, 1}
        broker.allow_heavy_overlap = False
        broker.preempted_scene_orders = set()
        younger = object()
        broker.clients = {younger: {'scene_order': 1}}
        broker.budget = SimpleNamespace(leases={younger: {'stage': 'amg', 'pid': 999, 'preempted': False}})
        with patch('realsg.resource_budget._signal_process_tree') as signal_tree:
            self.assertIsNone(broker._priority_wait(
                {'scene_order': 0, 'stage': 'attributes'}, {'reason': 'insufficient_ram'}))
            self.assertTrue(broker.budget.leases[younger]['preempted'])
            signal_tree.assert_called_once()

    def test_older_scene_preempts_younger_heavy_stage(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0, 1}
        broker.allow_heavy_overlap = False
        broker.completed_stage_history = {0: {'targets', 'fine_seeds'}, 1: set()}
        broker.handoff_consumed = set()
        broker.preempted_scene_orders = set()
        younger = object()
        broker.clients = {younger: {'scene_order': 1}}
        broker.budget = SimpleNamespace(leases={younger: {'stage': 'segmentation', 'pid': 999, 'preempted': False}})
        with patch('realsg.resource_budget._signal_process_tree') as signal_tree:
            self.assertIsNone(broker._priority_wait({'scene_order': 0, 'stage': 'fine_match'}))
            self.assertTrue(broker.budget.leases[younger]['preempted'])
            signal_tree.assert_called_once()

    def test_api_stage_resumes_preempted_younger_stage(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0, 1}
        broker.allow_heavy_overlap = False
        broker.completed_stage_history = {0: {'targets', 'fine_seeds'}, 1: set()}
        broker.handoff_consumed = set()
        broker.preempted_scene_orders = set()
        younger = object()
        broker.clients = {younger: {'scene_order': 1}}
        broker.budget = SimpleNamespace(leases={younger: {'stage': 'segmentation', 'pid': 999, 'preempted': True}})
        with patch('realsg.resource_budget._signal_process_tree') as signal_tree:
            self.assertIsNone(broker._priority_wait({'scene_order': 0, 'stage': 'targets'}))
            self.assertFalse(broker.budget.leases[younger]['preempted'])
            signal_tree.assert_called_once()

    def test_younger_scene_can_start_while_elder_fine_seeds_yields(self):
        broker = object.__new__(ResourceBroker)
        broker.lock = threading.Lock()
        broker.active_scenes = {0, 1}
        broker.allow_heavy_overlap = False
        elder = object()
        broker.clients = {elder: {'scene_order': 0}}
        broker.budget = SimpleNamespace(leases={elder: {'stage': 'fine_seeds', 'preempted': False}})
        self.assertIsNone(broker._priority_wait({'scene_order': 1, 'stage': 'amg'}))


if __name__ == '__main__':
    unittest.main()
