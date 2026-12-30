import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from realsg.fine_review_receipts import iter_review_observations, iter_review_receipts


class FineReviewReceiptTests(unittest.TestCase):
    def test_manual_audit_list_is_skipped_and_paid_receipts_are_preserved(self):
        receipts = {
            '0': {'parent_ids': [7], 'observations': [{'observation_id': 'a'}]},
            '1': {'parent_ids': [8, 9], 'observations': [{'observation_id': 'b'}]},
            'manual_identity_corrections': [
                {'parent_id': 28, 'entity_id': 'p28:e29', 'action': 'exclude_non_object'}],
        }

        self.assertEqual([key for key, _ in iter_review_receipts(receipts)], ['0', '1'])
        self.assertEqual([o['observation_id'] for _, o in iter_review_observations(receipts)],
                         ['a', 'b'])
        self.assertEqual([(key, o['observation_id'])
                          for key, o in iter_review_observations(receipts, 8)], [('1', 'b')])

    def test_malformed_paid_receipt_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'Invalid review receipt'):
            list(iter_review_receipts({'broken': [{'observation_id': 'a'}]}))

    def test_manual_key_with_wrong_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Invalid review receipt'):
            list(iter_review_receipts({'manual_identity_corrections': {'observations': []}}))


class CoarseReviewReplayTests(unittest.TestCase):
    def test_boundary_history_is_frozen_but_only_live_inputs_must_exist(self):
        from realsg.local_partition_review import retain_transport_binding
        from realsg.stage_evidence import asset
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            geometry, scratch = out/'live', out/'temporary'
            geometry.write_bytes(b'live')
            scratch.write_bytes(b'scratch')
            binding = {'source_geometry': asset(scratch)}
            inputs = {'source': {'source_geometry': asset(geometry), 'spatial_boundary': {'binding': binding}}}
            key = retain_transport_binding(out, 'local_partition', inputs)
            scratch.unlink()
            self.assertEqual(retain_transport_binding(out, 'local_partition', inputs), key)
            with patch.dict(binding, source_geometry=asset(geometry)):
                with self.assertRaisesRegex(ValueError, 'inputs changed'):
                    retain_transport_binding(out, 'local_partition', inputs)
            geometry.unlink()
            with self.assertRaises(FileNotFoundError):
                retain_transport_binding(out, 'local_partition', inputs)

    def test_auth_denial_replays_once_without_losing_the_review_budget(self):
        from realsg.gpt_vision import Settings
        from realsg.local_partition_review import review_fixed_tasks
        from realsg.stages import target_recognition
        settings = Settings('https://relay.invalid/v1', 'test', 'unused', protocol='responses')
        class AuthenticationError(Exception):
            pass
        reply = {'status': 'completed', 'output': [{'type': 'message', 'content': [{
            'type': 'output_text', 'text': json.dumps({'groups': [], 'unchanged': [1, 2],
                'unresolved': [], 'needs_evidence': []})}]}]}
        with tempfile.TemporaryDirectory() as tmp, patch(
                'realsg.local_partition_review.prepare_images', return_value=([], [])), patch(
                'realsg.coarse_batch.prepare_batch_transport', return_value=([], {'sufficient': True})), patch.object(
                target_recognition, 'call', side_effect=[AuthenticationError('401 denied'), reply]) as remote:
            out = Path(tmp)
            def run():
                return review_fixed_tasks([dict(members=[1, 2], chosen=[], edges=[])], {'frames': []},
                    {'review_counts': {}}, {'1': 'a', '2': 'b'}, {1: [1], 2: [2]}, {1: 1, 2: 1},
                    np.zeros((2, 3)), np.array([1, 2]), out, settings, 'surface_completion', 'frozen',
                    prompt_builder=lambda *args: 'fixed prompt', dispatch_budget_s=300)
            with self.assertRaisesRegex(RuntimeError, '401 denied'):
                run()
            denial = next(out.glob('gpt_*.json'))
            initial = denial.read_bytes()
            with patch('realsg.local_partition_review.time.time', return_value=denial.stat().st_mtime+600):
                self.assertEqual(run()[0]['unchanged'], [1, 2])
            next(out.glob('tasks/*/resolved.json')).unlink()
            self.assertEqual(run()[0]['unchanged'], [1, 2])
            self.assertEqual(remote.call_count, 2)
            self.assertEqual(denial.read_bytes(), initial)
            self.assertEqual(len(list(out.glob('*_auth_retry_1.json'))), 1)


if __name__ == '__main__':
    unittest.main()
