from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parent
REPO = SCRIPT.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPT))

from prepare_fine_restart import prepare
from run_realsg_queue import prepare_failed_fine_seeds
from realsg.frontend_contract import json_sha
from realsg.gpt_vision import Settings, atomic_json
from realsg.stages import target_recognition
import realsg.fine_seed_pages as fine_seed_pages
from realsg.fine_mask_review import _request_json_once
from realsg.resource_budget import Budget, ResourceBroker
from realsg.stages.fine_mask_hierarchy import phase_binding
from realsg.stages.scene_relations import runtime_budget


class APIConnectionError(Exception):
    pass


def completed_response():
    return {
        'status': 'completed',
        'output': [{'type': 'message', 'content': [
            {'type': 'output_text', 'text': '{"accepted":true}'}]}],
    }


def seed_request(parent_id=17):
    return {
        'kind': 'fine_seed_identities',
        'parent_id': parent_id,
        'seed_frames': [],
        'views': [],
        'seed_transport': {'maximum_body_bytes': 1000},
    }


class SeedRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            base_url='https://relay.invalid/v1', model='test-model',
            api_key='test-key', protocol='responses', stream=True)
        self.public_text_patch = patch.object(
            fine_seed_pages, 'public_text', lambda _request: 'frozen seed prompt')
        self.body_bound_patch = patch.object(
            fine_seed_pages, 'body_bound', lambda _images, _text: 1)
        self.public_text_patch.start()
        self.body_bound_patch.start()

    def tearDown(self):
        self.public_text_patch.stop()
        self.body_bound_patch.stop()

    def test_seed_transport_uses_two_bounded_retries(self):
        calls = []

        def remote(_settings, images, prompt, *, retry_transport=True):
            calls.append((images, prompt, retry_transport))
            if len(calls) < 3:
                raise APIConnectionError('simulated connection reset')
            return completed_response()

        with tempfile.TemporaryDirectory() as td:
            with patch.object(target_recognition, 'call', remote), \
                    patch('realsg.fine_mask_review.time.sleep', return_value=None):
                _request_json_once(
                    self.settings, seed_request(), 'seed prompt', [], [], Path(td),
                    lambda _request, _response: None)
            receipts = sorted((Path(td) / 'calls').glob('*.json'))
            statuses = [json.loads(p.read_text())['status'] for p in receipts]
            self.assertEqual(len(calls), 3)
            self.assertEqual(statuses, ['failed', 'failed', 'response'])

    def test_legacy_transport_failure_receipt_can_resume(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            with patch.object(target_recognition, 'call',
                              side_effect=RuntimeError('simulated interruption')):
                with self.assertRaises(RuntimeError):
                    _request_json_once(
                        self.settings, seed_request(19), 'seed prompt', [], [], out,
                        lambda _request, _response: None)
            receipt = out / 'calls/000.json'
            saved = json.loads(receipt.read_text())
            saved.update(error_type='APIConnectionError', status_code=None,
                         retryable=False)
            atomic_json(receipt, saved)
            with patch.object(target_recognition, 'call', return_value=completed_response()):
                _request_json_once(
                    self.settings, seed_request(19), 'seed prompt', [], [], out,
                    lambda _request, _response: None)
            statuses = [json.loads(p.read_text())['status']
                        for p in sorted((out / 'calls').glob('*.json'))]
            self.assertEqual(statuses, ['failed', 'response'])

    def test_completed_adaptive_seed_response_is_reused(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            request = seed_request()
            source = SCRIPT / 'realsg/fine_mask_review.py'
            request['protocol_code'] = {
                'path': str(source), 'sha256': '0' * 64,
                'bytes': source.stat().st_size + 1, 'role': 'project_source'}
            request['request_sha'] = json_sha(request)
            response = {'request_sha': request['request_sha'], 'entities': [],
                        'assignments': [], 'deferred': []}
            atomic_json(out / 'request.json', {'request': request, 'prompt': 'saved',
                'images': [], 'transport': {}, 'request_images': []})
            atomic_json(out / 'response.json', {'request_sha': request['request_sha'],
                'response': response, 'response_sha': json_sha(response)})
            atomic_json(out / 'observations.json', [])
            with patch.object(fine_seed_pages, 'validate', return_value={'ok': True}):
                result = fine_seed_pages.request_objects(
                    {}, 17, None, out, {}, {}, 1000)
            self.assertEqual(result['request_sha'], request['request_sha'])
            self.assertEqual(result['entities'], [])

    def test_empty_unrelated_failure_marker_does_not_break_relation_budget(self):
        with tempfile.TemporaryDirectory() as td:
            execution = Path(td) / 'execution'
            execution.mkdir()
            atomic_json(execution / 'normals.json', {
                'exit_code': 0, 'binding': {}, 'elapsed_s': 12.0})
            (execution / 'targets_failure.json').write_text('')
            self.assertEqual(runtime_budget(td, {
                'runtime_fraction': 0.5, 'max_seconds': 100.0}), 6.0)

    def test_first_heavy_worker_can_try_when_ram_estimate_exceeds_capacity(self):
        budget = Budget(reserve_ram=2.0, reserve_gpu=1.0)
        budget.set_capacity((8.0, 16.0))
        decision = budget.solo_decision(
            'segmentation', 1000, (6.0, 12.0),
            observed={'__global__': 0.5}, gpus={}, pressure=(0.0, 0.0))
        self.assertIsNone(decision['reason'])
        self.assertTrue(decision['exclusive'])
        self.assertTrue(decision['estimate_exceeds_available'])

    def test_over_capacity_attempt_waits_while_another_lease_is_active(self):
        budget = Budget(reserve_ram=2.0, reserve_gpu=1.0)
        budget.set_capacity((8.0, 16.0))
        budget.leases['active'] = {
            'stage': 'fine_match', 'frames': 200, 'pid': 42,
            'ram': 2.0, 'gpu': 1.0, 'peak_ram': 0.0,
            'peak_gpu': 0.0, 'exclusive': False}
        decision = budget.solo_decision(
            'segmentation', 1000, (6.0, 12.0),
            observed={'__global__': 0.5}, gpus={}, pressure=(0.0, 0.0))
        self.assertEqual(decision['reason'], 'rss_capacity')

    def test_resume_preempted_tolerates_concurrent_lease_removal(self):
        from types import SimpleNamespace
        from realsg import resource_budget

        broker = object.__new__(ResourceBroker)
        first = {'pid': 101, 'preempted': True}
        second = {'pid': 102, 'preempted': True}
        broker.budget = SimpleNamespace(leases={'first': first, 'second': second})

        def concurrent_release(pid, _sig):
            if pid == 101:
                broker.budget.leases.pop('second', None)

        with patch.object(resource_budget, '_signal_process_tree', concurrent_release):
            broker._resume_preempted()
        self.assertFalse(first['preempted'])
        self.assertFalse(second['preempted'])

    def test_source_only_seed_and_match_resume(self):
        source = SCRIPT / 'realsg/fine_seed_pages.py'
        current_asset = target_recognition.asset(source)
        old_asset = {**current_asset, 'sha256': '0' * 64,
                     'bytes': current_asset.get('bytes', 0) + 1}
        old_inputs = {'implementation': [old_asset], 'data': {'stable': 'same'}}
        new_inputs = {'implementation': [current_asset], 'data': {'stable': 'same'}}
        old = {'inputs': old_inputs, 'key': json_sha(old_inputs)}
        for phase in ('seeds', 'match'):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as td:
                out = Path(td)
                atomic_json(out / f'{phase}_binding.json', old)
                result, reused = phase_binding(out, phase, new_inputs)
                self.assertFalse(reused)
                self.assertEqual(result['key'], json_sha(new_inputs))
                pointer = out / 'seeds/prior_binding.json'
                if phase == 'seeds':
                    self.assertEqual(json.loads(pointer.read_text()), old)
                else:
                    self.assertFalse(pointer.exists())

    def test_fine_restart_restores_replayable_seed_receipts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build = root / 'scene/construction/build'
            hierarchy = build / 'hierarchy'
            execution = build / 'execution'
            attempts = hierarchy / 'seeds/attempts'
            execution.mkdir(parents=True)
            inputs = {'route': 'test', 'data': {'stable': True}}
            binding = {'inputs': inputs, 'key': json_sha(inputs)}
            parent = attempts / binding['key'] / '1'
            (parent / 'calls').mkdir(parents=True)
            atomic_json(hierarchy / 'seeds_binding.json', binding)
            atomic_json(parent / 'request.json', {'request': {'request_sha': 'r'}})
            atomic_json(parent / 'response.json', {'request_sha': 'r',
                'response': {}, 'response_sha': json_sha({})})
            atomic_json(parent / 'calls/000.json', {'status': 'response'})
            atomic_json(execution / 'fine_seeds_failure.json', {'exit_code': 1})
            result = prepare(build, 'seeds', True, archive_parent=root / 'archives')
            replay = hierarchy / 'seeds'
            self.assertEqual(json.loads((replay / 'prior_binding.json').read_text()), binding)
            self.assertTrue((replay / 'attempts' / binding['key'] / '1' / 'response.json').is_file())
            self.assertEqual(result['seed_replay']['completed_responses'], 1)

    def test_queue_retry_prepares_failed_fine_seeds_and_keeps_replay(self):
        with tempfile.TemporaryDirectory() as td:
            build = Path(td) / 'scene/construction/build'
            hierarchy = build / 'hierarchy'
            execution = build / 'execution'
            attempts = hierarchy / 'seeds/attempts'
            execution.mkdir(parents=True)
            inputs = {'route': 'queue-test', 'data': {'same': True}}
            binding = {'inputs': inputs, 'key': json_sha(inputs)}
            parent = attempts / binding['key'] / '7'
            (parent / 'calls').mkdir(parents=True)
            atomic_json(hierarchy / 'seeds_binding.json', binding)
            atomic_json(parent / 'request.json', {'request': {'request_sha': 'q'}})
            atomic_json(parent / 'response.json', {'request_sha': 'q',
                'response': {'kept': True}, 'response_sha': json_sha({'kept': True})})
            atomic_json(parent / 'calls/000.json', {'status': 'response'})
            atomic_json(execution / 'fine_seeds_failure.json', {'exit_code': 1})

            result = prepare_failed_fine_seeds(build)

            self.assertEqual(result['action'], 'prepared')
            self.assertEqual(result['seed_replay']['completed_responses'], 1)
            self.assertTrue((hierarchy / 'seeds/prior_binding.json').is_file())
            self.assertTrue((hierarchy / 'seeds/attempts' / binding['key']
                             / '7/response.json').is_file())
            self.assertFalse((execution / 'fine_seeds_failure.json').exists())

    def test_queue_retry_does_not_reset_completed_seeds_for_stale_failure_marker(self):
        with tempfile.TemporaryDirectory() as td:
            build = Path(td) / 'scene/construction/build'
            hierarchy = build / 'hierarchy'
            execution = build / 'execution'
            hierarchy.mkdir(parents=True)
            execution.mkdir(parents=True)
            atomic_json(hierarchy / 'seeds_completion.json', {'status': 'complete'})
            atomic_json(execution / 'fine_seeds_failure.json', {'exit_code': 1})
            self.assertIsNone(prepare_failed_fine_seeds(build))


if __name__ == '__main__':
    unittest.main()
