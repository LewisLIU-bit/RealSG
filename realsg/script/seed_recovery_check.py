from __future__ import annotations

import json
import os
import threading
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
from realsg.stages import fine_mask_hierarchy as hierarchy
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

    def test_truncated_seed_increases_only_output_and_replays_receipts(self):
        truncated = {'status': 'incomplete', 'incomplete_details': {'reason': 'max_output_tokens'}}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            def run():
                return _request_json_once(self.settings, seed_request(), 'seed prompt', [], [], out,
                                          lambda _request, _response: None)
            with patch.object(target_recognition, 'call', side_effect=[truncated, completed_response()]) as remote:
                run()
                self.assertEqual([c.args[0].max_output_tokens for c in remote.call_args_list], [4096, 8192])
                self.assertEqual(remote.call_args_list[0].args[1:], remote.call_args_list[1].args[1:])
            original = (out/'calls/000.json').read_bytes()
            self.assertEqual(json.loads((out/'calls/001.json').read_text())['model']['max_output_tokens'], 8192)
            (out/'response.json').unlink()
            with patch.object(target_recognition, 'call') as remote:
                run()
                remote.assert_not_called()
            (out/'response.json').unlink()
            (out/'calls/001.json').unlink()
            with patch.object(target_recognition, 'call', return_value=completed_response()) as remote:
                run()
                self.assertEqual(remote.call_args.args[0].max_output_tokens, 8192)
            self.assertEqual(original, (out/'calls/000.json').read_bytes())

    def test_truncated_seed_budget_persists_and_excludes_other_reasons(self):
        for reason, limits in [('max_output_tokens', [4096, 8192, 16384, 32768]), ('content_filter', [4096])]:
            raw = {'status': 'incomplete', 'incomplete_details': {'reason': reason}}
            with tempfile.TemporaryDirectory() as td, patch.object(target_recognition, 'call', return_value=raw) as remote:
                for _ in range(2):
                    with self.assertRaises(RuntimeError):
                        _request_json_once(self.settings, seed_request(), 'seed prompt', [], [], Path(td),
                                           lambda _request, _response: None)
                self.assertEqual([c.args[0].max_output_tokens for c in remote.call_args_list], limits)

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

    def test_parallel_seed_receipts_resume_without_another_call(self):
        from realsg import fine_mask_review
        inv = {'parent_ids': [7, 12], 'inventory_sha': 'scan'}
        binding = {'key': 'test', 'inputs': {'seed_max_mib': 48, 'seed_selection': {}}}
        context = {'name': 'test', 'description': 'fixture'}
        selection = {'policy': {'adaptive': True}}
        barrier = threading.Barrier(2, timeout=4)

        def plan(inv, pid, sel, ctx, folder, limit):
            q = dict(seed_request(pid), inventory_sha=inv['inventory_sha'], coarse_parent=ctx)
            q['seed_transport']['configured_maximum_body_bytes'] = limit
            return q, [], []

        def send(*args, **kwargs):
            barrier.wait()
            return completed_response()

        def normalize(q, reply):
            return {'request_sha': q['request_sha'], 'entities': [], 'deferred': [], 'assignments': []}

        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(os.environ, REALSG_EXECUTION='auto', REALSG_SEED_WORKERS='2'),
              patch('realsg.execution_tuning.hardware', return_value={'cpu_slots': 4, 'available_bytes': 9 * 1024**3}),
              patch.object(fine_mask_review, '_seed_semantics', return_value=context),
              patch('realsg.fine_view_selection.select_views', return_value=([], selection)),
              patch.object(fine_seed_pages, 'plan', side_effect=plan),
              patch.object(fine_seed_pages, 'normalize', side_effect=normalize),
              patch.object(fine_seed_pages, 'validate', return_value={}),
              patch.object(target_recognition, 'call', side_effect=send) as remote):
            out = Path(tmp)
            first = hierarchy.build_seed_tables(inv, self.settings, out, binding)
            self.assertEqual(remote.call_count, 2)
            remote.side_effect = AssertionError('duplicate GPT call')
            self.assertEqual(hierarchy.build_seed_tables(inv, self.settings, out, binding), first)
            self.assertEqual(remote.call_count, 2)
            for pid, table in first.items():
                folder = out / 'seeds/attempts/test' / pid
                saved = json.loads((folder / 'request.json').read_text())['request']
                self.assertEqual(saved['parent_id'], int(pid))
                self.assertEqual(saved['request_sha'], table['request_sha'])
                self.assertEqual(len(list((folder / 'calls').glob('*.json'))), 1)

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

    def test_priority_waits_for_running_successor_instead_of_restarting_it(self):
        from unittest.mock import Mock
        broker = object.__new__(ResourceBroker)
        broker.budget = Budget()
        broker.lock = threading.Lock()
        broker.active_scenes = {0, 1}
        broker.allow_heavy_overlap = broker.parallel_seeds = False
        broker.clients = {}
        broker.pending = []
        broker.last_messages = {}
        broker.idle_since = {}
        broker.heartbeat_s = 0
        elder, younger = Mock(), Mock()
        broker.clients[elder] = dict(stage='fine_match', frames=800, pid=101, scene_order=0)
        broker.clients[younger] = dict(stage='segmentation', frames=800, pid=102, scene_order=1)
        broker.pending.append(elder)
        self.assertTrue(broker.budget.admit(younger, 'segmentation', 800, 102, (40, 15)))
        with patch('os.kill') as kill:
            broker.grant_pending((20, 10), {102: 20})
            self.assertIn(younger, broker.budget.leases)
            self.assertIn(elder, broker.pending)
            broker._drop(younger)
            broker.grant_pending((40, 15))
            self.assertIn(elder, broker.budget.leases)
            kill.assert_not_called()

    def test_review_windows_follow_inflight_calls(self):
        for stage in ('coarse_review', 'fine_review'):
            broker = object.__new__(ResourceBroker)
            broker.budget = Budget()
            broker.lock = threading.Lock()
            broker.allow_heavy_overlap = False
            broker.handoff_consumed = set()
            broker.active_scenes = {0}
            self.assertTrue(broker.budget.admit('review', stage, 600, 101, (40, 15)))
            self.assertFalse(broker.can_overlap(0))
            broker._activity('review', b'++-')
            self.assertTrue(broker.can_overlap(0))
            broker._activity('review', b'-')
            self.assertFalse(broker.consume_overlap(0))
            broker._activity('review', b'+')
            self.assertTrue(broker.consume_overlap(0))
            self.assertFalse(broker.consume_overlap(0))
            self.assertEqual(broker.budget.solo_decision('segmentation', 800, (28, 15))['reason'],
                             'insufficient_ram')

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


class SeedSchedulingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.binding = {'inputs': {'seed_max_mib': 48, 'seed_selection': {}}, 'key': 'test'}
        self.inventory = {'parent_ids': [9, 5, 12, 14]}
        for p in (patch.dict(os.environ, REALSG_EXECUTION='auto', REALSG_SEED_WORKERS='2'),
                  patch('realsg.execution_tuning.hardware', return_value={
                      'cpu_slots': 8, 'available_bytes': 12 * 1024**3}),
                  patch('realsg.fine_mask_review.prepare_joint_seed',
                        side_effect=lambda inv, pid, folder, budget: pid)):
            p.start()
            self.addCleanup(p.stop)

    def run_seeds(self, request):
        with patch.object(hierarchy, 'request_fixed_identities', side_effect=request):
            return hierarchy.build_seed_tables(self.inventory, None, self.out, self.binding)

    def test_bounded_requests_can_finish_out_of_order(self):
        gate = threading.Event()
        lock = threading.Lock()
        active = set()
        seen = []

        def request(inv, pid, settings, folder, **kwargs):
            self.assertEqual(kwargs['prepared'], pid)
            self.assertEqual(folder, self.out / 'seeds/attempts/test' / str(pid))
            with lock:
                active.add(pid)
                self.assertLessEqual(len(active), 2)
            if pid == 9:
                self.assertTrue(gate.wait(3))
            with lock:
                active.remove(pid)
                seen.append(pid)
            if pid == 5:
                gate.set()
            return {'parent_id': pid}

        tables = self.run_seeds(request)
        self.assertEqual(seen[0], 5)
        self.assertCountEqual(seen, self.inventory['parent_ids'])
        self.assertEqual(list(tables), ['9', '5', '12', '14'])

    def test_failure_drains_started_work_and_does_not_queue_more(self):
        gate = threading.Barrier(2, timeout=3)
        seen = []
        def request(inv, pid, settings, folder, **kwargs):
            seen.append(pid)
            gate.wait()
            raise ValueError('invalid response')
        with self.assertRaisesRegex(ValueError, 'invalid response'):
            self.run_seeds(request)
        self.assertCountEqual(seen, [9, 5])

    def test_bound_request_checked_before_later_dispatch(self):
        folder = self.out / 'seeds/attempts/test/9'
        folder.mkdir(parents=True)
        (folder / 'request.json').write_text('{}')
        seen = []
        def request(inv, pid, settings, folder, **kwargs):
            self.assertIsNone(kwargs.get('prepared'))
            seen.append(pid)
            raise RuntimeError('Unknown seed dispatch')
        with self.assertRaisesRegex(RuntimeError, 'Unknown seed dispatch'):
            self.run_seeds(request)
        self.assertEqual(seen, [9])

    def test_low_memory_and_cpu_limits(self):
        for gib, cpus, expected in [(2, 8, 1), (5, 8, 2), (12, 8, 3), (12, 1, 1)]:
            self.assertEqual(hierarchy._seed_slots(3, {'cpu_slots': cpus,
                             'available_bytes': gib * 1024**3}), expected)

    def test_maskless_parent_preserves_coarse_evidence(self):
        from realsg import fine_mask_review
        semantics = {'name': 'wall', 'description': 'white wall', 'evidence_refs': ['rgb']}
        inv = {'maskless_parent_ids': [7], 'masks': [], 'coarse_semantics': {'path': 'coarse'}}
        with patch.object(fine_mask_review, '_seed_semantics', return_value=semantics):
            table = fine_mask_review.request_fixed_identities(inv, 7, None, self.out)
        self.assertEqual(table['parent_preservation']['coarse_semantics'], inv['coarse_semantics'])

    def test_prevent_duplicate_and_foreign_parents(self):
        with self.assertRaisesRegex(ValueError, 'different parent'):
            self.run_seeds(lambda *a, **kw: {'parent_id': 101})
        self.inventory['parent_ids'] = [9, 9]
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.run_seeds(lambda *a, **kw: self.fail('unexpected dispatch'))

    def test_serial_default_and_fixed_mode(self):
        for workers, mode in [('1', 'auto'), ('3', 'fixed')]:
            with patch.dict(os.environ, REALSG_SEED_WORKERS=workers, REALSG_EXECUTION=mode):
                def request(inv, pid, *args, **kwargs):
                    self.assertIs(threading.current_thread(), threading.main_thread())
                    return {'parent_id': pid}
                self.assertEqual(list(self.run_seeds(request)), ['9', '5', '12', '14'])

    def test_overlap_protects_younger_seed_requests(self):
        broker = ResourceBroker()
        try:
            broker.register_scene(0)
            broker.register_scene(1)
            req = {'scene_order': 1, 'stage': 'fine_seeds'}
            self.assertEqual(broker._priority_wait(req), 'earlier_scene_priority')
            broker.finish_scene(0)
            self.assertIsNone(broker._priority_wait(req))
        finally:
            broker.close()

    def test_queue_option_propagates_and_restores_environment(self):
        import run_realsg_queue as queue
        with patch.object(queue, 'dispatch_queue', side_effect=lambda *_: os.environ['REALSG_SEED_WORKERS']):
            self.assertEqual(queue.main(['--seed-workers', '3', '--scene', 'input', 'output']), '3')
            self.assertEqual(queue.main(['--scene', 'input', 'output']), '1')
        self.assertEqual(os.environ['REALSG_SEED_WORKERS'], '2')


class SeedGeometryTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from realsg.fine_view_selection import _geometry
        from realsg.stage_evidence import asset
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(_geometry.cache_clear)
        _geometry.cache_clear()
        self.path = Path(directory.name) / 'source.npz'
        self.points = np.arange(36, dtype=np.float32).reshape(12, 3)
        self.rgb = self.points.astype(np.uint8)
        np.savez_compressed(self.path, points=self.points, colors=self.rgb)
        self.inventory = dict(source_geometry=asset(self.path), source_row_count=len(self.points))
        env = patch.dict(os.environ, REALSG_EXECUTION='auto')
        env.start()
        self.addCleanup(env.stop)
        hw = patch('realsg.execution_tuning.hardware', return_value={'available_bytes': 10*1024**3})
        self.hardware = hw.start()
        self.addCleanup(hw.stop)

    def test_selector_and_sheet_reuse_readonly_data(self):
        import numpy as np
        from realsg.fine_view_selection import seed_geometry
        selected = seed_geometry(self.inventory)[0]
        points, colors = seed_geometry(self.inventory, colors=True)
        self.assertIs(selected, points)
        np.testing.assert_array_equal(points, self.points)
        np.testing.assert_array_equal(colors, self.rgb)
        for array in (points, colors):
            with self.assertRaises(ValueError):
                array[0, 0] = 3

    def test_replaced_file_cannot_reuse_stale_geometry(self):
        import numpy as np
        from realsg.fine_view_selection import seed_geometry
        from realsg.stage_evidence import asset
        seed_geometry(self.inventory)
        other = self.path.with_name('other.npz')
        np.savez_compressed(other, points=self.points + 1, colors=self.rgb)
        other.replace(self.path)
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            seed_geometry(self.inventory)
        self.inventory['source_geometry'] = asset(self.path)
        np.testing.assert_array_equal(seed_geometry(self.inventory)[0], self.points + 1)

    def test_memory_pressure_evicts_cached_scene(self):
        from realsg.fine_view_selection import _geometry, seed_geometry
        original = seed_geometry(self.inventory)[0]
        self.hardware.return_value = {'available_bytes': 4*1024**3}
        self.assertIsNot(original, seed_geometry(self.inventory, colors=True)[0])
        self.assertEqual(_geometry.cache_info().currsize, 0)

    def test_fixed_mode_has_no_shared_rgb(self):
        from realsg.fine_view_selection import seed_geometry
        with patch.dict(os.environ, REALSG_EXECUTION='fixed'):
            self.assertIsNone(seed_geometry(self.inventory)[1])
            self.assertIsNot(seed_geometry(self.inventory, colors=True)[1],
                             seed_geometry(self.inventory, colors=True)[1])


if __name__ == '__main__':
    unittest.main()
