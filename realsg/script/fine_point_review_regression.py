import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from realsg.fine_adaptive_review import (
    point_review_identity_context,
    point_review_plan_matches_parent,
    review_joint_points,
)
from realsg.fine_point_review import (
    canonicalize_point_response,
    point_correction_limit,
    validate_point_review,
)


class FinePointReviewPlanTests(unittest.TestCase):
    def test_dispatch_uses_selected_parent_even_when_last_parent_has_no_tasks(self):
        # The scheduler scans both parents before dispatching the first task.
        tables = {str(p): {'entities': [{'entity_id': f'p{p}:e01', 'disposition': 'indoor'}],
                           'labels': {json.dumps([str(p), '0', 'mask']): f'p{p}:e01'},
                           'seed_frames': ['0']} for p in (21, 119)}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'review').mkdir()
            (root / 'review/ledger.json').write_text('{}')
            metadata = {str(i): dict(tables[str(p)]['entities'][0], parent_id=p)
                        for i, p in enumerate((21, 119), 1)}
            (root / 'mask_assignment_receipt.json').write_text(json.dumps({'metadata': metadata}))
            (root / 'point_growth_audit.json').write_text(json.dumps({
                'missing_identity_root_review_rows': {'1': [0]}}))
            np.save(root / 'final_owner.npy', [21, 119])
            np.savez(root / 'point_growth_draft.npz', owner=[1, 2], locked_owner=[0, 2],
                     assignment_origin=[0, 0], review_reason=[32, 0], runner_id=[0, 0])
            np.savez(root / 'geometry.npz', points=np.zeros((2, 3)), colors=np.zeros((2, 3)))
            np.savez(root / 'raw.npz', source_rows=[0], pixel_index=[0], raw_row_ids=[1], depth_m=[1.])
            inventory = {'source_geometry': {'path': str(root / 'geometry.npz')}, 'masks': [],
                         'inventory_sha': 'test', 'parent_ids': [21, 119], 'parent_frames': {'21': ['0']},
                         'frames': {str(i): {'raw_index': {'path': str(root / 'raw.npz')}} for i in range(10)}}
            with (patch('realsg.fine_point_review.render_point_batch', return_value=([], [])),
                  patch('realsg.fine_mask_review.request_json', side_effect=StopIteration) as send):
                with self.assertRaises(StopIteration):
                    review_joint_points(root, root, inventory, tables, None)
                batch = send.call_args.args[1]
                self.assertTrue(batch['mandatory_root_review'])
                self.assertEqual(batch['parent_id'], 21)
                self.assertEqual(batch['entities'], tables['21']['entities'])
                self.assertEqual(batch['seed_labels'], tables['21']['labels'])
                self.assertEqual(batch['points'][0]['candidates'], ['p21:e01'])

    def test_identity_context_is_scoped_to_the_current_parent(self):
        table = {
            'entities': [
                {'entity_id': 'p21:e01', 'disposition': 'indoor'},
                {'entity_id': 'p21:e02', 'disposition': 'indoor'},
                {'entity_id': 'p21:e03', 'disposition': 'exclude_outdoor'},
            ],
            'labels': {
                '["21","000001","mask-a"]': 'p21:e01',
                '["21","000001","mask-b"]': 'p21:e03',
            },
        }
        entities, labels = point_review_identity_context(table)
        self.assertEqual([item['entity_id'] for item in entities], ['p21:e01', 'p21:e02'])
        self.assertEqual(list(labels.values()), ['p21:e01'])

    def test_persisted_plan_from_another_parent_is_rejected(self):
        plan = {
            'parent_id': 21,
            'entities': [{'entity_id': 'p119:e01'}],
            'seed_labels': {'mask': 'p119:e01'},
            'points': [{
                'parent_id': 21,
                'candidates': ['p119:e01'],
            }],
        }
        self.assertFalse(point_review_plan_matches_parent(plan, 21))

    def test_current_parent_plan_is_accepted(self):
        plan = {
            'parent_id': 21,
            'entities': [{'entity_id': 'p21:e01'}],
            'seed_labels': {'mask': 'p21:e01'},
            'points': [{
                'parent_id': 21,
                'candidates': ['p21:e01'],
            }],
        }
        self.assertTrue(point_review_plan_matches_parent(plan, 21))

    def test_point_response_fills_missing_direct_evidence_and_drops_extras(self):
        request = {
            'request_sha': 'sha',
            'points': [{
                'point_id': 'p21s7',
                'parent_id': 21,
                'source_row': 7,
                'candidates': ['p21:e01'],
                'observations': [{'frame_id': '000123'}, {'frame_id': '000456'}],
            }],
            'reference_frames': [],
        }
        response = {
            'request_sha': 'sha',
            'assignments': [{
                'point_id': 'p21s7', 'entity_id': 'p21:e01',
                'reason': 'direct observation',
            }],
        }
        normalized = canonicalize_point_response(request, response)
        self.assertEqual(normalized['assignments'], [{
            'point_id': 'p21s7', 'entity_id': 'p21:e01',
            'evidence_frame_ids': ['000123', '000456'],
        }])
        validate_point_review(request, normalized)

    def test_point_correction_budget_has_a_hard_total_cap(self):
        with TemporaryDirectory() as root:
            corrections = Path(root) / 'corrections'
            for number in range(1, 13):
                (corrections / str(number)).mkdir(parents=True, exist_ok=True)
            self.assertEqual(point_correction_limit(root), 4)


if __name__ == '__main__':
    unittest.main()
