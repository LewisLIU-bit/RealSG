import unittest

from realsg.fine_adaptive_review import (
    point_review_identity_context,
    point_review_plan_matches_parent,
)
from realsg.fine_point_review import (
    canonicalize_point_response,
    point_correction_limit,
    validate_point_review,
)


class FinePointReviewPlanTests(unittest.TestCase):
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
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as root:
            corrections = Path(root) / 'corrections'
            for number in range(1, 13):
                (corrections / str(number)).mkdir(parents=True, exist_ok=True)
            self.assertEqual(point_correction_limit(root), 4)


if __name__ == '__main__':
    unittest.main()
