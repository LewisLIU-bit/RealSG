import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from realsg.fine_mask_review import review_correction_limit
from realsg.fine_mask_inventory import mask_key, write_npz
from realsg.fine_point_growth import build_locked_support, missing_identity_seed_rows
from realsg.fine_point_review import point_correction_limit
from realsg.fine_seed_pages import _merge_patch, _seed_patch_retry_limit


class FineSeedPatchObjectFormatTests(unittest.TestCase):
    def setUp(self):
        self.request = {
            'request_sha': 'test-request',
            'seed_patch': {
                'pending': [['001795', 1]],
                'objects': [],
                'deferred': [],
            },
        }

    def test_accepts_ordered_new_object_metadata(self):
        response = {
            'request_sha': 'test-request',
            'updates': [['001795', 1, 1]],
            'new_objects': [[
                'wall clock',
                'Rounded-square wall clock with front rim and deep side.',
                'indoor',
                'Fixed wall-mounted object inside the room.',
            ]],
        }

        merged = _merge_patch(self.request, response)

        self.assertEqual(merged['objects'], [{
            'name': 'wall clock',
            'description': 'Rounded-square wall clock with front rim and deep side.',
            'disposition': 'indoor',
            'disposition_reason': 'Fixed wall-mounted object inside the room.',
            'masks': [['001795', [1]]],
        }])

    def test_keeps_named_new_object_metadata_compatible(self):
        response = {
            'request_sha': 'test-request',
            'updates': [['001795', 1, 1]],
            'new_objects': [{
                'name': 'wall clock',
                'description': 'Rounded-square wall clock.',
                'disposition': 'indoor',
                'disposition_reason': 'Fixed wall-mounted object.',
            }],
        }

        merged = _merge_patch(self.request, response)

        self.assertEqual(merged['objects'][0]['name'], 'wall clock')
        self.assertEqual(merged['objects'][0]['masks'], [['001795', [1]]])

    def test_rejects_incomplete_ordered_metadata(self):
        response = {
            'request_sha': 'test-request',
            'updates': [['001795', 1, 1]],
            'new_objects': [['wall clock', 'description', 'indoor']],
        }

        with self.assertRaisesRegex(ValueError, 'Invalid new seed object'):
            _merge_patch(self.request, response)

    def test_retry_budget_adds_two_after_existing_receipts(self):
        with TemporaryDirectory() as root:
            self.assertEqual(_seed_patch_retry_limit(root), 4)
            patches = Path(root) / 'patches'
            for number in range(1, 5):
                (patches / str(number)).mkdir(parents=True, exist_ok=True)
            (patches / 'notes').mkdir()
            self.assertEqual(_seed_patch_retry_limit(root), 6)
            for number in range(5, 13):
                (patches / str(number)).mkdir(parents=True, exist_ok=True)
            self.assertEqual(_seed_patch_retry_limit(root), 6)

    def test_review_budget_adds_two_after_existing_corrections(self):
        with TemporaryDirectory() as root:
            self.assertEqual(review_correction_limit(root), 2)
            corrections = Path(root) / 'corrections'
            for number in range(1, 3):
                (corrections / str(number)).mkdir(parents=True, exist_ok=True)
            (corrections / 'notes').mkdir()
            self.assertEqual(review_correction_limit(root), 4)
            for number in range(3, 13):
                (corrections / str(number)).mkdir(parents=True, exist_ok=True)
            self.assertEqual(review_correction_limit(root), 4)

    def test_excluded_outdoor_identity_cannot_be_locked(self):
        with TemporaryDirectory() as root:
            records = []
            labels = {}
            for eid, disposition, rows in (
                ('p5:e01', 'indoor', [0, 1]),
                ('p5:e02', 'exclude_outdoor', [2, 3]),
            ):
                record = {
                    'parent_id': 5,
                    'frame_id': '000001',
                    'mask_uid': eid,
                    'support': {'path': str(Path(root) / f'{eid}.npz')},
                }
                rows = np.asarray(rows, dtype=np.int64)
                write_npz(record['support']['path'], source_rows=rows,
                          raw_row_ids=rows + 100, raw_source_rows=rows)
                records.append(record)
                labels[mask_key(record)] = eid
            receipt = {
                'metadata': {
                    '1': {'entity_id': 'p5:e01', 'parent_id': 5, 'disposition': 'indoor'},
                    '2': {'entity_id': 'p5:e02', 'parent_id': 5, 'disposition': 'exclude_outdoor'},
                },
                'labels': labels,
            }

            state = build_locked_support(receipt, records, np.full(4, 5),
                original_seed_keys=list(labels))

            self.assertEqual(state.owner.tolist(), [1, 1, 0, 0])
            self.assertEqual(state.audit['excluded_fine_identity_ids'], [2])

    def test_outdoor_only_parent_compacts_without_indoor_locks(self):
        from realsg.fine_joint_association import _outdoor_parent_support
        from realsg.fine_outdoor import plan_exclusion
        from realsg.fine_point_growth import validate_completed_owner
        with TemporaryDirectory() as root:
            rows = np.array([1, 2, 3])
            points = np.array([[0., 0., 0.], [0., 0., 0.], [.2, 0., 0.], [.23, 0., 0.]])
            locked = np.zeros(3, np.int32)
            receipt = {'metadata': {}, 'labels': {}}
            records = []
            for i in (1, 2):
                eid = f'p5:e0{i}'
                record = dict(parent_id=5, frame_id='000001', mask_uid=eid,
                              support={'path': str(Path(root) / f'{i}.npz')})
                write_npz(record['support']['path'], source_rows=np.array([i]))
                records.append(record)
                receipt['labels'][mask_key(record)] = eid
                receipt['metadata'][str(i)] = dict(entity_id=eid, parent_id=5,
                    disposition='exclude_outdoor', disposition_reason='outside the window',
                    evidence_frame_ids=['000001'])
            table = dict(entities=list(receipt['metadata'].values()), seed_frames=['000001'])

            def run():
                return _outdoor_parent_support(5, rows, points, locked, receipt, records, table)

            owner, audit, _ = run()
            self.assertEqual(owner.tolist(), [1, 2, 2])
            self.assertEqual(audit['inferred_points'], 1)
            self.assertFalse(locked.any())
            coarse = np.full(3, 5)
            validate_completed_owner(owner, locked, coarse, receipt['metadata'])
            keep, _, retained, _ = plan_exclusion(owner, coarse, receipt['metadata'], {'5': table})
            self.assertFalse(keep.any())
            self.assertFalse(retained)
            receipt['withheld_point_masks'] = [mask_key(records[1])]
            owner, _, _ = run()
            keep, _, retained, _ = plan_exclusion(owner, coarse, receipt['metadata'], {'5': table})
            self.assertFalse(keep.any())
            self.assertFalse(retained)
            receipt.pop('withheld_point_masks')
            locked[0] = 1
            with self.assertRaises(ValueError):
                run()
            locked[0] = 0
            table['entities'][0]['evidence_frame_ids'] = ['not displayed']
            with self.assertRaisesRegex(ValueError, 'displayed GPT evidence'):
                run()
            table['entities'][0]['evidence_frame_ids'] = ['000001']
            for kind in ('indoor', 'exclude_non_object'):
                table['entities'][0]['disposition'] = kind
                with self.assertRaises(ValueError):
                    run()

    def test_contested_missing_seed_roots_are_candidates_for_point_review(self):
        with TemporaryDirectory() as root:
            records = []
            labels = {}
            for eid, rows, raw_rows in (
                ('p5:e01', [0, 1, 2, 3], [100, 101, 102, 103]),
                ('p5:e02', [0, 1], [100, 101]),
            ):
                record = {
                    'parent_id': 5,
                    'frame_id': '000001',
                    'mask_uid': eid,
                    'support': {'path': str(Path(root) / f'{eid}.npz')},
                }
                rows = np.asarray(rows, dtype=np.int64)
                raw_rows = np.asarray(raw_rows, dtype=np.int64)
                write_npz(record['support']['path'], source_rows=rows,
                          source_row_ids=rows, raw_row_ids=raw_rows,
                          raw_source_rows=rows[:len(raw_rows)])
                records.append(record)
                labels[mask_key(record)] = eid
            receipt = {
                'metadata': {
                    '1': {'entity_id': 'p5:e01', 'parent_id': 5, 'disposition': 'indoor'},
                    '2': {'entity_id': 'p5:e02', 'parent_id': 5, 'disposition': 'indoor'},
                },
                'labels': labels,
            }
            state = build_locked_support(receipt, records, np.full(4, 5),
                original_seed_keys=list(labels))
            self.assertFalse(np.any(state.owner == 2))

            pure = missing_identity_seed_rows(
                receipt, records, np.full(4, 5), state.owner, labels)
            contested = missing_identity_seed_rows(
                receipt, records, np.full(4, 5), state.owner, labels,
                allow_contested=True)

            self.assertNotIn('2', pure)
            self.assertEqual(contested['2'].tolist(), [0, 1])
            # Recovery discovers mandatory candidates only. It does not assign them.
            self.assertFalse(np.any(state.owner == 2))

    def test_point_review_budget_adds_two_after_existing_rounds(self):
        with TemporaryDirectory() as root:
            self.assertEqual(point_correction_limit(root), 2)
            corrections = Path(root) / 'corrections'
            for number in range(1, 3):
                (corrections / str(number)).mkdir(parents=True, exist_ok=True)
            (corrections / 'notes').mkdir()
            self.assertEqual(point_correction_limit(root), 4)

if __name__ == '__main__':
    unittest.main()
