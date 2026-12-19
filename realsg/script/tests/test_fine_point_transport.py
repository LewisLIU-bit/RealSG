"""Offline coverage for bounded fine point-review transport splitting."""
import unittest
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from realsg.fine_mask_review import SEED_PROMPT, REVIEW_PROMPT
from realsg.fine_point_review import split_point_batch_for_transport
from realsg.fine_seed_pages import PROMPT
from realsg.multiview_targets import prepare_transport
from realsg.stage_evidence import asset


class FinePromptTests(unittest.TestCase):
    def test_bed_pillows_are_separate_fine_objects(self):
        self.assertIn('BED AND PILLOW RULE', SEED_PROMPT)
        self.assertIn('BED PILLOWS', REVIEW_PROMPT)
        self.assertIn('BED AND PILLOW RULE', PROMPT)
        for prompt in (SEED_PROMPT, REVIEW_PROMPT, PROMPT):
            self.assertIn('separate fine', prompt)

    def test_pure_architectural_surfaces_are_named(self):
        self.assertIn('PURE ARCHITECTURAL TARGETS', SEED_PROMPT)
        self.assertIn('PURE STRUCTURE', REVIEW_PROMPT)
        for prompt in (SEED_PROMPT, REVIEW_PROMPT):
            self.assertIn('ceiling', prompt)
        self.assertIn('pure architectural surface', PROMPT)


class PointTransportSplitTests(unittest.TestCase):
    def test_splits_points_with_disjoint_assignments(self):
        batch = {
            'points': [
                {'point_id': f'p{i}', 'observations': [{'frame_id': f'f{i}'}]}
                for i in range(5)
            ],
            'review_frames': [f'f{i}' for i in range(5)],
            'reference_frames': ['seed-a', 'seed-b'],
            'batch_sha': 'parent',
        }
        children = split_point_batch_for_transport(batch)
        ids = [[p['point_id'] for p in child['points']] for child in children]
        self.assertEqual(len(children), 2)
        self.assertEqual(sorted(pid for group in ids for pid in group), [f'p{i}' for i in range(5)])
        self.assertFalse(set(ids[0]) & set(ids[1]))
        self.assertTrue(all(child['batch_sha'] != 'parent' for child in children))

    def test_drops_redundant_seed_references_only_after_point_isolated(self):
        batch = {
            'points': [{'point_id': 'p0', 'observations': [{'frame_id': 'observed'}]}],
            'review_frames': ['observed'],
            'reference_frames': ['seed-a', 'seed-b', 'seed-c'],
            'batch_sha': 'parent',
        }
        first = split_point_batch_for_transport(batch)[0]
        self.assertEqual(first['reference_frames'], ['seed-a'])
        self.assertEqual(first['review_frames'], ['observed'])
        second = split_point_batch_for_transport(first)[0]
        self.assertEqual(second['reference_frames'], [])
        self.assertEqual(second['points'], batch['points'])
        self.assertEqual(second['review_frames'], batch['review_frames'])


class CommonTransportTests(unittest.TestCase):
    def test_large_image_collection_uses_all_view_scaled_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            rng=np.random.default_rng(42)
            source=root/'marked.png'
            Image.fromarray(rng.integers(0,256,(192,256,3),dtype=np.uint8)).save(source)
            ref=asset(source)
            transport_root=root/'transport';transport_root.mkdir()
            images,receipt=prepare_transport([ref]*662,'review all visible points',transport_root)
            self.assertEqual(len(images),662)
            self.assertLessEqual(receipt['body_bytes_upper_bound'],8*1024**2)
            self.assertTrue(receipt.get('all_views_preserved',True))


if __name__ == '__main__':
    unittest.main()
