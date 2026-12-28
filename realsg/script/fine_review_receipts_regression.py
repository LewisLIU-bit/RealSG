import unittest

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


if __name__ == '__main__':
    unittest.main()
