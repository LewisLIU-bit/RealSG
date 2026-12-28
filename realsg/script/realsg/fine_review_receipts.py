"""Validated readers for mixed fine-review and audit JSON receipts."""
from __future__ import annotations


def iter_review_receipts(receipts):
    """Yield paid-review records, excluding the known manual audit list.

    ``review/reviews.json`` stores paid request receipts alongside a separate
    ``manual_identity_corrections`` audit list. All other entries must satisfy
    the paid-review record schema so malformed data fails before export.
    """
    if not isinstance(receipts, dict):
        raise ValueError('Review receipts must be a dictionary')
    for key, record in receipts.items():
        if key == 'manual_identity_corrections' and isinstance(record, list):
            continue
        if (not isinstance(record, dict)
                or not isinstance(record.get('parent_ids'), list)
                or not isinstance(record.get('observations'), list)):
            raise ValueError('Invalid review receipt: ' + str(key))
        if any(isinstance(pid, bool) or not isinstance(pid, int) for pid in record['parent_ids']):
            raise ValueError('Invalid review parent IDs: ' + str(key))
        if any(not isinstance(row, dict) for row in record['observations']):
            raise ValueError('Invalid review observations: ' + str(key))
        yield str(key), record


def iter_review_observations(receipts, parent_id=None):
    """Yield observations from paid-review records, optionally by parent."""
    for key, record in iter_review_receipts(receipts):
        if parent_id is not None and int(parent_id) not in record['parent_ids']:
            continue
        for observation in record['observations']:
            yield key, observation
