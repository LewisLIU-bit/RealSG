"""Probe SAM grid throughput only on local RGB; no calls to a remote model."""
import hashlib

import numpy as np


def signature(annotations):
    # Order, binary coverage and confidence affect downstream proposal lineage.
    digest = hashlib.sha256()
    for ann in annotations:
        digest.update(np.ascontiguousarray(ann['segmentation'], dtype=np.bool_))
        digest.update(np.asarray([ann['predicted_iou'], ann['stability_score']], np.float32))
    return len(annotations), digest.hexdigest()
