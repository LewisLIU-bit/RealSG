"""Probe SAM grid throughput only on local RGB; no calls to a remote model."""
import hashlib
import json
import time

import numpy as np


def signature(annotations):
    # Order, binary coverage and confidence affect downstream proposal lineage.
    digest = hashlib.sha256()
    for ann in annotations:
        digest.update(np.ascontiguousarray(ann['segmentation'], dtype=np.bool_))
        digest.update(np.asarray([ann['predicted_iou'], ann['stability_score']], np.float32))
    return len(annotations), digest.hexdigest()


def tune(generator, images, ceiling, cuda):
    """Only enlarge on measured gains and exact agreement with the reference."""
    original = generator.points_per_batch
    if ceiling <= original or not images:
        return original, []
    def measure(size, image):
        generator.points_per_batch = size
        cuda.synchronize()
        start = time.perf_counter()
        result = generator.generate(image)
        cuda.synchronize()
        elapsed = time.perf_counter() - start
        return signature(result), elapsed

    trials = []
    winner = original
    try:
        # Warm up kernels separately so first-call overhead cannot favor a larger batch.
        measure(original, images[0])
        baseline = [measure(original, image) for image in images]
        expected = [pair[0] for pair in baseline]
        best = sum(pair[1] for pair in baseline)
        trials.append(dict(batch=original, seconds=best, status='baseline'))
        for size in (32, 64, 128):
            if not original < size <= ceiling:
                continue
            try:
                results = [measure(size, image) for image in images]
            except cuda.OutOfMemoryError:
                trials.append(dict(batch=size, status='out_of_memory'))
                break
            elapsed = sum(pair[1] for pair in results)
            matches = [pair[0] for pair in results] == expected
            trials.append(dict(batch=size, seconds=elapsed, status='equal' if matches else 'changed'))
            if matches and elapsed < .95*best:
                winner, best = size, elapsed
    finally:
        generator.predictor.reset_predictor()
        generator.points_per_batch = original
        cuda.empty_cache()
    print(json.dumps(dict(event='amg_calibration', selected=winner, trials=trials)), flush=True)
    return winner, trials
