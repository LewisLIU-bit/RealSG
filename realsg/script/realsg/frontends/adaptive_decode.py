"""Full-frame UnSAMv2+ decoder and one-embedding calibration for new runs."""
import hashlib
import time

import numpy as np
import torch

from ..execution_tuning import GIB, hardware, require_host_space


def headroom():
    cuda = torch.cuda
    return cuda.mem_get_info()[0] + cuda.memory_reserved() - cuda.memory_allocated()


def binary_batch(generator, points, shape, granularity):
    """Match the pinned full-image M2M path up to, but not including, RLE conversion."""
    from sam2.utils.amg import batched_mask_to_box, calculate_stability_score
    predictor = generator.predictor
    points = torch.as_tensor(points, dtype=torch.float32, device=predictor.device)
    coords = predictor._transforms.transform_coords(points, normalize=True, orig_hw=shape)
    labels = torch.ones(len(coords), dtype=torch.int, device=predictor.device)
    masks, _, low = predictor._predict(coords[:, None, :], labels[:, None],
        multimask_output=generator.multimask_output, return_logits=True, gra=granularity, granularity=None)
    repeats = masks.shape[1]
    del masks
    logits, quality = generator.refine_with_m2m(coords.repeat_interleave(repeats, dim=0),
        labels.repeat_interleave(repeats), low.flatten(0, 1), generator.points_per_batch, gra=granularity)
    del low
    quality = quality.squeeze(1)
    keep = quality > generator.pred_iou_thresh
    logits, quality = logits.squeeze(1)[keep], quality[keep]
    stable = calculate_stability_score(logits, generator.mask_threshold, generator.stability_score_offset)
    keep = stable >= generator.stability_score_thresh
    masks = logits[keep] > generator.mask_threshold
    # No crop-edge filtering: the crop is exactly the full frame on every side.
    return masks, batched_mask_to_box(masks), quality[keep], stable[keep]


def binary_decode(generator, points, shape, granularity, limit):
    """NMS in the original order. Transfer only winners, spill packed bits if needed."""
    from torchvision.ops.boxes import batched_nms
    batches, boxes, scores, stability = [], [], [], []
    batch = generator.points_per_batch
    budget = max(0, headroom()-GIB)//4
    offset = 0
    for start in range(0, len(points), batch):
        masks, bounds, quality, stable = binary_batch(generator, points[start:start+batch], shape, granularity)
        if not len(masks):
            continue
        boxes.append(bounds)
        scores.append(quality)
        stability.append(stable)
        cost = masks.numel()
        if cost <= budget:
            data = masks
            budget -= cost
        else:
            require_host_space(2*cost)
            data = np.packbits(masks.cpu().numpy().reshape(len(masks), -1), axis=1)
        batches.append((offset, data))
        offset += len(masks)
        del data, masks
    if not offset:
        return []
    boxes, quality = torch.cat(boxes).float(), torch.cat(scores)
    keep = batched_nms(boxes, quality, torch.zeros_like(boxes[:, 0]), generator.box_nms_thresh).tolist()
    scores = quality.float().cpu().numpy()
    stability = torch.cat(stability).float().cpu().numpy()
    pixels = shape[0]*shape[1]
    require_host_space(min(limit, len(keep))*pixels + len(keep)*((pixels+7)//8))
    chosen = {}
    for start, data in batches:
        indices = [i-start for i in keep if start <= i < start+len(data)]
        if not indices:
            continue
        if isinstance(data, np.ndarray):
            for i in indices:
                chosen[start+i] = data[i]
        else:
            # One transfer per group, not one device synchronization per candidate.
            if len(indices)*pixels >= 32*1024**2:
                require_host_space(len(indices)*pixels*2)
            for i, mask in zip(indices, data[indices].cpu().numpy()):
                chosen[start+i] = np.packbits(mask)
    result = []
    for i in keep:
        mask = np.unpackbits(chosen[i], count=pixels).reshape(shape).view(bool)
        area = int(np.count_nonzero(mask))
        if 12 <= area <= .8*pixels:
            result.append(dict(segmentation=mask, area=area, predicted_iou=float(scores[i]),
                               stability_score=float(stability[i])))
            if len(result) == limit:
                break
    return result


def signature(items):
    digest = hashlib.sha256()
    for item in items:
        digest.update(np.ascontiguousarray(item['segmentation']))
        digest.update(np.asarray([item['predicted_iou'], item['stability_score']], np.float32))
    return len(items), digest.hexdigest()


def calibrate(generator, image, decode, initial, *, grid=None):
    """Use an already encoded frame. A failed or changed optimization is never adopted."""
    shape = image.shape[:2]
    if grid is None:
        from sam2.utils.amg import build_point_grid
        grid = build_point_grid(32)*shape[::-1]
    # Keep the original baseline. Only test a wider grid on large devices;
    # calibration never changes the number of production prompt locations.
    count = 256 if headroom() >= 20*GIB and hardware()['available_bytes'] >= 16*GIB else 128
    sample = grid[np.linspace(0, len(grid)-1, count, dtype=int)]
    trials = []
    cuda = torch.cuda

    def measure(width, binary):
        generator.points_per_batch = width
        generator.binary_masks = binary
        cuda.synchronize()
        base = cuda.memory_allocated()
        cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        outputs = decode(generator, sample, shape, .45, len(sample)*3)
        cuda.synchronize()
        return signature(outputs), time.perf_counter()-start, max(1, cuda.max_memory_allocated()-base)

    selected = (initial, False)
    generator.points_per_batch = initial
    try:
        # Keep the encoder warm. The first decoder call may compile kernels.
        generator.binary_masks = False
        decode(generator, sample[:initial], shape, .45, initial*3)
        reference, best, peak = measure(initial, False)
        trials.append(dict(batch=initial, binary=False, seconds=best, peak=peak, status='baseline'))
        if not reference[0]:
            return selected, trials
        for width in (initial, initial*2, initial*4, initial*8):
            if width > len(sample) or hardware()['available_bytes'] < 3*GIB:
                break
            if peak*width/initial*1.3 > headroom()-GIB:
                break
            output, duration, used = measure(width, True)
            equal = output == reference
            trials.append(dict(batch=width, binary=True, seconds=duration, peak=used,
                               status='equal' if equal else 'changed'))
            if not equal:
                break
            if duration < .95*best:
                # Validate gap/detail prompts too; a grid-only match is not sufficient.
                for granularity in (.65, .85, .20):
                    test = sample[:min(64, width)]
                    generator.points_per_batch, generator.binary_masks = initial, False
                    expected = signature(decode(generator, test, shape, granularity, 3*len(test)))
                    generator.points_per_batch, generator.binary_masks = width, True
                    if signature(decode(generator, test, shape, granularity, 3*len(test))) != expected:
                        trials[-1].update(status='changed', granularity=granularity)
                        break
                else:
                    selected, best = (width, True), duration
                if trials[-1]['status'] == 'changed':
                    break
    except (cuda.OutOfMemoryError, MemoryError):
        trials.append(dict(batch=generator.points_per_batch, status='out_of_memory'))
    finally:
        generator.points_per_batch, generator.binary_masks = selected
    cuda.empty_cache()
    return selected, trials
