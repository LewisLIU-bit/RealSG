"""Full-frame UnSAMv2+ decoder and one-embedding calibration for new runs."""
import hashlib
import time

import numpy as np
import torch

from ..execution_tuning import GIB, hardware, require_host_space


def headroom():
    cuda = torch.cuda
    return cuda.mem_get_info()[0] + cuda.memory_reserved() - cuda.memory_allocated()


class _PromptGraph:
    """One predictor's fixed-width M2M calls. Never share buffers across streams."""
    def __init__(self, predictor, width, shape):
        from copy import copy
        self.width, self.shape = width, tuple(shape)
        self.xy = torch.ones((width, 1, 2), device=predictor.device, dtype=torch.float32)
        self.labels = torch.ones((width, 1), device=predictor.device, dtype=torch.int)
        self.gra = torch.full((width, 1), .45, device=predictor.device, dtype=torch.float32)
        # The predictor resets its feature dictionary after each frame. Capture
        # private tensors and explicitly refresh them before the first replay.
        static = copy(predictor)
        self.features = tuple(t.clone() for t in self._inputs(predictor))
        static._features = dict(image_embed=self.features[0], high_res_feats=list(self.features[1:]))

        def predict():
            # MaskDecoderGra always returns its granularity mask. The initial
            # multimask choice only affects unused scores and CPU-side indexing.
            _, _, low = static._predict(self.xy, self.labels, multimask_output=False,
                                        return_logits=True, gra=self.gra, granularity=None)
            logits, quality, _ = static._predict(self.xy, self.labels, mask_input=low,
                multimask_output=False, return_logits=True, gra=self.gra, granularity=None)
            return logits, quality

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                predict()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = predict()

    @staticmethod
    def _inputs(predictor):
        feats = predictor._features
        return (feats['image_embed'], *feats['high_res_feats'])

    def bind(self, predictor, shape):
        current = self._inputs(predictor)
        if (tuple(shape) != self.shape or len(current) != len(self.features)
                or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                       for a, b in zip(self.features, current))):
            return False
        for dst, src in zip(self.features, current):
            dst.copy_(src)
        return True

    def replay(self, coords, granularity):
        self.xy.copy_(coords[:, None, :])
        self.gra.fill_(granularity)
        self.graph.replay()
        return self.output


def _refine(generator, coords, shape, granularity):
    graph = getattr(generator, 'prompt_graph', None)
    if (graph is not None and len(coords) == graph.width == generator.points_per_batch
            and tuple(shape) == graph.shape):
        try:
            return graph.replay(coords, granularity)
        except torch.cuda.OutOfMemoryError:
            raise  # Retry the whole frame after releasing graph memory.
        except RuntimeError:
            generator.prompt_graph = None
            generator.graph_trial = dict(status='fallback', reason='replay_error')
    predictor = generator.predictor
    labels = torch.ones(len(coords), dtype=torch.int, device=predictor.device)
    masks, _, low = predictor._predict(coords[:, None, :], labels[:, None],
        multimask_output=generator.multimask_output, return_logits=True, gra=granularity, granularity=None)
    repeats = masks.shape[1]
    del masks
    return generator.refine_with_m2m(coords.repeat_interleave(repeats, dim=0),
        labels.repeat_interleave(repeats), low.flatten(0, 1), generator.points_per_batch, gra=granularity)


def probe_graph(generator, shape):
    """Only capture on the serial setup thread, after the frame is encoded."""
    from sam2.utils.amg import build_point_grid
    predictor = generator.predictor
    width = generator.points_per_batch
    generator.prompt_graph = None
    if (not generator.binary_masks or width < 4 or not generator.use_m2m
            or type(predictor.model.sam_mask_decoder).__name__ != 'MaskDecoderGra'
            or headroom() < 2*GIB + 32*width*shape[0]*shape[1]):
        return dict(status='skipped')
    grid = build_point_grid(32)*shape[::-1]
    original = generator.pred_iou_thresh
    try:
        graph = _PromptGraph(predictor, width, shape)
        # Warm both paths before timing, including the mask filtering kernels.
        binary_batch(generator, grid[:width], shape, .45)
        generator.prompt_graph = graph
        binary_batch(generator, grid[:width], shape, .45)
        if generator.prompt_graph is None:
            return dict(status='fallback', reason='warmup_error')

        def trial(candidate):
            generator.prompt_graph = candidate
            results = []
            torch.cuda.synchronize()
            start = time.perf_counter()
            for n, gra in enumerate((.45, .65, .85, .20)):
                generator.pred_iou_thresh = .65 if gra < .5 else .50
                positions = grid[np.linspace(n, len(grid)-1-n, width, dtype=int)]
                results.append(binary_batch(generator, positions, shape, gra))
            torch.cuda.synchronize()
            return results, time.perf_counter()-start
        ref, serial = trial(None)
        alt, replay = trial(graph)
        if generator.prompt_graph is None:
            return dict(status='fallback', reason='replay_error')
        equal = any(len(row[0]) for row in ref) and all(
            torch.equal(a, b) for x, y in zip(ref, alt) for a, b in zip(x, y))
        status = 'changed' if not equal else ('enabled' if replay < .95*serial else 'slower')
        if status != 'enabled':
            generator.prompt_graph = None
        return dict(status=status, width=width, serial_s=serial, replay_s=replay)
    except (MemoryError, RuntimeError) as error:
        generator.prompt_graph = None
        return dict(status='fallback', reason=type(error).__name__)
    finally:
        generator.pred_iou_thresh = original


def binary_batch(generator, points, shape, granularity):
    """Match the pinned full-image M2M path up to, but not including, RLE conversion."""
    from sam2.utils.amg import batched_mask_to_box, calculate_stability_score
    predictor = generator.predictor
    points = torch.as_tensor(points, dtype=torch.float32, device=predictor.device)
    coords = predictor._transforms.transform_coords(points, normalize=True, orig_hw=shape)
    logits, quality = _refine(generator, coords, shape, granularity)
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
