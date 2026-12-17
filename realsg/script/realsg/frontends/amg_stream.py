"""Bounded, ordered SAM grid pipeline. Only the calling thread owns CUDA."""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from time import perf_counter
import numpy as np

from ..execution_tuning import GIB, hardware, require_host_space

MIB = 1024**2


def resources(info):
    spare = max(0, info['available_bytes'] - 4*GIB)
    slots = info['cpu_slots']
    return dict(embedding_bytes=min(16*GIB, spare//3), read_bytes=min(GIB, spare//20),
                write_bytes=min(2*GIB, spare//12), readers=max(1, min(4, slots//6)),
                writers=max(1, min(4, slots//5)))


class Profile:
    """Stream events measure CUDA elapsed intervals, not additive kernel utilization."""
    def __init__(self):
        self.seconds = {}
        self.events = []

    @contextmanager
    def stage(self, name, gpu=False):
        if gpu:
            import torch
            first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            first.record()
        start = perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.) + perf_counter()-start
            if gpu:
                last.record()
                self.events.append((name, first, last))

    def finish(self):
        # CPU masks/scores have already been transferred. Wait only for the
        # trailing event on this stream, never synchronize the whole device.
        if self.events:
            self.events[-1][2].synchronize()
        for name, first, last in self.events:
            field = name+'_cuda'
            self.seconds[field] = self.seconds.get(field, 0.) + first.elapsed_time(last)/1000
        self.events.clear()
        return self.seconds


class Embeddings:
    """Run-local, lossless CPU copies. Never keep a CUDA batch alive through a view."""
    def __init__(self, limit):
        self.limit = limit
        self.data = OrderedDict()
        self.used = self.peak = self.hits = self.evicted = 0

    def trim(self, reserve=0):
        free = hardware()['available_bytes']
        target = min(self.limit, max(0, self.used + free - 4*GIB - reserve))
        while self.data and self.used > target:
            _, (size, _) = self.data.popitem(last=False)
            self.used -= size
            self.evicted += 1
        return target

    def store(self, key, features):
        size = sum(v.numel()*v.element_size() for v in features)
        if not self.limit or size > self.limit or key in self.data:
            return
        # Earlier frames are consumed first in the second pass. Keep the prefix
        # rather than thrash a full LRU in a repeated forward scan.
        target = self.trim(size)
        if self.used + size > target:
            return
        # Preserve channels-last strides. Making these arrays contiguous changes
        # the downstream decoder's kernel selection and can change mask pixels.
        values = tuple(v.to('cpu', copy=True) for v in features)
        if any(a.stride()[1:] != b.stride()[1:] for a,b in zip(values, features)):
            return
        self.data[key] = size, values
        self.used += size
        self.peak = max(self.peak, self.used)

    def take(self, key):
        if key not in self.data:
            return None
        size, values = self.data.pop(key)
        self.used -= size
        return values


class Streams:
    def __init__(self, plan):
        self.plan = plan
        self.embeddings = Embeddings(plan['embedding_bytes'])
        self.pending = deque()
        self.queued = self.peak = 0
        self.wait = 0.
        self.written = 0
        self.pool = ThreadPoolExecutor(plan['writers'], thread_name_prefix='amg-write')

    def _join(self):
        future, size, rows, index = self.pending.popleft()
        start = perf_counter()
        rows[index] = future.result()
        self.wait += perf_counter()-start
        self.queued -= size

    def submit(self, rows, index, size, fn, *args):
        while self.pending and (self.queued + size > self.plan['write_bytes'] or
                len(self.pending) >= self.plan['writers']*2 or self.pending[0][0].done()):
            self._join()
        self.written += 1
        self.embeddings.trim(size)
        require_host_space(size)
        if size > self.plan['write_bytes'] or hardware()['available_bytes'] < 3*GIB + size:
            rows[index] = fn(*args)
            return
        self.pending.append((self.pool.submit(fn, *args), size, rows, index))
        self.queued += size
        self.peak = max(self.peak, self.queued)

    def flush(self):
        while self.pending:
            self._join()

    def close(self):
        try:
            self.flush()
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def read(self, jobs, load, estimate):
        """Never enqueue a whole scan, even when images are tiny."""
        jobs = iter(jobs)
        todo = deque()
        limit = self.plan['read_bytes']
        used = 0
        with ThreadPoolExecutor(self.plan['readers'], thread_name_prefix='amg-read') as pool:
            job = next(jobs, None)
            while job is not None or todo:
                while job is not None and len(todo) < 4*self.plan['readers']:
                    size = estimate(job)
                    if todo and (used + size > limit or hardware()['available_bytes'] < 3*GIB + size):
                        break
                    self.embeddings.trim(size)
                    require_host_space(size)
                    todo.append((pool.submit(load, job), size))
                    used += size
                    job = next(jobs, None)
                future, size = todo.popleft()
                yield future.result()
                used -= size

    def report(self):
        e = self.embeddings
        return dict(**self.plan, writes=self.written, peak_embedding_bytes=e.peak, embedding_hits=e.hits,
                    evictions=e.evicted, peak_queued_bytes=self.peak, writer_wait_s=self.wait)


def encode(predictor, images):
    """Extract per-image views from SAM2's official single/batch encoder."""
    try:
        if len(images) == 1:
            predictor.set_image(images[0])
        else:
            predictor.set_image_batch(images)
        tensors = [predictor._features['image_embed'], *predictor._features['high_res_feats']]
        return [tuple(t[i:i+1] for t in tensors) for i in range(len(images))]
    finally:
        predictor.reset_predictor()


def activate(predictor, shape, features):
    predictor.reset_predictor()
    predictor._orig_hw = [shape[:2]]
    predictor._features = dict(image_embed=features[0], high_res_feats=list(features[1:]))
    predictor._is_image_set = True


class PreparedImage:
    """Bind exactly one pre-encoded RGB frame to the existing prompt routines."""
    def __init__(self, predictor, shape, features):
        self.predictor, self.shape, self.features = predictor, shape, features

    def set_image(self, image):
        if image.shape[:2] != self.shape[:2]:
            raise ValueError('AMG embedding/image shape mismatch')
        activate(self.predictor, self.shape, self.features)

    def reset_predictor(self):
        self.predictor.reset_predictor()

    def predict(self, **kwargs):
        return self.predictor.predict(**kwargs)


class CandidateLimit(Exception):
    """Switch to compressed SAM storage before exhausting host RAM."""


def direct_grid(generator, image, features, profile):
    """Full-image binary masks only. Same filtering and NMS, no RLE round trip."""
    import torch
    from torchvision.ops.boxes import batched_nms
    from sam2.utils.amg import batched_mask_to_box, calculate_stability_score
    h, w = image.shape[:2]
    if (generator.crop_n_layers or generator.use_m2m or generator.min_mask_region_area
            or generator.output_mode != 'binary_mask' or not generator.multimask_output
            or generator.pred_iou_thresh <= 0 or generator.stability_score_thresh <= 0):
        raise ValueError('Direct AMG requires a full image, standard filters and binary output')
    p = generator.predictor
    activate(p, image.shape, features)
    try:
        coords = torch.as_tensor(generator.point_grids[0]*[w, h], dtype=torch.float32, device=p.device)
        coords = p._transforms.transform_coords(coords, normalize=True, orig_hw=(h, w))
        labels = torch.ones((len(coords), 1), device=p.device, dtype=torch.int)
        blocks, boxes, qualities, stabilities, validities = [], [], [], [], []
        # Keep candidates on device when possible. Spill batches, not a full
        # concatenated image stack, before they consume decoder workspace.
        budget = min(GIB, max(0, torch.cuda.mem_get_info()[0]-GIB)//3)
        retained = spilled = 0
        host_limit = min(2*GIB, max(0, hardware()['available_bytes']-3*GIB)//4)
        for start in range(0, len(coords), generator.points_per_batch):
            sl = slice(start, start+generator.points_per_batch)
            with profile.stage('grid_decoder', gpu=True):
                logits, quality, _ = p._predict(coords[sl, None, :], labels[sl],
                    multimask_output=generator.multimask_output, return_logits=True)
            with profile.stage('grid_filter', gpu=True):
                logits, quality = logits.flatten(0, 1), quality.flatten()
                # Delay dynamic indexing until NMS. CUDA boolean selects inside
                # the prompt loop otherwise force a host sync for every batch.
                stability = calculate_stability_score(logits, generator.mask_threshold, generator.stability_score_offset)
                valid = (quality > generator.pred_iou_thresh) & (stability >= generator.stability_score_thresh)
                binary = logits > generator.mask_threshold
                del logits
                if len(coords)*h*w*3 > budget:
                    # High-resolution camera: compact each block before spilling.
                    binary, quality, stability = binary[valid], quality[valid], stability[valid]
                    if not len(binary):
                        continue
                    valid = torch.ones_like(quality, dtype=torch.bool)
                boxes.append(batched_mask_to_box(binary))
                qualities.append(quality)
                stabilities.append(stability)
                validities.append(valid)
                size = binary.numel()
                if retained + size <= budget:
                    blocks.append(binary)
                    retained += size
                else:
                    if spilled+size > host_limit:
                        raise CandidateLimit('AMG candidate buffer reached its host budget')
                    require_host_space(size+512*MIB)
                    blocks.append(binary.cpu())
                    spilled += size
        if not blocks:
            return []
        with profile.stage('grid_nms', gpu=True):
            boxes = torch.cat(boxes)
            quality, stability = torch.cat(qualities), torch.cat(stabilities)
            keep = torch.nonzero(torch.cat(validities), as_tuple=True)[0]
            if not len(keep):
                return []
            candidates = boxes[keep]
            selected = keep[batched_nms(candidates.float(), quality[keep], torch.zeros_like(candidates[:, 0]),
                                       iou_threshold=generator.box_nms_thresh)]
        with profile.stage('grid_transfer', gpu=True):
            indices = selected.cpu().numpy()
            require_host_space(3*len(indices)*h*w)
            output = np.empty((len(indices), h, w), dtype=bool)
            offset = 0
            for block in blocks:
                ids = np.flatnonzero((indices >= offset) & (indices < offset+len(block)))
                if len(ids):
                    output[ids] = block[torch.as_tensor(indices[ids]-offset, device=block.device)].cpu().numpy()
                offset += len(block)
            scores = torch.stack((quality[selected].float(), stability[selected].float()), 1).cpu().numpy()
        return [dict(segmentation=mask, area=int(mask.sum()), predicted_iou=float(q), stability_score=float(s))
                for mask, (q, s) in zip(output, scores)]
    finally:
        p.reset_predictor()


def calibrate(generator, images, plan, max_prompts=16):
    """Probe the direct path against stock SAM and test image batches on identical inputs."""
    import torch
    from .amg_tuning import signature
    p = generator.predictor
    trials = []
    selected = dict(direct=False, images=1)
    chosen = generator.points_per_batch
    def measure(fn):
        torch.cuda.synchronize()
        start = perf_counter()
        result = fn()
        torch.cuda.synchronize()
        return result, perf_counter()-start
    try:
        generator.generate(images[0])
        reference, baseline = measure(lambda: [signature(generator.generate(im)) for im in images[:3]])
        trials.append(dict(path='stock', seconds=baseline, frames=3))
        def fast():
            return [signature(direct_grid(generator, im, encode(p, [im])[0], Profile())) for im in images[:3]]
        actual, elapsed = measure(fast)
        trials.append(dict(path='binary', seconds=elapsed, frames=3, equal=actual==reference))
        if actual != reference or elapsed >= .95*baseline:
            return selected, trials
        selected['direct'] = True
        # Only tune the direct decoder. The stock fallback always retains its
        # original 16-prompt reference shape. Never publish probe predictions.
        best = elapsed
        pixels = max(im.shape[0]*im.shape[1] for im in images[:3])
        for count in (32, 64, 128):
            if count > max_prompts:
                break
            free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if free < 2*GIB + count*(32*MIB + 24*pixels) or hardware()['available_bytes'] < 3*GIB:
                trials.append(dict(path='decoder', prompts=count, status='headroom'))
                break
            generator.points_per_batch = count
            actual, elapsed = measure(fast)
            equal = actual == reference
            trials.append(dict(path='decoder', prompts=count, seconds=elapsed, equal=equal))
            if not equal:
                break
            if elapsed < .95*best:
                chosen, best = count, elapsed
        # Test image encoding independently from decoder shape.
        best_per_image = float('inf')
        for count in (2, 4, 8):
            if count > len(images) or count > plan:
                break
            group = images[:count]
            encode(p, group)  # warm up the new batch shape
            scalar, single_s = measure(lambda: [encode(p, [x])[0] for x in group])
            batched, batch_s = measure(lambda: encode(p, group))
            equal = all(torch.equal(x, y) and x.stride()[1:] == y.stride()[1:]
                        for a,b in zip(scalar, batched) for x,y in zip(a,b))
            trials.append(dict(path='encoder', images=count, scalar_s=single_s, seconds=batch_s, equal=equal))
            del scalar, batched
            if equal and batch_s < .95*single_s and batch_s/count < .95*best_per_image:
                selected['images'] = count
                best_per_image = batch_s/count
            if not equal:
                break
    except (CandidateLimit, torch.cuda.OutOfMemoryError, MemoryError):
        trials.append(dict(status='memory_limit'))
    finally:
        generator.points_per_batch = chosen
        p.reset_predictor()
        torch.cuda.empty_cache()
    return selected, trials


def read_rgb(job):
    import cv2
    index, frame, rotate = job
    start = perf_counter()
    image = cv2.cvtColor(cv2.imread(frame['rgb']), cv2.COLOR_BGR2RGB)
    if list(image.shape[:2]) != frame['rgb_shape'][:2]:
        raise ValueError('RGB shape changed: '+frame['rgb'])
    return index, (np.rot90(image, -1).copy() if rotate else image), perf_counter()-start


def read_cost(job):
    h, w = job[1]['rgb_shape'][:2]
    return h*w*9


def _batch_features(predictor, images):
    import torch
    # Fall back only to the calibrated scalar encoder, never reduce resolution.
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
    if len(images) == 1 or free > (1+len(images))*GIB:
        try:
            return encode(predictor, images), False
        except torch.cuda.OutOfMemoryError:
            if len(images) == 1:
                raise
    torch.cuda.empty_cache()
    print('AMG: falling back to single-image encoding', flush=True)
    return [None]*len(images), True


def stock_grid(generator, image):
    """Retain the official full-image embedding even if direct filtering loses."""
    class Capture:
        features = None

        def __getattr__(self, name):
            return getattr(original, name)

        def set_image(self, rgb):
            original.set_image(rgb)
            data = original._features
            self.features = (data['image_embed'], *data['high_res_feats'])

    original = generator.predictor
    capture = Capture()
    generator.predictor = capture
    try:
        annotations = generator.generate(image)
        return annotations, capture.features
    finally:
        generator.predictor = original
        original.reset_predictor()


def generate_base(frames, out, policy, streams, get_generator, get_predictor, checkpoint, save, report):
    import torch
    from itertools import islice
    from . import amg_parts
    rows = [None]*len(frames)
    rotate = policy['rotate_clockwise90_for_model']
    mode = policy['grid_execution']
    def jobs():
        for index, frame in enumerate(frames):
            rows[index] = checkpoint(frame, out)
            if rows[index] is None:
                yield index, frame, rotate
    reader = streams.read(jobs(), read_rgb, read_cost)
    if mode.get('images') not in (1, 2, 4, 8) or type(mode.get('direct')) is not bool:
        raise ValueError('Unsupported frozen AMG execution plan')
    active = mode['images']
    direct = mode['direct']
    while True:
        batch = list(islice(reader, active))
        if not batch:
            break
        generator = get_generator()
        images = [item[1] for item in batch]
        torch.cuda.reset_peak_memory_stats()
        profiles = [Profile() for _ in batch]
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            embeddings = [None]*len(batch)
            if direct:
                with profiles[0].stage('encoder_batch', gpu=True):
                    if len(images) == active:
                        embeddings, reduced = _batch_features(generator.predictor, images)
                        if reduced:
                            active = 1
            for position, ((index, image, read_s), profile) in enumerate(zip(batch, profiles)):
                features = embeddings[position] if embeddings else None
                frame = frames[index]
                report(index, len(frames), 'frames', 'AMG grid')
                profile.seconds['read'] = read_s
                if direct and features is None:
                    with profile.stage('encoder_scalar', gpu=True):
                        features = encode(generator.predictor, [image])[0]
                if features is not None and direct:
                    try:
                        anns = direct_grid(generator, image, features, profile)
                    except (CandidateLimit, torch.cuda.OutOfMemoryError):
                        active = 1
                        direct = False
                        anns = None
                    if anns is None:
                        embeddings.clear()
                        features = None
                        torch.cuda.empty_cache()
                        generator.points_per_batch = 16
                        print('AMG: retrying grid with stock SAM2 after memory pressure', flush=True)
                        with profile.stage('stock_fallback', gpu=True):
                            anns, features = stock_grid(generator, image)
                else:
                    with profile.stage('stock_grid', gpu=True):
                        anns, features = stock_grid(generator, image)
                if features is not None:
                    with profile.stage('cache_store'):
                        streams.embeddings.store(index, features)
                    predictor = PreparedImage(get_predictor(), image.shape, features)
                else:
                    predictor = get_predictor()
                with profile.stage('parts', gpu=True):
                    parts, audit = amg_parts.decompose(image, anns, predictor, policy['shared_parts'])
                times = profile.finish()
                shape = tuple(image.shape)
                peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
                # Include source, grids and stacked outputs in the pending byte budget.
                size = 2*(len(anns)+len(parts))*shape[0]*shape[1] + image.nbytes
                streams.submit(rows, index, size, save, frame, out, rotate, shape, anns, parts, audit, times, peak)
                del anns, parts, predictor, features
        del embeddings, batch, images
    streams.flush()
    return rows
