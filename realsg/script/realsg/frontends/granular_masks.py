"""UnSAMv2+ shared AMG. Encode once; refine the resulting partitions in RGB-D."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import nullcontext

import cv2
import numpy as np

from realsg import mask_source, mask_entities
from realsg.execution_tuning import automatic, cuda_plan, hardware, require_host_space
from realsg.frontends import amg_parts, amg_stream, amg_surface, surface_consensus
from realsg.frontends import mask_archive as archive
from realsg.progress import report

GENERATOR = dict(points_per_side=32, mask_threshold=-1, stability_score_offset=.7,
                 stability_score_thresh=.70, crop_n_layers=0, box_nms_thresh=.7,
                 min_mask_region_area=0, use_m2m=True)
GRID_LIMIT = 195
DETAIL_LIMIT = 12
REFERENCE_PIXELS = 256 * 192
DUAL_GPU_RESERVE = 2 * 1024**3
DUAL_RAM_RESERVE = 4 * 1024**3


def parallel_worker_plan(*, automatic_mode, free_vram_bytes, model_allocated_bytes,
                         measured_peak_bytes, free_ram_bytes, frame_shape, max_masks, paired_peak_bytes=0):
    """Choose one or two AMG decoder workers from current measured headroom.

    The second worker is admitted only after a real serial frame has measured
    the decoder's peak. The estimate covers another frame's GPU working set,
    mask candidates on the host and fixed safety reserves. A caller can repeat
    this check before every pair so a busy device falls back to one worker.
    """
    if not automatic_mode:
        return {'workers': 1, 'reason': 'fixed_execution'}
    if any(value is None for value in (free_vram_bytes, model_allocated_bytes,
                                       measured_peak_bytes, free_ram_bytes)):
        return {'workers': 1, 'reason': 'missing_headroom_telemetry'}
    if min(free_vram_bytes, free_ram_bytes) <= 0:
        return {'workers': 1, 'reason': 'invalid_headroom'}
    h, w = map(int, frame_shape[:2])
    # The caller includes reclaimable allocator blocks in free_vram_bytes.
    # Subtract weights already resident, not memory from other applications.
    projected = max(2*measured_peak_bytes, paired_peak_bytes)
    gpu_need = max(0, projected - model_allocated_bytes)
    if free_vram_bytes < gpu_need + DUAL_GPU_RESERVE:
        return {'workers': 1, 'reason': 'insufficient_vram',
                'required_vram_bytes': gpu_need + DUAL_GPU_RESERVE}
    host_need = amg_stream.pair_bytes(h*w, max_masks)
    if h*w <= 512*512:
        return {'workers': 1, 'reason': 'small_frame_predictor_guard'}
    if free_ram_bytes < host_need + DUAL_RAM_RESERVE:
        return {'workers': 1, 'reason': 'insufficient_ram',
                'required_ram_bytes': host_need + DUAL_RAM_RESERVE}
    return {'workers': 2, 'reason': 'headroom_ok',
            'required_vram_bytes': gpu_need + DUAL_GPU_RESERVE,
            'required_ram_bytes': host_need + DUAL_RAM_RESERVE}


def speed_choice(serial_s, pair_s, equal):
    """Both durations cover the same two complete, warm frame decodes."""
    reason = 'outputs_changed' if not equal else ('dual_faster' if pair_s < serial_s else 'single_faster')
    return dict(workers=2 if reason == 'dual_faster' else 1, reason=reason,
                serial_s=serial_s, pair_s=pair_s, equal=equal)


def decode(generator, points, shape, granularity, limit):
    """Keep compact runs and box scores, never an entire grid of dense logits."""
    import torch
    from realsg.frontends import adaptive_decode
    from sam2.utils.amg import rle_to_mask
    from torchvision.ops.boxes import batched_nms
    if not len(points):
        return []
    h, w = shape
    generator.pred_iou_thresh = .65 if granularity < .5 else .50
    if getattr(generator, 'binary_masks', False):
        return adaptive_decode.binary_decode(generator, points, shape, granularity, limit)
    batch = generator.points_per_batch
    boxes, scores, stability, runs = [], [], [], []
    for start in range(0, len(points), batch):
        data = generator._process_batch(points[start:start+batch], shape, [0, 0, w, h], shape,
                                        normalize=True, gra=granularity)
        boxes.append(data['boxes'])
        scores.append(data['iou_preds'])
        stability.append(data['stability_score'])
        runs.extend(np.asarray(r['counts'], dtype=np.int32) for r in data['rles'])
        del data
    boxes, scores = torch.cat(boxes).float(), torch.cat(scores)
    keep = batched_nms(boxes, scores, torch.zeros_like(boxes[:, 0]), GENERATOR['box_nms_thresh'])
    quality = scores.float().cpu().numpy()
    stable = torch.cat(stability).float().cpu().numpy()
    result = []
    for i in keep.tolist():
        area = int(runs[i][1::2].sum())
        if 12 <= area <= .8*h*w:
            mask = rle_to_mask(dict(size=shape, counts=runs[i].tolist()))
            result.append(dict(segmentation=mask, area=area, predicted_iou=float(quality[i]),
                               stability_score=float(stable[i])))
            if len(result) == limit:
                break
    return result


def probes(saliency, limit, *, gap):
    # A suppression circle touches only 2r+1 rows. First argmax in each
    # dimension preserves minMaxLoc's row-major tie breaking on these maps.
    points = []
    peaks = saliency.max(axis=1)
    for _ in range(limit):
        y = int(peaks.argmax())
        peak = float(peaks[y])
        if peak <= 0 or (gap and peak < 1.9):
            break
        x = int(saliency[y].argmax())
        points.append((x+.5, y+.5))
        radius = max(6, min(16, round(.7*peak))) if gap else 7
        cv2.circle(saliency, (x, y), radius, 0, -1)
        band = slice(max(y-radius, 0), y+radius+1)
        peaks[band] = saliency[band].max(axis=1)
    return np.asarray(points).reshape(-1, 2)


def union(items, shape):
    covered = np.zeros(shape, bool)
    for item in items:
        covered |= item['segmentation']
    return covered


def proposals(generator, image):
    from sam2.utils.amg import build_point_grid
    h, w = shape = image.shape[:2]
    points = build_point_grid(GENERATOR['points_per_side']) * [w, h]
    items = decode(generator, points, shape, .45, GRID_LIMIT)
    covered = union(items, shape)
    counts = [len(items)]
    for granularity, limit in ((.65, 128), (.85, 64)):
        if len(items) < GRID_LIMIT:
            distance = cv2.distanceTransform(np.pad((~covered).astype(np.uint8), 1), cv2.DIST_L2, 5)
            points = probes(distance[1:-1, 1:-1].copy(), limit, gap=True)
            candidates = decode(generator, points, shape, granularity, limit*3)
            for item in sorted(candidates, key=lambda a: -a['predicted_iou']*a['stability_score']):
                mask = item['segmentation']
                if np.count_nonzero(mask & ~covered) < max(24, .18*item['area']):
                    continue
                items.append(item)
                covered |= mask
                if len(items) == GRID_LIMIT:
                    break
            del candidates
        counts.append(len(items))
    # Probe small structures even inside already-covered surfaces.
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 50, 120)
    saliency = cv2.boxFilter((edges > 0).astype(np.float32), -1, (13, 13))
    saliency *= np.minimum(cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)/2.5, 1)
    points = probes(saliency, 128, gap=False)
    scale = max(1., h*w/REFERENCE_PIXELS)
    for item in decode(generator, points, shape, .2, 3*128):
        area = item['area']
        if not 32 <= area <= 480*scale or item['predicted_iou'] < .74 or item['stability_score'] < .82:
            continue
        mask = item['segmentation']
        if any(np.count_nonzero(mask & other['segmentation']) > .7*np.count_nonzero(mask | other['segmentation'])
               for other in items if .7*area < other['area'] < 1.43*area):
            continue
        items.append(item)
        if len(items) == counts[-1]+DETAIL_LIMIT:
            break
    return items, counts+[len(items)]


def _finish_frame(items, counts, recipe, shape, batch, binary):
    parts, audit = amg_parts.decompose(items, recipe)
    if len(parts) > recipe['max_masks'] or not np.array_equal(
            union(items, shape[:2]), union(parts, shape[:2])):
        raise ValueError('Shared AMG decomposition changed coverage or exceeded the mask limit')
    audit.update(points_per_batch=batch, binary_masks=binary, cumulative_counts=counts)
    return parts, audit


def generate_frame(generator, image, recipe, batch, retry, prepare=None, *, raw=False):
    import torch
    generator.binary_masks = getattr(generator, 'binary_masks', False) is True
    try:
        generator.predictor.set_image(image)
        if prepare is not None:
            batch = prepare(generator, image)
        if (getattr(generator, 'prompt_graph', None) is not None
                and not generator.prompt_graph.bind(generator.predictor, image.shape[:2])):
            generator.prompt_graph = None
            generator.graph_trial = dict(status='fallback', reason='frame_layout')
        if getattr(generator, 'probe_graph', False):
            from realsg.frontends.adaptive_decode import probe_graph
            generator.probe_graph = False
            generator.graph_trial = probe_graph(generator, image.shape[:2])
            print(json.dumps(dict(event='amg_prompt_graph', **generator.graph_trial)), flush=True)
        while True:
            generator.points_per_batch = batch
            try:
                items, counts = proposals(generator, image)
                break
            except (torch.cuda.OutOfMemoryError, MemoryError):
                if batch == 1 and not getattr(generator, 'binary_masks', False):
                    raise
            if getattr(generator, 'prompt_graph', None) is not None:
                generator.prompt_graph = None
                generator.graph_trial = dict(status='fallback', reason='out_of_memory')
                torch.cuda.empty_cache()
                continue
            # Leave the exception scope before clearing any retained tensors.
            gc.collect()
            torch.cuda.empty_cache()
            if generator.binary_masks is True:
                generator.binary_masks = False
            else:
                batch //= 2
            retry(batch)
    finally:
        generator.predictor.reset_predictor()
    if raw:
        return items, counts, batch, generator.binary_masks
    return _finish_frame(items, counts, recipe, image.shape, batch, generator.binary_masks)


def generate_base(frames, out, policy, streams, calibrate=False):
    import torch
    from realsg.frontends import adaptive_decode
    rows = [None] * len(frames)
    rotate = policy['rotate_clockwise90_for_model']
    model = None
    factory = None
    generator = None
    measured_peak = None
    dual_generators = None
    dual_streams = None
    dual_disabled = False
    parallel_events = []
    largest = max(frames, key=lambda f: f['rgb_shape'][0]*f['rgb_shape'][1])['rgb_shape']
    image_cost = largest[0]*largest[1]*policy['shared_parts']['max_masks']
    post_jobs = streams.plan['post_jobs'] if automatic() else 0
    pending = deque()
    post_limit = 1 + min(1, post_jobs)
    post_pool = ThreadPoolExecutor(post_jobs, thread_name_prefix='amg-post') if post_jobs else None
    paired_peak = 0
    calibration = None

    def run_post(args):
        started = time.perf_counter()
        result = _finish_frame(*args)
        return result[0], result[1], time.perf_counter() - started

    def submit_post(index, image, items, counts, batch, binary, read_time, peak, timing):
        args = (items, counts, policy['shared_parts'], image.shape, batch, binary)
        future = post_pool.submit(run_post, args) if post_pool else None
        pending.append((index, future, args, read_time, peak, timing))

    def consume_post(force=False):
        while pending and (force or len(pending) >= post_limit):
            index, future, args, read_time, peak, timing = pending.popleft()
            if future is not None:
                parts, audit, cpu_elapsed = future.result()
            else:
                started = time.perf_counter()
                parts, audit = _finish_frame(*args)
                cpu_elapsed = time.perf_counter() - started
            timing = dict(timing, cpu_mask_decompose=cpu_elapsed)
            timing.pop('adaptive_started', None)
            image_shape = args[3]
            size = 3 * len(parts) * image_shape[0] * image_shape[1] + 3 * image_shape[0] * image_shape[1]
            streams.submit(rows, index, size, archive.save_base, frames[index], out, rotate,
                           image_shape, parts, audit, timing, peak,
                           policy.get('mask_storage') == mask_entities.PACKED_MASKS)

    def prepare(local_generator, image):
        (batch, binary), trials = adaptive_decode.calibrate(
            local_generator, image, decode, policy['points_per_batch'])
        policy.update(points_per_batch=batch, binary_masks=binary)
        archive.freeze_policy(out.parent / 'frozen_mask_policy.json', policy)
        record = dict(batch=batch, binary_masks=binary, trials=trials)
        archive.atomic_json(out.parent / 'prompt_calibration.json', record)
        print(json.dumps(dict(event='amg_calibration', **record)), flush=True)
        torch.cuda.reset_peak_memory_stats()
        return batch

    def build_generator(batch):
        nonlocal model, factory
        if model is None:
            build, factory = mask_source.load_backend()
            model = build(policy['config'], policy['checkpoint'], device='cuda', apply_postprocessing=True)
        local_generator = factory(model=model, points_per_batch=batch, **GENERATOR)
        local_generator.binary_masks = policy['binary_masks']
        local_generator.probe_graph = (automatic() and len(frames) >= 12
                                       and os.environ.get('REALSG_AMG_GRAPH', 'auto') != '0')
        return local_generator

    def run_frame(local_generator, index, image, read_time, *, do_calibrate=False,
                  cuda_stream=None, measure_peak=True):
        frame = frames[index]
        retry_path = out / (frame['frame_id'] + '.batch.json')
        batch = policy['points_per_batch']
        binary = policy['binary_masks']
        if retry_path.exists():
            retry = json.loads(retry_path.read_text())
            batch, binary = retry['batch'], retry['binary_masks']
            if type(binary) is not bool or (binary and not policy['binary_masks']):
                raise ValueError('Invalid frozen AMG retry backend')
            if type(batch) is not int or not 1 <= batch <= policy['points_per_batch'] or batch & (batch - 1):
                raise ValueError('Invalid frozen AMG retry batch')
        local_generator.binary_masks = binary
        require_host_space(4 * policy['shared_parts']['max_masks'] * image.shape[0] * image.shape[1])
        if measure_peak:
            torch.cuda.reset_peak_memory_stats()
        context = torch.cuda.stream(cuda_stream) if cuda_stream is not None else nullcontext()
        with context:
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                def retry_batch(n):
                    if cuda_stream is not None:
                        # Do not persist speculative batch changes to a real frame.
                        raise MemoryError('Parallel decoder exceeded its budget')
                    archive.atomic_json(retry_path, dict(batch=n, binary_masks=local_generator.binary_masks))
                adaptive_started = time.perf_counter()
                items, counts, used_batch, used_binary = generate_frame(
                    local_generator, image, policy['shared_parts'], batch, retry_batch,
                    prepare if do_calibrate else None, raw=True)
            if cuda_stream is not None:
                cuda_stream.synchronize()
        peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()) if measure_peak else (0, 0)
        timing = dict(rgb_read=read_time, adaptive_masks=time.perf_counter() - adaptive_started,
                      adaptive_started=adaptive_started)
        return dict(index=index, image=image, items=items, counts=counts,
                    used_batch=used_batch, used_binary=used_binary, peak=peak, timing=timing)

    def commit(result):
        submit_post(result['index'], result['image'], result['items'], result['counts'],
                    result['used_batch'], result['used_binary'],
                    result['timing']['rgb_read'], result['peak'], result['timing'])
        # Backpressure also applies after admission, e.g. another scene
        # starts while a large post job is in flight.
        if hardware()['available_bytes'] < DUAL_RAM_RESERVE + 4*image_cost:
            consume_post(force=True)
            streams.flush()
        else:
            consume_post()

    def current_parallel_plan():
        if not policy.get('dual_decode', True) or streams.plan['decoder_slots'] < 2:
            return {'workers': 1, 'reason': 'single_predictor'}
        if (getattr(generator, 'prompt_graph', None) is not None and dual_generators is None
                and len(frames) - first[0] <= 24):
            # A second predictor repeats two whole frames and captures a new
            # graph. Short jobs would need over 10% dual speedup to break even.
            return {'workers': 1, 'reason': 'short_graph_run'}
        if model is None or measured_peak is None or dual_disabled:
            return {'workers': 1, 'reason': 'not_ready'}
        try:
            allocated = torch.cuda.memory_allocated()
            free_vram = int(torch.cuda.mem_get_info()[0]) + torch.cuda.memory_reserved() - allocated
        except (RuntimeError, AttributeError):
            free_vram = allocated = None
        try:
            free_ram = int(hardware()['available_bytes'])
        except (KeyError, RuntimeError):
            free_ram = None
        return parallel_worker_plan(
            automatic_mode=automatic(), free_vram_bytes=free_vram,
            model_allocated_bytes=allocated, measured_peak_bytes=measured_peak,
            paired_peak_bytes=paired_peak,
            free_ram_bytes=free_ram, frame_shape=largest,
            max_masks=policy['shared_parts']['max_masks'])

    def announce(plan):
        row = dict(event='amg_parallel_plan', workers=plan.get('workers', 1),
                   reason=plan.get('reason'))
        for key in ('required_vram_bytes', 'required_ram_bytes'):
            if key in plan:
                row[key] = plan[key]
        # Allocator peaks vary every frame. Log decisions, not every byte.
        if not parallel_events or any(parallel_events[-1][k] != row[k] for k in ('workers', 'reason')):
            parallel_events.append(row)
            print(json.dumps(row), flush=True)

    def release_dual():
        nonlocal dual_generators, dual_streams, dual_disabled
        dual_disabled = True
        dual_generators = dual_streams = None
        gc.collect()
        torch.cuda.empty_cache()

    def run_pair(first, second):
        nonlocal paired_peak
        torch.cuda.reset_peak_memory_stats()
        def worker(position):
            index, image, read_time = (first, second)[position]
            return run_frame(dual_generators[position], index, image, read_time,
                             cuda_stream=dual_streams[position], measure_peak=False)
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='amg-decode') as pool:
            results = list(pool.map(worker, range(2)))
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
        paired_peak = max(paired_peak, *peak)
        for result in results:
            result['peak'] = peak
        return results

    def fingerprint(result):
        return (adaptive_decode.signature(result['items']), result['counts'],
                result['used_batch'], result['used_binary'])

    def calibrate_pair(specs, expected, serial_s):
        nonlocal dual_generators, dual_streams
        from copy import deepcopy
        # A separate predictor alone still shares mutable model state.
        # Copy after the serial embedding has been released, then synchronize
        # the copy before either non-default stream uses its parameters.
        second = factory(model=deepcopy(model), points_per_batch=policy['points_per_batch'], **GENERATOR)
        if getattr(generator, 'prompt_graph', None) is not None:
            # Capture before either worker starts. CUDA capture requires a
            # quiet device and a private graph for each predictor.
            second.binary_masks = True
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                try:
                    second.predictor.set_image(specs[1][1])
                    second.graph_trial = adaptive_decode.probe_graph(second, specs[1][1].shape[:2])
                finally:
                    second.predictor.reset_predictor()
        torch.cuda.synchronize()
        dual_generators = [generator, second]
        dual_streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        start = time.perf_counter()
        trial = run_pair(*specs)
        pair_s = time.perf_counter() - start
        equal = [fingerprint(r) for r in trial] == expected
        return dict(speed_choice(serial_s, pair_s, equal), serial_peak_bytes=measured_peak,
                    pair_peak_bytes=paired_peak)

    def jobs():
        for index, frame in enumerate(frames):
            rows[index] = archive.base_checkpoint(frame, out)
            if rows[index] is None:
                yield index, frame, rotate
            else:
                archive.check_parts_receipt(policy, rows[index])

    reader = iter(streams.read(jobs(), amg_stream.read_rgb, amg_stream.read_cost))
    first = next(reader, None)
    if first is not None:
        index, image, read_time = first
        report(index, len(frames), 'frames', 'UnSAMv2+ shared masks')
        generator = build_generator(policy['points_per_batch'])
        # The first generated frame remains serial so calibration and the
        # measured decoder peak define the admission budget for the second
        # worker. This also keeps the frozen prompt recipe single-owner.
        result = run_frame(generator, index, image, read_time, do_calibrate=calibrate)
        commit(result)
        calibrate = False
        measured_peak = max(result['peak'])
        calibrated_shape = image.shape
        del result
        initial_plan = current_parallel_plan()
        if initial_plan['workers'] != 2:
            announce(initial_plan)
        elif len(frames)-index >= 5:
            # Use ordinary production frames as the single-lane baseline.
            # Probe results are never published, including on OOM or mismatch.
            specs, expected, serial_s = [], [], 0.
            for _ in range(2):
                spec = next(reader, None)
                if spec is None:
                    break
                report(spec[0], len(frames), 'frames', 'UnSAMv2+ shared masks')
                specs.append(spec)
                result = run_frame(generator, *spec)
                measured_peak = max(measured_peak, *result['peak'])
                serial_s += result['timing']['adaptive_masks']
                expected.append(fingerprint(result))
                commit(result)
                del result
            if len(specs) == 2 and all(x[1].shape == image.shape for x in specs):
                calibration = current_parallel_plan()
                if calibration['workers'] == 2:
                    try:
                        calibration = calibrate_pair(specs, expected, serial_s)
                    except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError, TypeError) as exc:
                        calibration = dict(workers=1, reason='probe_failed', error=str(exc)[:240])
                    if calibration['workers'] == 1:
                        release_dual()
                    else:
                        post_limit = 1 + min(post_jobs, 2)
                    print(json.dumps(dict(event='amg_decoder_benchmark', **calibration)), flush=True)
                announce(calibration)
            del specs, expected

    buffered = None
    while True:
        current = buffered if buffered is not None else next(reader, None)
        buffered = None
        if current is None:
            break
        if dual_generators is None:
            index, image, read_time = current
            report(index, len(frames), 'frames', 'UnSAMv2+ shared masks')
            commit(run_frame(generator, index, image, read_time))
            continue
        next_item = next(reader, None)
        if next_item is None:
            index, image, read_time = current
            report(index, len(frames), 'frames', 'UnSAMv2+ shared masks')
            commit(run_frame(generator, index, image, read_time))
            break
        next_plan = current_parallel_plan()
        if current[1].shape != calibrated_shape or next_item[1].shape != calibrated_shape:
            next_plan = dict(workers=1, reason='untested_shape')
        announce(next_plan)
        if next_plan['workers'] != 2:
            if next_plan['reason'] == 'insufficient_vram':
                torch.cuda.empty_cache()
            post_limit = 1 + min(1, post_jobs)
            consume_post(force=True)
            streams.flush()
            index, image, read_time = current
            report(index, len(frames), 'frames', 'UnSAMv2+ shared masks')
            commit(run_frame(generator, index, image, read_time))
            buffered = next_item
            continue
        post_limit = 1 + min(post_jobs, 2)
        pair = [current, next_item]
        for pair_index, _, _ in pair:
            report(pair_index, len(frames), 'frames', 'UnSAMv2+ shared masks')
        try:
            results = run_pair(*pair)
        except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as error:
            print(json.dumps(dict(event='amg_parallel_fallback', error=str(error)[:240])), flush=True)
            results = None
        if results is None:
            release_dual()
            post_limit = 1 + min(1, post_jobs)
            for spec in pair:
                commit(run_frame(generator, *spec))
        else:
            for result in results:
                commit(result)
            del result, results

    while pending:
        consume_post(force=True)
    streams.flush()
    if post_pool:
        post_pool.shutdown(wait=True, cancel_futures=True)
    if dual_streams:
        for cuda_stream in dual_streams:
            cuda_stream.synchronize()
    return rows, dict(workers=max((event['workers'] for event in parallel_events), default=1),
                      prompt_graph=getattr(generator, 'graph_trial', None) if first is not None else None,
                      events=parallel_events, disabled=dual_disabled, calibration=calibration)

def choose_batch(frames):
    import torch
    plan = cuda_plan(torch, 'amg')
    batch = plan['max_prompts']
    pixels = max(f['rgb_shape'][0]*f['rgb_shape'][1] for f in frames)
    if automatic() and pixels <= 4*REFERENCE_PIXELS and batch >= 32:
        batch = max(batch, 64)
    while batch > 1 and batch*pixels > 32*1024**2:
        batch //= 2
    return batch


def release_base_buffers(streams):
    # Base writes are complete. Drop idle writer arenas before budgeting
    # the separate RGB-D phase. Other allocators need not provide malloc_trim.
    import ctypes
    streams.close()
    gc.collect()
    trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
    if trim is not None:
        trim(0)


def run(source, frames, out, policy, calibrate):
    import torch
    pixels = max(f['rgb_shape'][0]*f['rgb_shape'][1] for f in frames)
    plan = amg_stream.resources(hardware(), pixels, policy['shared_parts']['max_masks'])
    streams = amg_stream.Streams(plan)
    start = time.perf_counter()
    parallel_profile = {'workers': 1, 'events': [], 'disabled': False}
    try:
        base, parallel_profile = generate_base(frames, out/'base', policy, streams, calibrate)
        release_base_buffers(streams)
        torch.cuda.empty_cache()
        grid_end = time.perf_counter()
        rows = archive.publish_refined(source, frames, base, out, policy, streams)
    finally:
        streams.close()
    profile = dict(**streams.report(), parallel=parallel_profile, surface_plan=streams.surface_plan,
                   grid_wall_s=grid_end-start,
                   surface_wall_s=time.perf_counter()-grid_end, frames=len(rows))
    if streams.written or not (out/'stream_profile.json').exists():
        archive.atomic_json(out/'stream_profile.json', profile)
    print(json.dumps(dict(event='amg_stream', **profile)), flush=True)
    return rows


def main():
    from realsg.frontends import adaptive_decode
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-mask-pool', type=Path)
    parser.add_argument('--rotate-clockwise90', action='store_true')
    parser.add_argument('--crop-n-layers', type=int, choices=[0], default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    source = json.loads(args.source_manifest.read_text())
    frames = source['frames']
    if not frames or len({f['frame_id'] for f in frames}) != len(frames):
        raise ValueError('AMG requires a nonempty selection of distinct frames')
    out = args.output.resolve()
    frozen = out/'frozen_mask_policy.json'
    origin = args.reuse_mask_pool.resolve(strict=True) if args.reuse_mask_pool else None
    prior = json.loads((origin/'mask_manifest.json').read_text()) if origin else None
    if prior is not None:
        mask_source.verify_manifest(mask_source.DEFAULT, prior)
        if origin == out or prior.get('complete_for_selected_source') is not True:
            raise ValueError('Reuse requires a complete separate mask pool')
    if (out/'base').is_symlink() or (not frozen.exists() and (any(out.glob('*.npz')) or
            (out/'mask_manifest.json').exists() or any((out/'base').glob('*')))):
        raise ValueError('Unsafe or unfrozen AMG directory; start a separate build')
    previous = json.loads(frozen.read_text()) if frozen.exists() else (prior['policy'] if prior else None)
    batch = previous['points_per_batch'] if previous else choose_batch(frames)
    if type(batch) is not int or batch not in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        raise ValueError('Unsupported frozen UnSAMv2+ prompt batch')
    binary = previous.get('binary_masks') if previous else False
    if type(binary) is not bool:
        raise ValueError('Invalid frozen UnSAMv2+ decoder')
    modules = (adaptive_decode, archive, mask_entities, amg_parts, amg_surface, amg_stream, surface_consensus, mask_source)
    dual = (previous.get('dual_decode', False) if previous is not None else
            automatic() and os.environ.get('REALSG_AMG_DUAL', 'auto') != '0')
    if type(dual) is not bool:
        raise ValueError('Invalid frozen AMG concurrency policy')
    policy = dict(model=mask_source.MODEL, config='configs/unsamv2_small.yaml', dual_decode=dual,
                  **mask_source.assets(), **GENERATOR, points_per_batch=batch, binary_masks=binary, precision='bfloat16 autocast',
                  class_prompts=None, box_prompts=None, rotate_clockwise90_for_model=args.rotate_clockwise90,
                  mask_output_frame='original RGB pixels; exact inverse rotation',
                  shared_parts=amg_parts.POLICY,
                  surface_guidance=surface_consensus.POLICY, observations=archive.observation_digest(source, frames),
                  generator_sha256=archive.sha(__file__), source_manifest_sha256=archive.sha(args.source_manifest),
                  module_digests={m.__name__: archive.sha(m.__file__) for m in modules})
    if previous is not None:
        if 'mask_storage' in previous:
            if previous['mask_storage'] != mask_entities.PACKED_MASKS:
                raise ValueError('Unsupported frozen AMG storage format')
            policy['mask_storage'] = previous['mask_storage']
    elif automatic():
        policy['mask_storage'] = mask_entities.PACKED_MASKS
    (out/'base').mkdir(parents=True, exist_ok=True)
    calibrate = previous is None and automatic() and len(frames) >= 12
    if not calibrate:
        archive.freeze_policy(frozen, policy)
    reused = archive.reuse_pool(prior, origin, policy, frames, out)
    rows = [reused[f['frame_id']] for f in frames] if reused else run(source, frames, out, policy, calibrate)
    report(len(frames), len(frames), 'frames', 'AMG', force=True)
    archive.atomic_json(out/'mask_manifest.json', dict(schema='realsg_2d_mask_observations_v1',
        provider='UnSAMv2+ adaptive grid and bilateral RGB-D consensus', policy=policy,
        source_manifest=str(args.source_manifest.resolve()), frames=rows, complete_for_selected_source=True,
        GT_used=False, v19_used=False, text_prompt_used=False))


if __name__ == '__main__':
    main()
