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

from realsg import mask_source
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
                         measured_peak_bytes, free_ram_bytes, frame_shape, max_masks):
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
    # Small ARKit frames expose a mutable predictor/model race under two
    # streams even with ample headroom. Never admit them to the experimental
    # dual-worker path.
    if h * w <= 512 * 512:
        return {'workers': 1, 'reason': 'small_frame_predictor_guard'}
    # A single measured frame does not cover a pair plus CPU decomposition
    # and archive copies. Leave room for an interactive host and other jobs.
    if free_ram_bytes < 16*1024**3:
        return {'workers': 1, 'reason': 'low_host_headroom'}
    if free_vram_bytes < 6*1024**3:
        return {'workers': 1, 'reason': 'insufficient_vram'}
    decoder_extra = max(512 * 1024**2,
                        int(measured_peak_bytes) - int(model_allocated_bytes))
    gpu_need = int(decoder_extra * 1.35)
    if free_vram_bytes < gpu_need + DUAL_GPU_RESERVE:
        return {'workers': 1, 'reason': 'insufficient_vram',
                'required_vram_bytes': gpu_need + DUAL_GPU_RESERVE}
    mask_bytes = max(1, int(max_masks)) * h * w
    host_need = int(2 * (mask_bytes + 3 * h * w) * 1.15)
    if free_ram_bytes < host_need + DUAL_RAM_RESERVE:
        return {'workers': 1, 'reason': 'insufficient_ram',
                'required_ram_bytes': host_need + DUAL_RAM_RESERVE}
    return {'workers': 2, 'reason': 'headroom_ok',
            'required_vram_bytes': gpu_need + DUAL_GPU_RESERVE,
            'required_ram_bytes': host_need + DUAL_RAM_RESERVE}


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
    points = []
    for _ in range(limit):
        _, peak, _, (x, y) = cv2.minMaxLoc(saliency)
        if peak <= 0 or (gap and peak < 1.9):
            break
        points.append((x+.5, y+.5))
        radius = max(6, min(16, round(.7*peak))) if gap else 7
        cv2.circle(saliency, (x, y), radius, 0, -1)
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
        while True:
            generator.points_per_batch = batch
            try:
                items, counts = proposals(generator, image)
                break
            except (torch.cuda.OutOfMemoryError, MemoryError):
                if batch == 1 and not getattr(generator, 'binary_masks', False):
                    raise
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
    model_allocated = None
    measured_peak = None
    dual_generators = None
    dual_streams = None
    dual_disabled = False
    parallel_events = []
    info = hardware()
    post_workers = 1
    if automatic() and info['available_bytes'] >= 16*1024**3:
        post_workers = min(4, max(1, (info['cpu_slots'] + 5) // 6))
    pending = deque()
    # A single CPU job can overlap the next GPU frame on mid-sized hosts.
    # Keep at most two frames (including the one being consumed) in flight.
    overlap_one = (automatic() and 8*1024**3 <= info['available_bytes'] < 16*1024**3
                   and info['cpu_slots'] >= 2)
    post_limit = 2 if overlap_one else post_workers
    post_pool = ThreadPoolExecutor(post_workers, thread_name_prefix='amg-post') if post_limit > 1 else None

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
                           image_shape, parts, audit, timing, peak)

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
        nonlocal model, factory, model_allocated
        if model is None:
            build, factory = mask_source.load_backend()
            model = build(policy['config'], policy['checkpoint'], device='cuda', apply_postprocessing=True)
            model_allocated = int(torch.cuda.memory_allocated())
        local_generator = factory(model=model, points_per_batch=batch, **GENERATOR)
        local_generator.binary_masks = policy['binary_masks']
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
        consume_post()

    def current_parallel_plan(image):
        # Two predictors sharing one model produced different masks on
        # repeated high-resolution inputs. Keep CPU overlap independent.
        if not policy.get('dual_decode', False):
            return {'workers': 1, 'reason': 'single_predictor'}
        if model is None or measured_peak is None or dual_disabled:
            return {'workers': 1, 'reason': 'not_ready'}
        try:
            free_vram = int(torch.cuda.mem_get_info()[0])
        except (RuntimeError, AttributeError):
            free_vram = None
        try:
            free_ram = int(hardware()['available_bytes'])
        except (KeyError, RuntimeError):
            free_ram = None
        return parallel_worker_plan(
            automatic_mode=automatic(), free_vram_bytes=free_vram,
            model_allocated_bytes=model_allocated, measured_peak_bytes=measured_peak,
            free_ram_bytes=free_ram, frame_shape=image.shape,
            max_masks=policy['shared_parts']['max_masks'])

    def announce(plan):
        row = dict(event='amg_parallel_plan', workers=plan.get('workers', 1),
                   reason=plan.get('reason'))
        for key in ('required_vram_bytes', 'required_ram_bytes'):
            if key in plan:
                row[key] = plan[key]
        if not parallel_events or parallel_events[-1] != row:
            parallel_events.append(row)
            print(json.dumps(row), flush=True)

    def run_pair(first, second):
        nonlocal dual_disabled
        specs = [first, second]
        try:
            torch.cuda.reset_peak_memory_stats()
            def worker(position):
                index, image, read_time = specs[position]
                return run_frame(dual_generators[position], index, image, read_time,
                                 cuda_stream=dual_streams[position], measure_peak=False)
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='amg-decode') as pool:
                results = list(pool.map(worker, range(2)))
            torch.cuda.synchronize()
            pair_peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
            for result in results:
                # The CUDA allocator reports the combined pair peak. Keeping
                # that conservative value in both receipts prevents later
                # resource calibration from underestimating dual-worker use.
                result['peak'] = pair_peak
            return results
        except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as error:
            # Re-run both frames through the known-good single worker. This
            # makes device pressure and predictor/model concurrency failures
            # lossless, then disables further dual admission for this build.
            dual_disabled = True
            for local_generator in dual_generators:
                local_generator.predictor.reset_predictor()
            gc.collect()
            torch.cuda.empty_cache()
            reason = 'out_of_memory' if isinstance(error, (torch.cuda.OutOfMemoryError, MemoryError)) else 'runtime_error'
            print(json.dumps(dict(event='amg_parallel_fallback', reason=reason,
                                  error=str(error)[:240])), flush=True)
            return [run_frame(generator, index, image, read_time)
                    for index, image, read_time in specs]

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
        measured_peak = int(result['peak'][0])
        del result
        dual_plan = current_parallel_plan(image)
        announce(dual_plan)
        if dual_plan['workers'] == 2:
            dual_generators = [generator, build_generator(policy['points_per_batch'])]
            dual_streams = [torch.cuda.Stream(), torch.cuda.Stream()]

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
        next_plan = current_parallel_plan(current[1])
        announce(next_plan)
        if next_plan['workers'] != 2:
            index, image, read_time = current
            report(index, len(frames), 'frames', 'UnSAMv2+ shared masks')
            commit(run_frame(generator, index, image, read_time))
            buffered = next_item
            continue
        pair = [current, next_item]
        for pair_index, _, _ in pair:
            report(pair_index, len(frames), 'frames', 'UnSAMv2+ shared masks')
        for result in run_pair(*pair):
            commit(result)
        del result

    while pending:
        consume_post(force=True)
    streams.flush()
    if post_pool:
        post_pool.shutdown(wait=True, cancel_futures=True)
    if dual_streams:
        for cuda_stream in dual_streams:
            cuda_stream.synchronize()
    return rows, dict(workers=max((event['workers'] for event in parallel_events), default=1),
                      events=parallel_events, disabled=dual_disabled)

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
    plan = amg_stream.resources(hardware())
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
    modules = (adaptive_decode, archive, amg_parts, amg_surface, amg_stream, surface_consensus, mask_source)
    dual = (previous.get('dual_decode', False) if previous is not None else
            os.environ.get('REALSG_AMG_DUAL') == '1')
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
