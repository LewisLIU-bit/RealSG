"""SegMASt3R dense head + original masked mean; fixed K decoding lives elsewhere."""
from __future__ import annotations
import json,sys,time,shutil
from contextlib import ExitStack, contextmanager
from collections import OrderedDict
from pathlib import Path
import numpy as np
from .stage_evidence import asset
from .mask_entities import read_masks
from .execution_tuning import (automatic, hardware, match_cache_limit, require_host_space,
                               GIB, PAIR_WIDTHS, POOL_WIDTHS)
from .deployment import installed_path, configuration

UPSTREAM_COMMIT='cd6583ec507ad6365a9e30bc94192e254d2d0002'
HF_REVISION='769237c4f6e8efc244c7a262db54828398e916da'
REPO=Path(__file__).resolve().parents[1]/'thirdparty/segmast3r'
CHECKPOINT=installed_path('segmast3r_checkpoint', '/home/lewisliu/models/segmast3r/segmast3r_spp.ckpt')
REFERENCE_MASK_PIXELS = 256 * 192
GPU_MASK_CACHE_VERSION = 'nearest_mask_cache_v1'
DESCRIPTOR_PATH = 'scalar_decoder_local_features_v1'


def read_rgb(path, size):
    import cv2
    from PIL import Image
    with Image.open(path) as source:
        return cv2.resize(np.asarray(source.convert('RGB')), (size, size), interpolation=cv2.INTER_LINEAR)


def _local_features(head, sides, size):
    """Only the frozen CatMLP local branch contributes to unnormalized desc24."""
    import torch
    first, last = zip(*sides)
    def stack(parts):
        return (parts[0] if len(parts) == 1 else torch.cat(parts)).float()
    features = head.head_local_features(torch.cat((stack(first), stack(last)), dim=-1))
    patch = head.patch_size
    grid = size // patch
    features = features.transpose(1, 2).reshape(len(sides), -1, grid, grid)
    # Keep the confidence channel through the original MLP and pixel shuffle.
    return torch.nn.functional.pixel_shuffle(features, patch)[:, :24].contiguous()

MODEL_PYTHON=installed_path('segmast3r_python', Path(__file__).resolve().parents[2]/'.runtime/segmast3r/bin/python')

def model_binding(pool_batch=16):
    if not MODEL_PYTHON.is_file():raise RuntimeError('SegMASt3R runtime missing: '+str(MODEL_PYTHON))
    lock_path=configuration('segmast3r_model')
    lock=json.loads(lock_path.read_text())
    if lock['upstream_commit']!=UPSTREAM_COMMIT:raise ValueError('Unexpected SegMASt3R source revision')
    for ref in lock['code_assets']:
        if asset(ref['path'])['sha256']!=ref['sha256']:raise ValueError('SegMASt3R source SHA changed: '+ref['path'])
    if asset(lock['checkpoint']['path'])['sha256']!=lock['checkpoint']['sha256']:raise ValueError('SegMASt3R checkpoint SHA changed')
    return {'lock':asset(lock_path),'adapter':asset(__file__),
            'checkpoint':lock['checkpoint'],'upstream_commit':UPSTREAM_COMMIT,
            'preprocess':{'id':'official_gradio_square512_rgb01_nearest_v1','resolution':512,'full_frame':True},
            'runtime':{'python':str(MODEL_PYTHON),'torch':'2.14.0+cu130','huggingface_hub':'0.25.2'},
            'precision':'float32_weights_bfloat16_encoder_autocast_heads_float32','pooling':f'original_masked_average_pooling_chunk{pool_batch}'}

def scalar_restart_options(inputs):
    """Keep the exact calibrated scalar plan when importing pair receipts."""
    pool = inputs.get('pool_batch', 16)
    batch = inputs.get('pair_batch', 1)
    reuse = inputs.get('reuse_tokens', False)
    if (type(pool) is not int or pool not in POOL_WIDTHS or type(batch) is not int
            or batch != 1 or type(reuse) is not bool or 'prior_match' in inputs
            or inputs.get('association_mode') != 'joint_camera_metric'):
        raise ValueError('Expected a single-generation scalar joint match')
    if 'descriptor_path' in inputs and (inputs['descriptor_path'] != DESCRIPTOR_PATH or not reuse):
        raise ValueError('Invalid descriptor path for scalar restart')
    return {k: inputs[k] for k in ('pool_batch', 'pair_batch', 'reuse_tokens', 'descriptor_path') if k in inputs}


class SegMASt3RAdapter:
    def __init__(self, pool_batch=16, pair_batch=1, reuse_tokens=False, descriptor_path=None):
        self.pool_batch = pool_batch
        self.binding=model_binding(self.pool_batch);self.model=None;self.timings=[];self.load_seconds=0.

        self.tokens = OrderedDict()
        self.mask_planes = OrderedDict()
        self.gpu_mask_cache = OrderedDict()
        self.gpu_mask_cache_bytes = 0
        self.gpu_mask_cache_peak = 0
        self.gpu_mask_cache_hits = 0
        self.gpu_mask_cache_misses = 0
        self.mask_working_set = 0
        self.frame_costs = {}
        self.frame_shapes = {}
        self.mask_promotions = 0
        self.cache_masks = automatic()
        self.cache_limit = self.cache_peak = self.limit_peak = 0
        self.pair_workspace = 768*1024**2
        self.mask_evictions = self.dense_hits = self.packed_hits = 0
        self.mask_bytes = self.mask_peak = self.mask_hits = self.mask_misses = 0
        self.encoded = self.reused = 0
        self.evictions = self.disk_hits = self.fallbacks = self.peak_tokens = 0
        self.spills = self.spill_bytes = 0
        self.token_dir = None
        self.probe_features = {}
        self.pool_probe = None
        self.token_index = {}
        self.rgb_pending = {}
        self.rgb_hits = self.rgb_fallbacks = 0
        self.configure_pairs(pair_batch, reuse_tokens, descriptor_path)

    def configure_pairs(self, batch, reuse, descriptor_path=None):
        if type(batch) is not int or batch not in PAIR_WIDTHS or type(reuse) is not bool:
            raise ValueError('Unsupported frozen SegMASt3R execution plan')
        if descriptor_path is not None and (descriptor_path != DESCRIPTOR_PATH or batch > 4 or not reuse):
            raise ValueError('Unsupported frozen descriptor path')
        self.descriptor_only = descriptor_path is not None
        if self.descriptor_only:
            self.binding['descriptor_path'] = descriptor_path
        else:
            self.binding.pop('descriptor_path', None)
        self.pair_batch = batch
        self.release_tokens()
        self.reuse_tokens = reuse
        self._refresh_budget()
        self.binding.update(pair_batch=batch, reuse_tokens=reuse)

    def release_tokens(self):
        self._sample_grid = self._pool_buffer = None
        self.tokens.clear()
        self.mask_planes.clear()
        self.mask_bytes = self.token_bytes = 0
        self.gpu_mask_cache.clear()
        self.gpu_mask_cache_bytes = 0

    def unload(self):
        self.release_tokens()
        if self.model is not None:
            import torch
            self.model = None
            torch.cuda.empty_cache()

    def _trim(self, limit):
        while self.tokens and self.token_bytes > limit:
            key, old = self.tokens.popitem(last=False)
            cost = sum(x.numel()*x.element_size() for x in old)
            self.token_bytes -= cost
            if self.token_dir is not None and key not in self.token_index:
                self._spill(key, old, cost)
            self.evictions += 1

    def _trim_masks(self, limit):
        while self.mask_planes and self.mask_bytes > limit:
            _, (planes, _) = self.mask_planes.popitem(last=False)
            self.mask_bytes -= planes.nbytes
            self.mask_evictions += 1

    @property
    def resident_bytes(self):
        return self.mask_bytes + self.token_bytes

    def _refresh_budget(self, extra=0):
        """Reclaim disposable masks before spilling expensive image tokens."""
        info = hardware()
        free = info['available_bytes']
        # Never treat the memory of another process or a reduced cgroup limit as ours.
        self.cache_limit = (match_cache_limit(free, self.resident_bytes, extra, physical=info.get('ram_bytes'))
                            if self.cache_masks or self.reuse_tokens else 0)
        self.limit_peak = max(self.limit_peak, self.cache_limit)
        if self.resident_bytes > self.cache_limit:
            self._trim_masks(max(0, self.cache_limit-self.token_bytes))
            self._trim(max(0, self.cache_limit-self.mask_bytes))
            free = hardware()['available_bytes']
        return free

    def _admit(self, cost, *, token=False, transient=0):
        free = self._refresh_budget(transient)
        # New masks may borrow all idle space, but never evict tokens. A token
        # may reclaim either LRU. Actual free bytes are checked after eviction.
        protected = 0 if token else self.token_bytes
        if cost <= 0 or cost+protected > self.cache_limit:
            return False
        if self.resident_bytes + cost > self.cache_limit:
            self._trim_masks(max(0, self.cache_limit-self.token_bytes-cost))
            if token:
                self._trim(max(0, self.cache_limit-self.mask_bytes-cost))
            free = hardware()['available_bytes']
        return free >= 3*GIB + transient + cost and self.resident_bytes+cost <= self.cache_limit

    @contextmanager
    def _frame_masks(self, source):
        """Native bool planes when abundant, packed planes when tight, mmap otherwise."""
        from .amg_backtracking import mapped_masks
        path = source['path']
        key = (path, source['sha256'])
        if self.cache_masks:
            self._refresh_budget()
        if key in self.mask_planes:
            self.mask_planes.move_to_end(key)
            self.mask_hits += 1
            planes, width = self.mask_planes[key]
            if width is not None:
                # Only promote on a second access. Preserve room for the other
                # packed frames; never displace an existing entry for promotion.
                cost = planes.shape[0]*planes.shape[1]*width
                packed_room = (self.mask_working_set+7)//8
                if (self.mask_working_set and self.resident_bytes + cost + packed_room <= self.cache_limit
                        and hardware()['available_bytes'] >= 3*GIB + 2*cost):
                    try:
                        dense = np.unpackbits(planes, axis=2, count=width).view(bool)
                    except MemoryError:
                        dense = None
                    if dense is not None:
                        self.mask_bytes += dense.nbytes-planes.nbytes
                        planes, width = dense, None
                        self.mask_planes[key] = (planes, width)
                        self.mask_promotions += 1
                        self.mask_peak = max(self.mask_peak, self.mask_bytes)
                        self.cache_peak = max(self.cache_peak, self.resident_bytes)
            self.dense_hits += int(width is None)
            self.packed_hits += int(width is not None)
            yield planes, width
            return
        self.mask_misses += 1
        # If the full frame fits, decompress straight to RAM. Do not write a
        # temporary .npy on SSD just to copy it into the host cache.
        cost = self.frame_costs.get(path, 0)
        if (self.cache_masks and cost and self.mask_working_set and self.mask_working_set + self.token_bytes <= self.cache_limit
                and self.resident_bytes + 2*cost <= self.cache_limit and self._admit(cost, transient=cost)):
            try:
                with np.load(path, allow_pickle=False) as data:
                    direct = read_masks(data)
            except MemoryError:
                direct = None
            if direct is not None:
                if direct.dtype == np.bool_ and direct.nbytes <= cost:
                    self._store_planes(key, direct, None)
                yield direct, None
                return
        with mapped_masks(path) as masks:
            if not self.cache_masks or not masks.size or masks.dtype != np.bool_:
                yield masks, None
                return
            packed_size = len(masks)*masks.shape[1]*((masks.shape[2]+7)//8)
            if not self._admit(packed_size, transient=masks.nbytes):
                yield masks, None
                return
            try:
                planes, width = np.packbits(masks, axis=2), masks.shape[2]
            except MemoryError:
                planes = None
            if planes is None:
                yield masks, None
                return
        self._store_planes(key, planes, width)
        yield planes, width

    def _store_planes(self, key, planes, width):
        self.mask_planes[key] = (planes, width)
        self.mask_bytes += planes.nbytes
        self.mask_peak = max(self.mask_peak, self.mask_bytes)
        self.cache_peak = max(self.cache_peak, self.resident_bytes)

    def guard_host(self, extra=0):
        free = self._refresh_budget(extra)
        require_host_space(extra, available=free)
        return free

    def _remember(self, key, value):
        if not self.reuse_tokens or key in self.tokens:
            return
        cost = sum(x.numel()*x.element_size() for x in value)
        if not self._admit(cost, token=True, transient=2*cost):
            return
        try:
            self.tokens[key] = tuple(x.cpu() for x in value)
        except MemoryError:
            return
        self.token_bytes += cost
        self.peak_tokens = max(self.peak_tokens, self.token_bytes)
        self.cache_peak = max(self.cache_peak, self.resident_bytes)

    def _spill(self, key, value, cost):
        """Back evicted tokens only, not a redundant copy of every resident frame."""
        import torch
        from .frontend_contract import json_sha
        if hardware()['available_bytes'] < GIB + 2*cost:
            return
        self.token_dir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.token_dir).free < 2*GIB + 2*cost:
            return
        path = self.token_dir/(json_sha(key)+'.npz')
        # Raw bytes preserve bfloat16 without conversion or pickle.
        with path.open('wb') as stream:
            np.savez(stream, **{str(i):x.contiguous().view(torch.uint8).numpy() for i,x in enumerate(value)})
        self.token_index[key] = (asset(path), [(x.dtype, x.shape) for x in value])
        self.spill_bytes += path.stat().st_size
        self.spills += 1

    def _restore(self, key):
        import torch
        ref, spec = self.token_index[key]
        self.guard_host(2*ref['bytes'])
        if asset(ref['path']) != ref:
            raise ValueError('Changed offloaded frame tokens')
        with np.load(ref['path'], allow_pickle=False) as arrays:
            value = tuple(torch.from_numpy(arrays[str(i)]).view(dtype).reshape(shape)
                          for i,(dtype,shape) in enumerate(spec))
        self.disk_hits += 1
        self._remember(key, value)
        return value

    def execution_report(self):
        return dict(pair_batch=self.pair_batch, pool_batch=self.pool_batch, shared_cache_limit=self.cache_limit,
                    descriptor_only=self.descriptor_only, rgb_prefetched=self.rgb_hits, rgb_fallbacks=self.rgb_fallbacks,
                    shared_limit_peak=self.limit_peak, shared_payload_peak=self.cache_peak,
                    mask_working_set=self.mask_working_set, mask_evictions=self.mask_evictions,
                    dense_hits=self.dense_hits, packed_hits=self.packed_hits, mask_promotions=self.mask_promotions,
                    token_bytes=self.token_bytes, peak_token_bytes=self.peak_tokens,
                    mask_cache_peak=self.mask_peak,
                    mask_cache_hits=self.mask_hits, mask_cache_misses=self.mask_misses,
                    evictions=self.evictions, disk_hits=self.disk_hits, fallbacks=self.fallbacks,
                    spilled_frames=self.spills, spill_bytes=self.spill_bytes,
                    gpu_mask_cache_bytes=self.gpu_mask_cache_bytes,
                    gpu_mask_cache_peak=self.gpu_mask_cache_peak,
                    gpu_mask_cache_hits=self.gpu_mask_cache_hits,
                    gpu_mask_cache_misses=self.gpu_mask_cache_misses,
                    encoded_frames=self.encoded,
                    reused_frames=self.reused, batches=len(self.timings),
                    inference_seconds=sum(t['seconds'] for t in self.timings),
                    peak_allocated_bytes=max((t['peak_bytes'] for t in self.timings), default=0))

    def _probe_pool(self, features, records, size, ceiling, trials):
        """Time the masked reduction on an actual decoder output; do not rerun the pair."""
        import torch
        from statistics import median
        cuda = torch.cuda
        selected = self.pool_batch
        if len(records) <= selected or ceiling <= selected:
            return
        best = float('inf')
        ref = None
        try:
            for batch in POOL_WIDTHS:
                if batch > ceiling or batch < selected or (batch > 16 and len(records) <= batch//2):
                    continue
                free = cuda.mem_get_info()[0] + cuda.memory_reserved() - cuda.memory_allocated()
                if free < GIB + batch*size*size*12 or hardware()['available_bytes'] < 3*GIB:
                    trials.append(dict(pool=batch, status='headroom'))
                    break
                self.pool_batch = batch
                actual = self._pool_masks(features, records, size)
                if ref is None:
                    ref = actual
                if not np.array_equal(ref, actual, equal_nan=True):
                    trials.append(dict(pool=batch, status='changed'))
                    break
                samples = []
                for _ in range(3):
                    cuda.synchronize()
                    start = time.perf_counter()
                    actual = self._pool_masks(features, records, size)
                    cuda.synchronize()
                    samples.append(time.perf_counter()-start)
                    if not np.array_equal(ref, actual, equal_nan=True):
                        trials.append(dict(pool=batch, status='changed'))
                        return
                elapsed = median(samples)
                trials.append(dict(pool=batch, masks=len(records), seconds=elapsed, status='equal'))
                if elapsed < .95*best:
                    selected, best = batch, elapsed
        except (cuda.OutOfMemoryError, MemoryError):
            trials.append(dict(pool=self.pool_batch, status='out_of_memory'))
        finally:
            self.pool_batch = selected

    def calibrate(self, requests, ceiling, pool_ceiling=16):
        """Measure against scalar references; discard all experimental outputs."""
        import torch
        cuda = torch.cuda
        trials = []
        def measure(batch):
            start = time.perf_counter()
            result = []
            for i in range(0, len(requests), batch):
                result.extend(self.infer_pairs(requests[i:i+batch]))
            return result, time.perf_counter()-start

        def matches(result):
            return len(result) == len(reference) and all(
                np.array_equal(x, y, equal_nan=True)
                for a, b in zip(reference, result) for x, y in zip(a, b))

        self.configure_pairs(1, False)
        # Warm up on the side with the most masks. Inspect the exact same
        # dense features at each pool width, then establish scalar references.
        warmup = max(requests, key=lambda r: max(len(r[2]),len(r[3])))
        self.pool_probe = (pool_ceiling, trials) if pool_ceiling > self.pool_batch else None
        try:
            self.infer_pairs([warmup])
        finally:
            self.pool_probe = None
        self.binding['pooling'] = f'original_masked_average_pooling_chunk{self.pool_batch}'
        cuda.empty_cache()
        headroom = cuda.mem_get_info()[0] + cuda.memory_reserved() - cuda.memory_allocated()
        # Subtract persistent model memory: only transient workspace scales with pairs.
        scalar = max(768*1024**2, self.timings[-1]['peak_bytes'] - cuda.memory_allocated())
        self.pair_workspace = scalar
        while ceiling > 1 and headroom < GIB + ceiling*scalar*5//4:
            ceiling //= 2
        reference, best = measure(1)
        trials.append(dict(batch=1, cache=False, seconds=best, status='baseline'))
        choice = (1, False)
        self.configure_pairs(1, True)
        cache_valid = False
        if self.reuse_tokens and self.cache_limit:
            # Check cold misses (including one-sided hits) and warm reloads separately.
            try:
                cold, full_cold = measure(1)
                warm, elapsed = measure(1)
                cache_valid = equal = matches(cold) and matches(warm)
                trials.append(dict(batch=1, cache=True, seconds=elapsed, cold_s=full_cold,
                                   status='equal' if equal else 'changed'))
                if equal and elapsed < .95*best:
                    choice, best = (1, True), elapsed
            except (cuda.OutOfMemoryError, MemoryError):
                trials.append(dict(batch=1, cache=True, status='out_of_memory'))
        # Full decoder batches can change the attention output. Test only
        # scalar decoding + the frozen descriptor branch for new bindings.
        path = None
        if cache_valid and self._supports_local_features():
            # Pair grouping also saves work on encoder misses. Require a warm
            # gain over the full head, then compare cold + warm for each width.
            full_warm = best
            best_total = full_cold + full_warm
            for batch in (1, 2, 4):
                if batch > ceiling or len(requests) % batch:
                    break
                try:
                    current = cuda.mem_get_info()[0] + cuda.memory_reserved() - cuda.memory_allocated()
                    if current < GIB + batch*scalar*5//4 or self.guard_host() < 3*GIB + batch*64*1024**2:
                        trials.append(dict(batch=batch, status='headroom'))
                        break
                    self.configure_pairs(batch, True, DESCRIPTOR_PATH)
                    cold, cold_s = measure(batch)
                    warm, elapsed = measure(batch)
                    equal = matches(cold) and matches(warm)
                except (cuda.OutOfMemoryError, MemoryError):
                    trials.append(dict(batch=batch, descriptor_only=True, status='out_of_memory'))
                    break
                trials.append(dict(batch=batch, cache=True, descriptor_only=True, cold_s=cold_s,
                                   seconds=elapsed, status='equal' if equal else 'changed'))
                if (equal and elapsed < .95*full_warm and elapsed <= best
                        and cold_s + elapsed < .95*best_total):
                    choice, best, path = (batch, True), elapsed, DESCRIPTOR_PATH
                    best_total = cold_s + elapsed
        self.configure_pairs(*choice, path)
        # Reuse validated scalar samples in production, never publish probes as scores.
        self.probe_features = {(req[0]['frame_id'], req[1]['frame_id']): value
                               for req, value in zip(requests, reference)}
        self.evictions = self.disk_hits = self.fallbacks = self.peak_tokens = 0
        self.spills = self.spill_bytes = 0
        self.mask_hits = self.mask_misses = self.mask_peak = 0
        self.cache_peak = self.mask_evictions = self.dense_hits = self.packed_hits = self.mask_promotions = 0
        self.gpu_mask_cache_bytes = self.gpu_mask_cache_peak = 0
        self.gpu_mask_cache_hits = self.gpu_mask_cache_misses = 0
        self.limit_peak = self.cache_limit
        self.timings.clear()
        self.encoded = self.reused = 0
        cuda.empty_cache()
        print(json.dumps(dict(event='fine_match_calibration', pair_batch=choice[0], pool_batch=self.pool_batch,
                              post_load_headroom=headroom, scalar_workspace=scalar, pair_ceiling=ceiling,
                              reuse_tokens=choice[1], descriptor_path=path, trials=trials)), flush=True)
        return choice

    def _load(self):
        if self.model is not None:return
        import torch,huggingface_hub
        if str(torch.__version__)!=self.binding['runtime']['torch'] or huggingface_hub.__version__!=self.binding['runtime']['huggingface_hub']:
            raise RuntimeError('Use the frozen SegMASt3R runtime: '+str(MODEL_PYTHON))
        start=time.perf_counter()
        if not torch.cuda.is_available():raise RuntimeError('SegMASt3R requires the admitted CUDA device')
        self.guard_host(5*GIB)
        if torch.cuda.mem_get_info()[0] < 4*GIB:
            raise RuntimeError('Insufficient free VRAM for SegMASt3R; checkpoints retained')
        sys.path.insert(0,str(REPO))
        from configs.default import cfg
        from model_infer import MASt3RSegFeatInfer
        config=cfg.clone();config.merge_from_file(str(REPO/'configs/config_eval_spp_resz.yaml'))
        # Construct without a second, randomly initialized multi-GiB CPU copy.
        with torch.device('meta'):
            model=MASt3RSegFeatInfer(config)
        # Match official constructor/checkpoint exactly, including its published
        # dataset branch. No architecture "fix" without checkpoint validation.
        ckpt=torch.load(self.binding['checkpoint']['path'],map_location='cpu',weights_only=False,mmap=True)
        model.load_state_dict(ckpt['state_dict'],strict=True,assign=True)
        model.prepare('cuda');self.model=model
        from src.models.mast3r_segfeat.diff_masked_pooling import masked_average_pooling
        self.pool=masked_average_pooling
        self.load_seconds=time.perf_counter()-start

    def mutual_score(self, pair, first, second):
        """Published Sinkhorn+dustbin reciprocal decision on cached descriptors.

        An original AMG region can occur in several parents. Compete once per
        original region, with the parent-local 3-D check done by the caller.
        """
        import torch
        self._load()
        def unique(side, record):
            indices = {}
            desc = pair['desc_'+side]
            for i, mask in enumerate(pair['masks_'+side]):
                if np.isfinite(desc[i]).all():
                    indices.setdefault(mask['amg_index'], i)
            if record['amg_index'] not in indices:
                return None, None
            x = torch.from_numpy(desc[list(indices.values())].T[None]).to(self.model.device)
            return x, list(indices).index(record['amg_index'])
        a, i = unique('a', first)
        b, j = unique('b', second)
        if i is None or j is None:
            return 0.
        with torch.inference_mode():
            prob = self.model.feature_matcher(a, b).exp()[0]
            if int(prob[i].argmax()) != j or int(prob[:, j].argmax()) != i:
                return 0.
            return float(prob[i, j])

    def infer_mask_features(self, frame_a, frame_b, masks_a, masks_b):
        return self.run_pairs([(frame_a, frame_b, masks_a, masks_b)])[0]

    def _supports_local_features(self):
        if self.binding['preprocess']['resolution'] != 512:
            return False
        for side in (1, 2):
            head = getattr(self.model.encoder, f'downstream_head{side}', None)
            if (type(head).__name__ != 'Cat_MLP_LocalFeatures_DPT_Pts3d'
                    or head.training or head.local_feat_dim != 24 or head.patch_size != 16
                    or not head.two_confs or not callable(head.head_local_features)):
                return False
        return True

    def run_pairs(self, requests):
        """Only fall back from a calibrated batch to its scalar reference."""
        import torch
        self._load()
        free = self.guard_host(128*1024**2)
        cuda = torch.cuda
        headroom = cuda.mem_get_info()[0] + cuda.memory_reserved() - cuda.memory_allocated()
        if len(requests) == 1 and headroom < 512*1024**2:
            raise RuntimeError('Insufficient free VRAM for scalar matching; checkpoints retained')
        needed = GIB + len(requests)*self.pair_workspace*5//4
        supported = not self.descriptor_only or self._supports_local_features()
        if supported and (len(requests) == 1 or (free >= 3*GIB and headroom >= needed)):
            try:
                return self.infer_pairs(requests)
            except (cuda.OutOfMemoryError, MemoryError):
                if len(requests) == 1 and not self.descriptor_only:
                    raise
        # Leave the exception scope first: its traceback may still own CUDA tensors.
        # GPU pressure alone should not discard valid CPU frame features.
        self.guard_host()
        cuda.empty_cache()
        self.fallbacks += 1
        # Keep the frozen receipt namespace. Only the live execution changes.
        self.descriptor_only = False
        self.pair_batch = 1
        print(json.dumps(dict(event='fine_match_scalar_fallback', pairs=len(requests))), flush=True)
        return [self.run_pairs([req])[0] for req in requests]

    def _encode(self, frames, size):
        """Only pre-cross-attention tokens are independent of the other image."""
        import torch
        def image(frame):
            key = (frame['frame_id'], frame['rgb']['sha256'])
            job = self.rgb_pending.pop(key, None)
            im = None
            if job is not None:
                try:
                    im = job.result()
                    self.rgb_hits += 1
                except (OSError, RuntimeError, MemoryError):
                    self.rgb_fallbacks += 1
            if im is None:
                im = read_rgb(frame['rgb']['path'], size)
            return torch.from_numpy(im).permute(2, 0, 1).float().unsqueeze(0).cuda()/255.

        keys = [(f['frame_id'], f['rgb']['sha256']) for f in frames]
        ready, missing = {}, {}
        for key, frame in zip(keys, frames):
            if key in ready:
                continue
            if key in self.tokens:
                self.tokens.move_to_end(key)
                ready[key] = self.tokens[key]
            elif key in self.token_index:
                ready[key] = self._restore(key)
            else:
                missing[key] = frame
        self.reused += len(keys) - len(missing)
        self.encoded += len(missing)
        items = list(missing.items())
        shape = torch.tensor([[size, size]], device='cuda')
        # Keep the original two-image encoder shape even for an odd final miss.
        for offset in range(0, len(items), 2):
            group = items[offset:offset+2]
            left = image(group[0][1])
            right = image(group[1][1]) if len(group) == 2 else left
            a, b, pa, pb = self.model.encoder._encode_image_pairs(left, right, shape, shape)
            for (key, _), value in zip(group, ((a, pa), (b, pb))):
                ready[key] = value
                if self.reuse_tokens:
                    self._remember(key, value)
        # Each unique cached image crosses the bus at most once per batch.
        device = {k: tuple(x.cuda() for x in value) for k, value in ready.items()}
        return [device[k] for k in keys]

    def infer_pairs(self, requests):
        self._load()
        import torch
        size = self.binding['preprocess']['resolution']
        count = len(requests)
        self.guard_host(count*64*1024**2)
        torch.cuda.synchronize()
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            encoder = self.model.encoder
            # Partial misses and tails still use the scalar reference.
            local = self.descriptor_only and count == self.pair_batch
            with torch.autocast('cuda', dtype=torch.bfloat16):
                # Canonical pairs are not a symmetrized batch; never interleave them.
                encoded = self._encode([f for req in requests for f in req[:2]], size)
                def stack(side, part):
                    if count == 1:
                        return encoded[side][part]
                    return torch.cat([v[part] for v in encoded[side::2]], dim=0)
                if local:
                    # Multi-pair decoding changes the first block numerically.
                    sides = ([], [])
                    for i in range(0, len(encoded), 2):
                        decoded = encoder._decoder(*encoded[i], *encoded[i+1])
                        for dest, layers in zip(sides, decoded, strict=True):
                            dest.append((layers[0], layers[-1]))
                        del layers
                else:
                    dec_a, dec_b = encoder._decoder(stack(0, 0), stack(0, 1), stack(1, 0), stack(1, 1))
            with torch.autocast('cuda', enabled=False):
                if local:
                    left = _local_features(encoder.downstream_head1, sides[0], size)
                    right = _local_features(encoder.downstream_head2, sides[1], size)
                else:
                    shape = torch.tensor([[size, size]]*count, device='cuda')
                    ha = encoder._downstream_head(1, [x.float() for x in dec_a], shape)['desc']
                    hb = encoder._downstream_head(2, [x.float() for x in dec_b], shape)['desc']
                    left, right = (h.permute(0, 3, 1, 2).float() for h in (ha, hb))
            if self.pool_probe is not None:
                ma, mb = requests[0][2:]
                feature, masks = (left, ma) if len(ma) >= len(mb) else (right, mb)
                self._probe_pool(feature[:1], masks, size, *self.pool_probe)
            results = [(self._pool_masks(left[i:i+1], ma, size), self._pool_masks(right[i:i+1], mb, size))
                       for i, (_, _, ma, mb) in enumerate(requests)]
        torch.cuda.synchronize()
        self.timings.append(dict(seconds=time.perf_counter()-start, pairs=count,
                                 peak_bytes=torch.cuda.max_memory_allocated()))
        return results

    def _nearest_indices(self, shape, size, device):
        """Get the same sample coordinates as the model, including rounding at edges."""
        import torch
        key = (tuple(shape), size, device)
        if self._sample_grid is None or self._sample_grid[0] != key:
            h, w = shape
            # Use the original nearest kernel on separable coordinate ramps.
            def axis(n, vertical):
                src, dst = ((n, 1), (size, 1)) if vertical else ((1, n), (1, size))
                ramp = torch.arange(n, device=device, dtype=torch.float32).view(1, 1, *src)
                return torch.nn.functional.interpolate(
                    ramp, size=dst, mode='nearest').cpu().numpy().reshape(-1).astype(np.intp)
            flat = axis(h, True)[:, None] * w + axis(w, False)[None, :]
            self._sample_grid = key, flat
        return self._sample_grid[1]

    @contextmanager
    def _pool_planes(self, source, size, device):
        """Cache only the bits actually consumed by the descriptor head."""
        from .amg_backtracking import mapped_masks
        path = source['path']
        shape = self.frame_shapes.get(path)
        if not shape or shape[0]*shape[1] <= size*size or not self.cache_masks:
            with self._frame_masks(source) as planes:
                yield planes
            return
        key = (path, source['sha256'], size, 'nearest')
        free = self._refresh_budget()
        if key in self.mask_planes:
            self.mask_planes.move_to_end(key)
            self.mask_hits += 1
            self.packed_hits += 1
            yield self.mask_planes[key]
            return
        self.mask_misses += 1
        cost = self.frame_costs[path]
        with ExitStack() as stack:
            masks = None
            if free >= 3*GIB + 2*cost:
                try:
                    with np.load(path, allow_pickle=False) as archive:
                        masks = read_masks(archive)
                except MemoryError:
                    pass
            if masks is None:
                masks = stack.enter_context(mapped_masks(path))
            if masks.shape[1:] != shape:
                raise ValueError('Frame mask shape changed')
            packed_size = len(masks)*size*((size+7)//8)
            if (not masks.size or masks.dtype != np.bool_
                    or not self._admit(packed_size, transient=16*size*size)):
                yield masks, None
                return
            indices = self._nearest_indices(shape, size, device)
            plane = np.empty((size, size), dtype=np.uint8)
            packed = np.empty((len(masks), size, (size+7)//8), dtype=np.uint8)
            for i in range(len(masks)):
                np.take(masks[i].view(np.uint8), indices, out=plane, mode='clip')
                packed[i] = np.packbits(plane, axis=1)
            del masks, plane
        self._store_planes(key, packed, size)
        yield packed, size

    def _pool_masks(self,features,records,size):
        import torch
        result=np.full((len(records),24),np.nan,np.float32)
        groups={}
        for i,m in enumerate(records):
            source = m['mask_source']
            groups.setdefault((source['path'],source['sha256']),[]).append((i,m['amg_index']))
        for (path, digest), items in groups.items():
            source = records[items[0][0]]['mask_source']
            # A full GPU hit must not read, expand, or promote the native frame.
            with ExitStack() as stack:
                planes = None
                for start in range(0,len(items),self.pool_batch):
                    block=items[start:start+self.pool_batch]
                    cache_key = (GPU_MASK_CACHE_VERSION, digest, int(size),
                                 'nearest', tuple(int(j) for _, j in block))
                    masks_gpu = self._gpu_mask_cache_get(cache_key) if self.cache_masks else None
                    if masks_gpu is None:
                        if planes is None:
                            planes = stack.enter_context(self._pool_planes(source, size, features.device))
                        masks, width = planes
                        shape = (masks.shape[1], width or masks.shape[2])
                        binary = width is not None or masks.dtype == np.bool_
                        dtype = np.uint8 if binary else np.float32
                        capacity = (self.pool_batch, *shape)
                        need = int(np.prod(capacity))*np.dtype(dtype).itemsize
                        if need >= 32*1024**2:
                            self.guard_host(need if need <= 64*1024**2 else need*len(block)//self.pool_batch)
                        if need <= 64*1024**2:
                            if (self._pool_buffer is None or self._pool_buffer.shape != capacity
                                    or self._pool_buffer.dtype != dtype):
                                self._pool_buffer = np.empty(capacity, dtype=dtype)
                            values = self._pool_buffer[:len(block)]
                        else:
                            values = np.empty((len(block), *shape), dtype=dtype)
                        for n, (_, j) in enumerate(block):
                            values[n] = (masks[j] if width is None else
                                         np.unpackbits(masks[j], axis=1, count=width))
                        # Blocking copy ensures safe reuse on the next block.
                        masks_gpu = torch.from_numpy(values).to(features.device).float()
                        if shape != (size, size):
                            masks_gpu = torch.nn.functional.interpolate(
                                masks_gpu.unsqueeze(1), size=(size,size),mode='nearest').squeeze(1)
                        height, native_width = self.frame_shapes.get(path, shape)
                        if (self.cache_masks and binary and features.is_cuda
                                and height*native_width > REFERENCE_MASK_PIXELS):
                            self._gpu_mask_cache_put(cache_key, masks_gpu)
                        del values
                    else:
                        masks_gpu = masks_gpu.to(dtype=torch.float32)
                    valid=masks_gpu.flatten(1).sum(1)>0
                    pooled=self.pool(features,masks_gpu.unsqueeze(0)).squeeze(0).T.cpu().numpy().astype(np.float32)
                    valid_cpu = valid.cpu().numpy()
                    for n, (i, _) in enumerate(block):
                        if valid_cpu[n]:result[i]=pooled[n]
                    del masks_gpu, valid, pooled
        return result

    def _gpu_mask_cache_limit(self):
        import torch
        if not self.cache_masks or not torch.cuda.is_available():
            return 0
        try:
            free = int(torch.cuda.mem_get_info()[0])
        except (RuntimeError, ValueError):
            return 0
        # Keep a bounded fraction for the derived planes. The model and pair
        # workspace retain priority, and cache admission remains best effort.
        return max(0, min(2 * GIB, free // 6))

    def _gpu_mask_cache_trim(self, required=0):
        import torch
        limit = self._gpu_mask_cache_limit()
        while self.gpu_mask_cache and self.gpu_mask_cache_bytes + required > limit:
            _, old = self.gpu_mask_cache.popitem(last=False)
            self.gpu_mask_cache_bytes -= int(old.numel() * old.element_size())
            del old
        if self.gpu_mask_cache_bytes < 0:
            self.gpu_mask_cache_bytes = 0

    def _gpu_mask_cache_get(self, key):
        value = self.gpu_mask_cache.get(key)
        if value is None:
            self.gpu_mask_cache_misses += 1
            return None
        self.gpu_mask_cache.move_to_end(key)
        self.gpu_mask_cache_hits += 1
        return value

    def _gpu_mask_cache_put(self, key, value):
        import torch
        if not self.cache_masks or not torch.cuda.is_available():
            return
        compact = value.detach().to(dtype=torch.uint8).contiguous()
        cost = int(compact.numel() * compact.element_size())
        self._gpu_mask_cache_trim(cost)
        if cost <= 0 or cost > self._gpu_mask_cache_limit():
            del compact
            return
        old = self.gpu_mask_cache.pop(key, None)
        if old is not None:
            self.gpu_mask_cache_bytes -= int(old.numel() * old.element_size())
            del old
        self.gpu_mask_cache[key] = compact
        self.gpu_mask_cache_bytes += cost
        self.gpu_mask_cache_peak = max(self.gpu_mask_cache_peak, self.gpu_mask_cache_bytes)
