"""SegMASt3R dense head + original masked mean; fixed K decoding lives elsewhere."""
from __future__ import annotations
import json,sys,time,shutil
from contextlib import contextmanager
from collections import OrderedDict
from pathlib import Path
import numpy as np
from .stage_evidence import asset
from .execution_tuning import automatic, hardware, token_cache_limit, require_host_space, GIB
from .deployment import installed_path, configuration

UPSTREAM_COMMIT='cd6583ec507ad6365a9e30bc94192e254d2d0002'
HF_REVISION='769237c4f6e8efc244c7a262db54828398e916da'
REPO=Path(__file__).resolve().parents[1]/'thirdparty/segmast3r'
CHECKPOINT=installed_path('segmast3r_checkpoint', '/home/lewisliu/models/segmast3r/segmast3r_spp.ckpt')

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

class SegMASt3RAdapter:
    def __init__(self, pool_batch=16, pair_batch=1, reuse_tokens=False):
        self.pool_batch = pool_batch
        self.binding=model_binding(self.pool_batch);self.model=None;self.timings=[];self.load_seconds=0.

        self.tokens = OrderedDict()
        self.mask_planes = OrderedDict()
        self.mask_budget = max(0, hardware()['available_bytes']-6*GIB)//8 if automatic() else 0
        self.mask_bytes = self.mask_peak = self.mask_hits = self.mask_misses = 0
        self.encoded = self.reused = 0
        self.evictions = self.disk_hits = self.fallbacks = self.peak_tokens = 0
        self.spills = self.spill_bytes = 0
        self.token_dir = None
        self.probe_features = {}
        self.pool_probe = None
        self.token_index = {}
        self.configure_pairs(pair_batch, reuse_tokens)

    def configure_pairs(self, batch, reuse):
        if type(batch) is not int or batch not in (1, 2, 4, 8) or type(reuse) is not bool:
            raise ValueError('Unsupported frozen SegMASt3R execution plan')
        self.pair_batch = batch
        self.release_tokens()
        free = hardware()['available_bytes'] if reuse else 0
        # A 1000-frame pass needs about 4 GiB at the current resolution. Grow
        # only for actual misses; retain room for the score queue and geometry.
        self.token_budget = token_cache_limit(free)
        self.binding.update(pair_batch=batch, reuse_tokens=reuse)

    def release_tokens(self):
        self.tokens.clear()
        self._trim_masks(0)
        self.token_bytes = 0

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

    @contextmanager
    def _frame_masks(self, source):
        """Keep immutable contours, never pair-specific pooled descriptors, in the LRU."""
        from .amg_backtracking import mapped_masks
        path = source['path']
        key = (path, source['sha256'])
        if key in self.mask_planes:
            self.mask_planes.move_to_end(key)
            self.mask_hits += 1
            yield self.mask_planes[key]
            return
        self.mask_misses += 1
        with mapped_masks(path) as masks:
            cost = len(masks)*masks.shape[1]*((masks.shape[2]+7)//8)
            if not self.mask_budget or not 0 < cost <= self.mask_budget or masks.dtype != np.bool_:
                yield masks, None
                return
            self._trim_masks(self.mask_budget-cost)
            if hardware()['available_bytes'] < 3*GIB + cost + masks.nbytes:
                yield masks, None
                return
            width = masks.shape[2]
            try:
                packed = np.packbits(masks, axis=2)
            except MemoryError:
                packed = None
            if packed is None:
                yield masks, None
                return
        self.mask_planes[key] = (packed, width)
        self.mask_bytes += packed.nbytes
        self.mask_peak = max(self.mask_peak, self.mask_bytes)
        yield packed, width

    def guard_host(self, extra=0):
        free = hardware()['available_bytes']
        if free < 3*GIB + extra and self.mask_planes:
            self._trim_masks(max(0, self.mask_bytes + free - 3*GIB - extra))
            free = hardware()['available_bytes']
        if free < 3*GIB + extra and self.tokens:
            self._trim(max(0, self.token_bytes + free - 3*GIB - extra))
            free = hardware()['available_bytes']
        require_host_space(extra, available=free)
        return free

    def _remember(self, key, value):
        cost = sum(x.numel()*x.element_size() for x in value)
        if not self.token_budget or cost > self.token_budget:
            return
        free = self.guard_host(3*cost)
        if free < 2*GIB + 3*cost:
            return
        self._trim(self.token_budget-cost)
        self.tokens[key] = value
        self.token_bytes += cost
        self.peak_tokens = max(self.peak_tokens, self.token_bytes)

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
        return dict(pair_batch=self.pair_batch, pool_batch=self.pool_batch, token_budget=self.token_budget,
                    token_bytes=self.token_bytes, peak_token_bytes=self.peak_tokens,
                    mask_cache_budget=self.mask_budget, mask_cache_peak=self.mask_peak,
                    mask_cache_hits=self.mask_hits, mask_cache_misses=self.mask_misses,
                    evictions=self.evictions, disk_hits=self.disk_hits, fallbacks=self.fallbacks,
                    spilled_frames=self.spills, spill_bytes=self.spill_bytes,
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
            for batch in (16, 32, 64):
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
        while ceiling > 1 and headroom < GIB + ceiling*scalar*5//4:
            ceiling //= 2
        reference, best = measure(1)
        trials.append(dict(batch=1, cache=False, seconds=best, status='baseline'))
        choice = (1, False)
        self.configure_pairs(1, True)
        cache_valid = False
        if self.token_budget:
            # Check cold misses (including one-sided hits) and warm reloads separately.
            try:
                cold, _ = measure(1)
                warm, elapsed = measure(1)
                cache_valid = equal = matches(cold) and matches(warm)
                trials.append(dict(batch=1, cache=True, seconds=elapsed, status='equal' if equal else 'changed'))
                if equal and elapsed < .95*best:
                    choice, best = (1, True), elapsed
            except (cuda.OutOfMemoryError, MemoryError):
                trials.append(dict(batch=1, cache=True, status='out_of_memory'))
        for batch in (2, 4, 8):
            if batch > ceiling or len(requests) % batch or not cache_valid:
                break
            try:
                result, elapsed = measure(batch)
                equal = matches(result)
                if equal and elapsed < .95*best:
                    # A cold batch also needs room for uncached images and encoding.
                    self.configure_pairs(1, True)
                    cold, _ = measure(batch)
                    equal = matches(cold)
            except (cuda.OutOfMemoryError, MemoryError):
                trials.append(dict(batch=batch, cache=True, status='out_of_memory'))
                break
            trials.append(dict(batch=batch, cache=True, seconds=elapsed, status='equal' if equal else 'changed'))
            if equal and elapsed < .95*best:
                choice, best = (batch, True), elapsed
        self.configure_pairs(*choice)
        # Reuse validated scalar samples in production, never publish probes as scores.
        self.probe_features = {(req[0]['frame_id'], req[1]['frame_id']): value
                               for req, value in zip(requests, reference)}
        self.evictions = self.disk_hits = self.fallbacks = self.peak_tokens = 0
        self.spills = self.spill_bytes = 0
        self.mask_hits = self.mask_misses = self.mask_peak = 0
        self.timings.clear()
        self.encoded = self.reused = 0
        cuda.empty_cache()
        print(json.dumps(dict(event='fine_match_calibration', pair_batch=choice[0], pool_batch=self.pool_batch,
                              post_load_headroom=headroom, scalar_workspace=scalar, pair_ceiling=ceiling,
                              reuse_tokens=choice[1], trials=trials)), flush=True)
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

    def run_pairs(self, requests):
        """Only fall back from a calibrated batch to its scalar reference."""
        import torch
        self._load()
        free = self.guard_host(128*1024**2)
        cuda = torch.cuda
        headroom = cuda.mem_get_info()[0] + cuda.memory_reserved() - cuda.memory_allocated()
        if len(requests) == 1 and headroom < 512*1024**2:
            raise RuntimeError('Insufficient free VRAM for scalar matching; checkpoints retained')
        if len(requests) == 1 or (free >= 3*GIB and headroom >= (1+len(requests))*GIB//2):
            try:
                return self.infer_pairs(requests)
            except (cuda.OutOfMemoryError, MemoryError):
                if len(requests) == 1:
                    raise
        # Leave the exception scope first: its traceback may still own CUDA tensors.
        self.release_tokens()
        cuda.empty_cache()
        self.fallbacks += 1
        self.pair_batch = 1
        print(json.dumps(dict(event='fine_match_scalar_fallback', pairs=len(requests))), flush=True)
        return [self.run_pairs([req])[0] for req in requests]

    def _encode(self, frames, size):
        """Only pre-cross-attention tokens are independent of the other image."""
        import torch, cv2
        from PIL import Image
        def image(frame):
            with Image.open(frame['rgb']['path']) as source:
                im = cv2.resize(np.asarray(source.convert('RGB')), (size, size), interpolation=cv2.INTER_LINEAR)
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
                if self.token_budget:
                    self._remember(key, tuple(x.cpu() for x in value))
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
            shape = torch.tensor([[size, size]]*count, device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                # Canonical pairs are not a symmetrized batch; never interleave them.
                encoded = self._encode([f for req in requests for f in req[:2]], size)
                def stack(side, part):
                    if count == 1:
                        return encoded[side][part]
                    return torch.cat([v[part] for v in encoded[side::2]], dim=0)
                dec_a, dec_b = encoder._decoder(stack(0, 0), stack(0, 1), stack(1, 0), stack(1, 1))
            with torch.autocast('cuda', enabled=False):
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

    def _pool_masks(self,features,records,size):
        import torch
        result=np.full((len(records),24),np.nan,np.float32)
        groups={}
        for i,m in enumerate(records):groups.setdefault(m['mask_source']['path'],[]).append((i,m['amg_index']))
        for items in groups.values():
            with self._frame_masks(records[items[0][0]]['mask_source']) as (masks, width):
                shape = (masks.shape[1], width or masks.shape[2])
                for start in range(0,len(items),self.pool_batch):
                    block=items[start:start+self.pool_batch]
                    need = len(block)*int(np.prod(shape))*4
                    if need >= 32*1024**2:
                        self.guard_host(need)
                    values = np.empty((len(block), *shape), dtype=np.float32)
                    for n, (_, j) in enumerate(block):
                        values[n] = (masks[j] if width is None else
                                     np.unpackbits(masks[j], axis=1, count=width))
                    masks_gpu=torch.nn.functional.interpolate(torch.from_numpy(values).unsqueeze(1).cuda(),size=(size,size),mode='nearest').squeeze(1)
                    valid=masks_gpu.flatten(1).sum(1)>0
                    pooled=self.pool(features,masks_gpu.unsqueeze(0)).squeeze(0).T.cpu().numpy().astype(np.float32)
                    valid_cpu = valid.cpu().numpy()
                    for n, (i, _) in enumerate(block):
                        if valid_cpu[n]:result[i]=pooled[n]
                    del values, masks_gpu, valid, pooled
        return result
