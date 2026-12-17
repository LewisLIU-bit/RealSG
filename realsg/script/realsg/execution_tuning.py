"""Linux execution sizing. Never change observations, model weights or review budgets."""
from collections import OrderedDict
from functools import wraps
import json
import os
from pathlib import Path

GIB = 1024**3


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def cgroup_paths(root=Path('/sys/fs/cgroup'), membership=Path('/proc/self/cgroup')):
    # Unified hierarchy; a container may expose only the root of its namespace.
    relative = next((row[3:] for row in _read(membership).splitlines() if row.startswith('0::')), '/')
    parts = Path(relative).parts
    if '..' in parts or not relative.startswith('/'):
        return [root]
    return [root.joinpath(*parts[1:i]) for i in range(1, len(parts)+1)]


def hardware(paths=None, meminfo=Path('/proc/meminfo'), affinity=None):
    if affinity is None:
        try:
            affinity = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            affinity = os.cpu_count() or 1
    cpus = affinity
    fields = {row.split(':')[0]: int(row.split()[1])*1024 for row in _read(meminfo).splitlines()
              if row.startswith(('MemAvailable:', 'MemTotal:'))}
    total = fields.get('MemTotal', 0)
    available = fields.get('MemAvailable', 0)
    for folder in cgroup_paths() if paths is None else paths:
        quota = _read(folder/'cpu.max').split()
        if len(quota) == 2 and all(x.isdigit() for x in quota) and int(quota[1]):
            cpus = min(cpus, max(1, int(quota[0]) // int(quota[1])))
        current = _read(folder/'memory.current')
        for key in ('memory.max', 'memory.high'):
            limit = _read(folder/key)
            if limit.isdigit():
                total = min(total, int(limit))
                available = min(available, max(0, int(limit)-int(current)) if current.isdigit() else 0)
    return dict(cpu_slots=max(1, cpus), ram_bytes=total, available_bytes=min(available, total))


def mode():
    value = os.environ.get('REALSG_EXECUTION', 'auto')
    if value not in ('auto', 'fixed'):
        raise ValueError('REALSG_EXECUTION must be auto or fixed')
    return value


def automatic():
    # A standalone internal worker without a new run policy keeps old settings.
    return os.environ.get('REALSG_EXECUTION', 'fixed') == 'auto'


def cpu_plan(stage, slots):
    # Independent geometry queries scale better than small dense BLAS calls.
    usable = slots - max(1, slots//8) if slots > 3 else slots
    if stage in ('targets', 'dino_visual'):
        usable = max(1, usable//2)
    threads = min(usable, 8 if stage in ('source','superpoints','normals','segmentation',
                                       'fine_point_grow','attributes') else 4)
    return dict(threads=threads, query_workers=min(32, usable))


def stage_environment(stage, env, info=None):
    if env.get('REALSG_EXECUTION') != 'auto':
        return env
    info = hardware() if info is None else info
    plan = cpu_plan(stage, info['cpu_slots'])
    threads = str(plan['threads'])
    print(json.dumps(dict(event='execution_resources', stage=stage, **info, **plan)), flush=True)
    return {**env, 'OMP_NUM_THREADS':threads, 'OPENBLAS_NUM_THREADS':threads,
            'MKL_NUM_THREADS':threads, 'REALSG_QUERY_WORKERS':str(plan['query_workers'])}


def workers(size, default=4):
    if not automatic():
        return default
    limit = os.environ.get('REALSG_QUERY_WORKERS')
    count = int(limit) if limit is not None else cpu_plan('', hardware()['cpu_slots'])['query_workers']
    return max(1, min(count, size//2048))


def cache_budget(available):
    # Budget actual payload bytes, not a frame count: RGB resolution and mask
    # count vary greatly. Never preallocate and keep space for uncached work.
    return min(6*GIB, max(0, available-3*GIB)//8)


def require_host_space(extra, *, available=None):
    """Stop before a known large allocation rather than rely on catching the OOM killer."""
    if available is None:
        available = hardware()['available_bytes']
    if available < GIB + extra:
        raise MemoryError(f'Insufficient host headroom: {available} bytes available, '
                          f'{extra} requested plus 1 GiB reserve. Checkpoints retained.')


def array_cache(load, budget):
    entries = OrderedDict()
    used = 0
    @wraps(load)
    def cached(index):
        nonlocal used
        if index in entries:
            entries.move_to_end(index)
            return entries[index]
        value = load(index)
        if value.nbytes > budget or not budget:
            return value
        while used + value.nbytes > budget:
            used -= entries.popitem(last=False)[1].nbytes
        entries[index] = value
        used += value.nbytes
        return value
    return cached


def gpu_plan(free, available):
    # Inputs are actual headroom on the current CUDA device and host. All
    # values are execution ceilings, not allocations or predicted speedups.
    gpu = max(0, free-GIB)
    host = max(0, available-2*GIB)
    prompts = 16
    for size, minimum in ((32, 7), (64, 11), (128, 19)):
        if gpu >= minimum*GIB and host >= 4*GIB:
            prompts = size
    scale = min(8, max(1, min(gpu//(3*GIB), host//(4*GIB))))
    factor = 1 << (int(scale).bit_length()-1)
    return dict(max_prompts=prompts, projection_rows=262144*factor,
                pool_masks=min(64,16*factor), max_pairs=factor)


def cuda_plan(torch, stage):
    defaults = gpu_plan(0, 0)
    if not automatic():
        return defaults
    if not torch.cuda.is_available():
        return defaults
    free, total = torch.cuda.mem_get_info()
    info = hardware()
    plan = gpu_plan(free, info['available_bytes'])
    print(json.dumps(dict(event='cuda_execution', stage=stage, free_bytes=free,
                          total_bytes=total, **plan)), flush=True)
    return plan


if __name__ == '__main__':
    info = hardware()
    print(json.dumps({**info, **cpu_plan('segmentation', info['cpu_slots']),
                      'cache_bytes':cache_budget(info['available_bytes'])}, indent=2))
    import torch
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(json.dumps(dict(free_bytes=free, total_bytes=total,
                              **gpu_plan(free, info['available_bytes'])), indent=2))
