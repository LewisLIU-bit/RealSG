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


def _cpu_list(value):
    cpus = set()
    for field in value.split(','):
        lo, sep, hi = field.strip().partition('-')
        if not lo.isdecimal() or (sep and not hi.isdecimal()):
            return set()
        cpus.update(range(int(lo), int(hi or lo)+1))
    return cpus


def cpu_topology(allowed=None, devices=Path('/sys/devices')):
    """Count visible cores, not all host sockets. Never infer core type from CPU order."""
    if allowed is None:
        try:
            allowed = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            allowed = set(range(os.cpu_count() or 1))
    allowed = set(allowed)
    groups = set()
    for cpu in allowed:
        path = devices/'system/cpu'/f'cpu{cpu}'/'topology'
        siblings = _cpu_list(_read(path/'core_cpus_list') or _read(path/'thread_siblings_list'))
        if cpu not in siblings:
            groups.clear()
            break
        groups.add(frozenset(siblings & allowed))
    valid = bool(groups) and sum(map(len, groups)) == len(allowed)
    p = _cpu_list(_read(devices/'cpu_core/cpus')) & allowed
    e = _cpu_list(_read(devices/'cpu_atom/cpus')) & allowed
    known = valid and (p | e) == allowed and all(g <= p or g <= e for g in groups) and not (p & e)
    return dict(logical_cpus=len(allowed), physical_cores=len(groups) if valid else None,
                smt_visible=len(groups)<len(allowed) if valid else None,
                performance_cores=sum(g <= p for g in groups) if known else None,
                efficiency_cores=sum(g <= e for g in groups) if known else None)


def cpu_plan(stage, slots, topology=None):
    topo = topology or {}
    physical = min(slots, topo.get('physical_cores') or slots)
    # Avoid nesting a machine-wide BLAS team under image readers or pair workers.
    # Leave scheduling to Linux; P/E information is not a CPU affinity mask.
    p, e = topo.get('performance_cores'), topo.get('efficiency_cores')
    capacity = physical if p is None or e is None else min(physical, p+(e+1)//2)
    geometry = stage in ('source','superpoints','normals','segmentation','fine_point_grow','attributes')
    threads = max(1, capacity//(2 if geometry else 3))
    query = max(1, slots//2) if stage in ('targets','dino_visual') else slots
    return dict(threads=threads, query_workers=query)


def stage_environment(stage, env, info=None):
    # NumPy reads this at import. Limit the setting to matching workers so
    # temporary mask buffers do not trigger synchronous huge-page compaction.
    if stage in ('fine_match', 'fine_review'):
        env = {'NUMPY_MADVISE_HUGEPAGE': '0', **env}
    if env.get('REALSG_EXECUTION') != 'auto':
        return env
    info = hardware() if info is None else info
    topo = cpu_topology()
    plan = cpu_plan(stage, info['cpu_slots'], topo)
    if 'REALSG_QUERY_WORKERS' in env:
        plan['query_workers'] = min(plan['query_workers'], max(1, int(env['REALSG_QUERY_WORKERS'])))
    if stage == 'amg':
        plan['threads'] = 1  # multiple independent RGB-D jobs; no nested BLAS teams
    threads = str(plan['threads'])
    print(json.dumps(dict(event='execution_resources', stage=stage, **info, **topo, **plan)), flush=True)
    return {**env, 'OMP_NUM_THREADS':threads, 'OPENBLAS_NUM_THREADS':threads,
            'MKL_NUM_THREADS':threads, 'REALSG_QUERY_WORKERS':str(plan['query_workers'])}


def _query_limit(info):
    # Bound thread stacks separately from the returned distances and indices.
    slots = info['cpu_slots']
    cap = int(os.environ.get('REALSG_QUERY_WORKERS', slots))
    return max(1, min(slots, cap, (info['available_bytes']-GIB)//(16*1024**2)))


def workers(size, default=4):
    if not automatic():
        return default
    return max(1, min(_query_limit(hardware()), size//2048))


def query_candidates(limit, topo):
    # Include a physical-core trial before assuming SMT siblings are beneficial.
    counts = {1, 2, 4, 8, 12, 16, 20, 24, 32, limit, limit//2,
              topo.get('physical_cores'), topo.get('performance_cores')}
    return sorted(w for w in counts if w and 0 < w <= limit)


_query_plans = {}


def query_workers(tree, points, k, task, *, upper=float('inf'), default=4, block=None):
    """Probe actual query coordinates. Do not change the tree, distances or tie order."""
    if not automatic():
        return default
    import numpy as np
    from time import perf_counter
    from statistics import median
    info = hardware()
    n = len(points)
    rows = min(n, block or n)
    limit = max(1, min(_query_limit(info), rows//1024))
    if n < 131072 or limit < 2:
        return max(1, min(limit, rows//2048))
    sample_rows = min(rows, 49152, max(8192, n//32))
    if info['available_bytes'] < 2*GIB + sample_rows*(64+48*k):
        return 1
    key = (task, k, upper, limit, block)
    if key in _query_plans:
        return _query_plans[key]
    topo = cpu_topology()
    counts = query_candidates(limit, topo)
    # Include both edges of the scene without copying the entire point array.
    try:
        sample = points[np.linspace(0, n-1, sample_rows, dtype=np.int64)]
    except MemoryError:
        return 1
    timings = {c:[] for c in counts}
    start = perf_counter()
    def run(count):
        return tree.query(sample, k=k, distance_upper_bound=upper, workers=count)
    try:
        ref = run(1)
    except MemoryError:
        return 1
    rejected = set()
    for order in (counts, counts[::-1], counts):
        for c in order:
            if c in rejected:
                continue
            try:
                before = perf_counter()
                got = run(c)
                elapsed = perf_counter()-before
                if not all(np.array_equal(a,b) for a,b in zip(ref,got)):
                    rejected.add(c)
                else:
                    timings[c].append(elapsed)
                del got
            except (MemoryError, RuntimeError) as exc:
                if isinstance(exc, RuntimeError) and 'start new thread' not in str(exc):
                    raise
                rejected.update(w for w in counts if w >= c)
        if perf_counter()-start > 2.0:
            break
    times = {c:median(t) for c,t in timings.items() if t and c not in rejected}
    # Close results favor the smaller team, especially on asymmetric processors.
    best = min(times.values(), default=0.)
    selected = min((c for c,t in times.items() if t <= 1.05*best), default=1)
    _query_plans[key] = selected
    print(json.dumps(dict(event='cpu_query_calibration', task=task, k=k, rows=n,
                          sample_rows=sample_rows, limit=limit, selected=selected,
                          median_ms={c:round(1000*t,3) for c,t in times.items()},
                          rejected=sorted(rejected), wall_s=perf_counter()-start, **topo)), flush=True)
    return selected


def resource_sample(pid, *, gpu=False):
    """Worker counters and separately labeled whole-device metrics; best effort."""
    import subprocess
    proc = Path('/proc')/str(pid)
    values = {'pid':pid, 'available_bytes':hardware()['available_bytes']}
    for path, fields, scale in ((proc/'status', {'VmRSS':'rss_bytes','VmHWM':'peak_rss_bytes'},1024),
                                (proc/'io', {'read_bytes':'read_bytes','write_bytes':'write_bytes'},1)):
        for line in _read(path).splitlines():
            key, _, value = line.partition(':')
            if key in fields and value.split() and value.split()[0].isdigit():
                values[fields[key]] = int(value.split()[0])*scale
    stat = _read(proc/'stat')
    parts = stat[stat.rfind(')')+2:].split()
    if len(parts)>12:
        values['cpu_seconds'] = (int(parts[11])+int(parts[12]))/os.sysconf('SC_CLK_TCK')
    # Spawned RGB-D workers are separate processes. RSS sums can double-count
    # shared pages; expose them separately rather than changing the PID metric.
    children = _read(proc/'task'/str(pid)/'children').split()
    if children:
        child_rss = 0
        for child in children:
            for line in _read(Path('/proc')/child/'status').splitlines():
                if line.startswith('VmRSS:'):
                    child_rss += int(line.split()[1])*1024
        values.update(child_processes=len(children), child_rss_sum_bytes=child_rss)
    if gpu:
        try:
            result = subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total',
                                     '--format=csv,noheader,nounits'],capture_output=True,text=True,
                                    timeout=1,check=True)
            devices = []
            for line in result.stdout.splitlines():
                fields = [v.strip() for v in line.split(',')]
                if len(fields)==4:
                    devices.append(dict(zip(('index','busy_percent','used_mib','total_mib'),
                                            (int(v) if v.isdecimal() else None for v in fields))))
            values['whole_devices'] = devices
        except (OSError,subprocess.SubprocessError):
            pass
    return values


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


def scratch_plan(available):
    # Keep the previous envelope on constrained hosts; admit more resident
    # arrays only out of headroom beyond 16 GiB. Unused pages are not free.
    reserve = max(5*GIB, available//4)
    spare = max(0, available-reserve)
    limit = min(spare*3//4, spare//2 + max(0, available-16*GIB)//4)
    return reserve, limit


def device_budget(free):
    spare = max(0, free-2*GIB)
    return min(spare*3//4, spare//2 + max(0, free-8*GIB)//2)


def match_cache_limit(available, resident=0, extra=0, *, physical=None):
    """Budget all evictable host payloads together, not a separate pool per type.

    MemAvailable already excludes resident payloads. Add those back once,
    then reserve workspace and external headroom. Never allocate this eagerly.
    """
    capacity = max(0, available) + resident
    if physical is not None:
        capacity = min(capacity, physical)
    reserve = max(7*GIB, capacity//4)
    return max(0, capacity-reserve-extra)


def power_floor(n):
    return 1 << (max(1, int(n)).bit_length()-1)


# Execution widths only; frozen trials must survive restart on a smaller host.
PAIR_WIDTHS = (1, 2, 4, 8, 16, 32, 64)
POOL_WIDTHS = (16, 32, 64, 128, 256)


def surface_plan(info, frames, base, grid_side=512):
    """Joint host budget for immutable references and in-flight targets."""
    from math import prod
    room = max(0, info['available_bytes']-4*GIB)
    depth = sum(prod(f['depth_shape'])*4 for f in frames)
    masks = sum(min(prod(f['rgb_shape'][:2]), grid_side**2)*r.get('mask_count', 255)
                for f,r in zip(frames, base))
    budget = min(room//3, (depth+masks))
    depth_cache = min(depth, budget//4)
    mask_cache = min(masks, budget-depth_cache)
    depth_cache = min(depth, budget-mask_cache)
    # Include simultaneous decompression, output stacks, reference projections
    # and candidate workspaces. A single large image is never multiplied by CPU count.
    pixels = max(prod(f['rgb_shape'][:2]) for f in frames)
    task = max(512*1024**2, pixels*255*6 + min(pixels, grid_side**2)*4096)
    # Per-process reference caches must each accommodate a useful camera window.
    # Avoid process startup for small jobs; count aggregate budgets only once.
    frame_bytes = max(1, masks//len(frames))
    workers = max(1, min(info['cpu_slots']//3, len(frames)//8,
                         mask_cache//(32*frame_bytes), (room-budget)//task))
    # One camera window per worker is the useful minimum. Store actual
    # packed grid bytes, leaving room for the in-flight targets and depth.
    packed = any(max(f['rgb_shape'][:2]) > grid_side for f in frames)
    if packed:
        packed_bytes = sum(((min(prod(f['rgb_shape'][:2]), grid_side**2)+7)//8)
                           *r.get('mask_count', 255) for f, r in zip(frames, base))
        mask_cache = min(mask_cache, packed_bytes*workers, max(0, room-workers*task-depth_cache))
    return dict(workers=workers, depth_bytes=depth_cache, mask_bytes=mask_cache,
                task_bytes=task, packed_refs=packed)


def gpu_plan(free, available):
    # Inputs are actual headroom on the current CUDA device and host. All
    # values are execution ceilings, not allocations or predicted speedups.
    gpu = max(0, free-GIB)
    host = max(0, available-2*GIB)
    factor = power_floor(min(gpu//(3*GIB), host//(4*GIB)))
    prompts = 16
    for count, minimum in ((32, 4), (64, 9), (128, 18)):
        if gpu >= minimum*GIB and host >= 3*GIB:
            prompts = count
    # Small mask-pooling tiles need far less VRAM than a second full decoder.
    pool = max(32 if gpu >= 4*GIB and host >= 3*GIB else 16, min(POOL_WIDTHS[-1], 16*factor))
    # Pair count is a trial ceiling, not an allocation. Recheck after model load.
    pairs = min(PAIR_WIDTHS[-1], power_floor(min(gpu*3//(4*GIB), host//(2*GIB))))
    if gpu < 11*GIB or host < 16*GIB:
        pairs = min(pairs, factor)
    return dict(max_prompts=prompts, projection_rows=262144*factor,
                pool_masks=pool, max_pairs=pairs)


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
    topo = cpu_topology()
    print(json.dumps({**info, **topo, **cpu_plan('segmentation', info['cpu_slots'], topo),
                      'scratch_limit_bytes':scratch_plan(info['available_bytes'])[1],
                      'fine_match_shared_cache_bytes':match_cache_limit(info['available_bytes'])}, indent=2))
    import torch
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(json.dumps(dict(free_bytes=free, total_bytes=total,
                              **gpu_plan(free, info['available_bytes'])), indent=2))
