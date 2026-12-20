"""Bounded, ordered mask archive I/O. Only the calling thread owns CUDA."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np

from ..execution_tuning import GIB, hardware, require_host_space


def resources(info):
    spare = max(0, info['available_bytes'] - 4*GIB)
    slots = info['cpu_slots']
    # Queues grow only for actual pending reads/writes. Keep small hosts bounded.
    lanes = max(1, min(slots//3, 4 + spare//(16*GIB)))
    if info['available_bytes'] < 16*GIB:
        # Overlap at most one bounded write. Very small hosts write inline.
        limit = min(spare//4, 1536*1024**2) if info['available_bytes'] >= 10*GIB else 0
        return dict(read_bytes=min(spare//20, 128*1024**2), write_bytes=limit,
                    readers=1, writers=1, max_pending=1)
    return dict(read_bytes=spare//20, write_bytes=spare//12,
                readers=max(1, min(lanes, slots//5)), writers=max(1, min(lanes, slots//4)))


class Streams:
    def __init__(self, plan):
        self.plan = plan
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
                len(self.pending) >= self.plan.get('max_pending', self.plan['writers']*2) or self.pending[0][0].done()):
            self._join()
        self.written += 1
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
                    require_host_space(size)
                    todo.append((pool.submit(load, job), size))
                    used += size
                    job = next(jobs, None)
                future, size = todo.popleft()
                yield future.result()
                used -= size

    def report(self):
        return dict(**self.plan, writes=self.written, peak_queued_bytes=self.peak, writer_wait_s=self.wait)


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
