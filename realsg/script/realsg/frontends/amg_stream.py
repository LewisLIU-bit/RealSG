"""Bounded, ordered mask archive I/O. Only the calling thread owns CUDA."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np

from ..execution_tuning import GIB, hardware, require_host_space


def frame_costs(pixels, max_masks):
    # Four dense stacks for decode, two plus connected-component scratch
    # for CPU post, and three including stacking/rotation for archive writes.
    masks = pixels*max_masks
    return 4*masks, 2*masks + 16*pixels, 3*(masks + pixels), 9*pixels


def pair_bytes(pixels, max_masks):
    decode, post, write, read = frame_costs(pixels, max_masks)
    return 2*decode + post + write + 2*read


def resources(info, pixels=1920*1440, max_masks=255):
    """Budget decoder, post, writer and reader queues from a single pool."""
    room = max(0, info['available_bytes'] - 4*GIB)
    slots = info['cpu_slots']
    decode, post, write, read = frame_costs(pixels, max_masks)
    lanes = 2 if slots >= 4 and room >= pair_bytes(pixels, max_masks) else 1
    left = max(0, room - lanes*decode)
    # Reserve one CPU post and a write first. The writer accepts partial
    # budgets because submit knows the exact number of surviving masks.
    read_bytes = min(2*read, left)
    left -= read_bytes
    post_jobs = int(slots > 1 and left >= post)
    left -= post_jobs*post
    write_bytes = min(write, left) if slots > 1 + post_jobs and post_jobs else 0
    left -= write_bytes
    writers = int(bool(write_bytes))
    spare = max(0, slots - lanes - post_jobs - writers)
    extra = min(4-post_jobs, spare, left//post)
    post_jobs += extra
    left -= extra*post
    spare -= extra
    extra = min(4-writers, spare, left//write)
    writers += extra
    write_bytes += extra*write
    left -= extra*write
    readers = max(1, min(4, spare-extra, 1 + left//(4*read))) if post_jobs else 1
    read_bytes += min(left, 4*readers*read-read_bytes)
    return dict(read_bytes=read_bytes, write_bytes=write_bytes, readers=readers,
                writers=max(1, writers), max_pending=max(1, writers),
                post_jobs=post_jobs, decoder_slots=lanes)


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
