"""Read-only queue dashboard. Slow output disks never block terminal refresh."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import unicodedata

from .pair_progress import PairProgress
from .progress import bar
from .resource_budget import estimate, snapshot


PHASES = {
    'Processing NMS': 'Mask deduplication (NMS)',
    'projection_visibility': 'Multiframe projection',
    'depth_weight_audit': 'Depth weight validation',
    'visible_mask_support': 'Visible mask support',
    'superpoint_visibility': 'Superpoint visibility',
    'neighbor_affinity': 'Neighbor affinity',
    'region_growing': 'Region growing',
}


def seconds(text):
    try:
        return dt.datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return 0.0


def duration(value):
    value = max(0, int(value))
    hours, remainder = divmod(value, 3600)
    minutes, secs = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}'


def columns(text):
    return sum(0 if unicodedata.combining(c) else
               2 if unicodedata.east_asian_width(c) in {'W', 'F'} else 1 for c in text)


def clip(text, width):
    if columns(text) <= width:
        return text
    result = ''
    for char in text:
        if columns(result + char) > width - 1:
            break
        result += char
    return result + '…'


def process_inventory(proc=Path('/proc')):
    rows = {}
    for path in proc.iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = [x.decode(errors='replace') for x in (path / 'cmdline').read_bytes().split(b'\0') if x]
            if not args:
                continue
            stat = (path / 'stat').read_text()
            parts = stat[stat.rfind(')') + 2:].split()
            rows[int(path.name)] = {
                'pid': int(path.name), 'args': args, 'state': parts[0],
                'start_ticks': int(parts[19]),  # /proc/PID/stat field 22, since boot
                'parent': int(parts[1]), 'rss_gb': int(parts[21]) * os.sysconf('SC_PAGE_SIZE') / 1024**3,
            }
        except (OSError, ValueError, IndexError):
            continue
    return rows


def scene_launchers(processes, queue_pid, scenes):
    """Use the queue's direct children so workspace setup and publication count."""
    active = {}
    for row in processes.values():
        if row['parent'] != queue_pid:
            continue
        args = row['args']
        if '--workspace-worker' in args:
            pos = args.index('--workspace-worker') + 1
            if pos < len(args) and args[pos].isdigit():
                active[int(args[pos])] = row
        elif '--output' in args and any(Path(x).name in {'run_scene.py', 'run_realsg.sh'} for x in args):
            pos = args.index('--output') + 1
            if pos < len(args):
                for index, (_, out) in enumerate(scenes):
                    if Path(args[pos]) == out:
                        active[index] = row
    return active


def scene_arguments(args):
    scenes = []
    for index, arg in enumerate(args):
        if arg == '--scene' and index + 2 < len(args):
            # Avoid resolving paths on a busy external drive.
            scenes.append((Path(args[index + 1]), Path(args[index + 2])))
    return scenes


def find_queue(processes, requested=None):
    matches = []
    for pid, row in processes.items():
        args = row['args']
        if (pid != os.getpid() and any(Path(x).name == 'run_realsg_queue.py' for x in args)
                and '--watch' not in args and '--watch-pid' not in args
                and scene_arguments(args) and (requested is None or pid == requested)):
            scenes = scene_arguments(args)
            if '--local-work-root' in args and not os.environ.get('WSL_DISTRO_NAME'):
                from .local_workspace import native_scene_paths
                root = args[args.index('--local-work-root') + 1]
                scenes = [(inp, native_scene_paths(root, out)[1]) for inp, out in scenes]
            matches.append((pid, scenes))
    if len(matches) != 1:
        raise ValueError('No matching running queue found' if not matches else 'Multiple queues found; select one with --watch-pid PID')
    return matches[0]


def read_json(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


class SceneReader:
    """Isolate output I/O so a blocked DrvFS read cannot hold the viewer open."""
    def __init__(self, scenes, interval):
        self.scenes = scenes
        self.interval = interval
        self.stop = threading.Event()
        self.rows = {}
        self.connections = []
        self.processes = []
        context = multiprocessing.get_context('fork')
        for index, (_, out) in enumerate(scenes):
            receiver, sender = context.Pipe(duplex=False)
            worker = context.Process(target=self.run, args=(out, interval, sender), daemon=True)
            worker.start()
            sender.close()
            self.connections.append((index, receiver))
            self.processes.append(worker)

    @staticmethod
    def run(out, interval, sender):
        os.setsid()
        # A reader waiting on a disconnected drive must not retain the terminal
        # or the shell's stdout pipe after the viewer has exited.
        with open(os.devnull, 'r+b', buffering=0) as null:
            for descriptor in (0, 1, 2):
                os.dup2(null.fileno(), descriptor)
        reader = PairProgress('.', [], outputs={})
        previous = {}
        while True:
            try:
                row = SceneReader.read(out, reader)
                row['sampled_at'] = time.time()
                previous = row
            except (OSError, ValueError) as error:
                row = {**previous, 'read_error': str(error)}
            try:
                sender.send(row)
            except (BrokenPipeError, EOFError, OSError):
                return
            time.sleep(interval)

    @staticmethod
    def read(out, reader):
        # Retained native binding reports completion after SSD slot cleanup.
        state = read_json(out.parent / 'workspace.json')
        if state.get('work') == str(out) and state.get('phase') == 'archived':
            return {'packaged': True, 'stages': []}
        product = read_json(out / 'product.json')
        from .product_format import published_product
        if product and published_product(out, product):
            # Observation only; the watcher does not rehash multi-GB products.
            return {'packaged': True, 'stages': []}
        build = out / 'construction/build'
        execution = build / 'execution'
        stages = []
        frames = read_json(out / 'construction/input/execution_policy.json').get('named_frames', 300)
        for path in execution.glob('*_preflight.json'):
            name = path.name.removesuffix('_preflight.json')
            preflight = read_json(path)
            if not preflight.get('binding') or not preflight.get('started_utc'):
                continue
            receipt = read_json(execution / (name + '.json'))
            if receipt.get('exit_code') == 0 and receipt.get('binding') == preflight['binding']:
                continue
            start = seconds(preflight['started_utc'])
            progress = []
            for suffix, kind in [('.stderr.log', 'stderr'), ('.stdout.log', 'stdout'),
                                 ('.stdout.progress.jsonl', 'progress')]:
                result = reader._read_channel(execution / (name + suffix), kind)
                if result is not None and result[0] / 1e9 >= start:
                    # Each channel reports its own last measured substep.
                    # A later unrelated stdout line must not resurrect old tqdm.
                    progress.append((result[0], result[1]))
            failure = read_json(execution / (name + '_failure.json'))
            stages.append({'name': name, 'start': start,
                           'argv': preflight['binding'].get('argv', []),
                           'progress': max(progress, key=lambda x: x[0]) if progress else None,
                           'failure': failure if seconds(failure.get('finished_utc')) >= start else {}})
        return {'packaged': False, 'stages': stages, 'frames': frames}

    def snapshot(self):
        for index, receiver in self.connections:
            try:
                while receiver.poll():
                    self.rows[index] = receiver.recv()
            except (EOFError, OSError):
                pass
        return dict(self.rows)

    def close(self):
        self.stop.set()
        for _, connection in self.connections:
            connection.close()
        for worker in self.processes:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=.02)
            if worker.is_alive():
                # SIGKILL remains pending until a kernel disk wait returns.
                # Remove only this reader from Python's interpreter-exit join.
                worker.kill()
                multiprocessing.process._children.discard(worker)


def descendants(processes, root):
    chosen = {root}
    while True:
        extra = {pid for pid, row in processes.items() if row['parent'] in chosen} - chosen
        if not extra:
            return chosen
        chosen |= extra


def stage_process(stage, processes):
    argv = stage.get('argv', [])
    if len(argv) < 2:
        return None
    for row in processes.values():
        args = row['args']
        # export_recovery passes the original command as one JSON argument.
        if (args == argv or (len(args) > 1 and args[1:] == argv[1:])
                or ('realsg.export_recovery' in args and json.dumps(argv) in args)):
            return row
    return None


def pipeline_for(out, processes):
    for row in processes.values():
        args = row['args']
        if (any(x.endswith('/stages/pipeline.py') for x in args)
                and '--output' in args
                and args[args.index('--output') + 1] == str(out / 'construction/build')):
            return row
    return None


def stages_from_processes(out, processes):
    """Open log descriptors reveal admitted/waiting stages without disk reads."""
    pipeline = pipeline_for(out, processes)
    if not pipeline:
        return []
    names = set()
    try:
        for descriptor in Path('/proc', str(pipeline['pid']), 'fd').iterdir():
            try:
                target = str(descriptor.readlink())
            except OSError:
                continue
            parent = str(out / 'construction/build/execution') + '/'
            if target.startswith(parent) and target.endswith('.stdout.log'):
                names.add(Path(target).name.removesuffix('.stdout.log'))
    except OSError:
        return []
    stages = []
    for name in sorted(names):
        argv = []
        for pid in descendants(processes, pipeline['pid']) - {pipeline['pid']}:
            args = processes[pid]['args']
            if processes[pid]['parent'] != pipeline['pid']:
                continue
            try:
                target = str(Path('/proc', str(pid), 'fd/1').readlink())
            except OSError:
                continue
            if target == str(out / 'construction/build/execution' / (name + '.stdout.log')):
                argv = args
                break
        stages.append({'name': name, 'start': None, 'argv': argv})
    return stages


def render_progress(progress, now):
    if not progress:
        return 'Current substep: no measurable progress yet (percentage unavailable)'
    stamp, row = progress
    phase = PHASES.get(row.get('phase'), row.get('phase', 'work'))
    percent = row.get('percent')
    if not isinstance(percent, (float, int)) or not math.isfinite(percent):
        return 'Current substep: ' + str(phase)
    counts = f" {row['completed']}/{row['total']}" if 'completed' in row and 'total' in row else ''
    text = f'Latest substep: {phase} {bar(percent, 14)} {percent:.1f}%{counts}'
    if percent >= 100:
        text += '; substep complete; entire stage is not complete'
    text += f' | {duration(now - stamp / 1e9)} ago'
    return text


def render_dashboard(scenes, data, processes, queue_pid, free=None, now=None, width=120, queue_elapsed=None, scene_times=None, active_scenes=(), boot_now=None):
    now = time.time() if now is None else now
    packaged = sum(row.get('packaged', False) for row in data.values())
    workers = []
    data = {index: dict(row) for index, row in data.items()}
    for index, (_, out) in enumerate(scenes):
        stages = stages_from_processes(out, processes)
        if stages:
            previous = data.get(index, {})
            details = {stage['name']: stage for stage in previous.get('stages', [])}
            # Live open descriptors are authoritative if disk snapshots lag a
            # phase transition; retain measured progress only for the same stage.
            merged = [{**stage, **details.get(stage['name'], {}),
                       'argv': stage['argv'] or details.get(stage['name'], {}).get('argv', [])}
                      for stage in stages]
            data[index] = {**previous, 'packaged': False, 'stages': merged}
    for index, row in data.items():
        for stage in row.get('stages', []):
            worker = stage_process(stage, processes)
            if worker:
                workers.append((index, stage, worker))
    live = queue_pid in processes
    lines = [f'RealSG | Products {packaged}/{len(scenes)} | Workers {len(workers)} | Queue ' +
             ('running' if live else 'exited') + ' | ' + dt.datetime.fromtimestamp(now, dt.timezone(dt.timedelta(hours=8))).strftime('%H:%M:%S'),
             'Read-only monitor | Ctrl+C closes the monitor only | Percentages refer to substeps, not the whole scene']
    if queue_elapsed is not None:
        lines.insert(1, 'Queue elapsed: ' + duration(queue_elapsed) +
                     (' (including waits)' if live else ' (last observed)'))
    if free:
        ram, gpu = free
        lines.append(f'Available RAM {ram:.1f} GiB | Free VRAM at monitor startup ' +
                     (f'{gpu:.1f} GiB' if gpu is not None else 'unavailable'))
    blockers = ', '.join(scenes[index][0].name + '/' + stage['name'] for index, stage, _ in workers)
    if blockers:
        lines.append('Active work: ' + blockers)
    for index, (inp, out) in enumerate(scenes):
        row = data.get(index)
        title = f'[{index + 1}/{len(scenes)}] {inp.name}'
        active = index in active_scenes
        if scene_times and index in scene_times:
            title += ' | Scene elapsed: ' + duration(scene_times[index])
            if not active:
                title += ' (last observed)'
        if row is None:
            lines += [title + '  Reading status', '  Other scenes keep refreshing while the output disk is slow']
            continue
        if row.get('packaged'):
            lines.append(title + ('  Finalizing' if active else '  complete'))
            continue
        pipeline = pipeline_for(out, processes)
        stages = row.get('stages', [])
        if not stages:
            lines.append(title + ('  Validating existing results / preparing the next stage' if pipeline or active else
                                  '  Incomplete' if scene_times and index in scene_times else
                                  '  Queued' if live else '  Incomplete; queue exited'))
        else:
            lines.append(title)
        for stage in sorted(stages, key=lambda x: x.get('start') or 0):
            worker = stage_process(stage, processes)
            elapsed = None
            if stage.get('start') and (worker or pipeline):
                elapsed = now - stage['start']
            elif worker and boot_now is not None:
                elapsed = boot_now - worker['start_ticks'] / os.sysconf('SC_CLK_TCK')
            elif stage.get('failure'):
                elapsed = stage['failure'].get('elapsed_s')
            if worker:
                tree = descendants(processes, worker['pid'])
                ram = sum(processes[pid]['rss_gb'] for pid in tree)
                state = {'D': 'waiting for disk I/O', 'R': 'computing', 'T': 'paused',
                         't': 'paused', 'S': 'running (sleeping when sampled)'}.get(worker['state'], worker['state'])
                lines.append(f"  {stage['name']} | {state} | PID {worker['pid']} | Process-tree RAM {ram:.2f} GiB")
                lines.append('  ' + render_progress(stage.get('progress'), now))
            elif pipeline:
                text = f"  {stage['name']} | Waiting for resource admission / preflight validation"
                lines.append(text)
                if row.get('frames'):
                    ram, gpu = estimate(stage['name'], row['frames'])
                    lines[-1] += f' | Budget RAM {ram:.1f} / VRAM {gpu:.1f}GiB'
            else:
                failure = stage.get('failure') or {}
                state = ('checkpoint_handoff' if failure.get('exit_code') in {-15, 143}
                         else 'failed' if failure else 'Incomplete / no active process')
                lines.append(f"  {stage['name']} | {state}")
            if elapsed is not None:
                lines.append('  Stage elapsed: ' + duration(elapsed))
        age = now - row.get('sampled_at', now)
        if age > 15:
            lines.append('  Status files have not been refreshed for ' + duration(age) + '; showing the previous snapshot, possibly waiting for the output disk')
        if row.get('read_error'):
            lines.append('  Status read failed; keeping the previous snapshot')
    return [clip(line, max(20, width - 1)) for line in lines]


def main(argv=None):
    parser = argparse.ArgumentParser(description='Read-only status monitor for all graph builds; does not start, stop, or modify builds')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--watch-pid', type=int)
    parser.add_argument('--scene', nargs=2, action='append', default=[])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--interval', type=float, default=5.)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error('--interval must be positive')
    processes = process_inventory()
    try:
        queue_pid, discovered = find_queue(processes, args.watch_pid)
    except ValueError as error:
        if not args.scene:
            parser.error(str(error))
        queue_pid, discovered = args.watch_pid, []
    scenes = [(Path(a), Path(b)) for a, b in args.scene] or discovered
    # Measure the coordinator's lifetime, even if the monitor attaches late.
    start_ticks = processes[queue_pid]['start_ticks'] if discovered else None
    queue_elapsed = None
    scene_times = {}
    tick_rate = os.sysconf('SC_CLK_TCK')
    if start_ticks is not None:
        started = start_ticks / tick_rate
        queue_elapsed = time.clock_gettime(time.CLOCK_BOOTTIME) - started
    # Sample the external GPU command before starting disk-reader threads.
    # Never fork an external command while a reader may be stuck in DrvFS.
    try:
        initial_free = snapshot()
    except (OSError, RuntimeError):
        initial_free = None
    reader = SceneReader(scenes, args.interval)
    tty = sys.stdout.isatty()
    try:
        if tty:
            sys.stdout.write('\x1b[?1049h\x1b[?25l')
        initial_deadline = time.monotonic() + (3 if args.once else .5)
        while len(reader.snapshot()) < len(scenes) and time.monotonic() < initial_deadline:
            reader.stop.wait(.05)
        while True:
            # Brief initial wait; never wait for a stalled external disk.
            reader.stop.wait(.25)
            processes = process_inventory()
            boot_now = time.clock_gettime(time.CLOCK_BOOTTIME)
            active_scenes = {}
            if start_ticks is not None and queue_pid is not None:
                if processes.get(queue_pid, {}).get('start_ticks') == start_ticks:
                    queue_elapsed = boot_now - started
                    if not args.scene:
                        active_scenes = scene_launchers(processes, queue_pid, scenes)
                        for index, row in active_scenes.items():
                            scene_times[index] = boot_now - row['start_ticks'] / tick_rate
                else:
                    queue_pid = None  # Freeze the last sample on exit or PID reuse.
            free = initial_free
            if initial_free:
                for line in Path('/proc/meminfo').read_text().splitlines():
                    if line.startswith('MemAvailable:'):
                        free = (int(line.split()[1]) / 1024**2, initial_free[1])
                        break
            lines = render_dashboard(scenes, reader.snapshot(), processes, queue_pid,
                                     free, width=shutil.get_terminal_size((120, 40)).columns,
                                     queue_elapsed=queue_elapsed, scene_times=scene_times,
                                     active_scenes=active_scenes, boot_now=boot_now)
            if tty:
                # Erase stale suffixes when a status line shrinks between refreshes.
                sys.stdout.write('\x1b[H' + '\x1b[K\r\n'.join(lines) + '\x1b[J')
            else:
                sys.stdout.write('\n'.join(lines) + '\n')
            sys.stdout.flush()
            if args.once:
                break
            reader.stop.wait(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
        if tty:
            sys.stdout.write('\x1b[?25h\x1b[?1049l')
            sys.stdout.flush()
    return 0
