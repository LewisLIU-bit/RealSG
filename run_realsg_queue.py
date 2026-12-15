#!/usr/bin/env python3
"""Stagger RealSG scans with resource admission and isolated scene failures."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import getpass
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
sys.dont_write_bytecode = True
# A freshly cloned checkout can use the installer-created environment directly.
# Importing this module for offline checks must never re-execute the interpreter.
if __name__ == '__main__':
    installed_python = Path(__file__).resolve().parent / 'realsg/.runtime/main/bin/python'
    if installed_python.is_file() and Path(sys.prefix) != installed_python.parent.parent:
        os.execv(str(installed_python), [str(installed_python), '-B', __file__, *sys.argv[1:]])
import threading
import time
import warnings

REPO = Path(__file__).resolve().parent
RUNNER = REPO / 'run_realsg.sh'
sys.path.insert(0, str(REPO / 'realsg/script'))
from realsg.pair_progress import PairProgress
from realsg.resource_budget import ResourceBroker
from realsg.gpt_vision import SESSION_API_KEY_ENV


@contextmanager
def api_key_session(ask=False):
    """Prompt once without echo, inherit in workers, restore on every exit."""
    if not ask:
        yield
        return
    try:
        with warnings.catch_warnings():
            # getpass normally falls back to echoed stdin without a terminal.
            # Fail before reading a credential when hidden input is unavailable.
            warnings.simplefilter('error', getpass.GetPassWarning)
            key = getpass.getpass('RealSG API key (hidden; this queue only): ').strip()
    except (EOFError, getpass.GetPassWarning):
        raise ValueError('Hidden API key input requires an interactive terminal') from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    if not key or any(c.isspace() for c in key) or 'YOUR_' in key:
        raise ValueError('API key must be nonempty and contain no whitespace or placeholder')
    previous = os.environ.get(SESSION_API_KEY_ENV)
    os.environ[SESSION_API_KEY_ENV] = key
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(SESSION_API_KEY_ENV, None)
        else:
            os.environ[SESSION_API_KEY_ENV] = previous


def available_memory_gb():
    with open('/proc/meminfo') as stream:
        for line in stream:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1024**2
    raise RuntimeError('Cannot determine available RAM')


def gpu_memory_gb():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True, capture_output=True,
            check=True, timeout=5)
        return [float(x.strip()) / 1024 for x in result.stdout.splitlines() if x.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def resources_ready(min_memory_gb, min_gpu_gb):
    gpus = gpu_memory_gb()
    return available_memory_gb() >= min_memory_gb and (not gpus or min(gpus) >= min_gpu_gb)


def scene_command(input_path, output_path, force_resume=False, *, max_frames=None):
    if not (input_path.is_dir() or (input_path.is_file() and input_path.suffix == '.sens')):
        raise FileNotFoundError(f'Scene input does not exist: {input_path}')
    if output_path.exists() and not output_path.is_dir():
        raise NotADirectoryError(str(output_path))
    frozen = (output_path / 'construction/input/capture_manifest.json').is_file()
    if output_path.exists() and not frozen:
        raise RuntimeError(f'Existing output has no frozen resume inputs: {output_path}')
    command = ['bash', str(RUNNER), '--input', str(input_path), '--output', str(output_path)]
    if max_frames is not None:
        command.extend(['--max-frames', str(max_frames)])
    # --resume applies only to existing frozen runs. New scans start normally.
    if frozen:
        command.append('--resume')
    return command


def packaged_scene(output_path):
    path = output_path / 'product.json'
    if not path.is_file():
        return False
    value = json.loads(path.read_text())
    from realsg.product_format import package_manifest
    value = package_manifest(output_path, value)
    for row in value['files']:
        rel = Path(row['path']); target = output_path / rel
        if rel.is_absolute() or not target.resolve().is_relative_to(output_path.resolve()):
            raise ValueError(f'Unsafe product asset: {rel}')
        digest = hashlib.sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != row['sha256']:
            raise ValueError(f'Changed product asset: {target}')
    return True



def run_staggered(scenes, *, force_resume=False, min_memory_gb=2.0,
                  min_gpu_gb=1.0, poll_seconds=15.0, max_active=None, max_frames=None):
    labels = [f'{i + 1}/{len(scenes)} {inp.name}' for i, (inp, _) in enumerate(scenes)]
    display = PairProgress(REPO, labels, outputs={key: out for key, (_, out) in zip(labels, scenes)})
    events = queue.Queue()
    jobs = {}; completed = set(); threads = []; failed = {}
    # Abstract local socket: no queue log, PID file or temporary pathname.
    broker = ResourceBroker(reserve_ram=min_memory_gb, reserve_gpu=min_gpu_gb)
    stopping = {'signal': None, 'deadline': None}
    failure = 0; next_index = 0; next_resource_check = 0.0; waiting_announced = False

    def stop_all(signum=None):
        if stopping['deadline'] is not None:
            return
        stopping.update(signal=signum, deadline=time.monotonic() + 30)
        for process in jobs.values():
            if process.poll() is None:
                try: os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError: pass

    def scene_failed(index, code, phase, error=None):
        nonlocal failure
        # A failed scene is terminal for this invocation, not for the queue.
        code = 128 - code if code < 0 else code
        failure = failure or code
        completed.add(index)
        row = {'status': 'failed', 'exit_code': code, 'failure_phase': phase}
        if error is not None:
            row.update(error_type=type(error).__name__, error=str(error))
        failed[index] = row
        display.consume(labels[index], json.dumps(row))

    def reader(index, process):
        try:
            for line in process.stdout:
                events.put((index, line))
        finally:
            process.stdout.close()
            events.put((index, None))

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        commands = {}
        for index, (inp, out) in enumerate(scenes):
            try:
                if packaged_scene(out):
                    completed.add(index)
                    display.consume(labels[index], json.dumps({'status': 'packaged_verified'}))
                else:
                    commands[index] = scene_command(inp, out, force_resume, max_frames=max_frames)
            except Exception as error:
                scene_failed(index, 1, 'preflight', error)
        for sig in previous:
            signal.signal(sig, lambda signum, _frame: stop_all(signum))
        while len(completed) < len(scenes) or any(p.poll() is None for p in jobs.values()):
            broker.check_health()
            while True:
                try: index, line = events.get_nowait()
                except queue.Empty: break
                if line is None:
                    code = jobs[index].wait(); completed.add(index)
                    if code:
                        scene_failed(index, code, 'run')
                    else:
                        display.consume(labels[index], json.dumps({'status': 'complete'}))
                else:
                    display.consume(labels[index], line)
            if stopping['deadline'] is not None:
                active = [p for p in jobs.values() if p.poll() is None]
                if not active:
                    break
                if time.monotonic() >= stopping['deadline']:
                    for process in active:
                        try: os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
            else:
                while next_index in completed:
                    next_index += 1
                active_count = sum(p.poll() is None for p in jobs.values())
                # Launchers only validate/freeze inputs. Every actual worker must
                # acquire a stage lease; a waiting worker is not a queue barrier.
                registered = all(i in completed or broker.has_registered_scene(i) for i in jobs)
                can_start = (next_index < len(scenes)
                             and (max_active is None or active_count < max_active) and registered)
                now = time.monotonic()
                if can_start and now >= next_resource_check:
                    if active_count == 0 or resources_ready(min_memory_gb, min_gpu_gb):
                        index = next_index
                        display.consume(labels[index], json.dumps({'status': 'starting', 'resource_admission': 'dynamic'}))
                        try:
                            process = subprocess.Popen(commands[index], cwd=str(REPO),
                                env={**os.environ, 'REALSG_RESOURCE_BROKER': broker.env_address, 'REALSG_SCENE_ORDER': str(index), 'PYTHONUNBUFFERED': '1'},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, start_new_session=True)
                        except (OSError, subprocess.SubprocessError) as error:
                            scene_failed(index, 1, 'start', error)
                        else:
                            jobs[index] = process
                            thread = threading.Thread(target=reader, args=(index, process), daemon=True)
                            thread.start(); threads.append(thread)
                        next_index += 1; waiting_announced = False
                    else:
                        if not waiting_announced:
                            display.consume(labels[next_index], json.dumps({'status': 'waiting_resources', 'available_ram_gb': round(available_memory_gb(), 2)}))
                            waiting_announced = True
                        next_resource_check = now + poll_seconds
            display.poll_progress()
            time.sleep(0.1)
        if stopping['signal'] is not None:
            display.display.event({'queue': 'interrupted', 'signal': stopping['signal']})
            return 128 + stopping['signal']
        if failed:
            display.display.event({'queue': 'finished_with_failures', 'exit_code': failure,
                'failed_scenes': [{'scene': labels[index], 'output': str(scenes[index][1]), **row}
                                  for index, row in sorted(failed.items())]})
        return failure
    finally:
        stop_all()
        for process in jobs.values():
            if process.poll() is None:
                try: process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait()
        for thread in threads: thread.join(timeout=2)
        for sig, handler in previous.items(): signal.signal(sig, handler)
        display.close(); broker.close()


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if '--watch' in arguments or any(arg == '--watch-pid' or arg.startswith('--watch-pid=') for arg in arguments):
        from realsg.queue_status import main as watch_main
        return watch_main(arguments)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-frames', type=int, help='Override the per-scene cap (default 1000, minimum argument 2). Adaptive coverage keeps at least 600 frames when available and allowed by the cap. Frozen runs keep their frames.')
    parser.add_argument('--input-cache-root', help='Decoded ARKitScenes/ScanNet/MultiScan cache outside the repository; inherited by every scene')
    parser.add_argument('--scene', nargs=2, action='append', metavar=('INPUT', 'OUTPUT'), required=True)
    parser.add_argument('--local-work-root', help='SSD checkpoint root; native Ubuntu runs without root, WSL retains its ext4 bind workflow')
    parser.add_argument('--archive-root', help='Final product collection; completed SSD builds are archived automatically')
    parser.add_argument('--resume', action='store_true', help='Resume frozen runs; new scans start normally')
    parser.add_argument('--ask-api-key', action='store_true',
                        help='Prompt once for a hidden API key; pass only to this queue and its workers, never save it')
    parser.add_argument('--min-free-memory-gb', type=float, default=2.0)
    parser.add_argument('--min-free-gpu-gb', type=float, default=1.0)
    parser.add_argument('--resource-poll-seconds', type=float, default=15.0)
    parser.add_argument('--max-active-scenes', type=int, default=None, help='Optional extra cap; default determined by resources')
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 2:
        parser.error('--max-frames must be at least 2')
    if args.min_free_memory_gb < 0 or args.min_free_gpu_gb < 0 or args.resource_poll_seconds <= 0 or (args.max_active_scenes is not None and args.max_active_scenes < 1):
        parser.error('Resource thresholds must be nonnegative and poll interval positive')
    if args.local_work_root and args.archive_root:
        from realsg.local_workspace import ensure_archive_mount
        ensure_archive_mount(args.archive_root)
    if args.input_cache_root:
        os.environ['REALSG_INPUT_CACHE_ROOT'] = str(Path(args.input_cache_root).expanduser().resolve())
    scenes = [(Path(a).expanduser().resolve(), Path(b).expanduser().resolve()) for a, b in args.scene]
    if len({out for _, out in scenes}) != len(scenes):
        parser.error('Each scene must have a distinct output directory')
    if bool(args.local_work_root) != bool(args.archive_root):
        parser.error('--local-work-root and --archive-root must be used together')
    try:
        with api_key_session(args.ask_api_key):
            return dispatch_queue(args, scenes)
    except ValueError as error:
        parser.error(str(error))


def dispatch_queue(args, scenes):
    """Run either queue mode inside the same temporary credential scope."""
    if args.local_work_root:
        from realsg.local_workspace import run_serial, run_native_serial
        def run_one(one):
            return run_staggered(one, force_resume=True, max_frames=args.max_frames, min_memory_gb=args.min_free_memory_gb,
                min_gpu_gb=args.min_free_gpu_gb, poll_seconds=args.resource_poll_seconds, max_active=1)
        workspace = dict(repo=REPO, work_root=Path(args.local_work_root).expanduser().resolve(),
                         archive_root=Path(args.archive_root).expanduser().resolve(), run_one=run_one, packaged=packaged_scene)
        if os.environ.get('WSL_DISTRO_NAME'):
            return run_serial(scenes, max_frames=args.max_frames, **workspace)
        return run_native_serial(scenes, **workspace)
    cap = args.max_active_scenes if args.max_active_scenes is not None else 'auto'
    print(f'queue: {len(scenes)} scene(s); max active={cap}; RAM/VRAM admission enabled', flush=True)
    print('queue: stage RAM/VRAM budgets control overlap; earlier scenes have priority; failures are isolated; no queue log/PID/temp files', flush=True)
    code = run_staggered(scenes, force_resume=args.resume, max_frames=args.max_frames, min_memory_gb=args.min_free_memory_gb,
        min_gpu_gb=args.min_free_gpu_gb, poll_seconds=args.resource_poll_seconds, max_active=args.max_active_scenes)
    if code == 0:
        message = 'queue: all scenes complete'
    else:
        message = 'queue: checkpoints retained; see per-scene status above; rerun the same command to resume unfinished scenes'
    print(message, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
