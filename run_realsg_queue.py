#!/usr/bin/env python3
"""Run RealSG scenes in order, optionally prestarting the next scene at targets or fine_seeds."""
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


def prepare_failed_fine_seeds(build):
    """Prepare a native fine-seeds restart while preserving reusable replies.

    Called only after the scene worker has exited. A completed seeds receipt is
    authoritative, so stale failure markers cannot invalidate a successful
    result. The restart helper archives affected derivatives and restores the
    prior request receipts for safe replay.
    """
    build = Path(build).resolve(strict=True)
    hierarchy = build / 'hierarchy'
    failure = build / 'execution/fine_seeds_failure.json'
    completion = hierarchy / 'seeds_completion.json'
    if not failure.is_file() or completion.is_file():
        return None
    from prepare_fine_restart import prepare
    return prepare(build, 'seeds', True)


def scene_command(input_path, output_path, force_resume=False, *, max_frames=None, seed_max_mib=48):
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
    command.extend(['--seed-max-mib', str(seed_max_mib)])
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


def publish_ordered_completions(ready, completed, next_index, publish):
    """Publish only the contiguous prefix of finished scenes.

    Workers may finish out of order under throughput mode. Their externally
    visible completion and failure events remain FIFO by scene start order.
    """
    while next_index in ready:
        code, payload = ready.pop(next_index)
        completed.add(next_index)
        publish(next_index, code, payload)
        next_index += 1
    return next_index



def run_staggered(scenes, *, force_resume=False, min_memory_gb=2.0,
                  min_gpu_gb=1.0, poll_seconds=15.0, max_active=1, max_frames=None, workspace=None, seed_max_mib=48,
                  allow_heavy_overlap=False):
    labels = [f'{i + 1}/{len(scenes)} {inp.name}' for i, (inp, _) in enumerate(scenes)]
    outputs={key: out for key, (_, out) in zip(labels, scenes)}
    if workspace and not os.environ.get('WSL_DISTRO_NAME'):
        from realsg.local_workspace import native_scene_paths
        outputs={key:native_scene_paths(workspace[0],out)[1] for key,out in outputs.items()}
    display = PairProgress(REPO, labels, outputs=outputs)
    events = queue.Queue()
    jobs = {}; completed = set(); threads = []; failed = {}; ready = {}
    scene_retry_counts = {}
    max_scene_retries = 2
    # Abstract local socket: no queue log, PID file or temporary pathname.
    broker = ResourceBroker(reserve_ram=min_memory_gb, reserve_gpu=min_gpu_gb,
                            allow_heavy_overlap=allow_heavy_overlap)
    stopping = {'signal': None, 'deadline': None}
    failure = 0; next_index = 0; next_publish = 0; next_resource_check = 0.0; waiting_announced = False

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
        broker.finish_scene(index)
        row = {'status': 'failed', 'exit_code': code, 'failure_phase': phase}
        if error is not None:
            row.update(error_type=type(error).__name__, error=str(error))
        failed[index] = row
        ready[index] = (code, row)

    def publish(index, code, payload):
        display.consume(labels[index], json.dumps(payload))

    def reader(index, process):
        try:
            for line in process.stdout:
                events.put((index, line))
        finally:
            process.stdout.close()
            events.put((index, None))

    def relaunch_from_checkpoint(index, reason):
        """Retry a failed scene from its durable checkpoint a bounded number of times."""
        if stopping['deadline'] is not None:
            return False
        attempt = scene_retry_counts.get(index, 0) + 1
        if attempt > max_scene_retries:
            return False
        scene_retry_counts[index] = attempt
        broker.finish_scene(index)
        try:
            if workspace:
                from realsg.local_workspace import native_scene_paths
                _, scene_root = native_scene_paths(workspace[0], scenes[index][1])
            else:
                scene_root = scenes[index][1]
            seed_restart = prepare_failed_fine_seeds(
                Path(scene_root) / 'construction/build')
        except Exception as error:
            display.consume(labels[index], json.dumps({
                'status': 'checkpoint_recovery_failed',
                'reason': 'fine_seeds_restart', 'error_type': type(error).__name__,
                'error': str(error), 'attempt': attempt}))
            return False
        if seed_restart is not None:
            display.consume(labels[index], json.dumps({
                'status': 'fine_seeds_recovered', 'attempt': attempt,
                'archive': seed_restart.get('archive'),
                'seed_replay': seed_restart.get('seed_replay')}))
        display.consume(labels[index], json.dumps({
            'status': 'retrying', 'reason': reason, 'attempt': attempt,
            'max_attempts': max_scene_retries + 1}))
        try:
            broker.register_scene(index)
            process = subprocess.Popen(commands[index], cwd=str(REPO),
                pass_fds=(workspace[2],) if workspace else (),
                env={**os.environ, 'REALSG_RESOURCE_BROKER': broker.env_address,
                     'REALSG_SCENE_ORDER': str(index), 'PYTHONUNBUFFERED': '1'},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                bufsize=1, start_new_session=True)
        except (OSError, subprocess.SubprocessError):
            broker.finish_scene(index)
            return False
        jobs[index] = process
        thread = threading.Thread(target=reader, args=(index, process), daemon=True)
        thread.start(); threads.append(thread)
        return True

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        commands = {}
        for index, (inp, out) in enumerate(scenes):
            try:
                if workspace:
                    commands[index] = [sys.executable, '-B', str(Path(__file__).resolve()),
                        '--workspace-worker', str(index),str(workspace[2]),str(workspace[0]),str(workspace[1]),
                        str(max_frames or 0),str(seed_max_mib),str(inp),str(out),*[str(dest) for _,dest in scenes]]
                elif packaged_scene(out):
                    ready[index] = (0, {'status': 'packaged_verified'})
                else:
                    commands[index] = scene_command(inp, out, force_resume, max_frames=max_frames, seed_max_mib=seed_max_mib)
            except Exception as error:
                scene_failed(index, 1, 'preflight', error)
        next_publish = publish_ordered_completions(ready, completed, next_publish, publish)
        for sig in previous:
            signal.signal(sig, lambda signum, _frame: stop_all(signum))
        while len(completed) < len(scenes) or any(p.poll() is None for p in jobs.values()) or ready:
            broker.check_health()
            while True:
                try: index, line = events.get_nowait()
                except queue.Empty: break
                if line is None:
                    if index in ready or index in completed:
                        continue
                    code = jobs[index].wait()
                    if code and broker.was_preempted(index) and stopping['deadline'] is None:
                        # The elder scene terminated this worker's current
                        # heavy stage to reclaim real GPU memory. Relaunch the
                        # same scene from its durable stage/frame checkpoint.
                        broker.finish_scene(index)
                        broker.clear_preempted(index)
                        display.consume(labels[index], json.dumps({
                            'status':'resuming', 'reason':'checkpoint_handoff'}))
                        try:
                            broker.register_scene(index)
                            process = subprocess.Popen(commands[index], cwd=str(REPO),
                                pass_fds=(workspace[2],) if workspace else (),
                                env={**os.environ, 'REALSG_RESOURCE_BROKER': broker.env_address,
                                     'REALSG_SCENE_ORDER': str(index), 'PYTHONUNBUFFERED': '1'},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                bufsize=1, start_new_session=True)
                        except (OSError, subprocess.SubprocessError) as error:
                            scene_failed(index, 1, 'restart', error)
                        else:
                            jobs[index] = process
                            thread = threading.Thread(target=reader, args=(index, process), daemon=True)
                            thread.start(); threads.append(thread)
                        continue
                    broker.finish_scene(index)
                    if code:
                        if not relaunch_from_checkpoint(index, 'checkpoint_resume'):
                            scene_failed(index, code, 'run')
                    else:
                        ready[index] = (0, {'status': 'complete'})
                else:
                    try:
                        event=json.loads(line)
                        stage=str(event.get('stage','')).split('/')[-1]
                        if event.get('status') in {'complete','reused_verified'} and stage in {'targets','fine_seeds'}:
                            broker.mark_stage_complete(index,stage)
                    except (TypeError,ValueError,json.JSONDecodeError):
                        pass
                    display.consume(labels[index], line)
            next_publish = publish_ordered_completions(ready, completed, next_publish, publish)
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
                active = [i for i in jobs if i not in completed]
                active_count = len(active)
                can_start = next_index < len(scenes) and (not active or (
                    max_active > 1 and len(active) < max_active and broker.can_overlap(active[0])))
                if not active:next_resource_check=0.0
                now = time.monotonic()
                if can_start and now >= next_resource_check:
                    if active_count == 0 or resources_ready(min_memory_gb, min_gpu_gb):
                        if active_count and not broker.consume_overlap(active[0]):
                            time.sleep(poll_seconds)
                            continue
                        index = next_index
                        display.consume(labels[index], json.dumps({'status': 'starting', 'resource_admission': 'dynamic'}))
                        try:
                            broker.register_scene(index)
                            process = subprocess.Popen(commands[index], cwd=str(REPO),
                                pass_fds=(workspace[2],) if workspace else (),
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


def workspace_worker(args):
    # A separate process isolates the per-scene publication environment. Only
    # the coordinator owns the queue lock and the cross-scene resource broker.
    from realsg.local_workspace import run_serial, run_native_serial
    index,fd,work,archive,cap,seed_mib,inp,out,*outputs=args
    if not os.environ.get('REALSG_RESOURCE_BROKER') or os.environ.get('REALSG_SCENE_ORDER')!=index:
        raise RuntimeError('Workspace worker requires a queue coordinator')
    limit=int(cap) or None
    # SIGTERM also reaches the scene launcher through the queue process group.
    # Reap it before unmounting WSL construction data.
    interrupted = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: interrupted.set())
    def run_one(one):
        if interrupted.is_set():return 143
        code=subprocess.call(scene_command(*one[0],max_frames=limit,seed_max_mib=int(seed_mib)),cwd=REPO)
        return 143 if interrupted.is_set() else code
    kwargs=dict(repo=REPO,work_root=Path(work),archive_root=Path(archive),run_one=run_one,
                packaged=packaged_scene,inherited_fd=int(fd))
    scenes=[(Path(inp),Path(out))]
    if os.environ.get('WSL_DISTRO_NAME'):
        return run_serial(scenes,**kwargs,max_frames=limit,queue_outputs=set(map(Path,outputs)))
    return run_native_serial(scenes,**kwargs)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1]==['--workspace-worker']:return workspace_worker(arguments[1:])
    if '--watch' in arguments or any(arg == '--watch-pid' or arg.startswith('--watch-pid=') for arg in arguments):
        from realsg.queue_status import main as watch_main
        return watch_main(arguments)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-workers', type=int, choices=(1, 2, 3), default=1,
                        help='Maximum concurrent GPT parents for automatic fine_seeds (default 1)')
    parser.add_argument('--seed-max-mib', type=int, default=None,
        help='Total request budget in MiB for new fine_seeds (default and maximum 48). Keep native size; JPEG quality floor 80, then drop redundant views.')
    parser.add_argument('--max-frames', type=int, help='Override the per-scene cap (default 1000, minimum argument 2). Adaptive coverage keeps at least 600 frames when available and allowed by the cap. Frozen runs keep their frames.')
    parser.add_argument('--input-cache-root', help='Decoded ARKitScenes/ScanNet/MultiScan cache outside the repository; inherited by every scene')
    from realsg import queue_batch
    queue_batch.add_options(parser)
    parser.add_argument('--local-work-root', help='SSD checkpoint root; native Ubuntu runs without root, WSL retains its ext4 bind workflow')
    parser.add_argument('--archive-root', help='Final product collection; completed SSD builds are archived automatically')
    parser.add_argument('--resume', action='store_true', help='Resume frozen runs; new scans start normally')
    parser.add_argument('--ask-api-key', action='store_true',
                        help='Prompt once for a hidden API key; pass only to this queue and its workers, never save it')
    parser.add_argument('--min-free-memory-gb', type=float, default=2.0)
    parser.add_argument('--min-free-gpu-gb', type=float, default=1.0)
    parser.add_argument('--resource-poll-seconds', type=float, default=15.0)
    parser.add_argument('--queue-mode',choices=['serial','overlap'],default=None,
                        help='serial keeps one scene active; overlap prestarts the successor when targets or fine_seeds starts')
    parser.add_argument('--max-active-scenes',type=int,choices=[1,2],help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.arkit_all:
        try:
            queue_batch.download_all(args)
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
        return 0
    if args.batch:
        if args.max_active_scenes is not None:
            parser.error('Use --queue-mode with --batch')
        if ((args.max_frames is not None and args.max_frames < 2)
                or (args.seed_max_mib is not None and not 1 <= args.seed_max_mib <= 48)
                or min(args.min_free_memory_gb, args.min_free_gpu_gb) < 0 or args.resource_poll_seconds <= 0):
            parser.error('Invalid batch budget or resource limits')
        try:
            expanded = queue_batch.resolve(args)
        except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
        if expanded is None:
            return 0
        # Let the regular monitor discover the same explicit native queue paths.
        if argv is None:
            os.execv(sys.executable, [sys.executable, '-B', str(Path(__file__).resolve()), *expanded])
        return main(expanded)
    if (args.plan_only or args.download_only or args.download or args.data_root is not None
            or args.arkit_groups is not None or args.batch_seed is not None):
        parser.error('Batch options require --batch')
    if args.seed_max_mib is None:
        args.seed_max_mib = 48
    if args.queue_mode is None:
        args.queue_mode = 'serial'
    if args.seed_max_mib < 1:
        parser.error('--seed-max-mib must be a positive integer')
    if args.max_active_scenes is not None:
        old_mode='serial' if args.max_active_scenes==1 else 'overlap'
        if any(a.split('=')[0]=='--queue-mode' for a in arguments) and args.queue_mode!=old_mode:
            parser.error('Conflicting queue modes')
        args.queue_mode=old_mode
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
    previous_workers = os.environ.get('REALSG_SEED_WORKERS')
    os.environ['REALSG_SEED_WORKERS'] = str(args.seed_workers)
    try:
        with api_key_session(args.ask_api_key):
            return dispatch_queue(args, scenes)
    except ValueError as error:
        parser.error(str(error))
    finally:
        if previous_workers is None:
            os.environ.pop('REALSG_SEED_WORKERS', None)
        else:
            os.environ['REALSG_SEED_WORKERS'] = previous_workers


def dispatch_queue(args, scenes):
    """Run either queue mode inside the same temporary credential scope."""
    limit=1 if args.queue_mode=='serial' else 2
    allow_heavy_overlap=False
    print(f'queue: {len(scenes)} scene(s); mode={args.queue_mode}; max active={limit}',flush=True)
    options=dict(force_resume=args.resume,max_frames=args.max_frames,seed_max_mib=args.seed_max_mib,min_memory_gb=args.min_free_memory_gb,
                 min_gpu_gb=args.min_free_gpu_gb,poll_seconds=args.resource_poll_seconds,max_active=limit,
                 allow_heavy_overlap=allow_heavy_overlap)
    if args.local_work_root:
        from realsg.local_workspace import _workspace_lock
        work=Path(args.local_work_root).expanduser().resolve()
        archive=Path(args.archive_root).expanduser().resolve()
        destinations=[o if o.is_relative_to(archive) else archive/o.parent.name/o.name for _,o in scenes]
        if len(set(destinations))!=len(scenes):raise ValueError('Duplicate archive destination')
        work.mkdir(parents=True,exist_ok=True)
        with _workspace_lock(work,None) as lock:
            code=run_staggered(scenes,workspace=(work,archive,lock.fileno()),**options)
    else:
        code=run_staggered(scenes,**options)
    if code == 0:
        message = 'queue: all scenes complete'
    else:
        message = 'queue: checkpoints retained; see per-scene status above; rerun the same command to resume unfinished scenes'
    print(message, flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
