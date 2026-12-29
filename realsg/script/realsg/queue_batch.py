"""Plan repeated ARKitScenes visits and expand a saved plan into native queue arguments."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import subprocess
import shutil
import fcntl
import tempfile
import zipfile

ASSETS = ('lowres_wide.traj', 'lowres_wide.zip', 'lowres_depth.zip',
          'lowres_wide_intrinsics.zip', 'confidence.zip')
BASE = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw'


def add_options(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--scene', nargs=2, action='append', metavar=('INPUT', 'OUTPUT'))
    group.add_argument('--batch', type=Path, help='Batch JSON file, or a simple name under DATA_ROOT/cache/batches')
    group.add_argument('--arkit-all', action='store_true',
                       help='All ARKitScenes training and validation scans with official trajectories (download only)')
    parser.add_argument('--download-only', action='store_true',
                        help='Download RealSG sensor inputs and exit without building or using the API')
    parser.add_argument('--arkit-groups', type=int, metavar='N',
                        help='Plan N new complete three-scan training visits in --batch')
    parser.add_argument('--data-root', type=Path, help='Root containing inputs/arkitscenes and cache')
    parser.add_argument('--batch-seed', type=int, help='Seed for stable visit selection')
    parser.add_argument('--plan-only', action='store_true', help='Create/inspect plan without building')
    parser.add_argument('--download', action='store_true', help='Fetch missing official sensor inputs before build')


def fetch(url, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch) / path.name
        subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location',
                        '--retry', '5', '--retry-all-errors', '--connect-timeout', '20',
                        '--max-time', '1800', '--output', str(tmp), url], check=True)
        if path.suffix == '.zip':
            with zipfile.ZipFile(tmp) as archive:
                if not archive.namelist() or archive.testzip():
                    raise ValueError('Corrupt ZIP: ' + str(path))
        elif tmp.stat().st_size == 0:
            raise ValueError('Empty file: ' + str(path))
        tmp.replace(path)


def identifiers(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Empty or malformed scan list')
    ids = []
    for row in rows:
        if (not isinstance(row, dict) or row.get('status') not in ('existing', 'queue')
                or not re.fullmatch('[0-9]{8}', str(row.get('scan', '')))):
            raise ValueError('Invalid ARKitScenes scan or status')
        ids.append(str(row['scan']))
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate scan in batch')
    return ids


def select_visits(root, archive, n, seed, batch):
    import numpy as np
    from scipy.spatial.distance import pdist
    from scipy.spatial.transform import Rotation
    from collections import defaultdict

    if n < 1:
        raise ValueError('--arkit-groups must be positive')
    cache = root / 'cache' / 'arkit-plans'
    meta = cache / 'metadata.csv'
    fetch(BASE + '/metadata.csv', meta)
    groups, blocked = defaultdict(set), set()
    with meta.open(encoding='utf-8-sig') as fp:
        for row in csv.DictReader(fp):
            v, s = row['visit_id'], row['video_id']
            if not v.isdigit():
                continue
            if (row['fold'] != 'Training' or row.get('is_in_threedod', 'True') != 'True'
                    or not re.fullmatch('[0-9]{8}', s)):
                blocked.add(v)
            else:
                groups[v].add(s)
    reserved = set()
    for path in batch.parent.glob('*.json'):
        if path == batch:
            continue
        try:
            other = json.loads(path.read_bytes())
        except (ValueError, OSError):
            continue
        if isinstance(other, dict) and other.get('schema') == 'realsg.arkit.batch.v1':
            reserved.update(identifiers(other['scans']))
    visits = sorted(v for v, ids in groups.items() if len(ids) == 3 and v not in blocked
                    and not ids.intersection(reserved) and not any((archive/s).exists() for s in ids))
    if n > len(visits):
        raise ValueError('Not enough unreserved complete visits')
    random.Random(seed).shuffle(visits)
    rows = []
    for v in visits:
        candidate = []
        for s in sorted(groups[v]):
            path = root / 'inputs' / 'arkitscenes' / s / ASSETS[0]
            if not path.is_file():
                path = cache / s / ASSETS[0]
                fetch(f'{BASE}/Training/{s}/{ASSETS[0]}', path)
            poses = np.loadtxt(path)
            if (poses.ndim != 2 or poses.shape[1] != 7 or not 650 <= len(poses) <= 2800
                    or not np.isfinite(poses).all()):
                break
            poses6 = poses[::6]
            span = float(pdist(Rotation.from_rotvec(poses6[:, 1:4]).inv().apply(-poses6[:, 4:7])).max())
            if span < 1.5:
                break
            candidate.append(dict(visit=v, scan=s, status='queue', poses=len(poses), span=round(span, 2)))
        if len(candidate) == 3:
            rows.extend(candidate)
        if len(rows) == 3*n:
            return rows
    raise ValueError('Insufficient visits after trajectory screening. No plan written.')


def available(dest, asset):
    path = dest / asset
    if path.is_file() and path.stat().st_size > 0:
        return True
    folder = dest / path.stem
    return path.suffix == '.zip' and folder.is_dir() and any(folder.iterdir())


def prepare_input(root, s, download, fold='Training'):
    dest = root/'inputs'/'arkitscenes'/s
    if download and not dest.exists():
        if shutil.disk_usage(root).free < 64 * 2**30:
            raise OSError('Less than 64 GiB free. Stopping before the next scan. Keep the download cache.')
        print(f'ARKitScenes download: {s}', flush=True)
        stage = root/'cache'/'arkit-downloads'/s
        for asset in ASSETS:
            fetch(f'{BASE}/{fold}/{s}/{asset}', stage/asset)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise ValueError('Input appeared while downloading: ' + str(dest))
        stage.rename(dest)
    required = ASSETS if download else ASSETS[:4]
    if not all(available(dest, f) for f in required):
        raise ValueError(f'Missing inputs in {dest}. Existing folders are preserved. '
                         'Use --download-only for absent scans.')


def download_all(args):
    if not args.data_root or args.plan_only == args.download_only:
        raise ValueError('--arkit-all requires --data-root and exactly one of --plan-only or --download-only')
    if (args.download or args.arkit_groups is not None or args.resume or args.ask_api_key
            or args.archive_root or args.local_work_root or args.batch_seed is not None):
        raise ValueError('Full sensor download is separate from production options')
    root = args.data_root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError('Mount the data root first')
    meta = root/'cache'/'arkit-plans'/'metadata.csv'
    fetch(BASE + '/metadata.csv', meta)
    scans = {}
    skipped = 0
    with meta.open(encoding='utf-8-sig') as fp:
        for row in csv.DictReader(fp):
            if row['is_in_threedod'] != 'True':
                skipped += 1
                continue
            s, fold = row['video_id'], row['fold']
            if not re.fullmatch('[0-9]{8}', s) or fold not in ('Training', 'Validation') or s in scans:
                raise ValueError('Malformed or duplicate scan in Apple metadata')
            scans[s] = fold
    if not scans:
        raise ValueError('No scans in metadata')
    raw = root/'inputs'/'arkitscenes'
    ready = sum(all(available(raw/s, f) for f in ASSETS) for s in scans)
    print(f'{len(scans)} scans, {ready} already present, {skipped} without trajectory. '
          f'Free space {shutil.disk_usage(root).free/2**30:.1f} GiB. Input root: {raw}', flush=True)
    if args.plan_only:
        return
    with (meta.parent/'all.lock').open('a') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, (s, fold) in enumerate(scans.items(), 1):
            prepare_input(root, s, True, fold)
            if index % 10 == 0 or index == len(scans):
                print(f'Ready {index}/{len(scans)}', flush=True)


def resolve(args):
    if args.download_only and (args.plan_only or args.download or args.ask_api_key):
        raise ValueError('Use --download-only separately from --plan-only, --download and --ask-api-key')
    if args.batch.parent == Path('.') and not args.batch.suffix:
        if not args.data_root or not re.fullmatch('[A-Za-z0-9_-]+', args.batch.name):
            raise ValueError('A short batch name requires --data-root')
        args.batch = args.data_root/'cache'/'batches'/(args.batch.name+'.json')
    batch = args.batch.expanduser().resolve()
    new = not batch.exists()
    if new:
        if args.resume:
            raise ValueError("Resume needs an existing batch file")
        if not (args.data_root and args.archive_root and args.arkit_groups):
            raise ValueError('New --batch requires --data-root, --archive-root and --arkit-groups')
        if batch.suffix != '.json' or not re.fullmatch('[A-Za-z0-9_-]+', batch.stem):
            raise ValueError('Use a simple unique batch name ending in .json')
        root = args.data_root.expanduser().resolve()
        archive = Path(args.archive_root).expanduser().resolve()
        if not root.is_dir() or not archive.is_dir():
            raise ValueError('Mount the data and archive roots first')
        if args.batch_seed is None:
            args.batch_seed = 1223
        rows = select_visits(root, archive, args.arkit_groups, args.batch_seed, batch)
        saved = {}
    else:
        obj = json.loads(batch.read_bytes())
        if isinstance(obj, list):
            if not (args.data_root and args.archive_root and args.local_work_root):
                raise ValueError('Legacy plan requires --data-root, --archive-root, --local-work-root')
            rows, saved = obj, {}
        elif isinstance(obj, dict) and obj.get('schema') == 'realsg.arkit.batch.v1':
            rows, saved = obj['scans'], obj['settings']
            if not isinstance(saved, dict) or set(saved) != {
                'data_root', 'archive_root', 'local_work_root', 'input_cache_root',
                'max_frames', 'seed_max_mib', 'queue_mode'
            }:
                raise ValueError('Incomplete batch settings')
            if any(not isinstance(saved[k], str) or not Path(saved[k]).is_absolute()
                   for k in saved if k.endswith('_root')):
                raise ValueError('Batch paths must be absolute')
            if any(type(saved[k]) is not int for k in ('max_frames', 'seed_max_mib')):
                raise ValueError('Invalid batch limits')
            if args.batch_seed is not None and args.batch_seed != obj.get('seed'):
                raise ValueError('Cannot change the selection seed on a saved batch')
        else:
            raise ValueError('Unrecognized batch file')
        identifiers(rows)
        if args.arkit_groups is not None and args.arkit_groups != len({r['visit'] for r in rows}):
            raise ValueError('Existing plan has different group count. Choose a new filename.')
        for key, value in saved.items():
            if key not in ('data_root','archive_root','local_work_root','input_cache_root',
                           'max_frames','seed_max_mib','queue_mode'):
                raise ValueError('Unknown batch setting')
            supplied = getattr(args, key)
            if key.endswith('_root') and supplied:
                supplied = str(Path(supplied).expanduser().resolve())
            if supplied is not None and supplied != value:
                raise ValueError('Frozen batch setting differs: ' + key)
            setattr(args, key, value)
        root = Path(args.data_root).expanduser().resolve()
        archive = Path(args.archive_root).expanduser().resolve()
    ids = identifiers(rows)
    todo = [s for s, r in zip(ids, rows) if r['status'] == 'queue']
    if not todo or not root.is_dir() or not archive.is_dir():
        raise ValueError('Empty queue or missing disk root')
    work = Path(args.local_work_root or root/'cache'/'runs'/batch.stem).expanduser().resolve()
    decoded = Path(args.input_cache_root or root/'cache'/'decoded').expanduser().resolve()
    settings = dict(data_root=str(root), archive_root=str(archive), local_work_root=str(work),
                    input_cache_root=str(decoded), max_frames=args.max_frames or 1000,
                    seed_max_mib=args.seed_max_mib or 48, queue_mode=args.queue_mode or 'overlap')
    if (settings['queue_mode'] not in ('serial','overlap') or settings['max_frames'] < 2
            or not 1 <= settings['seed_max_mib'] <= 48):
        raise ValueError('Invalid queue mode, frame or seed budget')
    if new:
        if work.exists():
            raise ValueError('Existing workspace: use its saved plan or a new workspace')
        batch.parent.mkdir(parents=True, exist_ok=True)
        with batch.open('x', encoding='utf-8') as fp:
            json.dump(dict(schema='realsg.arkit.batch.v1', settings=settings, scans=rows,
                           seed=args.batch_seed), fp, indent=2)
    print(f'Batch {batch}: {len(todo)} queued scans, {len(rows)-len(todo)} existing', flush=True)
    for r in rows:
        print(r.get('visit', '-'), r['scan'], r['status'], flush=True)
    if args.plan_only:
        return None
    # Never let two native batch coordinators race on the same workspace.
    work.mkdir(parents=True, exist_ok=True)
    with (work/'.workspace.lock').open('a') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Batch workspace is already active') from None
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda s: prepare_input(root, s, args.download or args.download_only), todo))
    if args.download_only:
        print(f"Inputs ready for {len(todo)} scans. No builds started.")
        return None
    expanded = []
    if getattr(args, 'seed_workers', 1) != 1:
        expanded.extend(['--seed-workers', str(args.seed_workers)])
    for key, value in settings.items():
        if key != 'data_root':
            expanded.extend(['--'+key.replace('_','-'), str(value)])
    for key in ('min_free_memory_gb','min_free_gpu_gb','resource_poll_seconds'):
        expanded.extend(['--'+key.replace('_','-'), str(getattr(args, key))])
    for flag in ('resume', 'ask_api_key'):
        if getattr(args, flag):
            expanded.append('--'+flag.replace('_','-'))
    for s in todo:
        expanded.extend(['--scene',str(root/'inputs'/'arkitscenes'/s),str(archive/s)])
    return expanded
