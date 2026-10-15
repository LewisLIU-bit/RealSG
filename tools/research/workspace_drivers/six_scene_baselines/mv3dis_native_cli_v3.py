"""Recover native MV3DIS CLI bookkeeping with fresh per-scene working directories."""
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

WORK = Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin/v20_work')
SOURCE = WORK / 'baseline_sources/MV3DIS-3f1b7023c45c6d08dedbf9db3201e2f0620378c0'
SERVICE = WORK / 'six_scene_runtime/mv3dis_native_cli_v3'
INPUTS = Path('/home/lewisliu/baselines/mv3dis_inputs')
DATASET = Path('/home/lewisliu/baselines/mv3dis_dataset')
POINTS = Path('/home/lewisliu/baselines/mv3dis_points')
OUTPUT = Path('/home/lewisliu/baselines/mv3dis_outputs/native_cli_v3')
MASKS = INPUTS / 'masks_aligned'
NATIVE_PY = '/home/lewisliu/baselines/mv3dis-env/bin/python'
EVAL_PY = '/home/lewisliu/miniconda3/envs/scannet-sg/bin/python'
SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00')
FRAME_COUNTS = (60, 50, 15)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(scene):
    import numpy as np
    import torch
    evaluator = load_module('fixed_scene_eval', WORK.parent / 'scan200_work/evaluate_scan200.py')
    evaluator.verify_evaluator()
    decoder = load_module('native_mv3dis_decoder', SOURCE / 'evaluation/eval_class_agnostic_scannet200.py')
    path = OUTPUT / scene / 'final' / (scene + '.pth')
    before = sha(path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    # All native rows and their native constant confidence are retained, as in the native evaluator.
    rows = saved['ins']
    xyz, gt, gt_rows, gt_hashes = evaluator.ground_truth(scene)
    masks = [decoder.decode_rle(row).astype(bool) for row in rows]
    if any(len(mask) != len(xyz) for mask in masks):
        raise ValueError('Native mask order/count differs from original mesh vertices')
    predictions = {str(i): dict(mask=mask, label_id=3, conf=1.0) for i, mask in enumerate(masks)}
    metrics = evaluator.scannet_eval([predictions], [gt], None, (3,), ('object',), {3: 'object'})
    assert before == sha(path)
    receipt = dict(schema='eviscene.MV3DIS_native_independent_AP.v1', scene=scene, complete=True,
                   metrics={key: float(metrics[key]) for key in ['all_ap_25%', 'all_ap_50%', 'all_ap']},
                   predictions=len(predictions), mesh_vertices=len(xyz),
                   eligible_GT_instances=sum(row['eligible'] for row in gt_rows),
                   native_prediction_sha256=before, native_prediction=str(path), GT_hashes=gt_hashes,
                   evaluator_sha256=sha(WORK.parent / 'scan200_work/evaluate_scan200.py'),
                   original_decoder_sha256=sha(SOURCE / 'evaluation/eval_class_agnostic_scannet200.py'),
                   confidence='Native exported class-agnostic labels have constant 1.0 confidence',
                   mask_filter_or_NMS_added=False, source_mesh_order_unchanged=True,
                   GT_in_construction=False, model_reruns_in_evaluation=0,
                   protocol='class_agnostic_point_mask_0.50_0.90', timestamp_utc=now())
    save(SERVICE / (scene + '_evaluation.json'), receipt)
    print('MV3DIS_NATIVE_AP', scene, receipt['metrics'], flush=True)


def run():
    import torch
    SERVICE.mkdir(parents=True, exist_ok=True)
    lock = (SERVICE / 'service.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (SERVICE / 'frozen_spec.json').exists() or (SERVICE / 'service.exit').exists():
        raise RuntimeError('Prior v3 declaration exists: inspect receipts instead of duplicating')
    prior = WORK / 'six_scene_runtime/mv3dis_core_framekey_v2'
    assert "already exists in 'processed.txt'" in (prior / 'scene0011_00.log').read_text()
    assert not list(Path('/home/lewisliu/baselines/mv3dis_outputs/final').glob('*.pth'))
    key_receipt_path = WORK / 'six_scene_runtime/mv3dis_frame_key_adapter.json'
    key_receipt = json.loads(key_receipt_path.read_text())
    assert key_receipt['complete'] and tuple(row['scene'] for row in key_receipt['rows']) == SCENES
    bindings = []
    for scene, count, key_row in zip(SCENES, FRAME_COUNTS, key_receipt['rows']):
        path = MASKS / '2d_pth_score' / (scene + '.pth')
        assert sha(path) == key_row['adapted_sha256']
        data = torch.load(path, map_location='cpu', weights_only=False)
        images = sorted((INPUTS / scene / 'color').glob('*.jpg'))
        assert len(images) == len(data) == count
        keys = [str(int(path.name[-9:-4])) for path in images]
        assert len(set(keys)) == count and set(keys) == set(data)
        assert all(len(data[key]['masks']) for key in keys)
        bindings.append(dict(scene=scene, frames=count, mask_cache=str(path), mask_sha256=sha(path),
                             masks=sum(len(data[key]['masks']) for key in keys), native_key_coverage_verified=True))
    sources = {str(path.relative_to(SOURCE)): sha(path) for path in sorted(SOURCE.rglob('*.py'))}
    processed = SOURCE / 'processed.txt'
    original_marker = sha(processed) if processed.exists() else None
    spec = dict(schema='eviscene.MV3DIS_native_cli_recovery.v3', created_at_utc=now(),
                source_commit='3f1b7023c45c6d08dedbf9db3201e2f0620378c0', source_files=sources,
                worker_sha256=sha(__file__), key_adapter_receipt_sha256=sha(key_receipt_path), inputs=bindings,
                original_source_processed_marker_sha256=original_marker,
                actual_frontend='Official GroundingDINO+SAM2.1-Hiera-L cache with unchanged masks/conf/score',
                cause='Native CLI writes processed.txt before success; old failed scene markers suppress all future work when cwd is reused.',
                repair='Unmodified CLI runs in a new isolated cwd for each scene, with disjoint outputs. No marker deletion and no math/source edit.',
                original_bookkeeping_preserved=True, frontend_model_calls=0, API_calls=0, training=False,
                GT_in_construction=False, scope='Three fixed ScanNet development anchors; Hypersim not evaluated by this run')
    save(SERVICE / 'frozen_spec.json', spec)
    state = dict(state='running_native_CLI', pid=os.getpid(), scenes=[], started_at_utc=now())
    (SERVICE / 'service.pid').write_text(str(os.getpid()) + '\n')
    def status():
        state['updated_at_utc'] = now()
        save(SERVICE / 'service_status.json', state)
    status()
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONHASHSEED='0')
    try:
        with Path('/home/lewisliu/.cache/partaware-sg/gpu.lock').open('a+') as gpu:
            fcntl.flock(gpu, fcntl.LOCK_EX)
            for binding in bindings:
                scene = binding['scene']
                row = dict(scene=scene, state='native_3D_inference')
                state['scenes'].append(row); status()
                cwd = SERVICE / (scene + '_cwd')
                cwd.mkdir(exist_ok=False)
                target = OUTPUT / scene
                assert not target.exists()
                command = [NATIVE_PY, str(SOURCE / 'mv3dis_main.py'), '--base_dir', str(DATASET),
                           '--scans_dir', str(DATASET), '--points_path', str(POINTS),
                           '--sam2d_path', str(MASKS), '--data2d_path', str(INPUTS),
                           '--scene_id', scene, '--view_freq', '1', '--eval_dir', str(target)]
                with (SERVICE / (scene + '_construction.log')).open('x') as log:
                    result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
                (SERVICE / (scene + '_construction.exit')).write_text(str(result.returncode) + '\n')
                prediction = target / 'final' / (scene + '.pth')
                if result.returncode or not prediction.is_file():
                    row.update(state='failed_native_3D_preserved', exit_code=result.returncode,
                               prediction_present=prediction.is_file())
                    status(); continue
                row.update(state='independent_evaluation', prediction_sha256=sha(prediction)); status()
                with (SERVICE / (scene + '_evaluation.log')).open('x') as log:
                    result = subprocess.run([EVAL_PY, str(Path(__file__).resolve()), '--evaluate', scene],
                                            cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
                (SERVICE / (scene + '_evaluation.exit')).write_text(str(result.returncode) + '\n')
                assert sha(prediction) == row['prediction_sha256']
                assert sha(binding['mask_cache']) == binding['mask_sha256']
                if result.returncode:
                    row.update(state='independent_evaluation_failed', exit_code=result.returncode)
                else:
                    evaluation = json.loads((SERVICE / (scene + '_evaluation.json')).read_text())
                    row.update(state='complete', metrics=evaluation['metrics'], predictions=evaluation['predictions'],
                               evaluation_sha256=sha(SERVICE / (scene + '_evaluation.json')))
                status()
        assert sources == {str(path.relative_to(SOURCE)): sha(path) for path in sorted(SOURCE.rglob('*.py'))}
        assert (sha(processed) if processed.exists() else None) == original_marker
        complete = len(state['scenes']) == 3 and all(row['state'] == 'complete' for row in state['scenes'])
        if complete:
            state['scannet_arithmetic_mean'] = {name: sum(row['metrics'][key] for row in state['scenes']) / 3
                                                for name, key in [('AP25', 'all_ap_25%'), ('AP50', 'all_ap_50%'), ('AP', 'all_ap')]}
        state.update(state='complete' if complete else 'completed_with_failures',
                     official_source_bytes_unchanged=True, original_marker_bytes_unchanged=True,
                     six_scene_comparison_complete=False, frontend_model_calls=0, API_calls=0)
    except Exception as exc:
        state.update(state='failed_preserved', failure=dict(type=type(exc).__name__, message=str(exc)))
        (SERVICE / 'service_traceback.log').write_text(traceback.format_exc())
    finally:
        status()
        success = state['state'] == 'complete'
        (SERVICE / 'service.exit').write_text('0\n' if success else '1\n')
    return 0 if state['state'] == 'complete' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', choices=SCENES)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
    else:
        raise SystemExit(run())
