"""Unmodified MaskClustering graph pipeline with signed CropFormer caches and native CUDA BallQuery."""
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
import types

WORK = Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin/v20_work')
REPO = Path('/home/lewisliu/PartAware-SG')
SOURCE = WORK / 'baseline_sources/MaskClustering-eb2d41c2267cde21966f4340c37b8cf94b05c23c'
SERVICE = WORK / 'six_scene_runtime/maskclustering_native_graph_v1'
PY = '/home/lewisliu/baselines/mv3dis-env/bin/python'
EVAL_PY = '/home/lewisliu/miniconda3/envs/scannet-sg/bin/python'
SCANS = ('scene0011_00', 'scene0015_00', 'scene0019_00')
HYPERSIM = ('ai_005_001', 'ai_008_005', 'ai_010_003')
SCENES = SCANS + HYPERSIM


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


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def cache_index(scene):
    if scene in SCANS:
        spec = json.loads((WORK / 'independent_entity_frontend/fullshape_v2_service_run/service_spec.json').read_text())
        row = next(row for row in spec['entries'] if row['scene'] == scene)
        return Path(row['cache_directory']) / 'cache_index.json'
    return WORK / 'six_scene_runtime/cropformer_new_hypersim/cache' / scene / 'cache_index.json'


def load_ballquery():
    import torch
    proof = json.loads((WORK / 'six_scene_runtime/maskclustering_ballquery_ninja_recovery/build_receipt.json').read_text())
    assert proof['complete'] and proof['strict_native_neighbor_order_and_padding_verified']
    binary = Path(proof['binary_path'])
    assert sha(binary) == proof['binary_sha256']
    native = module('eviscene_official_ballquery_88e182f', binary)
    def forward(p1, p2, lengths1=None, lengths2=None, K=500, radius=.2, return_nn=True):
        if return_nn or p1.requires_grad or p2.requires_grad:
            raise ValueError('This baseline only uses the native no-grad return_nn=False forward')
        assert p1.dtype == p2.dtype == torch.float32
        assert lengths1.dtype == lengths2.dtype == torch.int64
        idx, dists = native.ball_query(p1.contiguous(), p2.contiguous(), lengths1.contiguous(), lengths2.contiguous(), K, radius, False)
        return dists, idx, None
    root = types.ModuleType('pytorch3d'); root.__path__ = []
    ops = types.ModuleType('pytorch3d.ops'); ops.ball_query = forward
    root.ops = ops
    sys.modules['pytorch3d'] = root; sys.modules['pytorch3d.ops'] = ops
    return proof


def build(scene):
    import cv2
    import numpy as np
    import open3d as o3d
    import torch
    sys.path.insert(0, str(WORK / 'independent_entity_frontend'))
    sys.path.insert(0, str(REPO / 'scannet/script'))
    from entity_cache_v2 import read_cache
    from entity_cache import verified_file
    from partaware.geometry import load_capture
    index_path = cache_index(scene)
    index = json.loads(index_path.read_text())
    assert index['complete'] and index['capture_scope'] == 'all_original_frames'
    capture_record = index['capture']
    capture_path = verified_file(capture_record)
    capture = json.loads(capture_path.read_text())
    manifest = verified_file(capture['manifest'])
    data, jobs, kd, kc, scale = load_capture(manifest)
    if scene in HYPERSIM:
        assert 'ground_truth_source' not in data
    assert data['scene_id'] == scene
    assert [row['frame_id'] for row in index['frames']] == [job['frame_id'] for job in jobs]
    out = SERVICE / scene
    masks_dir = out / 'aligned_native_masks'; masks_dir.mkdir()
    records = []
    for i, (cache, job) in enumerate(zip(index['frames'], jobs)):
        arrays, receipt = read_cache(verified_file(cache['receipt']), expected_model_signature=index['model_record']['model_signature'])
        assert sha(job['rgb']) == receipt['original_rgb']['sha256']
        depth = cv2.imread(str(job['depth']), cv2.IMREAD_UNCHANGED)
        h, w = depth.shape
        rh, rw = receipt['image_shape']
        # Author mask_predict.py defaults: score>=.5; original-pixel area>=400; ascending score ownership.
        chosen = np.flatnonzero(arrays['scores'] >= .5)
        order = np.argsort(arrays['scores'][chosen], kind='stable')
        original = np.zeros((rh, rw), np.uint16)
        count = 0
        for k in chosen[order]:
            if arrays['masks'][k].sum() < 400:
                continue
            count += 1
            original[arrays['masks'][k]] = count
        yy, xx = np.mgrid[:h, :w]
        ur = (xx - kd[0, 2]) * kc[0, 0] / kd[0, 0] + kc[0, 2]
        vr = (yy - kd[1, 2]) * kc[1, 1] / kd[1, 1] + kc[1, 2]
        aligned = cv2.remap(original, ur.astype(np.float32), vr.astype(np.float32), cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        path = masks_dir / (str(i) + '.png')
        assert cv2.imwrite(str(path), aligned)
        records.append(dict(frame_id=job['frame_id'], cached_entity_receipt_sha256=sha(cache['receipt']['path']),
                            original_rgb_sha256=sha(job['rgb']), depth_sha256=sha(job['depth']), pose_sha256=sha(job['pose']),
                            masks_after_native_gates=count, aligned_mask_sha256=sha(path)))
        del arrays, original
    if scene in SCANS:
        cloud = Path('/home/lewisliu/datasets/scannet/scans') / scene / (scene + '_vh_clean_2.ply')
        points = np.asarray(o3d.io.read_point_cloud(str(cloud)).points)
        geometry = dict(kind='Original unlabeled ScanNet reconstructed mesh vertices', source=str(cloud), sha256=sha(cloud))
    else:
        cloud = WORK / 'six_scene_runtime/esam' / scene / 'observed_domain.npz'
        with np.load(cloud) as saved:
            points = saved['xyz'].copy()
        geometry = dict(kind='GT-free RGB-D observed stride2, 1cm voxel-mean cloud; no full hidden mesh', source=str(cloud), sha256=sha(cloud))
    assert len(points) and np.isfinite(points).all()
    class Dataset:
        seq_name = scene
        object_dict_dir = str(out / 'object')
        def get_scene_points(self):
            return points
        def get_frame_list(self, stride):
            assert stride == 1
            return list(range(len(jobs)))
        def get_intrinsics(self, frame_id):
            depth = cv2.imread(str(jobs[frame_id]['depth']), cv2.IMREAD_UNCHANGED)
            h, w = depth.shape
            return o3d.camera.PinholeCameraIntrinsic(w, h, kd[0, 0], kd[1, 1], kd[0, 2], kd[1, 2])
        def get_extrinsic(self, frame_id):
            return np.loadtxt(jobs[frame_id]['pose'])
        def get_depth(self, frame_id):
            return (cv2.imread(str(jobs[frame_id]['depth']), cv2.IMREAD_UNCHANGED) / scale).astype(np.float32)
        def get_segmentation(self, frame_id, align_with_depth=False):
            return cv2.imread(str(masks_dir / (str(frame_id) + '.png')), cv2.IMREAD_UNCHANGED)
    proof = load_ballquery()
    sys.path.insert(0, str(SOURCE))
    from graph.construction import mask_graph_construction
    from graph.iterative_clustering import iterative_clustering
    from utils.post_process import post_process
    config = json.loads((SOURCE / 'configs/scannet.json').read_text())
    args = argparse.Namespace(**config)
    args.step = 1; args.debug = False; args.seq_name = scene; args.config = 'fixed_shared_cropformer'
    dataset = Dataset()
    with torch.no_grad():
        nodes, thresholds, mask_points, point_frames = mask_graph_construction(args, points, dataset.get_frame_list(1), dataset)
        objects = iterative_clustering(nodes, thresholds, args.view_consensus_threshold, False)
        post_process(dataset, objects, mask_points, points, point_frames, list(range(len(jobs))), args)
    output = out / 'data/prediction/fixed_shared_cropformer_class_agnostic' / (scene + '.npz')
    assert output.is_file()
    save(out / 'construction_completion.json', dict(complete=True, scene=scene, frames=len(jobs), source_index_sha256=sha(index_path),
         model_signature=index['model_record']['model_signature'], geometry=geometry, input_manifest_sha256=sha(manifest),
         GT_in_construction=False, mask_gates={'score_at_least': .5, 'original_pixel_area_at_least': 400},
         original_maskclustering_thresholds=config, sampling='All fixed preselected frames, step1; explicit sparse-input adaptation',
         actual_pytorch3d_CUDA_binary_sha256=proof['binary_sha256'], records=records,
         output=str(output), output_sha256=sha(output), name='Native MaskClustering graph with signed CropFormer v2 cached frontend',
         full_official_paper_reproduction=False, no_new_frontend_inference=True, API_calls=0, new_training=False))


def evaluate(scene):
    import numpy as np
    out = SERVICE / scene
    completion = json.loads((out / 'construction_completion.json').read_text())
    path = Path(completion['output']); assert sha(path) == completion['output_sha256']
    with np.load(path) as saved:
        masks, scores = saved['pred_masks'].copy().T.astype(bool), saved['pred_score'].copy()
    assert len(masks) == len(scores)
    if scene in SCANS:
        ev = module('fixed_point_eval', WORK.parent / 'scan200_work/evaluate_scan200.py'); ev.verify_evaluator()
        xyz, gt, gt_rows, gt_hashes = ev.ground_truth(scene)
        assert masks.shape[1] == len(xyz)
        predictions = {str(i): dict(mask=mask, label_id=3, conf=float(score)) for i, (mask, score) in enumerate(zip(masks, scores))}
        result = ev.scannet_eval([predictions], [gt], None, (3,), ('object',), {3: 'object'})
        metrics = {name: float(result[key]) for name, key in [('AP25', 'all_ap_25%'), ('AP50', 'all_ap_50%'), ('AP', 'all_ap')]}
        proof = dict(GT_hashes=gt_hashes, eligible_GT=sum(row['eligible'] for row in gt_rows), protocol='class_agnostic_point_mask_0.50_0.90')
    else:
        reference = json.loads((WORK / 'six_scene_runtime/esam' / scene / 'independent_evaluation.json').read_text())
        # Reuse identical independently materialized official GT boxes, after source hashes were fixed by ESAM evaluation.
        sys.path.insert(0, str(REPO / 'scannet/script'))
        from evaluate_hypersim import box_overlap, average_precision
        domain = Path(completion['geometry']['source']); assert sha(domain) == completion['geometry']['sha256']
        with np.load(domain) as saved:
            xyz = saved['xyz']
        assert masks.shape[1] == len(xyz)
        boxes = [(xyz[mask].min(0), xyz[mask].max(0)) if mask.any() else (np.zeros(3), np.zeros(3)) for mask in masks]
        gt_rows = reference['ground_truth_objects']
        matrix = np.array([[box_overlap(np.asarray(gt['bounds']), bounds)[0] for gt in gt_rows] for bounds in boxes]).reshape(len(boxes), len(gt_rows))
        metrics = {name: average_precision(matrix, scores, threshold, strict=False) for name, threshold in [('AP25', .25), ('AP50', .5)]}
        metrics['AP'] = float(np.mean([average_precision(matrix, scores, threshold, strict=False) for threshold in np.arange(.5, 1, .05)]))
        proof = dict(eligible_GT=len(gt_rows), independent_GT_source_sha256=sha(WORK / 'six_scene_runtime/esam' / scene / 'independent_evaluation.json'),
                     protocol='strict_geometry_box_0.50_0.95', box_source='Bounds of native predicted measured masks; no learned/amodal box head')
    assert sha(path) == completion['output_sha256']
    save(out / 'evaluation.json', dict(complete=True, scene=scene, metrics=metrics, predictions=len(scores),
         protocol=proof, independent_evaluation=True, prediction_sha256=sha(path), GT_in_construction=False,
         original_source_byte_unchanged=True, full_official_paper_reproduction=False))
    print('MASKCLUSTERING_FIXED_AP', scene, metrics, flush=True)


def run():
    SERVICE.mkdir(parents=True, exist_ok=True)
    lock = (SERVICE / 'service.lock').open('a+'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (SERVICE / 'service_spec.json').exists():
        raise RuntimeError('Existing source declaration: do not duplicate')
    sources = {str(path.relative_to(SOURCE)): sha(path) for path in sorted(SOURCE.rglob('*.py'))}
    bindings = {scene: sha(cache_index(scene)) for scene in SCENES}
    spec = dict(schema='eviscene.maskclustering_six_scene.v1', sources=sources, indexes=bindings,
                worker_sha256=sha(__file__), variant='Official graph/code and native CUDA BallQuery; common existing fullshape-v2 CropFormer caches',
                checkpoint_scope='Existing actual full CropFormer checkpoint; no claim of matching the older MaskClustering paper-specific checkpoint',
                native_geometric_parameters_unchanged=True, all_fixed_selected_frames=True,
                all_six_scoped_before_execution=True, full_official_paper_reproduction=False,
                GPT_API_calls=0, training=False, created_at_utc=now())
    save(SERVICE / 'service_spec.json', spec)
    state = dict(state='running', pid=os.getpid(), scenes=[], started_at_utc=now())
    (SERVICE / 'service.pid').write_text(str(os.getpid()) + '\n')
    def status():
        state['updated_at_utc'] = now(); save(SERVICE / 'service_status.json', state)
    status()
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    try:
        for scene in SCENES:
            out = SERVICE / scene; out.mkdir()
            row = dict(scene=scene, state='waiting_for_GPU'); state['scenes'].append(row); status()
            with Path('/home/lewisliu/.cache/partaware-sg/gpu.lock').open('a+') as gpu:
                fcntl.flock(gpu, fcntl.LOCK_EX)
                row['state'] = 'native_graph_inference'; status()
                with (out / 'construction.log').open('x') as log:
                    result = subprocess.run([PY, str(Path(__file__).resolve()), '--build', scene], cwd=out, env=env,
                                            stdout=log, stderr=subprocess.STDOUT)
            (out / 'construction.exit').write_text(str(result.returncode) + '\n')
            if result.returncode:
                row.update(state='failed_preserved_no_retry', exit_code=result.returncode); status(); continue
            row['state'] = 'independent_evaluation'; status()
            with (out / 'evaluation.log').open('x') as log:
                result = subprocess.run([EVAL_PY, str(Path(__file__).resolve()), '--evaluate', scene], cwd=out, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            (out / 'evaluation.exit').write_text(str(result.returncode) + '\n')
            if result.returncode:
                row.update(state='evaluation_failed', exit_code=result.returncode)
            else:
                evaluation = json.loads((out / 'evaluation.json').read_text())
                row.update(state='complete', metrics=evaluation['metrics'], predictions=evaluation['predictions'], evaluation_sha256=sha(out / 'evaluation.json'))
            status()
        assert sources == {str(path.relative_to(SOURCE)): sha(path) for path in sorted(SOURCE.rglob('*.py'))}
        complete = len(state['scenes']) == 6 and all(row['state'] == 'complete' for row in state['scenes'])
        state['state'] = 'complete' if complete else 'completed_with_failures'
        if complete:
            for name, selected in [('scannet', SCANS), ('hypersim', HYPERSIM), ('six_scene_composite', SCENES)]:
                state[name + '_mean'] = {metric: sum(row['metrics'][metric] for row in state['scenes'] if row['scene'] in selected) / len(selected)
                                        for metric in ['AP25', 'AP50', 'AP']}
        state.update(source_unchanged=True, training=False, new_API_calls=0, full_official_paper_reproduction=False)
    except Exception as exc:
        state.update(state='failed_preserved', failure=dict(type=type(exc).__name__, message=str(exc)))
        (SERVICE / 'traceback.log').write_text(traceback.format_exc())
    finally:
        status(); (SERVICE / 'service.exit').write_text('0\n' if state['state'] == 'complete' else '1\n')
    return 0 if state['state'] == 'complete' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', choices=SCENES)
    parser.add_argument('--evaluate', choices=SCENES)
    args = parser.parse_args()
    if args.build:
        build(args.build)
    elif args.evaluate:
        evaluate(args.evaluate)
    else:
        raise SystemExit(run())
