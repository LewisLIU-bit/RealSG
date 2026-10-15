"""GT-free native depth-ray agreement audit; no construction or API calls."""
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import cv2

WORK = Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin/v20_work')
spec = importlib.util.spec_from_file_location('frozen_mc_v1', WORK / 'run_maskclustering_six.py')
v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
OUT = WORK / 'six_scene_runtime/maskclustering_depth_recovery_v2'
OUT.mkdir(exist_ok=True)
assert not (OUT / 'depth_audit.json').exists(), 'Audit already exists; inspect it instead of overwriting'
assert (v1.SERVICE / 'service.exit').read_text().strip() == '1'
sys.path.insert(0, str(v1.REPO / 'scannet/script'))
sys.path.insert(0, str(WORK / 'independent_entity_frontend'))
from partaware.geometry import load_capture
from entity_cache import verified_file
with Path('/home/lewisliu/.cache/partaware-sg/gpu.lock').open('a+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    v1.load_ballquery()
    sys.path.insert(0, str(v1.SOURCE))
    from utils.mask_backprojection import DEPTH_TRUNC, backproject, get_depth_mask
    import open3d as o3d
    rows = []
    for scene in v1.SCENES:
        index_path = v1.cache_index(scene)
        index = json.loads(index_path.read_text())
        capture = json.loads(verified_file(index['capture']).read_text())
        manifest = verified_file(capture['manifest'])
        data, jobs, kd, kc, scale = load_capture(manifest)
        frames = []
        for job in jobs:
            depth = (cv2.imread(str(job['depth']), cv2.IMREAD_UNCHANGED) / scale).astype(np.float32)
            native_mask = get_depth_mask(depth).cpu().numpy().reshape(depth.shape)
            assert np.array_equal(native_mask, (depth > 0) & (depth < DEPTH_TRUNC))
            h, w = depth.shape
            intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, kd[0,0], kd[1,1], kd[0,2], kd[1,2])
            raw = np.asarray(backproject(depth, intrinsic, np.eye(4)).points)
            gated = np.where(native_mask, depth, 0).astype(np.float32)
            fixed = np.asarray(backproject(gated, intrinsic, np.eye(4)).points)
            assert len(fixed) == native_mask.sum()
            yy, xx = np.nonzero(native_mask)
            z = depth[native_mask].astype(np.float64)
            expected = np.column_stack(((xx-kd[0,2])*z/kd[0,0], (yy-kd[1,2])*z/kd[1,1], z))
            error = float(np.max(np.abs(fixed-expected))) if len(fixed) else 0.
            assert error < 1e-10
            unchanged = depth.tobytes() == gated.tobytes()
            if unchanged:
                assert np.array_equal(raw, fixed)
            frames.append(dict(frame_id=job['frame_id'], depth_sha256=v1.sha(job['depth']),
                raw_points=len(raw), native_valid_rays=int(native_mask.sum()), gated_points=len(fixed),
                original_ray_mismatch=bool(len(raw) != native_mask.sum()), input_bytes_unchanged_by_gate=unchanged,
                changed_pixels=int(np.count_nonzero(depth != gated)), max_analytic_ray_error=error))
        rows.append(dict(scene=scene, frames=frames, manifest_sha256=v1.sha(manifest),
            cache_index_sha256=v1.sha(index_path), all_depth_arrays_unchanged_by_gate=all(r['input_bytes_unchanged_by_gate'] for r in frames),
            original_mismatched_frames=sum(r['original_ray_mismatch'] for r in frames)))
    receipt = dict(complete=True, created_at_utc=v1.now(), native_DEPTH_TRUNC=DEPTH_TRUNC,
        cause='Open3D float depth backprojection retains positive rays outside the native mask depth<20 domain',
        repair='Uniformly zero only rays excluded by the original native depth mask before native Open3D projection',
        raw_input_files_modified=False, GT_read=False, model_or_API_calls=0,
        audit_source_sha256=v1.sha(__file__), frozen_worker_sha256=v1.sha(WORK/'run_maskclustering_six.py'), rows=rows)
    v1.save(OUT / 'depth_audit.json', receipt)
    print(json.dumps({r['scene']: dict(mismatches=r['original_mismatched_frames'], unchanged=r['all_depth_arrays_unchanged_by_gate']) for r in rows}), flush=True)
