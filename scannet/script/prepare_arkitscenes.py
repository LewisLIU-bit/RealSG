"""Official ARKitScenes RAW adapter. Intrinsic rectification is not pose repair."""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np


def trajectory_matrix(row):
    row = np.asarray(row, dtype=float)
    if row.shape != (7,) or not np.isfinite(row).all(): raise ValueError('Invalid trajectory')
    w2c = np.eye(4)
    w2c[:3, :3] = cv2.Rodrigues(row[1:4])[0]
    w2c[:3, 3] = row[4:7]
    return np.linalg.inv(w2c)


def rectification_maps(source_k, target_k, shape):
    v, u = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    maps = ((u-target_k[0, 2])*source_k[0, 0]/target_k[0, 0]+source_k[0, 2],
            (v-target_k[1, 2])*source_k[1, 1]/target_k[1, 1]+source_k[1, 2])
    return tuple(value.astype(np.float32) for value in maps)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(raw, output, count):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    rows = np.loadtxt(raw/'lowres_wide.traj'); times = rows[:, 0]
    candidates, rejected = [], []
    for depth in sorted((raw/'lowres_depth').glob('*.png')):
        stamp = depth.stem.split('_', 1)[1]; timestamp = float(stamp)
        rgb, confidence = raw/'lowres_wide'/depth.name, raw/'confidence'/depth.name
        intr = raw/'lowres_wide_intrinsics'/(depth.stem+'.pincam')
        index = int(np.argmin(np.abs(times-timestamp))); delta = float(abs(times[index]-timestamp))
        if not all(p.is_file() for p in (rgb, confidence, intr)) or delta > .005:
            rejected.append({'timestamp': stamp, 'pose_delta_seconds': delta}); continue
        candidates.append((timestamp, stamp, rgb, depth, confidence, intr, index, delta))
    candidates.sort()
    if len(candidates) < count or count < 2: raise ValueError('Insufficient synchronized samples')
    selected = [candidates[i] for i in np.rint(np.linspace(0, len(candidates)-1, count)).astype(int)]
    initial = np.loadtxt(candidates[0][5]); w, h = initial[:2].astype(int)
    k = np.array([[initial[2], 0, initial[4]], [0, initial[3], initial[5]], [0, 0, 1.]])
    output.mkdir(parents=True); frames, statistics, tiles = [], [], []
    for i, (timestamp, stamp, rgb_path, depth_path, conf_path, intr_path, index, delta) in enumerate(selected):
        fid = str(i)
        rgb, depth, conf = cv2.imread(str(rgb_path)), cv2.imread(str(depth_path), -1), cv2.imread(str(conf_path), -1)
        values = np.loadtxt(intr_path)
        if tuple(values[:2].astype(int)) != (w, h) or rgb.shape[:2] != (h, w) or depth.shape != (h, w) or depth.dtype != np.uint16 or conf.shape != depth.shape:
            raise ValueError('Unexpected raw camera/depth dimensions')
        source_k = np.array([[values[2], 0, values[4]], [0, values[3], values[5]], [0, 0, 1.]])
        mx, my = rectification_maps(source_k, k, (h, w))
        color = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        z = cv2.remap(depth, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        c = cv2.remap(conf, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        valid_map = (mx >= 0) & (mx <= w-1) & (my >= 0) & (my <= h-1); z[~valid_map] = 0
        names = {'rgb': f'frame-{i:06d}.color.png', 'depth': f'frame-{i:06d}.depth.png', 'pose': f'frame-{i:06d}.pose.txt'}
        for name, image in [('rgb', color), ('depth', z)]:
            if not cv2.imwrite(str(output/names[name]), image): raise IOError(names[name])
        cv2.imwrite(str(output/f'frame-{i:06d}.confidence.png'), c)
        np.savetxt(output/names['pose'], trajectory_matrix(rows[index]), fmt='%.12g')
        np.savez_compressed(output/f'frame-{i:06d}.pixel_mapping.npz', rgb_source_u=mx, rgb_source_v=my,
            depth_source_u=np.rint(mx).astype(np.int16), depth_source_v=np.rint(my).astype(np.int16),
            valid=valid_map, source_k=source_k, target_k=k)
        frames.append({'frame_id': fid, **names, 'source_timestamp': stamp, 'pose_timestamp': float(times[index]),
            'pose_delta_seconds': delta, 'source_rgb': str(rgb_path), 'source_depth': str(depth_path),
            'source_confidence': str(conf_path), 'source_intrinsics': str(intr_path),
            'source_rgb_sha256': sha(rgb_path), 'pixel_mapping': f'frame-{i:06d}.pixel_mapping.npz'})
        valid = depth > 0
        statistics.append({'frame_id': fid, 'source_timestamp': stamp, 'source_valid_depth_fraction': float(valid.mean()),
            'source_low_confidence_fraction_valid': float(np.mean(conf[valid] == 0)),
            'source_high_confidence_fraction_valid': float(np.mean(conf[valid] == 2)),
            'source_depth_m_quantiles': (np.quantile(depth[valid], [.01, .5, .99])/1000).tolist(),
            'rectification_valid_fraction': float(valid_map.mean()), 'source_intrinsics': values.tolist()})
        tile = cv2.resize(rgb, (384, 288), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f'{fid}: {stamp}', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1); tiles.append(tile)
    intrinsic = np.eye(4); intrinsic[:3, :3] = k; matrix = ' '.join(map(str, intrinsic.ravel()))
    (output/'_info.txt').write_text(f'm_colorWidth = {w}\nm_colorHeight = {h}\nm_depthWidth = {w}\nm_depthHeight = {h}\nm_depthShift = 1000\nm_calibrationColorIntrinsic = {matrix}\nm_calibrationDepthIntrinsic = {matrix}\n')
    manifest = {'format': 'scannet_sg_input', 'schema_version': 1, 'dataset': 'arkitscenes', 'scene_id': raw.name,
        'camera_info': '_info.txt', 'length_unit': 'meter', 'pose_convention': 'T_world_from_camera',
        'world_frame': 'arkit_official_scan_world', 'depth_type': 'optical_axis_z', 'depth_encoding': 'uint16',
        'depth_scale': 1000., 'invalid_depth': 0, 'source_sensor': '2020 iPad Pro LiDAR (official RAW lowres)',
        'sampling': {'rule': f'{count} equally spaced indices in timestamp-sorted RGB/depth/confidence/intrinsics intersection with nearest official pose <=5 ms; no output-based selection',
            'requested_count': count, 'eligible_count': len(candidates), 'rejected_count': len(rejected)},
        'calibration': {'method': 'intrinsic-only inverse image warp to first eligible frame K; RGB bilinear, depth/confidence nearest',
            'target_k': k.tolist(), 'depth_samples_resampled': True, 'new_depth_values_synthesized': False, 'poses_optimized': False, 'confidence_filter_applied': False,
            'nearest_depth_pixel_error_bound': '0.5 pixel per axis away from border; no new surfaces'},
        'ground_truth_used': False, 'frames': frames}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (output/'input_diagnostics.json').write_text(json.dumps({'frames': statistics, 'rejected': rejected,
        'trajectory_sha256': sha(raw/'lowres_wide.traj'), 'source_download_receipt': str(raw/'download_receipt.json')}, indent=2)+'\n')
    while len(tiles)%4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(output/'source_rgb_contact_sheet.jpg'), np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]))
    print(json.dumps({'manifest': str(output/'manifest.json'), 'frames': len(frames), 'eligible': len(candidates), 'rejected': len(rejected), 'duration_seconds': selected[-1][0]-selected[0][0]}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--raw', required=True); p.add_argument('--output', required=True); p.add_argument('--frames', type=int, default=24)
    a = p.parse_args(); prepare(a.raw, a.output, a.frames)
