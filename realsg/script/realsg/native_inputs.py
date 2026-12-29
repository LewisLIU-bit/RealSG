"""Native ARKitScenes, ScanNet SENS, MultiScan and Princeton ReScan inputs.

Only sensor data/calibration/poses are read. Labels, meshes and alignment files
are never used. Decoded inputs and recovery records live outside the repository.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
import zipfile
import zlib
import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ADAPTER_REVISION = 1

def event(status, **values):
    print(json.dumps({"stage": "input_adaptation", "status": status, **values}), flush=True)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)

def detect(path):
    """Return native kind/source; prepared formats always take precedence."""
    from .scan_input import resolve_scan_root
    path = Path(path).expanduser().resolve(strict=True)
    if path.is_file():
        if path.suffix == ".sens":
            return "scannet", path
        if path.suffix == ".h264":
            from .rescan import sources
            return "rescan", sources(path)[0]
        raise ValueError("Expected ScanNet .sens or Princeton ReScan .h264")
    resolved = resolve_scan_root(path)
    if ((resolved / "_info.txt").is_file() or (resolved / "calibration.json").is_file()
            or (resolved / "exported/color").is_dir()):
        return "prepared", resolved
    if (path / "lowres_wide.traj").is_file():
        return "arkitscenes", path
    sens = sorted(path.glob("*.sens"))
    multi = [p for p in path.glob("*.json") if p.with_suffix(".jsonl").is_file()
             and p.with_suffix(".mp4").is_file() and p.with_suffix(".depth.zlib").is_file()]
    if len(sens) == 1 and not multi:
        return "scannet", sens[0]
    if len(multi) == 1 and not sens:
        return "multiscan", multi[0]
    raise ValueError("Unrecognized or ambiguous input. Expected calibrated RGB-D, one ScanNet .sens, "
                     "ARKitScenes lowres_wide.traj plus sensor folders/ZIPs, or MultiScan JSON/JSONL/MP4/depth.zlib")

def source_files(kind, source):
    if kind == "rescan":
        from .rescan import sources
        return list(sources(source))
    if kind == "scannet":
        return [source]
    if kind == "multiscan":
        return [source.with_suffix("." + ext) for ext in ("json", "jsonl", "mp4", "depth.zlib")]
    result = [source / "lowres_wide.traj"]
    for name in ("lowres_wide", "lowres_depth", "lowres_wide_intrinsics", "confidence"):
        folder, archive = source / name, source / (name + ".zip")
        if folder.is_dir():
            result.extend(sorted(p for p in folder.rglob("*") if p.is_file()))
        elif archive.is_file():
            result.append(archive)
        elif name != "confidence":
            raise FileNotFoundError("Missing ARKitScenes asset: " + str(folder))
    return result

def valid_pose(pose):
    return (pose.shape == (4, 4) and np.isfinite(pose).all()
            and np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
            and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=2e-3)
            and abs(np.linalg.det(pose[:3, :3]) - 1) < 2e-3)

def intrinsic(k):
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Invalid pinhole intrinsics")
    if not np.allclose(k[2], [0, 0, 1]) or not np.allclose([k[0, 1], k[1, 0]], 0):
        raise ValueError("Unsupported skew/projective intrinsics")
    return k

def write_info(output, color_size, depth_size, kc, kd, scale, sensor):
    intrinsic(kc); intrinsic(kd)
    def matrix(k):
        m = np.eye(4); m[:3, :3] = k
        return " ".join(map(str, m.ravel()))
    identity = matrix(np.eye(3))
    cw, ch = color_size; dw, dh = depth_size
    if min(cw, ch, dw, dh) < 1 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid camera dimensions or depth scale")
    info = (f"m_sensorName = {sensor}\nm_colorWidth = {cw}\nm_colorHeight = {ch}\n"
            f"m_depthWidth = {dw}\nm_depthHeight = {dh}\nm_depthShift = {scale}\n"
            f"m_calibrationColorIntrinsic = {matrix(kc)}\nm_calibrationDepthIntrinsic = {matrix(kd)}\n"
            f"m_calibrationColorExtrinsic = {identity}\nm_calibrationDepthExtrinsic = {identity}\n")
    (output / "_info.txt").write_text(info)

def write_frame(output, index, rgb, depth, pose, confidence=None):
    if not valid_pose(pose):
        raise ValueError("Non-rigid camera-to-world pose: " + str(index))
    stem = f"frame-{index:06d}"
    for suffix, data in (("color.png", rgb), ("depth.png", depth), ("confidence.png", confidence)):
        if data is not None and not cv2.imwrite(str(output / (stem + "." + suffix)), data):
            raise OSError("Image write failed: " + stem)
    np.savetxt(output / (stem + ".pose.txt"), pose, fmt="%.12g")

def progress(done, total):
    if done % 25 == 0 or done == total:
        event("running", completed=done, total=total, percent=round(done * 100 / total, 1))

def unpack_arkit(source, scratch):
    """Read extracted assets or ZIPs without writing into the user's RAW folder."""
    scratch.mkdir(parents=True, exist_ok=True)
    for name in ("lowres_wide", "lowres_depth", "lowres_wide_intrinsics", "confidence"):
        folder = source / name
        if folder.is_dir():
            shutil.copytree(folder, scratch / name)
        elif (source / (name + ".zip")).is_file():
            with zipfile.ZipFile(source / (name + ".zip")) as archive:
                bad = archive.testzip()
                if bad:
                    raise ValueError("ARKitScenes ZIP CRC failed: " + bad)
                for item in archive.infolist():
                    relative = Path(item.filename)
                    destination = scratch / relative
                    if (relative.is_absolute() or ".." in relative.parts
                            or not relative.parts or relative.parts[0] != name
                            or not destination.resolve().is_relative_to(scratch.resolve())):
                        raise ValueError("Unexpected ARKitScenes ZIP member: " + item.filename)
                    if item.is_dir():
                        destination.mkdir(parents=True, exist_ok=True)
                    else:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(item) as src, destination.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
    shutil.copyfile(source / "lowres_wide.traj", scratch / "lowres_wide.traj")
    return scratch

def decode_arkit(source, output, scratch):
    names = ("lowres_wide", "lowres_depth", "lowres_wide_intrinsics")
    extracted = all((source / name).is_dir() for name in names)
    confidence_zip_only = (source / "confidence.zip").is_file() and not (source / "confidence").is_dir()
    raw = source if extracted and not confidence_zip_only else unpack_arkit(source, scratch)
    rows = np.atleast_2d(np.loadtxt(raw / "lowres_wide.traj"))
    if rows.shape[1] != 7 or not np.isfinite(rows).all():
        raise ValueError("Invalid ARKitScenes trajectory")
    rows = rows[np.argsort(rows[:, 0])]
    times = rows[:, 0]
    selected = []; rejected = 0
    for depth in sorted((raw / "lowres_depth").glob("*.png")):
        stamp = float(depth.stem.split("_", 1)[1])
        rgb = raw / "lowres_wide" / depth.name
        intr = raw / "lowres_wide_intrinsics" / (depth.stem + ".pincam")
        # Official loader permits adjacent rounded millisecond intrinsic names.
        if not intr.is_file():
            prefix = depth.stem.split("_", 1)[0]
            alternatives = [raw / "lowres_wide_intrinsics" / f"{prefix}_{stamp+d:.3f}.pincam"
                            for d in (-.001, .001)]
            intr = next((p for p in alternatives if p.is_file()), intr)
        index = int(np.argmin(abs(times - stamp)))
        if not rgb.is_file() or not intr.is_file() or abs(times[index] - stamp) > .005:
            rejected += 1; continue
        selected.append((stamp, rgb, depth, intr, index))
    selected.sort()
    if len(selected) < 2:
        raise ValueError("Fewer than two synchronized ARKitScenes samples")
    vals = np.loadtxt(selected[0][3])
    if vals.shape != (6,):
        raise ValueError("Invalid ARKitScenes .pincam")
    w, h = vals[:2].astype(int)
    k0 = intrinsic(np.array([[vals[2], 0, vals[4]], [0, vals[3], vals[5]], [0, 0, 1.]]))
    v, u = np.mgrid[:h, :w].astype(np.float32)
    for i, (stamp, rp, dp, ip, index) in enumerate(selected):
        rgb = cv2.imread(str(rp)); depth = cv2.imread(str(dp), -1); values = np.loadtxt(ip)
        if (values.shape != (6,) or not np.isfinite(values).all() or min(values[2:4]) <= 0
                or tuple(values[:2].astype(int)) != (w, h) or rgb is None or depth is None
                or rgb.shape != (h, w, 3) or depth.shape != (h, w) or depth.dtype != np.uint16):
            raise ValueError("Unsupported ARKitScenes RGB-D/intrinsic dimensions")
        mx = ((u-k0[0, 2])*values[2]/k0[0, 0]+values[4]).astype(np.float32)
        my = ((v-k0[1, 2])*values[3]/k0[1, 1]+values[5]).astype(np.float32)
        color = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        z = cv2.remap(depth, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        z[(mx < 0) | (mx > w-1) | (my < 0) | (my > h-1)] = 0
        cp = raw / "confidence" / dp.name
        conf = cv2.imread(str(cp), -1) if cp.is_file() else None
        if conf is not None:
            if conf.shape != (h, w):
                raise ValueError("ARKitScenes confidence dimensions differ")
            conf = cv2.remap(conf, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        w2c = np.eye(4); w2c[:3, :3] = cv2.Rodrigues(rows[index, 1:4])[0]; w2c[:3, 3] = rows[index, 4:7]
        write_frame(output, i, color, z, np.linalg.inv(w2c), conf)
        progress(i+1, len(selected))
    write_info(output, (w, h), (w, h), k0, k0, 1000., "ARKitScenes RAW")
    return {"frames": len(selected), "rejected": rejected, "world_frame": "arkit_official_scan_world",
            "rectification": "first eligible intrinsics; RGB bilinear; depth/confidence nearest; pose tolerance 5ms"}

def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated ScanNet SENS stream")
    return data

def decode_scannet(source, output, scratch):
    """Streaming SENS v4 decoder following ScanNet's public SensorData format."""
    def unpack(stream, fmt):
        return struct.unpack(fmt, read_exact(stream, struct.calcsize(fmt)))
    with source.open("rb") as stream:
        if unpack(stream, "<I")[0] != 4:
            raise ValueError("Only ScanNet SENS v4 is supported")
        length = unpack(stream, "<Q")[0]
        if length > 1024 * 1024:
            raise ValueError("Invalid SENS sensor-name length")
        read_exact(stream, length)
        kc, ec, kd, ed = [np.frombuffer(read_exact(stream, 64), "<f4").reshape(4, 4) for _ in range(4)]
        color_type, depth_type, cw, ch, dw, dh, scale, count = unpack(stream, "<iiIIIIfQ")
        if color_type not in (0, 1, 2) or depth_type not in (0, 1):
            raise ValueError("Unsupported SENS compression (OCCI requires the official decoder)")
        if not np.allclose(ec, np.eye(4)) or not np.allclose(ed, np.eye(4)):
            raise ValueError("Non-identity SENS extrinsics need explicit RGB/depth registration")
        write_info(output, (cw, ch), (dw, dh), kc[:3, :3], kd[:3, :3], scale, "ScanNet SENS v4")
        valid = 0
        for i in range(count):
            pose = np.frombuffer(read_exact(stream, 64), "<f4").reshape(4, 4)
            tc, td, color_bytes, depth_bytes = unpack(stream, "<QQQQ")
            if color_bytes > 256 * 1024**2 or depth_bytes > 256 * 1024**2:
                raise ValueError("Invalid SENS frame payload size")
            color = read_exact(stream, color_bytes); compressed = read_exact(stream, depth_bytes)
            if not valid_pose(pose):
                progress(i+1, count); continue
            rgb = (np.frombuffer(color, np.uint8).reshape(ch, cw, 3)[:, :, ::-1]
                   if color_type == 0 else cv2.imdecode(np.frombuffer(color, np.uint8), cv2.IMREAD_COLOR))
            decoded = zlib.decompress(compressed) if depth_type == 1 else compressed
            if len(decoded) != dw * dh * 2:
                raise ValueError("SENS decoded depth size differs from metadata")
            depth = np.frombuffer(decoded, "<u2").reshape(dh, dw)
            if rgb is None or rgb.shape != (ch, cw, 3):
                raise ValueError("SENS decoded RGB size differs from metadata")
            write_frame(output, i, rgb, depth, pose)
            valid += 1; progress(i+1, count)
    if valid < 2:
        raise ValueError("Fewer than two valid ScanNet poses")
    return {"frames": valid, "rejected": count-valid, "world_frame": "scannet_sensor_world",
            "rectification": "none; sensor calibration and camera-to-world poses preserved"}

def inflate(source, target, expected):
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    total = 0
    with source.open("rb") as src, target.open("wb") as dst:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            while block:
                chunk = decoder.decompress(block, 8 * 1024 * 1024)
                total += len(chunk)
                if total > expected:
                    raise ValueError("MultiScan depth exceeds declared frame count")
                dst.write(chunk)
                block = decoder.unconsumed_tail
        tail = decoder.flush(); total += len(tail); dst.write(tail)
    if total != expected or not decoder.eof or decoder.unused_data:
        raise ValueError("Truncated or inconsistent MultiScan raw-deflate stream")

def decode_multiscan(source, output, scratch):
    meta = json.loads(source.read_text())
    poses = [json.loads(line) for line in source.with_suffix(".jsonl").read_text().splitlines() if line.strip()]
    streams = {x["type"]: x for x in meta["streams"]}
    color, depth = streams["color_camera"], streams["lidar_sensor"]
    ch, cw = map(int, color["resolution"]); dh, dw = map(int, depth["resolution"])
    count = len(poses)
    if count < 2 or count != color["number_of_frames"] or count != depth["number_of_frames"]:
        raise ValueError("MultiScan video/depth/pose frame counts differ")
    if color.get("encoding") != "h264" or depth.get("encoding") not in ("float16_zlib", "uint16_zlib"):
        raise ValueError("Unsupported MultiScan stream encoding")
    if any(x.get("extrinsics") is not None and not np.allclose(
            np.array(x["extrinsics"]).reshape(4, 4, order="F"), np.eye(4)) for x in (color, depth)):
        raise ValueError("MultiScan non-identity stream extrinsics require an explicit adapter")
    unit = meta["depth_unit"]
    if unit not in ("m", "mm"):
        raise ValueError("Unsupported MultiScan depth unit")
    if (unit == "m") != (depth["encoding"] == "float16_zlib"):
        raise ValueError("MultiScan depth encoding/unit mismatch")
    k0 = intrinsic(np.asarray(poses[0]["intrinsics"]).reshape(3, 3, order="F"))
    d0 = np.diag([dw/cw, dh/ch, 1.]) @ k0
    world = np.eye(4); world[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    camera = np.diag([1., -1., -1., 1.])
    scratch.mkdir(parents=True, exist_ok=True)
    raw = scratch / "depth.raw"
    inflate(source.with_suffix(".depth.zlib"), raw, count*dh*dw*2)
    values = np.memmap(raw, mode="r", dtype="<f2" if unit == "m" else "<u2", shape=(count, dh, dw))
    cap = cv2.VideoCapture(str(source.with_suffix(".mp4")))
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            raise ValueError("MultiScan MP4 frame count differs from metadata")
        timestamps = np.array([x["timestamp"] for x in poses])
        if np.any(np.diff(timestamps) <= 0):
            raise ValueError("MultiScan poses must follow strictly increasing capture timestamps")
        for i, row in enumerate(poses):
            ok, rgb = cap.read()
            if not ok or rgb.shape != (ch, cw, 3):
                raise ValueError("MultiScan video frame decode failed")
            k = intrinsic(np.asarray(row["intrinsics"]).reshape(3, 3, order="F"))
            d = np.diag([dw/cw, dh/ch, 1.]) @ k
            rgb = cv2.warpPerspective(rgb, k0 @ np.linalg.inv(k), (cw, ch), flags=cv2.INTER_LINEAR)
            z = np.asarray(values[i], dtype=np.float32)
            if unit == "m":
                z = z * 1000
            z = np.where(np.isfinite(z) & (z > 0) & (z <= 65535), np.rint(z), 0).astype(np.uint16)
            z = cv2.warpPerspective(z, d0 @ np.linalg.inv(d), (dw, dh), flags=cv2.INTER_NEAREST)
            pose = world @ np.array(row["transform"]).reshape(4, 4, order="F") @ camera
            write_frame(output, i, rgb, z, pose)
            progress(i+1, count)
    finally:
        cap.release()
        del values
    write_info(output, (cw, ch), (dw, dh), k0, d0, 1000., "MultiScan RAW")
    return {"frames": count, "rejected": 0, "world_frame": "multiscan_z_up_scan_world",
            "rectification": "first frame intrinsics; RGB bilinear; depth nearest; OpenGL camera to OpenCV; proper world rotation x->x,y->z,z->-y"}

def adapt_input(path, cache_root=None, *, frozen_resume=False):
    """Return a verified prepared directory, or pass through supported RGB-D."""
    kind, source = detect(path)
    if kind == "prepared":
        return source
    cache = Path(cache_root or os.environ.get("REALSG_INPUT_CACHE_ROOT",
                   Path.home() / "datasets/realsg_input_cache")).expanduser().resolve()
    if cache.is_relative_to(REPO):
        raise ValueError("Decoded input cache must stay outside the RealSG repository")
    if cache == source or cache.is_relative_to(source) or source.is_relative_to(cache):
        raise ValueError("Decoded input cache must not be inside the native input")
    key = hashlib.sha256(str(source).encode()).hexdigest()[:12]
    scene = source.stem if kind != "arkitscenes" else source.name
    slot = cache / kind / f"{scene}_{key}"
    if slot.is_symlink():
        raise ValueError("Refusing a symbolic input-cache slot")
    slot.mkdir(parents=True, exist_ok=True)
    target = slot / scene
    with (slot / "adapt.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        event("validating", dataset=kind, source=str(source))
        binding = {"revision": ADAPTER_REVISION, "dataset": kind, "source": str(source),
                   "assets": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}
                              for p in source_files(kind, source)], "GT_used": False}
        if kind == "rescan":
            from . import rescan
            binding["adapter"] = {"python": sha(rescan.__file__), "decoder": sha(rescan.CODE),
                                  "shift_table": rescan.TABLE_SHA}
        receipt = slot / "completion.json"
        if target.is_symlink():
            raise ValueError("Refusing a symbolic decoded-input target")
        ready = slot / "ready.json"
        if ready.is_file() and not receipt.is_file():
            recovery = json.loads(ready.read_text())
            stage = slot / "partial"
            if recovery["binding"] != binding:
                raise ValueError("Interrupted native input binding changed")
            candidate = target if target.is_dir() else stage
            if candidate.is_symlink() or not candidate.is_dir():
                raise ValueError("Interrupted input publication has no valid directory")
            for row in recovery["files"]:
                p = candidate / row["path"]
                if not p.is_file() or p.stat().st_size != row["bytes"] or sha(p) != row["sha256"]:
                    raise ValueError("Interrupted decoded input is incomplete: " + str(p))
            if candidate == stage:
                stage.rename(target)
            os.replace(ready, receipt)
        if receipt.is_file():
            previous = json.loads(receipt.read_text())
            # c7a6442 used the same sensor decoder before extended retrieval.
            # Allow its sealed outputs only for an existing frozen scene. Raw
            # asset hashes, calibration table and every cached file still match.
            compatible = [binding]
            if kind == "rescan" and frozen_resume:
                compatible.append({**binding, "adapter": {
                    "python": "d709b23d8fef490e0e7b23d52ea7024ac6a7208cde722d38b2f6210e90ec4b57",
                    "decoder": "a865b1e4dc89418f32e6e26addb8c26ca953e22a7a95ee12fad11a1f153fdedb",
                    "shift_table": rescan.TABLE_SHA}})
            if previous["binding"] not in compatible:
                raise ValueError("Native input changed; choose a new --input-cache-root to preserve the prior cache")
            for row in previous["files"]:
                p = target / row["path"]
                if not p.is_file() or p.stat().st_size != row["bytes"] or sha(p) != row["sha256"]:
                    raise ValueError("Decoded input cache is missing or modified: " + str(p))
            (slot / "pending.json").unlink(missing_ok=True)
            scratch = slot / "scratch"
            if scratch.is_symlink():
                raise ValueError("Refusing a symbolic input preparation workspace")
            if scratch.exists():
                shutil.rmtree(scratch)
            event("reused", dataset=kind, frames=previous["summary"]["frames"], output=str(target))
            return target
        pending = slot / "pending.json"
        if pending.is_file() and json.loads(pending.read_text()) != binding:
            raise ValueError("Interrupted native input binding changed; choose a new cache root")
        if target.exists():
            raise ValueError("Decoded output exists without a completion record; preserve it and use a new cache root")
        atomic_json(pending, binding)
        stage = slot / "partial"
        scratch = slot / "scratch"
        # Only this adapter's fixed partial/scratch paths are recoverable.
        for folder in (stage, scratch):
            if folder.is_symlink():
                raise ValueError("Refusing a symbolic input preparation workspace")
            if folder.exists():
                shutil.rmtree(folder)
        stage.mkdir()
        event("running", dataset=kind, source=str(source), output=str(target), percent=0)
        if kind == "rescan":
            decoder = rescan.decode
        else:
            decoder = {"arkitscenes": decode_arkit, "scannet": decode_scannet, "multiscan": decode_multiscan}[kind]
        summary = decoder(source, stage, scratch)
        # Reuse the actual pipeline validator before publishing decoded frames.
        from .scan_input import _read_info, _discover
        _read_info(stage / "_info.txt")
        if len(_discover(stage)) != summary["frames"]:
            raise ValueError("Decoded frame closure failed")
        atomic_json(stage / "native_input.json", {"dataset": kind, "scene_id": scene, **summary, "GT_used": False})
        inventory = [{"path": p.relative_to(stage).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
                     for p in sorted(stage.iterdir()) if p.is_file()]
        # Completion precedes rename: a crash between these can be recovered.
        atomic_json(slot / "ready.json", {"binding": binding, "summary": summary, "files": inventory})
        stage.rename(target)
        os.replace(slot / "ready.json", receipt)
        pending.unlink()
        if scratch.exists():
            shutil.rmtree(scratch)
        event("complete", dataset=kind, **summary, output=str(target))
        return target
