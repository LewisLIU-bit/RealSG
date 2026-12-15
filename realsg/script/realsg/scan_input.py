"""Filesystem-only RGB-D input adapter for the canonical RealSG scene command.

Supported on-disk contracts:
  1. Flat ScanNet/3RScan frames: frame-N.color.jpg, frame-N.depth.(pgm|png),
     frame-N.pose.txt and _info.txt.
  2. Organized folders named color|rgb, depth, pose with the same numeric
     frame stems, plus _info.txt or calibration.json.

The adapter creates only manifests and camera metadata in the run directory;
input pixels are read later by the normal source builder. It never copies raw
frames, estimates poses, or reads GT.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

_FLAT = re.compile(r"^frame-(\d+)\.(color\.(?:jpg|jpeg|png)|depth\.(?:pgm|png)|pose\.txt)$",re.I)


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def _read_info(path):
    values={}
    for line in path.read_text(encoding='utf-8').splitlines():
        if '=' in line:
            k,v=line.split('=',1);values[k.strip()]=v.strip()
    def matrix(name):
        raw=np.fromstring(values[name],sep=' ')
        if raw.size not in (9,16) or not np.isfinite(raw).all():
            raise ValueError(f'Invalid pinhole camera calibration field: {name}')
        m=raw.reshape(3,3) if raw.size==9 else raw.reshape(4,4)[:3,:3]
        if m[0,0]<=0 or m[1,1]<=0 or not np.allclose(m[2],[0,0,1]):
            raise ValueError(f'Unsupported camera calibration field: {name}')
        return m
    color=matrix('m_calibrationColorIntrinsic');depth=matrix('m_calibrationDepthIntrinsic')
    for key in ('m_calibrationColorExtrinsic','m_calibrationDepthExtrinsic'):
        raw=np.fromstring(values[key],sep=' ')
        if raw.size!=16 or not np.isfinite(raw).all() or not np.allclose(raw.reshape(4,4),np.eye(4)):
            raise ValueError('The current source backend requires identity RGB/depth extrinsics')
    scale=float(values['m_depthShift'])
    if not np.isfinite(scale) or scale<=0:raise ValueError('Depth scale must be positive')
    return values,color,depth,scale


def _discover(scan, excluded=None):
    flat={}
    for p in scan.iterdir():
        m=_FLAT.fullmatch(p.name)
        if m:
            fid,suffix=m.groups();row=flat.setdefault(fid,{})
            kind='rgb' if suffix.lower().startswith('color.') else 'pose' if suffix.lower()=='pose.txt' else 'depth'
            if kind in row:raise ValueError(f'Duplicate {kind} frame {fid}')
            row[kind]=p
    if flat:
        rows=flat
    else:
        folder_root=scan/'exported' if (scan/'exported').is_dir() else scan
        folders={'rgb':next((folder_root/n for n in ('color','rgb') if (folder_root/n).is_dir()),None),
                 'depth':folder_root/'depth','pose':folder_root/'pose'}
        if any(v is None or not v.is_dir() for v in folders.values()):
            raise ValueError('Expected flat frame-N triplets or color|rgb/, depth/, pose/ folders')
        rows={}
        for kind,directory in folders.items():
            for p in directory.iterdir():
                if not p.is_file():continue
                stem=p.stem
                if not re.fullmatch(r'\d+',stem):continue
                if kind=='rgb' and p.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
                if kind=='depth' and p.suffix.lower() not in ('.pgm','.png'):continue
                if kind=='pose' and p.suffix.lower() not in ('.txt','.pose'):continue
                row=rows.setdefault(stem,{})
                mapped='rgb' if kind=='rgb' else kind
                if mapped in row:raise ValueError(f'Duplicate {mapped} frame {stem}')
                row[mapped]=p
    if not rows:raise ValueError('No numeric RGB-D-pose frames found')
    result=[]
    for fid,row in sorted(rows.items(),key=lambda pair:int(pair[0])):
        if set(row)!={'rgb','depth','pose'}:
            if excluded is None: raise ValueError(f'Incomplete RGB-depth-pose triplet: {fid}')
            excluded.append({'frame_id':fid,'reason':'incomplete_triplet','missing':sorted({'rgb','depth','pose'}-set(row))})
            continue
        result.append((fid,row))
    return result


def resolve_scan_root(input_dir):
    """Accept an extracted 3RScan package directory containing sequence/."""
    root=Path(input_dir).expanduser().resolve(strict=True)
    if (root/'exported/color').is_dir() and (root/'exported/depth').is_dir() and (root/'exported/pose').is_dir():
        return root
    if (root/'_info.txt').is_file():return root
    if (root/'exported'/'scene.txt').is_file():return root/'exported'
    if (root/'sequence'/'_info.txt').is_file():return root/'sequence'
    return root


def _scannet_info(metadata_path):
    values={}
    for line in metadata_path.read_text(encoding='utf-8',errors='replace').splitlines():
        if '=' in line:
            k,v=line.split('=',1);values[k.strip()]=v.strip()
    required=('colorWidth','colorHeight','depthWidth','depthHeight','fx_color','fy_color','mx_color','my_color','fx_depth','fy_depth','mx_depth','my_depth')
    missing=[key for key in required if key not in values]
    if missing:raise ValueError('ScanNet metadata lacks calibration: '+', '.join(missing))
    def number(key):return float(values[key])
    return ('m_sensorName = ScanNet exported calibrated RGB-D\n'
        f"m_colorWidth = {int(values['colorWidth'])}\nm_colorHeight = {int(values['colorHeight'])}\n"
        f"m_depthWidth = {int(values['depthWidth'])}\nm_depthHeight = {int(values['depthHeight'])}\n"
        f"m_depthShift = {float(values.get('depthShift',1000))}\n"
        f"m_calibrationColorIntrinsic = {number('fx_color')} 0 {number('mx_color')} 0 0 {number('fy_color')} {number('my_color')} 0 0 0 1 0 0 0 0 1\n"
        f"m_calibrationDepthIntrinsic = {number('fx_depth')} 0 {number('mx_depth')} 0 0 {number('fy_depth')} {number('my_depth')} 0 0 0 1 0 0 0 0 1\n"
        "m_calibrationColorExtrinsic = 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n"
        "m_calibrationDepthExtrinsic = 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n")


def select_build_indices(count, max_frames=None):
    """Keep the original stride unless an explicit per-scene cap binds."""
    if count < 1:
        raise ValueError('No valid RGB-D-pose frames')
    if max_frames is not None and max_frames < 2:
        raise ValueError('max_frames must be at least 2')
    stride = min(8, max(1, count // 500))
    if max_frames is not None and count // stride > max_frames:
        # Sample the full valid sequence, not a prefix or a second pass over
        # stride samples. Adjacent gaps differ by at most one valid frame.
        return None, np.rint(np.linspace(0, count - 1, max_frames)).astype(int).tolist()
    return stride, list(range(stride - 1, (count // stride) * stride, stride))


def prepare_capture(input_dir, output_dir, *, frame_stride=None, holdout_count=0, max_frames=None):
    """Validate a supported scene folder and write a frozen internal capture."""
    scan=resolve_scan_root(input_dir)
    out=Path(output_dir).expanduser().resolve()
    if not scan.is_dir():raise NotADirectoryError(scan)
    if out.exists():raise FileExistsError(f'Fresh run directory required: {out}')
    if (frame_stride is not None and frame_stride<1) or holdout_count<0:raise ValueError('Invalid stride/holdout count')
    info=scan/'_info.txt'
    calibration_json=scan/'calibration.json'
    generated_info_text=None
    metadata_text=None
    if not info.is_file():
        scannet_txt=scan/(scan.name+'.txt')
        if (scan/'exported').is_dir() and scannet_txt.is_file():
            metadata_text=_scannet_info(scannet_txt)
        elif calibration_json.is_file():
            cfg=json.loads(calibration_json.read_text())
            info_text=cfg.get('scannet_sg_info_text')
            if not isinstance(info_text,str):
                raise ValueError('calibration.json must provide scannet_sg_info_text with pinhole K, units and identity extrinsics')
            metadata_text=info_text
        else:
            raise FileNotFoundError('Provide _info.txt or calibration.json with scannet_sg_info_text')
    generated_info_text=metadata_text
    if metadata_text is not None:
        values={}
        for line in metadata_text.splitlines():
            if '=' in line:
                k,v=line.split('=',1);values[k.strip()]=v.strip()
        # Parse from memory with the same strict calibration validator.
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',suffix='.info',delete=False) as stream:
            stream.write(metadata_text);temp=Path(stream.name)
        try:
            meta,_,_,scale=_read_info(temp)
        finally:
            temp.unlink(missing_ok=True)
    else:
        meta,_,_,scale=_read_info(info)
    excluded=[]
    discovered=_discover(scan, excluded)
    if max_frames is not None and (max_frames < 2 or frame_stride is not None or holdout_count):
        raise ValueError('max_frames requires automatic sampling and a limit of at least 2')
    all_frames=[]
    for fid,row in discovered:
        try: pose=np.loadtxt(row['pose'])
        except (OSError,ValueError):
            excluded.append({'frame_id':fid,'reason':'unreadable_rigid_pose'});continue
        valid=(pose.shape==(4,4) and np.isfinite(pose).all()
               and np.allclose(pose[3],[0,0,0,1],atol=1e-7)
               and np.max(np.abs(pose[:3,:3].T@pose[:3,:3]-np.eye(3)))<=2e-3
               and abs(np.linalg.det(pose[:3,:3])-1)<=2e-3)
        if valid: all_frames.append((fid,row))
        else: excluded.append({'frame_id':fid,'reason':'invalid_rigid_pose'})
    capped=False
    automatic=frame_stride is None
    if automatic:
        if holdout_count:
            raise ValueError('Automatic sampling does not reserve holdout frames')
        frame_stride,positions=select_build_indices(len(all_frames),max_frames)
        capped=frame_stride is None
        selected=[all_frames[i] for i in positions]
    else:
        selected=all_frames[::frame_stride]
    if holdout_count>len(selected):holdout_count=len(selected)//5
    if holdout_count:
        positions=np.floor(np.linspace(0,len(selected)-1,holdout_count)).astype(int).tolist()
        holdout_indices=set(positions)
    else:holdout_indices=set()
    build=[(i,row)for i,row in enumerate(selected)if i not in holdout_indices]
    held=[(i,row)for i,row in enumerate(selected)if i in holdout_indices]
    if not build:raise ValueError('Frame selection leaves no build frames')
    color_w=int(meta['m_colorWidth']);color_h=int(meta['m_colorHeight'])
    depth_w=int(meta['m_depthWidth']);depth_h=int(meta['m_depthHeight'])
    for _,(fid,row) in build+held:
        pose=np.loadtxt(row['pose'])
        if pose.shape!=(4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1],atol=1e-7):raise ValueError(f'Invalid camera-to-world pose: {fid}')
        if np.max(np.abs(pose[:3,:3].T@pose[:3,:3]-np.eye(3)))>2e-3 or abs(np.linalg.det(pose[:3,:3])-1)>2e-3:raise ValueError(f'Non-rigid pose: {fid}')
        with Image.open(row['rgb']) as image:
            if image.size!=(color_w,color_h):raise ValueError(f'RGB dimensions disagree with calibration: {fid}')
            image.verify()
        with Image.open(row['depth']) as image:
            if image.size!=(depth_w,depth_h) or image.mode not in ('I;16','I;16B','I;16L','I'):
                raise ValueError(f'Depth must be calibrated uint16 PNG/PGM: {fid}')
            image.verify()
    # Preserve the dataset scene identity when the adapter resolves an
    # extracted 3RScan package down to its ``sequence/`` payload directory.
    run_id=scan.parent.name if scan.name=='sequence' else scan.name
    info_out=out/'input_metadata/_info.txt'
    info_bytes=(generated_info_text.encode() if generated_info_text is not None else Path(info).read_bytes())
    frames=[];assets=[]
    for dest,items in ((frames,build),(None,held)):
        for _,(fid,row) in items:
            try:source_index=int(fid)
            except ValueError:source_index=fid
            output={'frame_id':fid,'rgb':str(row['rgb'].resolve()),'depth':str(row['depth'].resolve()),'pose':str(row['pose'].resolve()),'source_index':source_index}
            if dest is not None:dest.append(output)
            for key,path in row.items():assets.append({'kind':key,'frame_id':fid,'role':'build' if dest is not None else 'holdout','path':str(path.resolve()),'sha256':_sha(path),'size_bytes':path.stat().st_size})
    camera=info_out.relative_to(out).as_posix()
    dataset='3rscan' if scan.name=='sequence' else 'scannet' if (scan/'exported').is_dir() else 'rgbd_scene'
    native_path=scan/'native_input.json'
    native=json.loads(native_path.read_text()) if native_path.is_file() else None
    if native:
        if native.get('dataset') not in {'scannet','arkitscenes','multiscan'} or native.get('scene_id') != run_id or native.get('GT_used') is not False:
            raise ValueError('Invalid native input identity')
        dataset=native['dataset']
    manifest={'format':'scannet_sg_input','schema_version':1,'dataset':dataset,'scene_id':run_id,
              'camera_info':str(info_out),'length_unit':'meter','pose_convention':'T_world_from_camera',
              'world_frame':'input_scan_local_world','coordinate_frame_id':f'rgbd_scene:{run_id}:input_world',
              'depth_type':'optical_axis_z','depth_encoding':'uint16','depth_scale':scale,'invalid_depth':0,
              'cross_scan_alignment_applied':False,'frame_role':'build','frames':frames,'GT_used':False}
    if native:
        manifest['world_frame']=native['world_frame']
        manifest['coordinate_frame_id']=f"{dataset}:{run_id}:input_world"
    held_manifest={**manifest,'frame_role':'holdout','frames':[{'frame_id':fid,'source_index':int(fid) if fid.isdecimal() else fid}for _,(fid,_)in held],
                   'usage_restriction':'integrity metadata only until build prediction is frozen'}
    source_index={'schema':'realsg_raw_asset_index_v1','input_root':str(scan),'assets':assets}
    policy={'schema':'realsg_single_command_sampling_v1','input_root':str(scan),'source_frame_count':len(all_frames),
            'sampling_mode':'automatic_integer_stride' if automatic else 'explicit_legacy_stride',
            'automatic_sampling_rule':{'minimum_build_frames':500,'maximum_stride':8,'below_minimum':'all'} if automatic else None,
            'discovered_frame_count':len(discovered)+sum(x['reason']=='incomplete_triplet' for x in excluded),'excluded_invalid_frames':excluded,
            'trailing_incomplete_group_frames':len(all_frames)%frame_stride if automatic and not capped else 0,
            'frame_stride':frame_stride,'selected_candidates':len(selected),'build_count':len(frames),
            'holdout_count':len(held),'selected_frame_ids':[fid for fid,_ in selected],
            'build_frame_ids':[f['frame_id']for f in frames],'holdout_frame_ids':[fid for _,(fid,_)in held],
            'selection':('last frame of each complete stride group; no holdout' if automatic else 'numeric frame order, every k-th starting at first; holdout over candidates'),
            'raw_assets_copied':False,'pixels_used_for_selection':False,'GT_used':False}
    if max_frames is not None:
        policy['max_frames']=max_frames
    if capped:
        policy.update(sampling_mode='uniform_frame_cap', automatic_sampling_rule=None,
                      selection='uniformly spaced valid frame indices including both endpoints; no holdout')
    out.mkdir(parents=True,exist_ok=False)
    info_out.parent.mkdir(parents=True,exist_ok=True)
    info_out.write_bytes(info_bytes)
    for name,data in [('capture_manifest.json',manifest),('holdout_manifest.json',held_manifest),('input_assets_index.json',source_index),('sampling_policy.json',policy)]:
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    return out/'capture_manifest.json',out/'sampling_policy.json'
