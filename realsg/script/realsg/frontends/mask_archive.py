"""Atomic checkpoints and verified publication for the shared RGB-D mask pool."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import time
import zipfile

import numpy as np


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic_write(path, writer):
    """Publish only a flushed complete file; keep the previous file on failure."""
    path=Path(path)
    if path.is_symlink():raise ValueError('Symlink in AMG checkpoint: '+str(path))
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.writing',dir=path.parent)
    temporary=Path(name)
    try:
        with os.fdopen(fd,'wb') as stream:
            writer(stream);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        if temporary.exists():temporary.unlink()


def atomic_json(path, value):
    data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode('utf-8')
    atomic_write(path,lambda stream:stream.write(data))


def freeze_policy(path, policy):
    path=Path(path)
    if not path.exists():
        atomic_json(path,policy);return policy
    if path.is_symlink():raise ValueError('Symlink in frozen AMG policy')
    saved=json.loads(path.read_text())
    if saved==policy:return saved
    raise ValueError('Frozen unfinished AMG generation changed; explicitly restart or reuse verified completed masks')


def validate_mask_archive(path, row):
    with np.load(path,allow_pickle=False) as data:
        if set(data.files)!={'masks','scores','stability_scores','boxes_xywh'}:
            raise ValueError('AMG archive keys differ')
        masks,scores,stability,boxes=(data[k] for k in ('masks','scores','stability_scores','boxes_xywh'))
        n=int(row['mask_count'])
        if (masks.dtype!=np.bool_ or masks.shape!=(n,int(row['height']),int(row['width']))
                or scores.shape!=(n,) or stability.shape!=(n,) or boxes.shape!=(n,4)
                or not all(np.isfinite(a).all() for a in (scores,stability,boxes))):
            raise ValueError('AMG archive arrays differ from frame receipt')


def load_frame_checkpoint(frame,dst,receipt):
    """Return verified unpaid cache, or recompute an incomplete/corrupt frame."""
    dst,receipt=Path(dst),Path(receipt)
    for p in (dst,receipt):
        if p.is_symlink() or (p.exists() and not p.is_file()):
            raise ValueError('Unsafe AMG checkpoint path: '+str(p))
    if not dst.exists() or not receipt.exists():return None
    try:
        saved=json.loads(receipt.read_text())
    except (json.JSONDecodeError,UnicodeDecodeError):return None
    required={'frame_id','rgb','rgb_sha256','mask_path','mask_sha256','mask_count','width','height'}
    if not isinstance(saved,dict) or not required<=saved.keys():return None
    if (str(saved['frame_id'])!=str(frame['frame_id'])
            or saved['rgb']!=frame['rgb'] or saved['mask_path']!=str(dst)
            or saved['rgb_sha256']!=sha(frame['rgb'])):
        raise ValueError('AMG checkpoint belongs to different frame/RGB: '+str(receipt))
    if saved['mask_sha256']!=sha(dst):return None
    try:validate_mask_archive(dst,saved)
    except (ValueError,TypeError,KeyError,EOFError,zipfile.BadZipFile):return None
    return saved


def check_parts_receipt(policy, row):
    recipe = policy.get('shared_parts')
    record = row.get('shared_parts')
    if (not recipe or not record or record.get('version') != recipe['version']
            or len(record.get('outputs', [])) != row['mask_count']):
        raise ValueError('Frame does not match frozen shared AMG recipe')


def write_masks(dst, masks, scores, stability):
    boxes = []
    for mask in masks:
        y, x = np.nonzero(mask)
        boxes.append([x.min(), y.min(), np.ptp(x)+1, np.ptp(y)+1] if len(x) else [0]*4)
    atomic_write(dst, lambda stream: np.savez_compressed(
        stream, masks=np.ascontiguousarray(masks), scores=np.asarray(scores, np.float32),
        stability_scores=np.asarray(stability, np.float32),
        boxes_xywh=np.asarray(boxes, np.float32).reshape(-1, 4)))


def observation_digest(source, frames):
    """Changing even one reference view can change every target's refinement."""
    fields = ('intrinsics_depth', 'intrinsics_rgb', 'depth_scale', 'depth_type',
              'camera_extrinsics', 'length_unit')
    binding = {key: source[key] for key in fields}
    binding['pose'] = source['policy']['pose']
    binding['observations'] = []
    declared = {asset['path']: asset['sha256'] for asset in source.get('source_assets', [])}
    for frame in frames:
        row = [frame['frame_id'], frame['rgb_shape'], frame['depth_shape']]
        for key in ('rgb', 'depth', 'pose'):
            path = frame[key]
            digest = sha(path)
            if path in declared and declared[path] != digest:
                raise ValueError('AMG source changed: '+path)
            row.append(digest)
        binding['observations'].append(row)
    return hashlib.sha256(json.dumps(binding, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_surface_receipt(row, binding):
    audit = row.get('surface_refinement', {})
    if (audit.get('observations') != binding or len(audit.get('lineage', [])) != row['mask_count']
            or 'sibling_votes' not in audit):
        raise ValueError('Missing or incompatible cross-view AMG receipt')


def base_checkpoint(frame, out):
    fid = frame['frame_id']
    return load_frame_checkpoint(frame, out/(fid+'.npz'), out/(fid+'.json'))


def save_base(frame, out, rotate, shape, parts, audit, times, peak):
    start = time.perf_counter()
    fid = frame['frame_id']
    dst = out/(fid+'.npz')
    masks = np.stack([a['segmentation'] for a in parts]) if parts else np.empty((0,*shape[:2]), bool)
    if rotate:
        masks = np.rot90(masks, axes=(1, 2))
    if list(masks.shape[1:]) != frame['rgb_shape'][:2]:
        raise ValueError('AMG inverse rotation mismatch')
    write_masks(dst, masks, [a['predicted_iou'] for a in parts], [a['stability_score'] for a in parts])
    row = dict(frame_id=fid, rgb=frame['rgb'], rgb_sha256=sha(frame['rgb']), mask_path=str(dst),
               mask_sha256=sha(dst), mask_count=len(parts),
               peak_allocated_bytes=peak[0], peak_reserved_bytes=peak[1], width=masks.shape[2], height=masks.shape[1],
               rotation_inverse_checked=True, model_input_shape=list(shape), shared_parts=audit)
    times['base_write'] = time.perf_counter()-start
    row.update(stage_seconds=times, elapsed_s=sum(v for k,v in times.items() if not k.endswith('_cuda')))
    atomic_json(out/(fid+'.json'), row)
    return row


def publish_refined(source, frames, base, out, policy, streams):
    from realsg.frontends import amg_surface, surface_consensus
    from realsg.progress import report
    observations = policy['observations']
    scene = amg_surface.SurfaceViews(source, frames, base)
    base_binding = hashlib.sha256(json.dumps([
        (r['frame_id'], r['mask_sha256']) for r in base]).encode()).hexdigest()
    final = [None]*len(frames)
    for index, (frame, row) in enumerate(zip(frames, base)):
        report(index, len(frames), 'frames', 'AMG surface refinement')
        fid = frame['frame_id']
        dst, receipt = out/(fid+'.npz'), out/(fid+'.json')
        saved = load_frame_checkpoint(frame, dst, receipt)
        if saved is not None:
            check_parts_receipt(policy, saved)
            check_surface_receipt(saved, observations)
            if saved['surface_refinement'].get('base_binding') == base_binding:
                final[index] = saved
                continue
        start = time.perf_counter()
        with np.load(row['mask_path'], allow_pickle=False) as archive:
            masks, scores, stability = (archive[k] for k in ('masks','scores','stability_scores'))
        parts = row['shared_parts']
        timing = {'surface_read':time.perf_counter()-start}
        refined, audit = surface_consensus.refine(scene, index, masks, policy['shared_parts'],
                                                  parts['input_count'], timing)
        streams.submit(final, index, 2*refined.nbytes, save_surface, row, refined, scores, stability,
                       audit, timing, observations, base_binding, dst, receipt)
    streams.flush()
    report(len(frames), len(frames), 'frames', 'AMG surface refinement', force=True)
    return final


def save_surface(row, refined, scores, stability, audit, timing, observations, binding, dst, receipt):
    start = time.perf_counter()
    lineage = audit['lineage']
    write_masks(dst, refined, scores[lineage], stability[lineage])
    timing['surface_write'] = time.perf_counter()-start
    audit.update(observations=observations, base_binding=binding, elapsed_s=sum(timing.values()))
    result = dict(row)
    parts = row['shared_parts']
    outputs = [dict(parts['outputs'][i], base_index=i) for i in lineage]
    result.update(mask_path=str(dst), mask_sha256=sha(dst), mask_count=len(refined),
                  elapsed_s=row['elapsed_s']+audit['elapsed_s'], surface_refinement=audit,
                  stage_seconds={**row.get('stage_seconds', {}), **timing},
                  shared_parts={**parts, 'outputs':outputs})
    atomic_json(receipt, result)
    return result


def reuse_pool(prior, origin, policy, frames, out):
    reused={}
    if prior is not None:
        ignored={'source_manifest_sha256'}
        if {k:v for k,v in prior['policy'].items() if k not in ignored} != {k:v for k,v in policy.items() if k not in ignored}:
            raise ValueError('AMG reuse model/code/generation parameters differ')
        old={str(f['frame_id']):f for f in prior['frames']}
        if (len(old) != len(prior['frames']) or set(old) != {f['frame_id'] for f in frames}):
            raise ValueError('Cross-view reuse requires the same complete reference set')
        for f in frames:
            fid=str(f['frame_id']);row=old.get(fid)
            if row is None or row['rgb_sha256']!=sha(f['rgb']):
                raise ValueError('Missing cross-view reference or RGB mismatch')
            check_surface_receipt(row,policy['observations'])
            check_parts_receipt(policy,row)
            source_mask=Path(row['mask_path'])
            if sha(source_mask)!=row['mask_sha256']:raise ValueError('AMG reuse mask changed')
            dst=out/(fid+'.npz');receipt=out/(fid+'.json')
            if dst.is_symlink():raise ValueError('Unsafe AMG reuse target')
            if not dst.exists():atomic_write(dst,lambda stream:stream.write(source_mask.read_bytes()))
            if sha(dst)!=row['mask_sha256']:raise ValueError('AMG target collision')
            row={**row,'rgb':f['rgb'],'mask_path':str(dst),'reused_verified':True,
                 'reuse_manifest':str(origin/'mask_manifest.json')}
            validate_mask_archive(dst,row)
            atomic_json(receipt,row);reused[fid]=row
        atomic_json(out/'reuse_receipt.json',{'origin':str(origin),'frames':list(reused),
            'validation':'matching observations, calibration and AMG policy'})
    return reused
