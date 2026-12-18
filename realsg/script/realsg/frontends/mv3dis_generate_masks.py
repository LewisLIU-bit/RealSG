"""Shared class-agnostic AMG with optional frozen RGB-D surface guidance."""
from pathlib import Path
import argparse,sys,json,time,hashlib,contextlib,os,tempfile,zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[4]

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
    if recipe is None and record is None:
        return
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
    row = load_frame_checkpoint(frame, out/(fid+'.npz'), out/(fid+'.json'))
    grid = out/(fid+'.grid.npz')
    if (row is None or row.get('grid_path') != str(grid) or grid.is_symlink()
            or not grid.is_file() or sha(grid) != row.get('grid_digest')):
        return None
    return row


def save_base(frame, out, rotate, shape, anns, parts, audit, times, peak):
    start = time.perf_counter()
    fid = frame['frame_id']
    grid, dst = out/(fid+'.grid.npz'), out/(fid+'.npz')
    def stack(items):
        masks = np.stack([a['segmentation'] for a in items]) if items else np.empty((0,*shape[:2]), bool)
        return np.rot90(masks, axes=(1,2)) if rotate else masks
    atomic_write(grid, lambda handle: np.savez_compressed(handle, masks=np.ascontiguousarray(stack(anns))))
    masks = stack(parts)
    if list(masks.shape[1:]) != frame['rgb_shape'][:2]:
        raise ValueError('AMG inverse rotation mismatch')
    write_masks(dst, masks, [a['predicted_iou'] for a in parts], [a['stability_score'] for a in parts])
    row = dict(frame_id=fid, rgb=frame['rgb'], rgb_sha256=sha(frame['rgb']), mask_path=str(dst),
               mask_sha256=sha(dst), grid_path=str(grid), grid_digest=sha(grid), mask_count=len(parts),
               peak_allocated_bytes=peak[0], peak_reserved_bytes=peak[1], width=masks.shape[2], height=masks.shape[1],
               rotation_inverse_checked=True, model_input_shape=list(shape), shared_parts=audit)
    times['base_write'] = time.perf_counter()-start
    row.update(stage_seconds=times, elapsed_s=sum(v for k,v in times.items() if not k.endswith('_cuda')))
    atomic_json(out/(fid+'.json'), row)
    return row


def publish_refined(source, frames, base, out, policy, get_predictor, streams=None, *, consensus=None):
    import torch
    from realsg.frontends import amg_surface
    from realsg.progress import report
    observations = policy['observations']
    refs = base if consensus else [{'mask_path': row['grid_path']} for row in base]
    scene = amg_surface.SurfaceViews(source, frames, refs)
    base_binding = hashlib.sha256(json.dumps([
        (r['frame_id'], r['grid_digest'], r['mask_sha256']) for r in base]).encode()).hexdigest()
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
                if streams:
                    streams.embeddings.take(index)
                continue
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with np.load(row['mask_path'], allow_pickle=False) as archive:
            masks, scores, stability = (archive[k] for k in ('masks','scores','stability_scores'))
        parts = row['shared_parts']
        timing = {'surface_read':time.perf_counter()-start}
        cached = None
        if streams:
            streams.embeddings.trim()
            cached = streams.embeddings.take(index)
        if consensus:
            refined, audit = consensus(scene, index, masks, policy['shared_parts'], parts['input_count'], timing)
        else:
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                refined, audit = amg_surface.refine(scene, index, masks, get_predictor,
                    policy['shared_parts'], parts['input_count'], policy['rotate_clockwise90_for_model'],
                    cached=cached, timing=timing)
        if streams and cached is not None and audit['guide_count']:
            streams.embeddings.hits += 1
        del cached
        peak = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
        args = (row, refined, scores, stability, audit, peak, timing, observations, base_binding, dst, receipt)
        if streams:
            streams.submit(final, index, 2*refined.nbytes, save_surface, *args)
        else:
            final[index] = save_surface(*args)
    if streams:
        streams.flush()
    report(len(frames), len(frames), 'frames', 'AMG surface refinement', force=True)
    return final


def save_surface(row, refined, scores, stability, audit, peak, timing, observations, binding, dst, receipt):
    start = time.perf_counter()
    lineage = audit['lineage']
    write_masks(dst, refined, scores[lineage], stability[lineage])
    timing['surface_write'] = time.perf_counter()-start
    audit.update(observations=observations, base_binding=binding, elapsed_s=sum(timing.values()))
    result = {k:v for k,v in row.items() if k not in ('grid_path', 'grid_digest')}
    parts = row['shared_parts']
    outputs = [dict(parts['outputs'][i], base_index=i) for i in lineage]
    result.update(mask_path=str(dst), mask_sha256=sha(dst), mask_count=len(refined),
                  elapsed_s=row['elapsed_s']+audit['elapsed_s'], surface_refinement=audit,
                  stage_seconds={**row.get('stage_seconds', {}), **timing},
                  peak_allocated_bytes=max(row['peak_allocated_bytes'], peak[0]),
                  peak_reserved_bytes=max(row['peak_reserved_bytes'], peak[1]),
                  shared_parts={**parts, 'outputs':outputs})
    atomic_json(receipt, result)
    return result


def reuse_pool(prior, origin, policy, frames, out, guided):
    reused={}
    if prior is not None:
        ignored={'source_manifest_sha256'}
        if 'shared_parts' not in policy:
            ignored.update({'generator_sha256','refinement_source_sha256'})
        if {k:v for k,v in prior['policy'].items() if k not in ignored} != {k:v for k,v in policy.items() if k not in ignored}:
            raise ValueError('AMG reuse model/code/generation parameters differ')
        old={str(f['frame_id']):f for f in prior['frames']}
        if guided and (len(old) != len(prior['frames']) or set(old) != {f['frame_id'] for f in frames}):
            raise ValueError('Cross-view reuse requires the same complete reference set')
        for f in frames:
            fid=str(f['frame_id']);row=old.get(fid)
            if row is None or row['rgb_sha256']!=sha(f['rgb']):
                if guided:raise ValueError('Missing cross-view reference or RGB mismatch')
                continue
            if guided:check_surface_receipt(row,policy['observations'])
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
            'validation':'matching observations, calibration and AMG policy' if guided else 'matching RGB and legacy AMG parameters'})
    return reused


def main():
    import cv2
    import torch
    sys.path.insert(0,str(ROOT/'realsg/script/thirdparty/sam2'))
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from realsg.frontends import amg_refine, amg_parts, amg_surface

    ap=argparse.ArgumentParser();ap.add_argument('--reuse-mask-pool');ap.add_argument('--source-manifest',required=True);ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--rotate-clockwise90',action='store_true');ap.add_argument('--crop-n-layers',type=int,default=0);a=ap.parse_args()
    source=json.loads(Path(a.source_manifest).read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    from realsg.deployment import installed_path
    ckpt=installed_path('sam2_checkpoint', ROOT/'realsg/script/thirdparty/sam2/sam2.1_hiera_large.pt')
    policy={'model':'sam2.1_hiera_large','config':'configs/sam2.1/sam2.1_hiera_l.yaml','points_per_side':32,'points_per_batch':16,
      'pred_iou_thresh':0.8,'stability_score_thresh':0.95,'box_nms_thresh':0.7,'crop_n_layers':a.crop_n_layers,
      'min_mask_region_area':0,'output_mode':'binary_mask','class_prompts':None,'box_prompts':None,
      'precision':'bfloat16 autocast','device':'cuda','checkpoint':str(ckpt),'checkpoint_sha256':sha(ckpt),
      'source_manifest_sha256':sha(a.source_manifest),'input_images':'original RGB no resize before SAM2 internal processor','rotate_clockwise90_for_model':a.rotate_clockwise90,'mask_output_frame':'original RGB pixels; exact inverse rotation','generator_sha256':sha(__file__)}
    frames=source['frames'][:a.limit or None]
    if a.limit < 0 or not frames or len({f['frame_id'] for f in frames}) != len(frames):
        raise ValueError('AMG requires a nonempty selection of distinct frames')
    policy_path=out/'frozen_mask_policy.json'
    # Freeze the AMG recipe separately from the input/model checks. Existing
    # runs can finish with the same grid and refinement recipe they started with.
    saved=json.loads(policy_path.read_text()) if policy_path.is_file() else None
    if saved is None or 'shared_parts' in saved:
        if saved is None and (any(out.glob('*.npz')) or (out/'mask_manifest.json').exists()):
            raise ValueError('AMG archive lacks frozen policy; use a clean output directory')
        policy['shared_parts']=amg_parts.POLICY
        policy['parts_source_sha256']=sha(amg_parts.__file__)
        if saved is None or 'surface_guidance' in saved:
            policy['shared_parts']={**amg_parts.POLICY, 'version':'shared_mask_decomposition'}
            policy['surface_guidance']=amg_surface.POLICY
            policy['surface_source_sha256']=sha(amg_surface.__file__)
            policy['observations']=observation_digest(source,frames)
        elif saved['generator_sha256']=='7baae30eabad1b95e4a6563a01eb173b86f4ae93aba03a3f9d565008e76f4d7d':
            # Resume the last single-frame worker without enabling the second stage.
            policy['generator_sha256']=saved['generator_sha256']
    else:
        policy['points_per_side']=saved['points_per_side']
        policy['generator_sha256']=saved['generator_sha256']
        refinement=saved.get('large_mask_refinement')
        if refinement is not None:
            if refinement not in (amg_refine.LEGACY_POLICY, amg_refine.POLICY):
                raise ValueError('Unsupported frozen AMG refinement recipe')
            policy['large_mask_refinement']=refinement
            policy['refinement_source_sha256']=saved['refinement_source_sha256']
    from realsg.execution_tuning import automatic, cuda_plan
    from realsg.frontends import amg_tuning, amg_stream
    from realsg.execution_tuning import hardware
    model = predictor = amg = None

    def load_model():
        nonlocal model
        if model is None:
            model=build_sam2(policy['config'],str(ckpt),device='cuda',apply_postprocessing=False)
        return model

    def generator():
        keys=('points_per_side','points_per_batch','pred_iou_thresh','stability_score_thresh',
              'box_nms_thresh','crop_n_layers','min_mask_region_area','output_mode')
        return SAM2AutomaticMaskGenerator(load_model(), **{k:policy[k] for k in keys})

    # Batch can affect floating-point results. Bind it before the first archive
    # write. Resumes and explicit pool reuse must never calibrate again.
    prior = None
    if a.reuse_mask_pool:
        origin = Path(a.reuse_mask_pool).resolve(strict=True)
        prior = json.loads((origin/'mask_manifest.json').read_text())
    previous = saved if saved is not None else (prior['policy'] if prior else None)
    if previous is not None:
        batch = previous['points_per_batch']
        if type(batch) is not int or batch not in (16, 32, 64, 128):
            raise ValueError('Unsupported recorded AMG batch size')
        policy['points_per_batch'] = batch
        if 'grid_execution' in previous:
            policy['grid_execution'] = previous['grid_execution']
    elif automatic() and 'surface_guidance' in policy and not a.crop_n_layers:
        execution = dict(images=1, direct=False)
        if len(frames) >= 12:
            calibration_start = time.perf_counter()
            amg = generator()
            plan = cuda_plan(torch, 'amg')
            limit = plan['max_images']
            indexes = [0, len(frames)//2, len(frames)-1]
            indexes.extend(j for j in range(1,limit) if j not in indexes)
            samples = [amg_stream.read_rgb((j, frames[j], a.rotate_clockwise90))[1]
                       for j in indexes[:max(3,limit)]]
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                execution, trials = amg_stream.calibrate(amg, samples, limit, plan['max_prompts'])
            policy['points_per_batch'] = amg.points_per_batch
            del samples
            record = dict(selected=policy['points_per_batch'], execution=execution, trials=trials,
                          wall_s=time.perf_counter()-calibration_start)
            atomic_json(out/'prompt_calibration.json', record)
            print(json.dumps(dict(event='amg_calibration', **record)), flush=True)
        policy['grid_execution'] = execution
    if 'grid_execution' in policy:
        if a.crop_n_layers or 'surface_guidance' not in policy:
            raise ValueError('Streamed grid requires original full-frame surface guidance')
        policy['stream_source_sha256'] = sha(amg_stream.__file__)
    if 'surface_guidance' in policy:
        policy['tuning_source_sha256']=sha(amg_tuning.__file__)
    policy=freeze_policy(policy_path,policy)
    guided='surface_guidance' in policy
    base_dir=out/'base' if guided else out
    if base_dir.is_symlink():raise ValueError('Unsafe AMG base directory')
    base_dir.mkdir(exist_ok=True)
    reused = reuse_pool(prior, origin if prior else None, policy, frames, out, guided)
    def get_predictor():
        nonlocal predictor
        if predictor is None:
            predictor=SAM2ImagePredictor(load_model())
        return predictor

    rows=[]
    from realsg.progress import report
    streamed = 'grid_execution' in policy and not reused
    if streamed:
        def get_generator():
            nonlocal amg
            if amg is None:
                amg = generator()
            return amg
        def check(frame, folder):
            row = base_checkpoint(frame, folder)
            if row is not None:
                check_parts_receipt(policy, row)
            return row
        start = time.perf_counter()
        streams = amg_stream.Streams(amg_stream.resources(hardware()))
        try:
            base = amg_stream.generate_base(frames, base_dir, policy, streams, get_generator,
                                            get_predictor, check, save_base, report)
            grid_end = time.perf_counter()
            rows = publish_refined(source, frames, base, out, policy, get_predictor, streams)
        finally:
            streams.close()
        profile = dict(**streams.report(), grid_wall_s=grid_end-start,
                       surface_wall_s=time.perf_counter()-grid_end, frames=len(rows))
        if streams.written or not (out/'stream_profile.json').exists():
            atomic_json(out/'stream_profile.json', profile)
        print(json.dumps(dict(event='amg_stream', **profile)), flush=True)
    generate = [] if streamed or (guided and reused) else frames
    for frame_index,frame in enumerate(generate):
        report(frame_index,len(frames),'frames','AMG grid' if guided else 'AMG')
        fid=frame['frame_id'];dst=base_dir/(fid+'.npz');receipt=base_dir/(fid+'.json')
        grid=base_dir/(fid+'.grid.npz')
        saved=load_frame_checkpoint(frame,dst,receipt)
        if guided and saved is not None and (saved.get('grid_path')!=str(grid) or not grid.is_file() or grid.is_symlink() or sha(grid)!=saved.get('grid_digest')):
            saved=None
        if saved is not None:
            check_parts_receipt(policy,saved)
            rows.append(saved);continue
        if dst.exists() or receipt.exists():
            print(json.dumps({'frame_id':fid,'status':'recomputing_incomplete_amg_checkpoint'}),flush=True)
        if amg is None:
            amg = generator()
            if 'large_mask_refinement' in policy:
                crop_amg=SAM2AutomaticMaskGenerator(model,points_per_side=policy['large_mask_refinement']['crop_grid'],
                    points_per_batch=policy['points_per_batch'],pred_iou_thresh=policy['pred_iou_thresh'],
                    stability_score_thresh=policy['stability_score_thresh'],output_mode='binary_mask')
        if 'large_mask_refinement' in policy or 'shared_parts' in policy:
            get_predictor()
        image=cv2.cvtColor(cv2.imread(frame['rgb']),cv2.COLOR_BGR2RGB)
        model_image=np.rot90(image,k=3).copy() if a.rotate_clockwise90 else image
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        refinement=parts=None
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            anns=amg.generate(model_image)
            if guided:
                raw = np.stack([a['segmentation'] for a in anns]) if anns else np.empty((0,*model_image.shape[:2]),bool)
                if a.rotate_clockwise90:
                    raw = np.rot90(raw, axes=(1,2))
                atomic_write(grid, lambda stream: np.savez_compressed(stream, masks=np.ascontiguousarray(raw)))
                del raw
            if 'shared_parts' in policy:
                anns,parts=amg_parts.decompose(model_image,anns,predictor,policy['shared_parts'])
            if 'large_mask_refinement' in policy:
                anns,refinement=amg_refine.refine_large_masks(model_image,anns,crop_amg,predictor,policy['large_mask_refinement'])
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        masks=np.stack([x['segmentation'] for x in anns]) if anns else np.zeros((0,*model_image.shape[:2]),bool)
        if a.rotate_clockwise90:
            masks=np.rot90(masks,k=1,axes=(1,2)).copy()
        assert masks.shape[1:]==image.shape[:2]
        write_masks(dst, masks, [item['predicted_iou'] for item in anns],
                    [item['stability_score'] for item in anns])
        row={'frame_id':fid,'rgb':frame['rgb'],'rgb_sha256':sha(frame['rgb']),'mask_path':str(dst),'mask_sha256':sha(dst),
             'mask_count':len(anns),'elapsed_s':elapsed,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
             'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'width':image.shape[1],'height':image.shape[0],'rotation_inverse_checked':True,'model_input_shape':list(model_image.shape)}
        if guided:row.update(grid_path=str(grid),grid_digest=sha(grid))
        if parts is not None:row['shared_parts']=parts
        if refinement is not None:row['large_mask_refinement']=refinement
        atomic_json(receipt,row);rows.append(row)
        if not guided:print(json.dumps(row),flush=True)
    if guided and not streamed:
        if reused:
            rows=[reused[f['frame_id']] for f in frames]
        else:
            rows=publish_refined(source,frames,rows,out,policy,get_predictor)
    report(len(frames),len(frames),'frames','AMG',force=True)
    result={'schema':'realsg_2d_mask_observations_v1','provider':'SAM2.1 AMG class-agnostic grid prompts','policy':policy,
            'source_manifest':str(Path(a.source_manifest).resolve()),'frames':rows,'complete_for_selected_source':len(rows)==len(source['frames']),
            'GT_used':False,'v19_used':False,'text_prompt_used':False}
    if guided:result['provider']='SAM2.1 class-agnostic grid and cross-view surface prompts'
    atomic_json(out/'mask_manifest.json',result)

if __name__=='__main__':main()
