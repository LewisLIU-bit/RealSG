"""Fresh SAM2.1 AMG masks without class names, boxes or prior tracks."""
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


def main():
    import cv2
    import torch
    sys.path.insert(0,str(ROOT/'realsg/script/thirdparty/sam2'))
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from realsg.frontends import amg_refine, amg_parts

    ap=argparse.ArgumentParser();ap.add_argument('--reuse-mask-pool');ap.add_argument('--source-manifest',required=True);ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--rotate-clockwise90',action='store_true');ap.add_argument('--crop-n-layers',type=int,default=0);a=ap.parse_args()
    source=json.loads(Path(a.source_manifest).read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    from realsg.deployment import installed_path
    ckpt=installed_path('sam2_checkpoint', ROOT/'realsg/script/thirdparty/sam2/sam2.1_hiera_large.pt')
    policy={'model':'sam2.1_hiera_large','config':'configs/sam2.1/sam2.1_hiera_l.yaml','points_per_side':32,'points_per_batch':16,
      'pred_iou_thresh':0.8,'stability_score_thresh':0.95,'box_nms_thresh':0.7,'crop_n_layers':a.crop_n_layers,
      'min_mask_region_area':0,'output_mode':'binary_mask','class_prompts':None,'box_prompts':None,
      'precision':'bfloat16 autocast','device':'cuda','checkpoint':str(ckpt),'checkpoint_sha256':sha(ckpt),
      'source_manifest_sha256':sha(a.source_manifest),'input_images':'original RGB no resize before SAM2 internal processor','rotate_clockwise90_for_model':a.rotate_clockwise90,'mask_output_frame':'original RGB pixels; exact inverse rotation','generator_sha256':sha(__file__)}
    policy_path=out/'frozen_mask_policy.json'
    # Freeze the AMG recipe separately from the input/model checks. Existing
    # runs can finish with the same grid and refinement recipe they started with.
    saved=json.loads(policy_path.read_text()) if policy_path.is_file() else None
    if saved is None or 'shared_parts' in saved:
        if saved is None and (any(out.glob('*.npz')) or (out/'mask_manifest.json').exists()):
            raise ValueError('AMG archive lacks frozen policy; use a clean output directory')
        policy['shared_parts']=amg_parts.POLICY
        policy['parts_source_sha256']=sha(amg_parts.__file__)
    else:
        policy['points_per_side']=saved['points_per_side']
        policy['generator_sha256']=saved['generator_sha256']
        refinement=saved.get('large_mask_refinement')
        if refinement is not None:
            if refinement not in (amg_refine.LEGACY_POLICY, amg_refine.POLICY):
                raise ValueError('Unsupported frozen AMG refinement recipe')
            policy['large_mask_refinement']=refinement
            policy['refinement_source_sha256']=saved['refinement_source_sha256']
    policy=freeze_policy(policy_path,policy)
    reused={}
    if a.reuse_mask_pool:
        origin=Path(a.reuse_mask_pool).resolve(strict=True)
        prior=json.loads((origin/'mask_manifest.json').read_text())
        ignored={'source_manifest_sha256'}
        if 'shared_parts' not in policy:
            ignored.update({'generator_sha256','refinement_source_sha256'})
        if {k:v for k,v in prior['policy'].items() if k not in ignored} != {k:v for k,v in policy.items() if k not in ignored}:
            raise ValueError('AMG reuse model/code/generation parameters differ')
        old={str(f['frame_id']):f for f in prior['frames']}
        for f in source['frames']:
            fid=str(f['frame_id']);row=old.get(fid)
            if row is None or row['rgb_sha256']!=sha(f['rgb']):continue
            check_parts_receipt(policy,row)
            source_mask=Path(row['mask_path'])
            if sha(source_mask)!=row['mask_sha256']:raise ValueError('AMG reuse mask changed')
            dst=out/(fid+'.npz');receipt=out/(fid+'.json')
            if not dst.exists():atomic_write(dst,lambda stream:stream.write(source_mask.read_bytes()))
            if sha(dst)!=row['mask_sha256']:raise ValueError('AMG target collision')
            row={**row,'rgb':f['rgb'],'mask_path':str(dst),'reused_verified':True,
                 'reuse_manifest':str(origin/'mask_manifest.json')}
            validate_mask_archive(dst,row)
            atomic_json(receipt,row);reused[fid]=row
        atomic_json(out/'reuse_receipt.json',{'origin':str(origin),'frames':list(reused),
            'validation':'exact original RGB bytes, checkpoint and all AMG parameters; generator fingerprint is historical provenance; independent of depth/source ownership'})
    model=None
    rows=[];frames=source['frames'][:a.limit or None]
    from realsg.progress import report
    for frame_index,frame in enumerate(frames):
        report(frame_index,len(frames),'frames','AMG')
        fid=frame['frame_id'];dst=out/(fid+'.npz');receipt=out/(fid+'.json')
        saved=load_frame_checkpoint(frame,dst,receipt)
        if saved is not None:
            check_parts_receipt(policy,saved)
            rows.append(saved);continue
        if dst.exists() or receipt.exists():
            print(json.dumps({'frame_id':fid,'status':'recomputing_incomplete_amg_checkpoint'}),flush=True)
        if model is None:
            model=build_sam2(policy['config'],str(ckpt),device='cuda',apply_postprocessing=False)
            amg=SAM2AutomaticMaskGenerator(model,**{k:policy[k] for k in ('points_per_side','points_per_batch','pred_iou_thresh','stability_score_thresh','box_nms_thresh','crop_n_layers','min_mask_region_area','output_mode')})
            if 'large_mask_refinement' in policy:
                crop_amg=SAM2AutomaticMaskGenerator(model,points_per_side=policy['large_mask_refinement']['crop_grid'],
                    points_per_batch=policy['points_per_batch'],pred_iou_thresh=policy['pred_iou_thresh'],
                    stability_score_thresh=policy['stability_score_thresh'],output_mode='binary_mask')
            if 'large_mask_refinement' in policy or 'shared_parts' in policy:
                predictor=SAM2ImagePredictor(model)
        image=cv2.cvtColor(cv2.imread(frame['rgb']),cv2.COLOR_BGR2RGB)
        model_image=np.rot90(image,k=3).copy() if a.rotate_clockwise90 else image
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        refinement=parts=None
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            anns=amg.generate(model_image)
            if 'shared_parts' in policy:
                anns,parts=amg_parts.decompose(model_image,anns,predictor,policy['shared_parts'])
            if 'large_mask_refinement' in policy:
                anns,refinement=amg_refine.refine_large_masks(model_image,anns,crop_amg,predictor,policy['large_mask_refinement'])
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        masks=np.stack([x['segmentation'] for x in anns]) if anns else np.zeros((0,*model_image.shape[:2]),bool)
        if a.rotate_clockwise90:
            masks=np.rot90(masks,k=1,axes=(1,2)).copy()
        assert masks.shape[1:]==image.shape[:2]
        boxes=[]
        for mask in masks:
            ys,xs=np.nonzero(mask)
            boxes.append([int(xs.min()),int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)] if len(xs) else [0,0,0,0])
        scores=np.array([x['predicted_iou'] for x in anns],np.float32)
        atomic_write(dst,lambda stream:np.savez_compressed(stream,masks=masks,scores=scores,
          stability_scores=np.array([x['stability_score'] for x in anns],np.float32),
          boxes_xywh=np.array(boxes,np.float32).reshape(-1,4)))
        row={'frame_id':fid,'rgb':frame['rgb'],'rgb_sha256':sha(frame['rgb']),'mask_path':str(dst),'mask_sha256':sha(dst),
             'mask_count':len(anns),'elapsed_s':elapsed,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
             'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'width':image.shape[1],'height':image.shape[0],'rotation_inverse_checked':True,'model_input_shape':list(model_image.shape)}
        if parts is not None:row['shared_parts']=parts
        if refinement is not None:row['large_mask_refinement']=refinement
        atomic_json(receipt,row);rows.append(row);print(json.dumps(row),flush=True)
    report(len(frames),len(frames),'frames','AMG',force=True)
    result={'schema':'realsg_2d_mask_observations_v1','provider':'SAM2.1 AMG class-agnostic grid prompts','policy':policy,
            'source_manifest':str(Path(a.source_manifest).resolve()),'frames':rows,'complete_for_selected_source':len(rows)==len(source['frames']),
            'GT_used':False,'v19_used':False,'text_prompt_used':False}
    atomic_json(out/'mask_manifest.json',result)

if __name__=='__main__':main()
