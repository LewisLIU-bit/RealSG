"""One frozen native MV3DIS local frontend pass on the 168 preregistered RGBs."""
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

WORK=Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin/v20_work')
REPO=Path('/home/lewisliu/PartAware-SG')
SOURCE=WORK/'baseline_sources/MV3DIS-3f1b7023c45c6d08dedbf9db3201e2f0620378c0'
SERVICE=WORK/'six_scene_runtime/mv3dis_hypersim_frontend_v1'
DATA=Path('/home/lewisliu/baselines/mv3dis_hypersim_inputs')
PY='/home/lewisliu/baselines/mv3dis-env/bin/python'
SCENES=('ai_005_001','ai_008_005','ai_010_003')
sys.path[:0]=[str(REPO/'scannet/script'),str(WORK/'independent_entity_frontend')]
from partaware.geometry import load_capture
from entity_cache import verified_file
import numpy as np
import cv2

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp'); temp.write_text(json.dumps(obj,indent=2)+'\n'); os.replace(temp,path)

def main():
    SERVICE.mkdir(exist_ok=True)
    lock=(SERVICE/'service.lock').open('a+'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (SERVICE/'frozen_spec.json').exists(), 'Existing run declared: inspect, do not duplicate'
    assert not DATA.exists(), 'Existing native inputs need audit, do not overwrite'
    DATA.mkdir()
    validation=json.loads((WORK/'hypersim_transfer_inputs/validation_recovery_v2/receipt.json').read_text()); assert validation['complete']
    sources={str(p.relative_to(SOURCE)):sha(p) for p in sorted(SOURCE.rglob('*.py'))}
    rows=[]
    for scene,count in zip(SCENES,[34,67,67]):
        capture_path=WORK/'six_scene_runtime/cropformer_new_hypersim'/(scene+'_capture_v2.json')
        capture=json.loads(capture_path.read_text()); manifest=verified_file(capture['manifest'])
        data,jobs,kd,kc,scale=load_capture(manifest)
        assert data['scene_id']==scene and len(jobs)==len(capture['frames'])==count and 'ground_truth_source' not in data
        color=DATA/scene/'color'; color.mkdir(parents=True)
        records=[]
        for i,(job,frame) in enumerate(zip(jobs,capture['frames'])):
            rgb=verified_file(frame['rgb']); assert job['frame_id']==frame['frame_id'] and job['rgb']==rgb
            # The native 3D loader requires jpg suffixes; cv2/PIL decode by file signature.
            # Symlink the unchanged original PNG bytes, with no JPEG recompression or image selection.
            dst=color/(f'{i:06d}.jpg'); dst.symlink_to(rgb)
            assert sha(dst)==frame['rgb']['sha256']
            original=cv2.imread(str(rgb)); native=cv2.imread(str(dst)); assert np.array_equal(original,native)
            records.append(dict(index=i,frame_id=frame['frame_id'],original_rgb=str(rgb),original_rgb_sha256=sha(rgb),
                                native_path=str(dst),decoded_pixels_identical=True))
        rows.append(dict(scene=scene,frames=count,manifest_sha256=sha(manifest),capture_sha256=sha(capture_path),records=records))
    names=DATA/'scenes.txt'; names.write_text('\n'.join(SCENES)+'\n')
    grounding=REPO/'scannet/script/thirdparty/Grounded-Segment-Anything/GroundingDINO'
    gd_weight=grounding.parent/'groundingdino_swint_ogc.pth'
    sam_weight=Path('/home/lewisliu/baselines/pretrained/sam2.1_hiera_large.pt')
    assert sha(gd_weight)=='3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799'
    assert sha(sam_weight)=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
    masks=DATA/'masks/2d_pth_score'
    command=[PY,str(SOURCE/'mask_generator/run.py'),'--detector','grounding','--data-root',str(DATA),
             '--scene-list',str(names),'--classes-file',str(SOURCE/'mask_generator/scannet200_classes.txt'),
             '--output-dir',str(masks),'--grounding-dino-root',str(grounding),
             '--detector-config',str(grounding/'groundingdino/config/GroundingDINO_SwinT_OGC.py'),
             '--detector-checkpoint',str(gd_weight),
             '--sam2-root',str(WORK/'baseline_sources/Grounded-SAM-2-b7a9c29f196edff0eb54dbe14588d7ae5e3dde28'),
             '--sam2-config','configs/sam2.1/sam2.1_hiera_l.yaml','--sam2-checkpoint',str(sam_weight),'--image-interval','1']
    save(SERVICE/'frozen_spec.json',dict(schema='eviscene.mv3dis_hypersim_native_frontend.v1',created_at_utc=now(),
        worker_sha256=sha(__file__),source_files=sources,inputs=rows,command=command,
        source_commit='3f1b7023c45c6d08dedbf9db3201e2f0620378c0',weight_sha256={'GroundingDINO':sha(gd_weight),'SAM2_1_L':sha(sam_weight)},
        classes_sha256=sha(SOURCE/'mask_generator/scannet200_classes.txt'),
        input_adapter='Symlinks to original PNG bytes with native-required .jpg suffix; decoded pixels exactly equal',
        GT_in_frontend=False,API_calls=0,training=False,original_125_ScanNet_frames_rerun=False,
        full_3D_AP_complete=False,full_official_paper_reproduction=False))
    state=dict(state='waiting_shared_GPU_lock',pid=os.getpid(),started_at_utc=now(),scenes=[],full_3D_AP_complete=False,API_calls=0,training=False)
    (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
    def status(): state['updated_at_utc']=now(); save(SERVICE/'service_status.json',state)
    status()
    try:
        with Path('/home/lewisliu/.cache/partaware-sg/gpu.lock').open('a+') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            state['state']='native_grounding_SAM2_frontend'; status()
            env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            with (SERVICE/'frontend.log').open('x') as log:
                result=subprocess.run(command,cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT)
        (SERVICE/'frontend.exit').write_text(str(result.returncode)+'\n')
        import torch
        for scene,count in zip(SCENES,[34,67,67]):
            path=masks/(scene+'.pth')
            if not path.is_file():
                state['scenes'].append(dict(scene=scene,state='missing_after_frontend')); continue
            data=torch.load(path,map_location='cpu',weights_only=False)
            assert len(data)==count and set(data)=={f'{i:06d}' for i in range(count)}
            state['scenes'].append(dict(scene=scene,state='frontend_complete_3D_pending',frames=count,path=str(path),sha256=sha(path)))
        assert sources=={str(p.relative_to(SOURCE)):sha(p) for p in sorted(SOURCE.rglob('*.py'))}
        state['state']='frontend_complete_3D_pending' if result.returncode==0 and len(state['scenes'])==3 and all(r['state'].startswith('frontend_complete') for r in state['scenes']) else 'failed_preserved_no_retry'
        state.update(official_source_unchanged=True,full_3D_AP_complete=False)
    except Exception as exc:
        state.update(state='failed_preserved_no_retry',failure=dict(type=type(exc).__name__,message=str(exc)))
        (SERVICE/'traceback.log').write_text(traceback.format_exc())
    finally:
        status(); (SERVICE/'service.exit').write_text('0\n' if state['state']=='frontend_complete_3D_pending' else '1\n')
    return 0 if state['state']=='frontend_complete_3D_pending' else 1

if __name__=='__main__': raise SystemExit(main())
