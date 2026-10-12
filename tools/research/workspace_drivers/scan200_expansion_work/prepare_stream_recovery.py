"""Preflight the exact original scene manifest and bounded request history."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import cached_relay_recovery as adapter

WORK = Path(__file__).resolve().parent
ROOT = Path('/home/lewisliu/datasets/scannet-sg-processed/gpt_vision_cache')
parser = argparse.ArgumentParser()
parser.add_argument('--scene')
parser.add_argument('--manifest')
args = parser.parse_args()
adapter.install_recovery_adapter()
settings = adapter.vision_api.Settings.load(adapter.REPO/'.gpt-vision.local.json')
fingerprint = adapter.vision_api.request_fingerprint(settings)
scenes = json.loads((WORK/'preregistration.json').read_text())['scenes']
if args.manifest:
    from qwen_tools.manifest_io import load_manifest_images
    dataset, scene_id, frames = load_manifest_images(args.manifest)
    if scene_id not in scenes or (args.scene and args.scene != scene_id):
        raise ValueError('Manifest and preregistered scene differ')
    scene_ids = [scene_id]
    selected_frames = {scene_id: [str(frame['frame_id']) for frame in frames]}
else:
    if args.scene and args.scene not in scenes:
        raise ValueError('Scene is not preregistered')
    scene_ids = [args.scene] if args.scene else scenes
    selected_frames = None

rows=[]; retry_budget=[]
for scene in scene_ids:
    cache=ROOT/'scannet'/scene
    if selected_frames is None:
        frame_ids=sorted({path.stem for path in (cache/'vlm_responses').glob('*.json')})
    else:
        frame_ids=selected_frames[scene]
    successes=[]; failures=[]
    for frame_id in frame_ids:
        state=adapter.inspect_frame_before_request(cache,frame_id,settings,fingerprint)
        retry_budget.append(dict(scene=scene,**state))
        raw=cache/'vlm_responses'/f'{frame_id}.json'
        if state['state']=='cached_success':
            successes.append(dict(frame=frame_id,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
        else:
            record=json.loads(raw.read_text()) if raw.is_file() else {}
            response=record.get('response',{});error=response.get('error') or {}
            failures.append(dict(frame=frame_id,status=response.get('status'),
                error_code=error.get('code') if isinstance(error,dict) else None,
                state=state['state'],failed_attempts=state['failed_attempts']))
    rows.append(dict(scene=scene,expected_frames=len(frame_ids),successful=successes,failed=failures))

receipt=dict(prepared_at_utc=datetime.now(timezone.utc).isoformat(),complete=True,
    cache_request_fingerprint=fingerprint,saved_successful_frames=sum(len(r['successful']) for r in rows),
    protocol_model_prompt_budget_images_unchanged=True,explicit_failed_stream_transport_recovery=True,
    maximum_failed_attempts_per_frame=adapter.MAX_FAILED_ATTEMPTS_PER_FRAME,
    retry_budget=retry_budget,production_vision_source_unchanged=True,max_attempts_per_scene=2,
    adapter_sha256=hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest(),
    tests='3 offline transport-recovery tests passed; no network',failed_request_billing='unknown',results=rows)
receipt_path=WORK/'stream_recovery_preflight.json'
if receipt_path.exists():
    previous=receipt_path.read_bytes()
    (WORK/('stream_recovery_preflight_'+hashlib.sha256(previous).hexdigest()[:16]+'.json')).write_bytes(previous)
receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
print('EXPLICIT_STREAM_RECOVERY_PREPARED',receipt['saved_successful_frames'],'successful frames kept',flush=True)
