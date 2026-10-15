"""Bind PTH frame keys to MV3DIS's exact native filename parser."""
import hashlib
import json
from pathlib import Path

import torch

WORK = Path(__file__).resolve().parent
INPUTS = Path('/home/lewisliu/baselines/mv3dis_inputs')
SOURCE = INPUTS / 'masks/2d_pth_score'
TARGET = INPUTS / 'masks_aligned/2d_pth_score'
SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if TARGET.exists():
        raise RuntimeError('MV3DIS frame-key adapter already exists')
    TARGET.mkdir(parents=True)
    rows = []
    for scene in SCENES:
        source = SOURCE / (scene + '.pth')
        value = torch.load(source, map_location='cpu', weights_only=False)
        if not isinstance(value, dict) or len(value) == 0:
            raise ValueError('Expected complete official per-scene mask cache')
        new = {}
        key_map = []
        for key, frame in value.items():
            native_key = str(int(key) % 100000)
            if native_key in new:
                raise ValueError('Frame parser would collide keys: ' + native_key)
            if len(frame['masks']) != len(frame['conf']) or len(frame['masks']) != len(frame['score']):
                raise ValueError('Mask/score tensor lengths disagree')
            new[native_key] = frame
            key_map.append({'cropformer_original_key': key, 'mv3dis_get_mask_list_key': native_key,
                            'image_filename_stem': key, 'mv3dis_parsed_numeric_frame': int(key) % 100000,
                            'mask_count': len(frame['masks'])})
        output = TARGET / (scene + '.pth')
        torch.save(new, output)
        roundtrip = torch.load(output, map_location='cpu', weights_only=False)
        if set(roundtrip) != set(new):
            raise ValueError('Adapted PTH key roundtrip failed')
        for key in new:
            original = new[key]
            decoded = roundtrip[key]
            if original['masks'] != decoded['masks']:
                raise ValueError('Mask RLEs changed')
            if not torch.equal(torch.as_tensor(original['conf']), torch.as_tensor(decoded['conf'])):
                raise ValueError('Scores changed')
            if not torch.equal(torch.as_tensor(original['score']), torch.as_tensor(decoded['score'])):
                raise ValueError('Mask scores changed')
        rows.append(dict(scene=scene, input_sha256=sha(source), adapted_sha256=sha(output),
                         entries=len(new), total_masks=sum(len(v['masks']) for v in new.values()),
                         raw_mask_and_score_tensors_preserved=True, keys=key_map))
    receipt = dict(schema='eviscene.MV3DIS_cropformer_frame_key_adapter.v1', complete=True,
                   source='signed frozen CropFormer v2 scene caches', target=str(TARGET),
                   reason='Official MV3DIS loader parses int(color_name[-9:-4]) then looks up str(frame_id), whereas original cache keys are six-character zero-padded stems.',
                   transformation='rekey str(original_numeric_id % 100000) to exactly match the official five-digit filename slice; masks, conf and score bytes/values unchanged.',
                   source_frame_names_unchanged=True, no_image_or_model_reinference=True,
                   no_threshold_change=True, no_GPT_or_API=True, GT_in_construction=False,
                   rows=rows, adapter_sha256=sha(__file__))
    out = WORK / 'six_scene_runtime/mv3dis_frame_key_adapter.json'
    out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'complete': True, 'scenes': SCENES,
                      'adapted_masks': sum(r['total_masks'] for r in rows)}))


if __name__ == '__main__':
    main()
