"""Read-only SpatialLM architecture stage. Source points are never cropped here."""
from __future__ import annotations
import argparse
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types
import numpy as np

SCRIPT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPT))
from realsg.spatial_layout import alignment, parse_architecture, line_geometry, save_json, sha256


def sdpa_varlen(qkv, cu_seqlens, max_seqlen, dropout_p=0., softmax_scale=None, **kwargs):
    """Packed self-attention via Torch SDPA, same lengths/scale/weights as upstream.

    Avoid a FlashAttention extension tied to a different CUDA/PyTorch ABI.
    Group equal sequence lengths; chunk groups to bound memory.
    """
    import torch
    from torch.nn import functional as F
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).cpu().tolist()
    starts = cu_seqlens[:-1].cpu().tolist()
    result = torch.empty_like(qkv[:, 0])
    for length in sorted(set(lengths)):
        selected = [i for i, value in enumerate(lengths) if value == length]
        for lo in range(0, len(selected), 8):
            indices = selected[lo:lo+8]
            batch = torch.stack([qkv[starts[i]:starts[i]+length] for i in indices])
            q, k, v = (batch[:, :, j].transpose(1, 2) for j in range(3))
            output = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p,
                                                   scale=softmax_scale).transpose(1, 2)
            for j, i in enumerate(indices):
                result[starts[i]:starts[i]+length] = output[j]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-manifest', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve(strict=True)
    cfg = json.loads(cfg_path.read_text())
    repo = Path(cfg['repository']).resolve(strict=True)
    model_path = Path(cfg['model_path']).resolve(strict=True)
    sys.path.insert(0, str(repo))
    import torch
    import open3d as o3d
    import spatiallm
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from spatiallm.model import sonata_encoder
    from spatiallm.pcd import cleanup_pcd, get_points_and_colors
    from realsg.spatial_boundary import verify_model
    verify_model(cfg)
    upstream = importlib.import_module('inference')
    sonata_encoder.flash_attn = types.SimpleNamespace(flash_attn_varlen_qkvpacked_func=sdpa_varlen)
    manifest_path = Path(args.source_manifest).resolve(strict=True)
    source = json.loads(manifest_path.read_text())
    geometry_path = Path(source['source_geometry']['path'])
    if not geometry_path.is_absolute():
        product_root = manifest_path.parents[2]
        geometry_path = product_root / geometry_path
    geometry_path = geometry_path.resolve(strict=True)
    if sha256(geometry_path) != source['source_geometry']['sha256']:
        raise ValueError('Source geometry SHA changed')
    z = np.load(geometry_path, allow_pickle=False)
    points, colors, normals = z['points'], z['colors'], z['normals']
    R, evidence = alignment(points, normals, cfg['up_axis'])
    out = Path(args.output);out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg['seed'])
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                                local_files_only=True)
    model.to('cuda');model.set_point_backbone_dtype(torch.float32);model.eval()
    bins = int(model.config.point_config['num_bins'])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(float) @ R.T))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(float) / 255.)
    cloud = cleanup_pcd(cloud, voxel_size=spatiallm.Layout.get_grid_size(bins))
    aligned_points, aligned_colors = get_points_and_colors(cloud)
    if not len(aligned_points) or (np.ptp(aligned_points, axis=0) >= 32.).any():
        raise ValueError('Empty or out-of-range SpatialLM input')
    min_extent = aligned_points.min(0)
    tensor = upstream.preprocess_point_cloud(aligned_points, aligned_colors,
                                              spatiallm.Layout.get_grid_size(bins), bins)
    np.save(out/'model_input.npy', tensor.cpu().numpy(), allow_pickle=False)
    save_json(out/'input_binding.json', {
        'source_manifest': {'path': str(manifest_path), 'sha256': sha256(manifest_path)},
        'source_geometry': source['source_geometry'], 'config': {'path': str(cfg_path), 'sha256': sha256(cfg_path)},
        'model_identity': json.loads((model_path/'model_identity.json').read_text()),
        'repository_revision': cfg['repository_revision'],
        'adapter_sha256': sha256(__file__),
        'world_to_aligned': {'rotation': R.tolist(), **evidence},
        'post_cleanup_min_extent': min_extent.tolist(), 'num_bins': bins,
        'input_point_count': len(points), 'model_point_count': tensor.shape[1],
        'model_input_sha256': sha256(out/'model_input.npy'),
        'attention_backend': 'torch_sdpa_varlen_equivalent',
        'cleanup_affects_model_copy_only': True, 'source_membership_changed': False,
        'dtype': 'language=bfloat16; point_backbone=float32; packed_attention=float16',
        'seed': cfg['seed'], 'runtime_torch': torch.__version__,
        'runtime_transformers': importlib.import_module('transformers').__version__})
    print(json.dumps({'event':'model_input_ready','source_points':len(points),
                      'model_points':tensor.shape[1]}), flush=True)
    template=(repo/'code_template.txt').read_text()
    prompt='<|point_start|><|point_pad|><|point_end|>Detect walls, doors, windows. The reference code is as followed: '+template
    conversation=[{'role':'system','content':'You are a helpful assistant.'}, {'role':'user','content':prompt}]
    ids=tokenizer.apply_chat_template(conversation,add_generation_prompt=True,return_tensors='pt').to('cuda')
    base_seed=int(cfg['seed']);candidates=[];attempt_rows=[];max_attempts=3
    for attempt in range(max_attempts):
        seed=base_seed+attempt
        set_seed(seed)
        with torch.inference_mode():
            generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),point_clouds=tensor,
                max_new_tokens=cfg['max_new_tokens'],do_sample=True,temperature=.6,top_p=.95,top_k=10,
                num_beams=1,use_cache=True,pad_token_id=tokenizer.eos_token_id)
        tokens=generated[0,ids.shape[1]:].cpu().tolist()
        text=tokenizer.decode(tokens,skip_special_tokens=True)
        entities,errors=parse_architecture(text,num_bins=bins,min_extent=min_extent,rotation=R)
        complete=bool(tokens and tokens[-1]==tokenizer.eos_token_id)
        candidate={'schema':'realsg_layout_candidates_v1','stage':'layout','prediction_only':True,
          'source_manifest':str(manifest_path),'source_manifest_sha256':sha256(manifest_path),
          'source_rgb':str(manifest_path.parents[2]/'source_rgb.ply'),
          'coordinate_frame':source['coordinate_frame'],'length_unit':'m',
          'world_to_aligned':{'rotation':R.tolist(),**evidence},
          'entities':entities,'parse_errors':errors,'generation_complete':complete,
          'eligible_for_boundary_review':False,
          'crop_approved':False,'source_membership_changed':False,
          'line_geometry_world':line_geometry(entities,R),
          'counts':{k:sum(e['kind']==k for e in entities) for k in ('wall','door','window')},
          'elapsed_s':None}
        row={'seed':seed,'token_ids':tokens,'eos_seen':complete,
             'max_new_tokens':cfg['max_new_tokens'],'generated_tokens':len(tokens),
             'do_sample':True,'temperature':.6,'top_p':.95,'top_k':10}
        candidates.append({'layout':candidate,'generation':row})
        from realsg.spatial_boundary import validate_layout_candidate
        boundary=None
        try:
            boundary=validate_layout_candidate(candidate,cfg['margin_m'])
            valid=True;reason=None
        except ValueError as exc:
            valid=False;reason=str(exc)
        attempt_rows.append({'attempt':attempt+1,'seed':seed,'valid':valid,'reason':reason,
                             'generated_tokens':len(tokens),'parse_error_count':len(errors),
                             'counts':candidate['counts']})
        attempt_dir=out/f'attempt_{attempt+1:02d}';attempt_dir.mkdir(parents=True,exist_ok=True)
        save_json(attempt_dir/'layout.json',candidate)
        save_json(attempt_dir/'generation.json',row)
        (attempt_dir/'prediction.txt').write_text(text,encoding='utf-8')
        save_json(attempt_dir/'validation.json',{'attempt':attempt+1,'seed':seed,'valid':valid,
            'reason':reason,'boundary':boundary})
        print(json.dumps({'event':'layout_attempt','attempt':attempt+1,'max_attempts':max_attempts,
                          'valid':valid,'reason':reason,'parse_errors':len(errors),'counts':candidate['counts']}),flush=True)
        if valid:break
    from realsg.spatial_boundary import select_boundary_candidate
    selected,boundary,status=select_boundary_candidate(candidates,cfg['margin_m'],max_attempts)
    selected=copy.deepcopy(selected)
    selected['eligible_for_boundary_review']=bool(status['applied'])
    selected['boundary_validation']=status
    selected['validated_boundary']=boundary
    selected['elapsed_s']=time.monotonic()-start
    selected_index=next((i for i,c in enumerate(candidates) if c['layout']==selected),len(candidates)-1)
    selected_generation={**candidates[selected_index]['generation'],'layout_attempts':attempt_rows,
                         'selected_seed':candidates[selected_index]['generation']['seed'],
                         'selected_attempt':selected_index+1,'max_attempts':max_attempts}
    (out/'prediction.txt').write_text(json.dumps(selected['entities'],ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save_json(out/'generation.json',selected_generation)
    save_json(out/'layout.json',selected)
    save_json(out/'completion.json',{'status':'boundary_validated' if status['applied'] else 'fallback_uncropped',
        'generation_complete':selected['generation_complete'],'parse_error_count':len(selected['parse_errors']),
        'attempt_count':len(candidates),'attempts':attempt_rows,'boundary_applied':status['applied'],
        'counts':selected['counts'],'source_points':len(points),
        'source_geometry_sha256_after':sha256(geometry_path),'source_membership_changed':False,
        'layout_sha256':sha256(out/'layout.json'),'no_crop':True})
    if sha256(geometry_path)!=source['source_geometry']['sha256']:
        raise ValueError('Read-only source changed during layout inference')
    print(json.dumps({'event':'layout_complete','counts':selected['counts'],
                      'parse_errors':len(selected['parse_errors']),'generation_complete':selected['generation_complete'],
                      'boundary_applied':status['applied'],'attempt_count':len(candidates),
                      'elapsed_s':selected['elapsed_s']}),flush=True)

if __name__=='__main__':main()
