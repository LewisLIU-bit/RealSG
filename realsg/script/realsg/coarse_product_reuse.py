"""Restore a published coarse boundary for fine-only experiments, without fake stage receipts."""
from __future__ import annotations
import copy, hashlib, json, shutil, tarfile
from pathlib import Path
import numpy as np
from .stage_evidence import asset, nested_assets
from .gpt_vision import atomic_json
from .frontend_contract import json_sha


def read(path):
    return json.loads(Path(path).read_text())


def exact_subset(original, retained, rows):
    rows=np.asarray(rows)
    n=len(original['points'])
    if (rows.ndim!=1 or rows.dtype.kind not in 'iu' or len(rows)!=len(retained['points'])
        or np.any(rows<0) or np.any(rows>=n) or len(np.unique(rows))!=len(rows)):
        raise ValueError('Invalid published/source row mapping')
    if set(original)!=set(retained):raise ValueError('Source geometry fields differ')
    for key,value in retained.items():
        if not np.array_equal(value,original[key][rows]):
            raise ValueError('Published source differs from measured cache: '+key)
    return rows


def checked_extract(archive, destination):
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as stream:
        members=stream.getmembers()
        for member in members:
            target=(destination/member.name).resolve()
            if not target.is_relative_to(destination) or not (member.isfile() or member.isdir()):
                raise ValueError('Unsafe construction history member: '+member.name)
        stream.extractall(destination,members=members,filter='data')


def verify_boundary(build, capture=None, policy=None):
    build=Path(build);receipt=read(build/'coarse_product_reuse.json')
    nested_assets(receipt['outputs'])
    nested_assets(receipt.get('amg_assets',[]))
    if capture is not None:
        from .preprocessing_cache import capture_identity
        if capture_identity(capture)!=receipt['capture_identity']:
            raise ValueError('Coarse import capture changed')
    if policy is not None:
        from .preprocessing_cache import POLICY_DEFAULTS
        for key,default in POLICY_DEFAULTS.items():
            if policy.get(key,default)!=receipt['upstream_policy'].get(key,default):
                raise ValueError('Coarse import upstream policy changed: '+key)
    return receipt


def restore_boundary(product, history, measured_cache, build, capture, policy):
    """Import actual coarse ownership; validate raw depth membership against retained geometry."""
    from .preprocessing_cache import verify_build, build_path, capture_identity, POLICY_DEFAULTS
    from .product_format import package_manifest
    from .product_bundle import _decode_instance_ids, _validate_native
    from .stages.final_object_refinement import filtered_source_manifest
    from .entity_incidence import build_measurement_support, load_measurement_support
    from .stages.coarse_objects import export_objects
    product=Path(product).resolve(strict=True);history=Path(history).resolve(strict=True)
    cache=build_path(measured_cache);build=Path(build).resolve();build.mkdir(parents=True,exist_ok=True)
    receipt_path=build/'coarse_product_reuse.json'
    if receipt_path.exists():
        receipt=verify_boundary(build,capture,policy)
        if receipt['donors']!={'product':str(product),'history':str(history),'measured_cache':str(cache)}:
            raise ValueError('Coarse import donor changed')
        return receipt
    print(json.dumps({'stage':'coarse_import','status':'verifying_inputs'}),flush=True)
    verified=verify_build(measured_cache,capture=capture,policy=policy,mode='inputs')
    local=build/'coarse_import';local.mkdir(exist_ok=True)
    # Copy only the actual reusable product boundary. The public product remains immutable.
    index=package_manifest(product);digests={x['path']:x['sha256'] for x in index['files']}
    names=['product.json','source_rgb.ply','instance_cloud_coarse.ply','topology_map_coarse.json',
           *['construction/final/'+n for n in ['source_geometry.npz','ownership.npz','features.json','semantics.json']]]
    for name in names:
        if name not in digests:raise ValueError('Missing published coarse asset: '+name)
        dst=local/'product'/name;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copy2(product/name,dst)
        if asset(dst)['sha256']!=digests[name]:raise ValueError('Published coarse asset changed: '+name)
    archive_ref=asset(history);archive_receipt=read(history.parent/'receipt.json')
    if archive_receipt.get('sha256')!=archive_ref['sha256'] or archive_receipt.get('archive')!=history.name:
        raise ValueError('Construction history does not match its retained receipt')
    archive_copy=local/history.name
    if not archive_copy.exists():shutil.copy2(history,archive_copy)
    if asset(archive_copy)['sha256']!=archive_ref['sha256']:raise ValueError('Construction history copy changed')
    archived=local/'history'
    if not (local/'extracted.json').exists():
        checked_extract(archive_copy,archived)
        atomic_json(local/'extracted.json',{'archive':asset(archive_copy)})
    config=read(archived/'construction/configuration/build.json')['execution_policy.json']
    for key,default in POLICY_DEFAULTS.items():
        if policy.get(key,default)!=config.get(key,default):raise ValueError('Published coarse policy differs: '+key)
    old_source=read(archived/'construction/final/source_manifest.json')
    if old_source['scan_id']!=capture['scene_id'] or len(old_source['frames'])!=len(capture['frames']):
        raise ValueError('Published coarse belongs to another capture')
    measured=read(cache/'source_oriented/source_manifest.json')
    for old,new in zip(old_source['frames'],measured['frames']):
        if any(old[k]!=new[k] for k in ('frame_id','rgb_shape','depth_shape')):
            raise ValueError('Published coarse camera/frame order differs')
    old_geometry=local/'product/construction/final/source_geometry.npz'
    with np.load(old_geometry,allow_pickle=False) as z:retained={k:z[k].copy() for k in z.files}
    with np.load(measured['source_geometry']['path'],allow_pickle=False) as z:original={k:z[k].copy() for k in z.files}
    rows=exact_subset(original,retained,np.load(archived/'construction/final/final_to_input_source_rows.npy'))
    if np.any(np.diff(rows)<=0):raise ValueError('Filtered source order is not preserved')
    original_count=len(original['points'])
    del original,retained
    final=build/'final_object_refinement';native=final/'native';native.mkdir(parents=True,exist_ok=True)
    (native/'completion_receipt.json').unlink(missing_ok=True)
    keep=np.zeros(original_count,bool);keep[rows]=True
    print(json.dumps({'stage':'coarse_import','status':'restoring_measurements','source_rows':len(rows)}),flush=True)
    srcpath=final/'final_source_manifest.json'
    if not srcpath.exists():
        source,_,_,_,raw=filtered_source_manifest(measured,cache/'source_oriented/source_manifest.json',keep,final)
        del raw
        if source['counts']['raw_valid']!=old_source['counts']['raw_valid']:
            raise ValueError('Recovered raw measurement count differs from published coarse')
        # The exact historical geometry bytes are retained, not merely equal recompressed arrays.
        shutil.copy2(old_geometry,final/'final_source_geometry.npz')
        source['source_geometry']=asset(final/'final_source_geometry.npz')
        source['GT_used']=False;source['v19_used']=False
        atomic_json(srcpath,source)
    source=read(srcpath)
    shutil.copy2(archived/'construction/final/final_to_input_source_rows.npy',final/'final_to_input_source_rows.npy')
    np.save(final/'removed_source_rows.npy',np.flatnonzero(~keep))
    for src,dst in [('source_rgb.ply','source_rgb.ply'),('instance_cloud_coarse.ply','instance_cloud.ply')]:
        shutil.copy2(local/'product'/src,native/dst)
    graph=read(archived/'topology_map_coarse.json');graph['edge_hypotheses']={}
    graph['geometry_provenance']['source']='instance_cloud.ply'
    atomic_json(native/'topology_map.json',graph)
    with np.load(local/'product/construction/final/ownership.npz') as z:
        native_owner=z['owner'].copy();native_rows=z['export_to_source_row'].copy()
    if not np.array_equal(native_rows,np.arange(len(rows))):raise ValueError('Nonidentity native source mapping unsupported')
    idmap=read(archived/'construction/final/id_map.json')
    proposal_owner=np.zeros_like(native_owner)
    for pid,nid in idmap['proposal_to_native_id'].items():proposal_owner[native_owner==int(nid)]=int(pid)
    if np.any((native_owner>0)!=(proposal_owner>0)):raise ValueError('Incomplete parent ID map')
    np.save(final/'final_owner.npy',proposal_owner)
    shutil.copy2(local/'product/construction/final/ownership.npz',native/'ownership.npz')
    atomic_json(native/'id_map.json',idmap)
    # Restore archival relative references. They remain real paid evidence, never new observations.
    frame_paths={f'construction/raw/{kind}/{f["frame_id"]}{Path(f[field]).suffix}':f[field]
                 for f in source['frames'] for field,kind in [('rgb','rgb'),('depth','depth'),('pose','pose')]}
    def resolve(value):
        if value in frame_paths:return frame_paths[value]
        path=archived/value
        if not path.is_file():raise ValueError('Missing archived evidence: '+value)
        return str(path)
    def rebase(value):
        if isinstance(value,dict):return {k:rebase(v) for k,v in value.items()}
        if isinstance(value,list):return [rebase(v) for v in value]
        if isinstance(value,str) and value.startswith('construction/'):
            return resolve(value)
        return value
    observations=rebase(read(archived/'construction/final/observations.json'))
    from PIL import Image
    evidence=read(archived/'construction/evidence/images.json')
    restored_images=local/'images';restored_images.mkdir(exist_ok=True)
    for group in observations.values():
        for observation in group:
            ref=observation.get('source_rows')
            if isinstance(ref,dict) and 'array_key' in ref:
                with np.load(ref['path']) as z:observation['source_rows']=z[ref['array_key']].tolist()
            observation['images']=[]
            for digest in observation.pop('image_evidence',[]):
                desc=evidence[digest];dst=restored_images/(digest+'.png')
                if not dst.exists():
                    with Image.open(resolve(desc['rgb']['path'])) as im:
                        rgb=np.array(im.convert('RGB'))
                    x0,y0,x1,y1=desc['bbox_xyxy'];image=rgb[y0:y1,x0:x1].copy()
                    if 'overlay' in desc:
                        with np.load(resolve(desc['overlay']['path'])) as z:image.reshape(-1,3)[z['pixel_index']]=z['rgb']
                    if hashlib.sha256(image.tobytes()).hexdigest()!=desc['pixel_sha256']:
                        raise ValueError('Archived GPT image pixels differ')
                    Image.fromarray(image).save(dst)
                observation['images'].append(asset(dst))
            call=observation.get('call')
            if call and 'path' in call:
                src=Path(call['path']);dst=local/'gpt/calls'/src.name;dst.parent.mkdir(parents=True,exist_ok=True)
                if not dst.exists():shutil.copy2(src,dst)
                if asset(dst)['sha256']!=call['sha256']:raise ValueError('Archived paid call changed')
                observation['call']=asset(dst)
    for name,value in [('observations',observations),('semantics',read(archived/'construction/final/semantics.json')),
                       ('features',read(archived/'construction/final/features.json'))]:
        atomic_json(native/(name+'.json'),value);atomic_json(final/('final_'+name+'.json'),value)
    manifest=read(archived/'construction/final/semantic_manifest.json')
    manifest.update(source_manifest=asset(srcpath),source_row_count=len(rows),GT_used=False)
    atomic_json(native/'semantic_manifest.json',manifest);atomic_json(final/'final_semantic_manifest.json',manifest)
    # These supports describe the imported FINAL parent partition. They do not
    # claim to reconstruct the deleted original geometric proposals.
    shutil.copy2(final/'final_source_geometry.npz',native/'source_geometry.npz')
    supports={};proposals=[]
    for j,(pid,nid) in enumerate(idmap['proposal_to_native_id'].items()):
        selected=np.flatnonzero(native_owner==int(nid));key='imported_parent_'+str(j)
        supports[key]=selected;supports['native_'+str(nid)]=selected
        proposals.append({'proposal_id':pid,'native_id':str(nid),'indices_key':key,
            'raw_point_count':len(selected),'provider':'verified_published_coarse',
            'metadata':{'support_kind':'final_parent_partition','original_region_provenance_available':False}})
    np.savez_compressed(native/'supports.npz',**supports)
    atomic_json(native/'frontend_provenance.json',{'operation':'restore_published_coarse',
        'inputs':[asset(old_geometry),asset(archive_copy)],'proposals':proposals,
        'numeric_tolerances':{'box_containment_m':1e-7,'quaternion_norm':1e-8},
        'original_region_provenance_available':False})
    from .frontend_export import validate_frontend_export
    checks=validate_frontend_export(native)
    atomic_json(native/'validation.json',checks)
    atomic_json(native/'completion_receipt.json',{'status':'complete','operation':'restore_published_coarse',
        'assets':[{**asset(p),'path':p.name} for p in native.iterdir()
                  if p.is_file() and p.name!='completion_receipt.json']})
    _validate_native(native)
    xyz,labels=_decode_instance_ids(native/'instance_cloud.ply')
    with np.load(final/'final_source_geometry.npz') as z:
        if not np.array_equal(xyz,z['points']) or not np.array_equal(labels,native_owner):raise ValueError('Restored coarse PLY/ownership differs')
    if not (final/'final_support/support_manifest.json').exists():
        build_measurement_support(srcpath,proposal_owner,output_dir=final/'final_support')
    support=read(final/'final_support/support_manifest.json')
    # Exact old pixel/depth/source membership verifies recovery beyond merely equal point counts.
    keys=('pixel_index','source_index','source_row_id','raw_row_id','axial_z','owner')
    for fi,f in enumerate(source['frames']):
        if fi % 60 == 0:
            print(json.dumps({'stage':'coarse_import','status':'verifying_frame_support','completed':fi,'total':len(source['frames'])}),flush=True)
        expected=product/f'construction/masks/frame_{fi:06d}.npz'
        with np.load(expected) as a,np.load(support['frames'][str(f['frame_id'])]['arrays']['path']) as b:
            if any(not np.array_equal(a[k],b[k]) for k in keys):raise ValueError('Recovered coarse projection differs: '+str(f['frame_id']))
    if not (build/'coarse_objects/completion.json').exists():export_objects(native,build/'coarse_objects')
    # Segmentation and naming stages are imported as a boundary, not pretended to have run.
    outputs=[asset(p) for root in (final,build/'coarse_objects',local/'product',local/'images',local/'gpt')
             for p in root.rglob('*') if p.is_file()]
    outputs += [asset(archive_copy),asset(archived/'construction/final/observations.json')]
    amg=read(cache/'amg/mask_manifest.json')
    archived_masks={p.stem for p in (archived/'construction/masks/fine_original').glob('*.npz')}
    amg_assets=[asset(cache/'amg/mask_manifest.json')]
    for frame in amg['frames']:
        current=asset(frame['mask_path'])
        if current['sha256'] != frame['mask_sha256'] or current['sha256'] not in archived_masks:
            raise ValueError('Cached AMG differs from the original published masks')
        amg_assets.append(current)
    receipt={'operation':'restore_published_coarse_for_fine','donors':{'product':str(product),'history':str(history),'measured_cache':str(cache)},
        'capture_identity':capture_identity(capture),'upstream_policy':config,'source_rows':len(rows),
        'coarse_nodes':len(graph['object_nodes']['nodes']),'exact_geometry_fields':True,'all_frame_support_equal':True,'all_amg_bytes_equal':True,'amg_assets':amg_assets,
        'original_region_provenance_available':False,'new_upstream_model_calls':0,'new_upstream_gpt_calls':0,
        'outputs':outputs,'archive':asset(archive_copy)}
    atomic_json(receipt_path,receipt)
    print(json.dumps({'stage':'coarse_import','status':'complete','source_rows':len(rows),'coarse_nodes':receipt['coarse_nodes'],
                      'new_upstream_model_calls':0,'new_upstream_gpt_calls':0}),flush=True)
    return receipt
