"""Immutable full-parent mask inventory and fixed-identity contracts."""
from __future__ import annotations
import hashlib, json, os, tempfile
from pathlib import Path
import numpy as np
from .frontend_contract import json_sha
from .fine_view_selection import POLICY as VIEW_POLICY
from .stage_evidence import asset
from .gpt_vision import atomic_json

ROUTE = 'fixed_identity_segmast3r'
EXCLUDED_FINE_DISPOSITIONS = frozenset({'exclude_outdoor', 'exclude_non_object'})
POLICY = {'schema':'fine_fixed_identity_point_v3','seed_views':VIEW_POLICY['maximum_views'],'review_batch_frames':5,
          'appearance_min':0.02,'winner_gap':0.005,'spatial_weight':0.20,
          'spatial_conflict_fraction':0.10,'top_views':2,
          'review_frame_fraction_strict':0.25,'mask_page_size':8,
          'mask_hierarchy':'original_leaf_masks_exact_support_v1'}

def is_non_object_identity(identity):
    """Whether an identity is a reviewed non-instance omitted from Fine output."""
    return isinstance(identity, dict) and identity.get('disposition')=='exclude_non_object'


def is_excluded_fine_identity(identity):
    """Whether an identity is retained for audit but omitted from Fine output."""
    return isinstance(identity, dict) and identity.get('disposition') in EXCLUDED_FINE_DISPOSITIONS

def write_npz(path, **arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name)
    try:
        with os.fdopen(fd,'wb') as f: np.savez_compressed(f,**arrays)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def mask_key(record):
    return json.dumps([str(record['parent_id']),str(record['frame_id']),record['mask_uid']],separators=(',',':'))

def rows_of(record):
    with np.load(record['support']['path'],allow_pickle=False) as z:return z['source_rows'].copy()


def raw_rows_of(record):
    with np.load(record['support']['path'],allow_pickle=False) as z:
        return z['raw_row_ids'].copy()


def parent_frames(inventory,parent_id):
    return set(inventory.get('parent_frames',{}).get(str(parent_id),
        [m['frame_id'] for m in inventory['masks'] if int(m['parent_id'])==int(parent_id)]))

def validate_inventory(inventory, coarse_owner, rows_loader=rows_of):
    own=np.asarray(coarse_owner);domain=np.isin(own,inventory['parent_ids']);covered=np.zeros(len(own),bool)
    keys=set()
    for m in inventory['masks']:
        key=mask_key(m)
        if key in keys:raise ValueError('Duplicate mask key')
        keys.add(key);rows=np.asarray(rows_loader(m))
        if rows.ndim!=1 or rows.dtype.kind not in 'iu' or np.any(rows<0) or np.any(rows>=len(own)):
            raise ValueError('Invalid mask source indices')
        if len(np.unique(rows))!=len(rows) or np.any(own[rows]!=int(m['parent_id'])):
            raise ValueError('Mask support crosses final parent or repeats source rows')
        covered[rows]=True
    ref=inventory.get('raw_coverage')
    if not ref:raise ValueError('RAW_SOURCE_COVERAGE_FAILED: raw coverage receipt required')
    with np.load(ref['path'],allow_pickle=False) as z:
        raw_rows=z['source_rows'];gaps=z['mask_gap_rows']
    if not np.array_equal(raw_rows,np.flatnonzero(domain)):
        raise ValueError('RAW_SOURCE_COVERAGE_FAILED: parent source lacks real measurement')
    if not np.array_equal(gaps,np.flatnonzero(domain&~covered)):
        raise ValueError('Mask gap receipt differs from actual supports')
    missing=set(map(int,inventory['parent_ids']))-set(int(m['parent_id']) for m in inventory['masks'])
    if missing:
        valid=set(map(int,inventory.get('maskless_parent_ids',[])))
        if not missing<=valid:raise ValueError('Parent has no masks: '+str(sorted(missing-valid)))
    return covered

def leaf_indices(masks):
    """Keep minimal nonempty masks, breaking equal-mask ties by input order."""
    areas = [np.count_nonzero(mask) for mask in masks]
    leaves = []
    # A container must include at least the first pixel of the smaller mask.
    # This cheap necessary condition avoids most full-resolution comparisons.
    first_pixel = np.empty(len(masks), dtype=np.intp)
    for i in sorted(range(len(masks)), key=areas.__getitem__):
        if not areas[i]:
            continue
        current = np.asarray(masks[i], dtype=bool).ravel()
        for index in np.flatnonzero(current[first_pixel[:len(leaves)]]):
            leaf = np.asarray(masks[leaves[index]], dtype=bool).ravel()
            if current[leaf].all():
                break
        else:
            first_pixel[len(leaves)] = current.argmax()
            leaves.append(i)
    return leaves


def sibling_evidence(row, uids):
    """Translate local output indices to stable mask UIDs before parent clipping."""
    audit = row.get('surface_refinement')
    if audit is None:
        return []
    lineage = audit['lineage']
    if len(lineage) != len(uids) or any(type(i) is not int or not 0 <= i < audit['base_count'] for i in lineage):
        raise ValueError('Invalid shared AMG lineage')
    pairs = []
    for item in audit['sibling_votes']:
        left, right = item['indices']
        counts = [item[k] for k in ('together', 'apart', 'unknown')]
        if (not 0 <= left < right < len(uids) or lineage[left] != lineage[right]
                or any(type(v) is not int or v < 0 for v in counts) or sum(counts) > audit['reference_count']):
            raise ValueError('Invalid shared AMG sibling evidence')
        pairs.append([uids[left], uids[right], *counts])
    return pairs


def build_parent_inventory(coarse_dir, amg_path, out, original_owner=None):
    from .amg_backtracking import mapped_masks
    from .mask_entities import ensure_mask_uids
    import cv2
    coarse_dir=Path(coarse_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    source_path=coarse_dir/'final_source_manifest.json';source=json.loads(source_path.read_text())
    coarse=np.load(coarse_dir/'final_owner.npy',allow_pickle=False)
    domain=json.loads((coarse_dir.parent/'coarse_objects/domain.json').read_text())
    parents=sorted(map(int,domain['retained_proposal_ids']))
    mm=json.loads(Path(amg_path).read_text());byframe={str(f['frame_id']):f for f in mm['frames']}
    with np.load(source['raw_measurements']['path'],allow_pickle=False) as z:
        raw={k:z[k].copy() for k in ('frame_index','rgb_uv','depth_uv','raw_to_source')}
    nr=len(raw['frame_index'])
    if (raw['frame_index'].ndim!=1 or raw['raw_to_source'].shape!=(nr,)
        or raw['rgb_uv'].shape!=(nr,2) or raw['depth_uv'].shape!=(nr,2)
        or raw['frame_index'].dtype.kind not in 'iu' or raw['raw_to_source'].dtype.kind not in 'iu'
        or np.any(raw['frame_index']<0) or np.any(raw['frame_index']>=len(source['frames']))
        or np.any(raw['raw_to_source']<0) or np.any(raw['raw_to_source']>=len(coarse))):
        raise ValueError('Invalid raw measurement index domain')
    with np.load(source['source_geometry']['path'],allow_pickle=False) as z:
        source_ids=z['source_row_id'].copy() if 'source_row_id' in z.files else np.arange(len(coarse))
    rowmap=np.load(coarse_dir/'final_to_input_source_rows.npy',allow_pickle=False)
    if len(rowmap)!=len(coarse) or len(np.unique(rowmap))!=len(rowmap):raise ValueError('Invalid final/input source mapping')
    provenance=np.load(original_owner,allow_pickle=False) if original_owner else None
    from .entity_incidence import build_view_groups
    groups=build_view_groups(source_path)
    records=[];frames={};audit=[];pframes={str(p):[] for p in parents}
    raw_covered=np.zeros(len(coarse),bool)
    # Read each raw frame once instead of rescanning all measurements per parent.
    order=np.argsort(raw['frame_index'],kind='stable')
    bounds=np.searchsorted(raw['frame_index'][order],np.arange(len(source['frames'])+1))
    for fi,f in enumerate(source['frames']):
        from .progress import report
        report(fi,len(source['frames']),'frames','fine_inventory')
        fid=str(f['frame_id']);mr=byframe[fid]
        if asset(mr['mask_path'])['sha256']!=mr['mask_sha256'] or asset(f['rgb'])['sha256']!=mr['rgb_sha256']:
            raise ValueError('Original AMG/RGB SHA mismatch')
        ix=order[bounds[fi]:bounds[fi+1]];uv=raw['rgb_uv'][ix];duv=raw['depth_uv'][ix]
        h,w=map(int,f['rgb_shape'][:2]);dh,dw=map(int,f['depth_shape'][:2])
        sr=raw['raw_to_source'][ix]
        if np.any(sr<0) or np.any(sr>=len(coarse)):raise ValueError('Invalid raw/source mapping')
        retained=np.isin(coarse[sr],parents);ri=ix[retained];rs=sr[retained]
        depth=cv2.imread(f['depth'],cv2.IMREAD_UNCHANGED)
        if depth is None or depth.shape!=(dh,dw):raise ValueError('Invalid captured depth')
        if len(ri):
            ru=raw['rgb_uv'][ri].astype(np.int64);du=raw['depth_uv'][ri].astype(np.int64)
            rgb_ok=(ru[:,0]>=0)&(ru[:,0]<w)&(ru[:,1]>=0)&(ru[:,1]<h)
            dep_ok=(du[:,0]>=0)&(du[:,0]<dw)&(du[:,1]>=0)&(du[:,1]<dh)
            pix=np.where(rgb_ok,ru[:,1]*w+ru[:,0],-1)
            dep=np.full(len(ri),np.nan);dep[dep_ok]=depth[du[dep_ok,1],du[dep_ok,0]]/float(source['depth_scale'])
            all_uv=uv.astype(np.int64);all_duv=duv.astype(np.int64)
            all_good=(all_uv[:,0]>=0)&(all_uv[:,0]<w)&(all_uv[:,1]>=0)&(all_uv[:,1]<h)&(all_duv[:,0]>=0)&(all_duv[:,0]<dw)&(all_duv[:,1]>=0)&(all_duv[:,1]<dh)
            au=all_uv[all_good];ad=all_duv[all_good]
            az=depth[ad[:,1],ad[:,0]].astype(float)/float(source['depth_scale'])
            ap=au[:,1]*w+au[:,0];valid_z=np.isfinite(az)&(az>0)
            front=np.full(h*w,np.inf);np.minimum.at(front,ap[valid_z],az[valid_z])
            visible=rgb_ok&dep_ok&np.isfinite(dep)&(dep>0)
            visible[visible]=dep[visible]<=front[pix[visible]]+.005
            dst=out/'raw_index'/(json_sha(fid)+'.npz')
            write_npz(dst,source_rows=rs,raw_row_ids=ri,pixel_index=pix,depth_m=dep,
                      depth_pixel_index=np.where(dep_ok,du[:,1]*dw+du[:,0],-1),visible=visible)
            frames[fid]={'frame_id':fid,'rgb':asset(f['rgb']),'rgb_shape':[h,w],
                         'pose':asset(f['pose']),'depth':asset(f['depth']),
                         'raw_index':asset(dst),'mask_keys':[]}
            raw_covered[rs]=True
            for pid in sorted(set(map(int,coarse[rs]))):pframes[str(pid)].append(fid)
        safe=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)&(duv[:,0]>=0)&(duv[:,0]<dw)&(duv[:,1]>=0)&(duv[:,1]<dh)
        ix=ix[safe];uv=uv[safe];duv=duv[safe]
        # Stored UV coordinates are int16. Widen before multiplication: even
        # a 192x256 RGB frame otherwise wraps the lower third to wrong pixels.
        uv=uv.astype(np.int64,copy=False)
        z=depth[duv[:,1],duv[:,0]].astype(np.float64)/float(source['depth_scale']);pixels=uv[:,1]*w+uv[:,0]
        good=np.isfinite(z)&(z>0);ix=ix[good];pixels=pixels[good];z=z[good]
        first=np.full(h*w,np.inf);np.minimum.at(first,pixels,z)
        near=z<=first[pixels]+0.005;ix=ix[near];pixels=pixels[near]
        source_rows=raw['raw_to_source'][ix]
        if np.any(source_rows<0) or np.any(source_rows>=len(coarse)):raise ValueError('Invalid raw/source mapping')
        uids=ensure_mask_uids(mr,mm)
        frame_records=[]
        with mapped_masks(mr['mask_path']) as masks:
            if masks.shape[1:]!=(h,w):raise ValueError('Mask coordinate mismatch')
            leaves=leaf_indices(masks)
            for mi in leaves:
                hit=np.asarray(masks[mi],bool).reshape(-1)[pixels]
                for pid in sorted(set(int(p) for p in coarse[source_rows[hit]])&set(parents)):
                    selected=hit&(coarse[source_rows]==pid);sr=np.unique(source_rows[selected])
                    if not len(sr):continue
                    # Parent clips support only; the original binary contour remains unchanged.
                    token=json_sha([pid,fid,uids[mi]]);dst=out/'mask_support'/(token+'.npz')
                    write_npz(dst,source_rows=sr,source_row_ids=source_ids[sr],raw_row_ids=ix[selected],
                              raw_source_rows=source_rows[selected],pixel_index=pixels[selected])
                    rec={'parent_id':pid,'frame_id':fid,'mask_uid':uids[mi],'amg_index':int(mi),
                         'mask_source':asset(mr['mask_path']),'support':asset(dst),'source_count':len(sr),
                         'original_region_ids':sorted(map(int,np.unique(provenance[rowmap[sr]]))) if provenance is not None else []}
                    records.append(rec);frame_records.append(mask_key(rec))
        if frame_records:
            frames[fid]['mask_keys']=frame_records
            siblings = sibling_evidence(mr, uids)
            if siblings:
                frames[fid]['sibling_votes'] = siblings
        audit.append({'frame_id':fid,'amg_count':len(uids),'minimal_count':len(leaves),'participating':len(frame_records)})
    covered=np.zeros(len(coarse),bool)
    for m in records:covered[rows_of(m)]=True
    coverage=out/'raw_coverage.npz'
    write_npz(coverage,source_rows=np.flatnonzero(raw_covered),
              mask_gap_rows=np.flatnonzero(np.isin(coarse,parents)&~covered))
    all_mask_parents={int(m['parent_id']) for m in records}
    inv={'schema':'realsg_fine_mask_inventory_v2','route':ROUTE,'policy':POLICY,
         'parent_ids':parents,'frames':frames,'masks':records,'source_row_count':len(coarse),
         'maskless_parent_ids':sorted(set(parents)-all_mask_parents),
         'parent_frames':pframes,'raw_coverage':asset(coverage),'view_groups':groups,
         'mask_gap_count':int(np.count_nonzero(np.isin(coarse,parents)&~covered)),
         'source':asset(source_path),'source_geometry':source['source_geometry'],'coarse_owner':asset(coarse_dir/'final_owner.npy'),
         'final_to_input_source_rows':asset(coarse_dir/'final_to_input_source_rows.npy'),
         'amg_manifest':asset(amg_path),'audit':audit}
    inv['coarse_semantics']=asset(coarse_dir/'final_semantics.json')
    # Preserve diagnostics even when input completeness fails before any paid call.
    try:validate_inventory(inv,coarse)
    except ValueError as exc:
        atomic_json(out/'inventory_failure.json',{'error':str(exc),'inventory':inv});raise
    inv['inventory_sha']=json_sha(inv);atomic_json(out/'inventory.json',inv)
    return inv

def select_seed_views(inventory,parent_id,maximum=None):
    from .fine_view_selection import select_views
    return select_views(inventory,parent_id,maximum)[0]


def validate_seed_response(request,response,rows_loader=rows_of):
    if set(response)!={'request_sha','entities','assignments'} or response['request_sha']!=request['request_sha']:
        raise ValueError('Invalid fixed identity response binding/schema')
    pid=int(request['parent_id']);entities=response['entities'];ids=[]
    if not isinstance(entities,list) or not entities:raise ValueError('Empty identity table')
    for e in entities:
        fields=set(e);core={'entity_id','name','description'}
        if fields not in (core,core|{'disposition','disposition_reason','evidence_frame_ids'}):raise ValueError('Invalid identity fields')
        if any(not isinstance(e[k],str) or not e[k].strip() for k in core):raise ValueError('Invalid identity')
        if request.get('outdoor_disposition_protocol') and fields==core:raise ValueError('Explicit indoor/outdoor disposition required')
        if fields!=core:
            if e['disposition'] not in {'indoor','exclude_outdoor'}:raise ValueError('Invalid identity disposition')
            if not isinstance(e['disposition_reason'],str) or not e['disposition_reason'].strip():raise ValueError('Missing disposition evidence')
            frames=e['evidence_frame_ids']
            if not isinstance(frames,list) or not frames or any(not isinstance(f,str) for f in frames) or not set(frames)<=set(request.get('seed_frames',[m['frame_id'] for m in request['masks']])):raise ValueError('Disposition cites unseen frame')
        if not e['entity_id'].startswith('p'+str(pid)+':e') or e['name'].lower() in {'remain','unresolved','mixed','uncertain','unknown'}:raise ValueError('Invalid identity label')
        ids.append(e['entity_id'])
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate entity ID')
    expected={(m['frame_id'],m['mask_uid']):m for m in request['masks']};found={};support={i:set() for i in ids}
    for a in response['assignments']:
        if set(a)!={'frame_id','mask_uid','entity_id'}:raise ValueError('Invalid seed assignment')
        key=(a['frame_id'],a['mask_uid']);eid=a['entity_id']
        if key not in expected or key in found or eid not in support:raise ValueError('Unseen/duplicate seed key or entity')
        found[key]=eid;support[eid].update(map(int,rows_loader(expected[key])))
    if set(found)!=set(expected) or any(not r for r in support.values()):raise ValueError('Incomplete seed coverage or unsupported identity')
    for e in entities:
        if e.get('disposition')=='exclude_outdoor':
            actual={key[0] for key,eid in found.items() if eid==e['entity_id']}
            if not set(e['evidence_frame_ids'])<=actual:raise ValueError('Outdoor evidence does not show assigned target')
    labels={mask_key(expected[k]):eid for k,eid in found.items()}
    from .fine_mask_assignment import reconcile_source_claims
    draft={'labels':labels,'seed_keys':list(labels),'review_keys':[]}
    reconcile_source_claims(list(expected.values()),draft,rows_loader)
    return labels
