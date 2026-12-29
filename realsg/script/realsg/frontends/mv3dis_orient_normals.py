"""Normal sign-only source revision from real observation camera rays.

No points, colors, source ordering, depth, camera or pose are changed.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from realsg.execution_tuning import automatic, query_workers

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def observation_sums(centers, raw, count, *, block=65536):
    """Accumulate in raw row order, without a scene-sized float64 ray matrix."""
    frame, points, inverse = raw['frame_index'], raw['points'], raw['raw_to_source']
    if (frame.shape != (len(points),) or points.shape != (len(points), 3)
            or inverse.shape != frame.shape or inverse.dtype.kind not in 'iu'
            or frame.dtype.kind not in 'iu'):
        raise ValueError('Invalid observation array layout')
    sums = np.zeros((count, 3), dtype=np.float64)
    for start in range(0, len(points), block):
        sl = slice(start, start+block)
        ids, rows = frame[sl], inverse[sl]
        if ids.min() < 0 or ids.max() >= len(centers) or rows.min() < 0 or rows.max() >= count:
            raise ValueError('Invalid observation mapping')
        rays = centers[ids] - points[sl].astype(np.float64, copy=False)
        length = np.linalg.norm(rays, axis=1)
        if not (length > 1e-10).all():
            raise ValueError('Degenerate observation ray')
        rays /= length[:, None]
        rows = rows.astype(np.intp, copy=False)
        # Unbuffered addition retains every repeated source ID and the order
        # of floating-point additions across block boundaries.
        for k in range(3):
            np.add.at(sums[:, k], rows, rays[:, k])
    return sums

def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from realsg.progress import report
    report(0,1,'operation','native_compute',force=True)
    p=argparse.ArgumentParser();p.add_argument('--source-manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    manifest_path=Path(a.source_manifest);m=json.loads(manifest_path.read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    source_path=Path(m['source_geometry']['path']);raw_path=Path(m['raw_measurements']['path'])
    source_hash, raw_hash = sha(source_path), sha(raw_path)
    if source_hash != m['source_geometry']['sha256'] or raw_hash != m['raw_measurements']['sha256']:
        raise ValueError('Source geometry or raw measurement digest mismatch')
    with np.load(source_path,allow_pickle=False) as z:source={k:z[k] for k in z.files}
    xyz=source['points'];normal=source['normals'].astype(np.float64)
    policy={'operation':'normal sign-only v2','ray':'(raw camera center - raw measured xyz)/norm',
      'aggregation':'sum unit rays by exact raw_to_source','near_zero_sum_norm':1e-6,
      'flip':'dot(original normal, ray sum)<0 and sum norm>1e-6',
      'near_zero':'retain original normal, mark ambiguous','xyz_rgb_order_raw_inverse':'unchanged',
      'neighbor_diagnostic':'nearest nonself neighbor signed normal dot<0',
      'GT_used':False,'v19_used':False,'pose_optimized':False,
      'input_source_sha256':source_hash,'input_raw_sha256':raw_hash,
      'input_manifest_sha256':sha(manifest_path),'code_sha256':sha(__file__)}
    (out/'frozen_normal_policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    centers=np.stack([np.loadtxt(f['pose'])[:3,3] for f in m['frames']])
    with np.load(raw_path,allow_pickle=False) as raw:
        if automatic():
            sums = observation_sums(centers, raw, len(xyz))
        else:
            rays=centers[raw['frame_index']]-raw['points'].astype(float)
            length=np.linalg.norm(rays,axis=1);assert (length>1e-10).all();rays/=length[:,None]
            inverse=raw['raw_to_source'];sums=np.column_stack([np.bincount(inverse,weights=rays[:,k],minlength=len(xyz)) for k in range(3)])
            del rays, length, inverse
    magnitude=np.linalg.norm(sums,axis=1);ambiguous=magnitude<=1e-6
    flip=(np.einsum('ij,ij->i',normal,sums)<0)&~ambiguous
    oriented=source['normals'].copy();oriented[flip]*=-1
    tree = cKDTree(xyz)
    distances, nn = tree.query(xyz, k=2, workers=query_workers(tree, xyz, 2, 'normals'))
    neighbor = nn[:, 1]
    del tree, distances, normal
    old_dot=np.einsum('ij,ij->i',source['normals'],source['normals'][neighbor])
    new_dot=np.einsum('ij,ij->i',oriented,oriented[neighbor])
    del nn, neighbor
    source['normals']=oriented
    np.savez_compressed(out/'source_geometry.npz',**source)
    np.savez_compressed(out/'normal_orientation_evidence.npz',ray_sum=sums.astype(np.float32),
      ray_sum_norm=magnitude.astype(np.float32),flip=flip,ambiguous=ambiguous,
      old_nearest_dot=old_dot,new_nearest_dot=new_dot)
    unchanged, hashes = {}, {}
    with np.load(out/'source_geometry.npz',allow_pickle=False) as check:
        for key in source:
            if key == 'normals':continue
            saved = check[key]
            unchanged[key] = bool(np.array_equal(saved, source[key]))
            hashes[key] = array_sha(saved)
    if not all(unchanged.values()) or sha(source_path) != source_hash or sha(raw_path) != raw_hash:
        raise ValueError('Input or exported geometry changed during normal orientation')
    oriented_hash = sha(out/'source_geometry.npz')
    report={'policy':policy,'source_points':len(xyz),'flipped':int(flip.sum()),'ambiguous':int(ambiguous.sum()),
      'nearest_neighbor_negative_dot_before':int((old_dot<0).sum()),
      'nearest_neighbor_negative_dot_after':int((new_dot<0).sum()),
      'nearest_neighbor_conflict_fraction_before':float((old_dot<0).mean()),
      'nearest_neighbor_conflict_fraction_after':float((new_dot<0).mean()),
      'ray_sum_norm_quantiles':np.quantile(magnitude,[0,.01,.25,.5,.75,.99,1]).tolist(),
      'unchanged_source_arrays':unchanged,'unchanged_array_hashes':hashes,
      'old_source':str(source_path),'new_source':str(out/'source_geometry.npz'),
      'new_source_sha256':oriented_hash,
      'raw_measurements_reused_unchanged':{'path':str(raw_path),'sha256':raw_hash},
      'evidence_sha256':sha(out/'normal_orientation_evidence.npz'),
      'limitations':['Camera-facing sign is not globally oriented watertight mesh normals',
        'Thin two-sided surfaces may have conflicting rays; this changes only sign, not shape or pose']}
    (out/'normal_orientation_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    m['source_geometry']={'path':str(out/'source_geometry.npz'),'sha256':oriented_hash}
    m['normal_revision']={'profile':'camera_observation_sign_v2','parent_source':str(source_path),
      'parent_source_sha256':source_hash,'receipt':str(out/'normal_orientation_receipt.json'),
      'receipt_sha256':sha(out/'normal_orientation_receipt.json')}
    m['source_assets']+= [{'path':str(source_path),'sha256':source_hash},
      {'path':str(out/'normal_orientation_receipt.json'),'sha256':sha(out/'normal_orientation_receipt.json')}]
    (out/'source_manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    # RGB and XYZ are unchanged by normal orientation; reuse the source visualization.
    # Only the revised normals/source manifest are new stage data.
    print(json.dumps(report))

if __name__=='__main__':main()
