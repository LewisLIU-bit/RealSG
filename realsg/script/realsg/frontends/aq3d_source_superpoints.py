"""Generate geometry-only Segmentator point superpoints for all A2 frontends."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import torch

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def point_edges(xyz, k, radius, *, packed, workers=None, block=None):
    """Keep the reference KNN tie order and lexicographic undirected edge order."""
    from realsg.execution_tuning import query_workers
    tree = cKDTree(xyz)
    if workers is None:
        workers = query_workers(tree, xyz, k+1, 'superpoints')
    if not packed or len(xyz) >= 2**32 or not np.isfinite(radius):
        dist, nn = tree.query(xyz, k=k+1, workers=workers)
        del tree
        rows = np.repeat(np.arange(len(xyz)), k)
        cols = nn[:, 1:].reshape(-1)
        valid = (dist[:, 1:].reshape(-1) > 1e-7) & (dist[:, 1:].reshape(-1) <= radius)
        edges = np.stack([rows[valid], cols[valid]], 1)
        return np.unique(np.sort(edges, axis=1), axis=0).astype(np.int64)

    # Only the query rows are chunked. All rows search the same full tree.
    block = block or max(1, 2**21 // (k+1))
    keys = np.empty(len(xyz)*k, dtype=np.uint64)
    cursor = 0
    for start in range(0, len(xyz), block):
        dist, nn = tree.query(xyz[start:start+block], k=k+1, workers=workers)
        local, rank = np.nonzero((dist[:, 1:] > 1e-7) & (dist[:, 1:] <= radius))
        cols = nn[local, rank+1]
        local += start
        part = keys[cursor:cursor+len(local)]
        part[:] = np.minimum(local, cols)
        part <<= 32
        part |= np.maximum(local, cols).astype(np.uint64)
        cursor += len(part)
        del dist, nn, local, rank, cols, part
    del tree
    # The high 32 bits hold the smaller endpoint. Integer sort therefore
    # produces the exact order of unique(sorted_edges, axis=0).
    keys = keys[:cursor]
    keys.sort()
    distinct = np.empty(cursor, dtype=bool)
    distinct[:1] = True
    np.not_equal(keys[1:], keys[:-1], out=distinct[1:])
    keys = keys[distinct]
    del distinct
    edges = np.empty((len(keys), 2), dtype=np.int64)
    for start in range(0, len(keys), 2**21):
        part = keys[start:start+2**21]
        edges[start:start+len(part), 0] = part >> 32
        edges[start:start+len(part), 1] = part & 0xffffffff
    return edges

def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from realsg.progress import report
    from realsg.execution_tuning import automatic
    report(0,1,'operation','native_compute',force=True)
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--k",type=int,default=12)
    p.add_argument("--radius",type=float,default=.10)
    p.add_argument("--threshold",type=float,default=.01)
    p.add_argument("--min-size",type=int,default=20)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[4]
    from realsg.deployment import installed_path
    build=installed_path('aq3d_build', root/"realsg/script/thirdparty/aq3d_segmentator/csrc/build")
    sys.path.insert(0,str(build))
    import libsegmentator
    source=np.load(a.source,allow_pickle=False)
    xyz=np.ascontiguousarray(source["points"],dtype=np.float32)
    normal=np.ascontiguousarray(source["normals"],dtype=np.float32)
    assert np.isfinite(xyz).all() and np.isfinite(normal).all()
    report(0,1,'operation','superpoint_knn',force=True)
    edges = point_edges(xyz, a.k, a.radius, packed=automatic())
    start=time.monotonic()
    report(1,1,'operation','superpoint_knn',force=True)
    report(0,1,'operation','native_segmentator',force=True)
    s=libsegmentator.segment_point(
        torch.from_numpy(xyz),torch.from_numpy(normal),torch.from_numpy(edges),
        a.threshold,a.min_size).numpy()
    _,s=np.unique(s,return_inverse=True)
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    report(1,1,'operation','native_segmentator',force=True)
    np.save(out,s.astype(np.int32))
    report={"source":str(Path(a.source).resolve()),"source_sha256":sha(a.source),
            "source_points":len(xyz),"edges":len(edges),"superpoints":int(s.max()+1),
            "output":str(out),"sha256":sha(out),
            "algorithm":"official kenomo/segmentator segment_point",
            "code":str(root/"realsg/script/thirdparty/aq3d_segmentator/csrc/segmentator.cpp"),
            "code_sha256":sha(root/"realsg/script/thirdparty/aq3d_segmentator/csrc/segmentator.cpp"),
            "compiled_library_sha256":sha(build/"libsegmentator.so"),
            "parameters":{"knn":a.k,"edge_radius_m":a.radius,
                          "kThresh":a.threshold,"segMinVerts":a.min_size},
            "runtime_seconds":time.monotonic()-start,
            "supervision":"none; source normals and geometric neighbor edges only",
            "training_preprocess_difference":"point knn graph rather than mesh face edges"}
    out.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__=="__main__":main()
