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
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from realsg.progress import report
    from realsg.execution_tuning import query_workers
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
    tree = cKDTree(xyz)
    dist,nn=tree.query(xyz,k=a.k+1,workers=query_workers(tree,xyz,a.k+1,'superpoints'))
    del tree
    rows=np.repeat(np.arange(len(xyz)),a.k)
    cols=nn[:,1:].reshape(-1)
    valid=(dist[:,1:].reshape(-1)>1e-7)&(dist[:,1:].reshape(-1)<=a.radius)
    edges=np.stack([rows[valid],cols[valid]],1)
    edges=np.unique(np.sort(edges,axis=1),axis=0).astype(np.int64)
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
