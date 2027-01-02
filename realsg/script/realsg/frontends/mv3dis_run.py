"""Measured-source adapter around the official MV3DIS aggregation core.

No v19 predictions, labels, names, instances or tracks are consumed.
"""
from pathlib import Path
import sys,json,hashlib,argparse,time,subprocess,contextlib,gc
import numpy as np
import cv2
import torch
import tempfile
import os
import mmap
import shutil
from scipy import sparse

ROOT=Path(__file__).resolve().parents[4]
UPSTREAM=ROOT/'realsg/script/thirdparty/MV3DIS'
sys.path.insert(0,str(ROOT/'realsg/script'))
sys.path.insert(0,str(UPSTREAM))
from realsg.mask_entities import validate_mask_manifest, ensure_mask_uids, mask_stream, read_mask_block
from realsg.mv3dis_lineage import capture_mask_updates
from realsg.execution_tuning import query_workers, cuda_plan, automatic, hardware, GIB, scratch_plan, device_budget
from realsg.mv3dis_trace import capture_complete_mv_trace, stable_geometry_order
from mv3dis_main import ScanNetMV3DIS,build_argument_parser
from helpers import mv3dis_utils as utils

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def low_memory_mode():
    if os.environ.get('REALSG_SEGMENTATION_LOW_MEMORY') == '1':
        return True
    try:
        info=hardware()
        return info.get('ram_bytes',0) <= 64*GIB or info.get('available_bytes',0) <= 32*GIB
    except Exception:
        return False

class PackedMasks:
    """Immutable RGB mask rows in geometry order, packed along the x axis."""
    def __init__(self, bits, width):
        self.bits = bits
        self.shape = (*bits.shape[:2], width)
        self.size = self.nbytes = len(bits) * bits.shape[1] * width  # dense GPU staging cost

    def __len__(self):
        return len(self.bits)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            # Point gathers use paired arrays of clipped RGB pixel coordinates.
            row, y, x = index
            return (self.bits[row, y, x//8] & (128 >> (x%8))) != 0
        return np.unpackbits(self.bits[index], axis=-1, count=self.shape[2]).view(bool)

    def union(self, kept):
        merged = np.zeros(self.bits.shape[1:], dtype=np.uint8)
        for i in kept:
            np.bitwise_or(merged, self.bits[i], out=merged)
        return np.unpackbits(merged, axis=-1, count=self.shape[2]).view(bool)


def _packed_manifest(manifest, source):
    """Check the shared AMG contract before streaming the per-frame payloads.

    Named, noncanonical and fixed-mode inputs stay on the general validator.
    Only the normal, full-resolution C-order boolean archives are eligible.
    """
    from realsg.mask_entities import LEGACY_SCHEMA, _asset, _frames, _nested_assets
    from PIL import Image
    if manifest.get('schema') != LEGACY_SCHEMA:
        return False
    expected = _frames(source.get('frames'), 'Source')
    actual = _frames(manifest.get('frames'), 'Mask')
    if actual.keys() != expected.keys():
        raise ValueError('Mask/source frame sets differ')
    if not all(r.get('entities') is None and type(r.get('mask_count')) is int
               and 0 <= r['mask_count'] <= 255 and 'width' in r and 'height' in r
               for r in actual.values()):
        return False
    policy = manifest.get('policy', {})
    if (manifest.get('complete_for_selected_source') is not True
            or manifest.get('text_prompt_used') is not False
            or policy.get('class_prompts', 'missing') is not None
            or policy.get('box_prompts', 'missing') is not None
            or not isinstance(manifest.get('provider'), (str, dict)) or not manifest['provider']
            or any(doc.get(flag) is not False for doc in (source, manifest)
                   for flag in ('GT_used', 'v19_used'))):
        raise ValueError('Invalid shared AMG or source policy')
    assets = source.get('source_assets', [])
    for rec in (source['source_geometry'], source['raw_measurements'], *assets):
        _asset(rec)
    digests = {Path(a['path']).resolve(): a['sha256'] for a in assets}
    _nested_assets(manifest.get('assets', []))
    for fid, row in actual.items():
        frame = expected[fid]
        rgb = Path(frame['rgb']).resolve(strict=True)
        if (rgb not in digests or row['rgb_sha256'] != digests[rgb]
                or Path(row['rgb']).resolve(strict=True) != rgb):
            raise ValueError('Mask/source RGB binding differs')
        with Image.open(rgb) as image:
            w, h = image.size
        if ((row['height'], row['width']) != (h, w)
                or frame['rgb_shape'] not in ([h,w], [h,w,3])):
            raise ValueError('Mask/source image dimensions differ')
        if not isinstance(row['mask_path'], str):
            raise ValueError('Missing mask path')
        shape, fortran, dtype = masks_npz_shape(row['mask_path'])
        if shape != (row['mask_count'],h,w):
            raise ValueError('Mask dimensions or count differ')
        if fortran or dtype != np.bool_:
            return False
    return True


def _read_packed_frame(row, manifest, bits):
    """Verify and decode one archive. Workers never access CUDA or the allocator."""
    import io
    import zipfile
    from realsg.mask_entities import make_mask_uid
    n, h, w = row['mask_count'], row['height'], row['width']
    raw = Path(row['mask_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['mask_sha256']:
        raise ValueError('Mask asset hash mismatch: '+row['frame_id'])
    run = manifest.get('run_id', manifest.get('policy', {}).get('source_manifest_sha256', 'legacy'))
    uids = []
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if archive.namelist().count('scores.npy') != 1:
            raise ValueError('Missing or ambiguous AMG array')
        with archive.open('scores.npy') as stream:
            scores = np.lib.format.read_array(stream, allow_pickle=False)
        if scores.shape != (n,) or scores.dtype.kind not in 'fiu' or not np.isfinite(scores).all():
            raise ValueError('Invalid mask scores')
        with mask_stream(archive) as (stream, shape, fortran, dtype, packed):
            if shape != (n,h,w) or fortran or dtype != np.bool_:
                raise ValueError('Invalid AMG mask array')
            for i in range(n):
                plane = read_mask_block(stream, 1, h, w, dtype, packed)[0].view(np.uint8)
                if plane.max() > 1:
                    raise ValueError('Noncanonical binary AMG mask')
                uids.append(make_mask_uid(run, row['frame_id'], row['rgb_sha256'],
                                          manifest['provider'], i, plane.view(bool)))
                bits[i] = np.packbits(plane, axis=1)
                del plane
            if stream.read(1):
                raise ValueError('Trailing mask data')
    order = np.argsort(np.asarray(uids, dtype=str), kind='stable')
    # Reorder the small packed stack once, never a full-resolution dense stack.
    bits[:] = bits[order]
    return PackedMasks(bits, w), scores[order], [uids[i] for i in order], order, False, np.dtype(bool)


def _frame_workspace(row):
    n, h, w = row['mask_count'], row['height'], row['width']
    # Include the scratch destination, sorted copy, decode/UID planes and NPZ.
    return (2*n*h*((w+7)//8) + 5*h*w + 2*Path(row['mask_path']).stat().st_size
            + 8*1024**2)


def _packed_frames(core, manifest, rows):
    """One ordered, bounded queue, with headroom rechecked before each submit."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from realsg.execution_tuning import require_host_space
    from realsg.progress import report
    costs = [_frame_workspace(r) for r in rows]
    info = hardware()
    width = max(1, min(4, info['cpu_slots'], len(rows),
                       (info['available_bytes']-core.scratch.reserve)//max(costs)))
    print(json.dumps(dict(event='segmentation_mask_stream', workers=width,
                          max_frame_workspace=max(costs), frames=len(rows))), flush=True)
    pending = deque()
    cursor = reserved = 0
    seen = set()
    report(0, len(rows), 'frames', 'mask_preparation')
    with ThreadPoolExecutor(width, thread_name_prefix='mv-mask') as pool:
        try:
            while cursor < len(rows) or pending:
                while cursor < len(rows) and len(pending) < width:
                    cost = costs[cursor]
                    available = hardware()['available_bytes']
                    if pending and available < core.scratch.reserve + reserved + cost:
                        break
                    require_host_space(cost, available=available)
                    row = rows[cursor]
                    shape = row['mask_count'], row['height'], (row['width']+7)//8
                    bits = (core._new_map('frame_masks', np.uint8, shape) if shape[0]
                            else np.empty(shape, np.uint8))
                    pending.append((cursor, pool.submit(_read_packed_frame, row, manifest, bits)))
                    cursor += 1
                    reserved += cost
                index, future = pending.popleft()
                frame = future.result()
                reserved -= costs[index]
                uids = frame[2]
                if len(set(uids)) != len(uids) or seen.intersection(uids):
                    raise ValueError('Duplicate mask UID')
                seen.update(uids)
                core._evict_maps(frame[0])
                report(index+1, len(rows), 'frames', 'mask_preparation')
                yield frame
        finally:
            for _, future in pending:
                future.cancel()


class _ScratchArray(np.ndarray):
    """Mirror the mapped storage contract: never copy a full same-dtype matrix."""
    def astype(self,dtype,order='K',casting='unsafe',subok=True,copy=True):
        if np.dtype(dtype)==self.dtype:return self
        return super().astype(dtype,order=order,casting=casting,subok=subok,copy=copy)


class ScratchBudget:
    """Limit live host allocations, including maps not yet fully touched."""
    def __init__(self):
        info = hardware()
        free = info['available_bytes'] if (automatic() or low_memory_mode()) else 0
        self.reserve, self.limit = scratch_plan(free)
        self.live = self.peak = 0
        self.frame_limit = self.limit//5
        if low_memory_mode():
            self.limit = min(self.limit, max(6*GIB, self.limit//2))
            self.frame_limit = min(self.frame_limit, max(2*GIB, self.limit//8))
        self.used = self.mapped = self.gpu_points = self.gpu_frames = 0
        self.resident = {}
        self.edges = self.skipped = self.column_peak = self.knn_hits = 0
        self.sparse_point_observations = self.sparse_superpoint_observations = 0

    def allocate(self, name, dtype, shape, order='C'):
        from math import prod
        size = prod(map(int, shape))*np.dtype(dtype).itemsize
        # Keep capacity for repeated N x M visibility/weight passes even if
        # masks arrive first. Never pin the entire scan or depend on swap.
        ceiling = self.frame_limit if name in ('depth_images','frame_masks') else self.limit
        if (size and self.live + size <= ceiling and
                hardware()['available_bytes'] >= self.reserve + size):
            try:
                data = np.zeros(shape, dtype=dtype, order=order).view(_ScratchArray)
            except MemoryError:
                pass
            else:
                # Return capacity only when the owning ndarray and all views die.
                import weakref
                self.live += size
                self.peak = max(self.peak, self.live)
                weakref.finalize(data.base, self._release, size)
                self.used += size
                self.resident[name] = self.resident.get(name, 0) + size
                return data
        if name != 'point_knn':
            self.mapped += size
        return None

    def plan_frames(self, points, frames):
        # Hold room for projection (visibility, labels, weights, RGB indices),
        # the next label pass and graph temporaries before caching whole frames.
        geometry = points*frames*16 + 256*points
        self.frame_limit = max(self.limit//10 if low_memory_mode() else self.limit//5, min(self.limit//3 if low_memory_mode() else self.limit*2//3, self.limit-geometry))

    def _release(self, size):
        self.live -= size

    def report(self):
        return dict(frame_limit_bytes=self.frame_limit, host_peak_bytes=self.peak, host_live_bytes=self.live, host_limit_bytes=self.limit, host_reserve_bytes=self.reserve,
                    host_allocated_bytes=self.used, file_backed_bytes=self.mapped,
                    host_arrays=self.resident, gpu_point_bytes=self.gpu_points,
                    gpu_mask_frames=self.gpu_frames, knn_cache_hits=self.knn_hits, edge_visits=self.edges,
                    skipped_zero_weight_edges=self.skipped, peak_column_bytes=self.column_peak,
                    sparse_point_observations=self.sparse_point_observations,
                    sparse_superpoint_observations=self.sparse_superpoint_observations)


def device_cache(data, size, workspace):
    """Only stage a reusable tensor if transient copies and operator workspace fit."""
    if not automatic() or not torch.cuda.is_available():
        return None
    free = torch.cuda.mem_get_info(utils.device)[0]
    if size + workspace > device_budget(free):
        return None
    try:
        return data()
    except torch.cuda.OutOfMemoryError:
        pass
    torch.cuda.empty_cache()
    return None


class _ScratchMemmap(np.memmap):
    """Disk-backed array; same-dtype astype is a read-only alias."""
    def astype(self,dtype,order='K',casting='unsafe',subok=True,copy=True):
        if np.dtype(dtype)==self.dtype:return self
        return super().astype(dtype,order=order,casting=casting,subok=subok,copy=copy)


class MeasuredMV3DIS(ScanNetMV3DIS):
    """Measured RGB-D adapter with bounded RAM and file-backed intermediates."""
    def __init__(self,points,args,initial_superpoints):
        self.initial_superpoints=initial_superpoints
        self._working_dir=None
        self._working_maps={}
        self.scratch = ScratchBudget()
        self._map_counter=0
        self._graph_loaded=False
        self._sparse_point_view=None
        self._sparse_superpoint_view=None
        super().__init__(points,args)

    def _new_map(self,name,dtype,shape):
        if self._working_dir is None:raise RuntimeError('MV3DIS scratch directory is not initialized')
        path=self._working_dir/(name+'_'+str(self._map_counter)+'.dat')
        self._map_counter+=1
        order='F' if name in {'camera_points','color_pixels','depth_pixels','points_seen','point_masks','point_weights','updated_point_masks','visible_with_mask','weighted_visibility'} else 'C'
        if name in {'points_seen', 'point_weights', 'point_masks', 'updated_point_masks',
                    'packed_visibility', 'frame_masks', 'depth_images', 'color_pixels', 'masks_2d',
                    'mask_consistency_unit_vectors', 'mask_consistency_vectors',
                    'selected_visible_coords', 'selected_visible_weights'}:
            value = self.scratch.allocate(name, dtype, shape, order)
            if value is not None:
                return value
        value=_ScratchMemmap(path,mode='w+',dtype=dtype,shape=shape,order=order)
        self._working_maps[str(path)]=value
        return value

    def _discard_map(self,value):
        path_value=getattr(value,'filename',None)
        if path_value is None:return
        path=Path(path_value);key=str(path)
        mapped=self._working_maps.pop(key,None)
        if mapped is not None:
            mapped.flush();mapped._mmap.close();path.unlink(missing_ok=True)

    def cleanup_scratch(self):
        cache=getattr(self,'_point_visibility_cache',None)
        if cache is not None:
            for mapped in cache[1]:self._discard_map(mapped)
        self._point_visibility_cache=None
        self._point_knn_cache=None
        self._graph_point_cache=None
        self._current_points_seen=None
        self._sparse_point_view=None
        self._sparse_superpoint_view=None
        self._streamed_color_pixels=None
        self.seg_direct_neighbors=None
        self.seg_indirect_neighbors=None
        self.distance_matrix=None
        self.seg_members=None
        self.mask_list=[]
        self.pred_score=[]
        self.depths=None
        self.poses=None
        self.masks_2D=None
        gc.collect()
        for mapped in list(self._working_maps.values()):
            try:mapped.flush();mapped._mmap.close()
            except (BufferError,ValueError):pass
        self._working_maps.clear()
        self._working_dir=None
        gc.collect()

    def _group_members(self, ids, split_sizes):
        """Same dense IDs and ascending point rows as the upstream per-ID scans."""
        labels, mapping, roots = utils.num_to_natural(ids)
        counts = np.bincount(labels, minlength=len(roots))
        order = np.argsort(labels, kind='stable')
        offsets = np.cumsum(counts)
        members = {i: {'point_indices': order[stop-counts[i]:stop]}
                   for i,stop in enumerate(offsets)}
        if split_sizes is not None:
            sizes = np.zeros(len(roots))
            mapped = mapping[np.arange(len(split_sizes))+1]
            valid = mapped != -1
            np.add.at(sizes, mapped[valid], np.asarray(split_sizes)[valid])
            for i, entry in members.items():
                entry['seg_num'] = sizes[i]
        return labels, len(roots), members, None, counts, None

    def get_seg_data(self,*a,**kw):
        if kw.get('seg_ids') is None:kw['seg_ids']=self.initial_superpoints
        if kw.get('point_level') or self._working_dir is None:
            return super().get_seg_data(*a,**kw)
        from scipy.spatial import KDTree
        ids = kw['seg_ids']
        if (automatic() and len(a) <= 3 and len(ids) and np.min(ids) >= 0
                and hardware()['available_bytes'] >= 2*GIB + 64*len(ids)):
            grouped = self._group_members(ids, kw.get('ssp_split_sum'))
        else:
            grouped = super().get_seg_data(*a, **dict(kw, members_only=True))
        if kw.get('members_only'):
            return grouped
        seg_ids,seg_num,seg_members,_,counts,_=grouped
        k_graph=int(kw.get('k_graph',8))
        max_neighbors=int(kw.get('max_neighbor_distance',a[2] if len(a)>2 else 1))
        # Geometry and row order stay fixed across successive region-growth passes.
        # Only point IDs are reusable; segment membership is recomputed every pass.
        cache = getattr(self, '_graph_point_cache', None)
        key = (id(self.points), len(self.points), k_graph)
        hit = cache is not None and cache[0] == key
        if hit:
            indices = cache[1]
            self.scratch.knn_hits += 1
        else:
            tree = KDTree(self.points)
            count = query_workers(tree,self.points,k_graph,'segmentation_knn',block=50000,default=20)
            dtype = np.int32 if len(self.points) < 2**31 else np.int64
            indices = self.scratch.allocate('point_knn',dtype,(len(self.points),k_graph))
        edge_rows=[];edge_cols=[]
        for lo in range(0,len(self.points),50000):
            hi=min(lo+50000,len(self.points))
            if hit:
                point_neighbors = indices[lo:hi]
            else:
                point_neighbors = tree.query(self.points[lo:hi],k=k_graph,workers=min(count,hi-lo))[1]
                if indices is not None:
                    indices[lo:hi] = point_neighbors.reshape(hi-lo,k_graph)
            source_segments=np.repeat(seg_ids[lo:hi],k_graph)
            neighbor_segments=seg_ids[np.asarray(point_neighbors).reshape(-1)]
            edge_rows.append(source_segments);edge_cols.append(neighbor_segments)
            del point_neighbors,source_segments,neighbor_segments
        if not hit:
            del tree
            if indices is not None:
                self._graph_point_cache = key, indices
        edge_rows=np.concatenate(edge_rows);edge_cols=np.concatenate(edge_cols)
        direct=sparse.coo_matrix((np.ones(len(edge_rows),dtype=np.bool_),
                                  (edge_rows,edge_cols)),shape=(seg_num,seg_num)).tocsr()
        direct.setdiag(False);direct.eliminate_zeros()
        direct=direct.maximum(direct.T).tocsr()
        direct.setdiag(False);direct.eliminate_zeros()
        layers=[direct]
        for depth in range(1,max_neighbors):
            previous=layers[-1]
            reached=(previous @ direct).tocsr()
            reached.data[:]=True
            reached=reached.maximum(previous).tocsr()
            reached.setdiag(False);reached.eliminate_zeros()
            layers.append(reached)
        centroids=np.zeros((seg_num,self.points.shape[1]),dtype=np.float64)
        for sid,members in seg_members.items():
            centroids[sid]=np.mean(self.points[members['point_indices']],axis=0)
        return seg_ids,seg_num,seg_members,layers,counts,centroids

    def _release_graph_maps(self):
        layers=getattr(self,'seg_indirect_neighbors',None)
        distances=getattr(self,'distance_matrix',None)
        self.seg_direct_neighbors=None;self.seg_indirect_neighbors=None;self.distance_matrix=None
        if isinstance(layers,np.memmap):self._discard_map(layers)
        if isinstance(distances,np.memmap):self._discard_map(distances)
        self._graph_loaded=False

    def _load_segment_data(self,*a,**kw):
        if self._graph_loaded:self._release_graph_maps()
        super()._load_segment_data(*a,**kw)
        self._graph_loaded=True

    def _region_growth_python(self,adjacency,*a,**kw):
        if sparse.issparse(adjacency):
            threshold=a[0] if a else kw['threshold']
            seg_labels=kw.get('seg_labels',a[1] if len(a)>1 else None)
            from collections import deque
            from mv3dis_base import UnionFind,SortedRegionMembers
            node_count=adjacency.shape[0]
            union_find=UnionFind(node_count)
            member_cache=SortedRegionMembers(union_find,node_count)
            if seg_labels is not None:
                for label in np.unique(seg_labels):
                    group=np.flatnonzero(np.asarray(seg_labels)==label)
                    for index in range(1,len(group)):
                        member_cache.union(group[0],group[index])
            neighbors=[adjacency.indices[adjacency.indptr[i]:adjacency.indptr[i+1]] for i in range(node_count)]
            centroids=np.asarray(self.distance_matrix)
            # CSR advanced column indexing repeatedly copies the large selected
            # row submatrix. CSC plus a bounded column cache returns identical
            # values in the original region order without those copies.
            column_matrix=adjacency.tocsc()
            from collections import OrderedDict
            column_cache=OrderedDict()
            column_bytes = node_count * column_matrix.dtype.itemsize
            column_limit = 128
            adaptive_columns = automatic()
            misses = 0
            def column_capacity():
                available = hardware()['available_bytes'] + len(column_cache)*column_bytes
                room = max(0, available-self.scratch.reserve)//8
                return max(1, min(node_count, room//max(1,column_bytes)))
            column_matrix.sum_duplicates()
            def column_values(neighbor):
                nonlocal column_limit, misses
                if neighbor in column_cache:
                    column_cache.move_to_end(neighbor)
                    return column_cache[neighbor]
                if adaptive_columns and misses % 128 == 0:
                    column_limit = column_capacity()
                misses += 1
                while len(column_cache)>=column_limit:
                    column_cache.popitem(last=False)
                # CSC has a single canonical entry per row here. Do not build
                # a second sparse matrix for each column access.
                start, end = column_matrix.indptr[neighbor:neighbor+2]
                values = np.zeros(node_count,dtype=column_matrix.dtype)
                values[column_matrix.indices[start:end]] = column_matrix.data[start:end]
                column_cache[neighbor]=values
                self.scratch.column_peak = max(self.scratch.column_peak,len(column_cache)*column_bytes)
                return values
            def affinity(region,neighbor):
                region=np.asarray(region,dtype=np.int64)
                distance=np.linalg.norm(centroids[region]-centroids[neighbor],axis=1)
                distance[distance==0]=.0001
                weights=self.seg_member_count[region]/distance
                denominator=weights.sum()
                if denominator==0:return 0.0
                values=column_values(neighbor)[region]
                return float(np.dot(values,weights)/denominator)
            processed=np.zeros(node_count,dtype=bool)
            from realsg.progress import report
            for node in range(node_count):
                report(node,node_count,'superpoints','region_growth')
                if processed[node]:continue
                visited=np.zeros(node_count,dtype=bool);queue=deque([node])
                visited[node]=True;processed[node]=True
                while queue:
                    current=queue.popleft()
                    for neighbor in neighbors[current]:
                        if neighbor==current or visited[neighbor]:continue
                        root_a=union_find.find(current);root_b=union_find.find(neighbor)
                        region_a=member_cache.members(root_a)
                        if root_a==root_b or affinity(region_a,neighbor)<threshold:continue
                        if union_find.size[root_b]>1:
                            region_b=member_cache.members_without(root_b,neighbor)
                            if affinity(region_a,neighbor)<=affinity(region_b,neighbor):continue
                            member_cache.delete_from_region(neighbor)
                        visited[neighbor]=True;processed[neighbor]=True;queue.append(neighbor)
                        member_cache.union(current,neighbor)
            labels=np.array([union_find.find(i) for i in range(node_count)],dtype=np.int64)
            sizes=np.zeros(int(labels.max())+1,dtype=np.int64)
            for root in labels:sizes[root]=union_find.size[root]
            return labels,sizes
        try:return super().region_growth_scannet(adjacency,*a,**kw)
        finally:
            if isinstance(adjacency,np.memmap):self._discard_map(adjacency)

    def region_growth_scannet(self,adjacency,*a,**kw):
        threshold=a[0] if a else kw.get('threshold')
        seg_labels=kw.get('seg_labels',a[1] if len(a)>1 else None)
        if (sparse.issparse(adjacency) and automatic() and threshold is not None
                and not getattr(self,'_debug_validate_region_members',False)):
            try:
                from realsg.frontends.region_growth_native import run as native_growth
                labels,sizes,counters=native_growth(adjacency, self.distance_matrix,
                                                     self.seg_member_count, threshold, seg_labels)
                print(json.dumps({'event':'region_growth_native','nodes':int(adjacency.shape[0]),
                                  'edges':int(adjacency.nnz),'affinity_calls':int(counters[0]),
                                  'region_splits':int(counters[1]),
                                  'unions':int(counters[2]),'exact_fallbacks':int(counters[3])}),
                      flush=True)
                from realsg.progress import report
                report(adjacency.shape[0],adjacency.shape[0],'superpoints','region_growth')
                return labels,sizes
            except (OSError,RuntimeError,ValueError,MemoryError,AttributeError,TypeError) as error:
                print(json.dumps({'event':'region_growth_native_fallback',
                                  'error':type(error).__name__,'message':str(error)}),flush=True)
        return self._region_growth_python(adjacency,*a,**kw)

    @staticmethod
    def _evict_maps(*values):
        """Release reclaimable file pages after a bounded sequential pass."""
        low_memory = low_memory_mode()
        for value in values:
            if isinstance(value, PackedMasks):
                value = value.bits
            if isinstance(value,np.memmap):
                value.flush()
                value._mmap.madvise(mmap.MADV_DONTNEED)
                if low_memory and hasattr(mmap, 'MADV_FREE'):
                    value._mmap.madvise(mmap.MADV_FREE)
                if low_memory and hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                    descriptor = None
                    try:
                        descriptor = os.open(str(value.filename), os.O_RDONLY)
                        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
                    except (OSError, ValueError, AttributeError):
                        pass
                    finally:
                        if descriptor is not None:
                            os.close(descriptor)
        # On WSL the virtual filesystem can report free space beyond the
        # Windows volume that backs its VHD. Fail before exhausting that host.
        if Path('/mnt/d').is_dir() and shutil.disk_usage('/mnt/d').free < 8*1024**3:
            raise OSError('Insufficient host disk space: less than 8 GiB free on D; stop safely before VHD I/O failure')

    def parallel_world2cam_pixel(self,points,color_intrinsics,depth_intrinsics,poses):
        if self._working_dir is None:return super().parallel_world2cam_pixel(points,color_intrinsics,depth_intrinsics,poses)
        # Defer projection until the caller supplies depth/tolerance. No N*M*3
        # camera matrix or N*M*2 depth-coordinate matrix is ever materialized.
        self._streamed_projection=(points,color_intrinsics,depth_intrinsics,poses)
        return None,None,None

    def _project_visibility_bounded(self,depths,vis_dis,M):
        points,color_intrinsics,depth_intrinsics,poses=self._streamed_projection
        if len(poses)!=M:raise ValueError('Projection/visibility frame count differs')
        del self._streamed_projection
        color_dtype=np.uint16 if max(self.CW,self.CH)<=65536 else np.int32
        seen=self._new_map('points_seen',np.bool_,(self.N,M))
        labels=self._new_map('point_masks',np.uint8,(self.N,M))
        weights=self._new_map('point_weights',np.float32,(self.N,M))
        color=self._new_map('color_pixels',color_dtype,(self.N,M,2))
        sparse_rows=[]
        from realsg.progress import report
        with torch.no_grad():
            inverse=torch.linalg.inv(torch.as_tensor(poses,device=utils.device,dtype=torch.float32))
            ci=torch.as_tensor(color_intrinsics,device=utils.device,dtype=torch.float32)
            di=torch.as_tensor(depth_intrinsics,device=utils.device,dtype=torch.float32)
            block = cuda_plan(torch, 'segmentation')['projection_rows']
            def stage_points():
                result = torch.ones((self.N,4), device=utils.device, dtype=torch.float32)
                for start in range(0,self.N,block):
                    result[start:start+block,:3] = torch.as_tensor(points[start:start+block],
                        device=utils.device, dtype=torch.float32)
                return result
            cached = device_cache(stage_points, self.N*16, block*256)
            if cached is not None:
                self.scratch.gpu_points = self.N*16
            for frame in range(M):
                report(frame,M,'frames','projection_visibility')
                for lo in range(0,self.N,block):
                    hi=min(lo+block,self.N)
                    if cached is None:
                        world=torch.as_tensor(points[lo:hi],device=utils.device,dtype=torch.float32)
                        homogeneous=torch.cat((world,torch.ones((len(world),1),device=utils.device,dtype=torch.float32)),1)
                        del world
                    else:
                        homogeneous=cached[lo:hi]
                    transformed=torch.matmul(inverse[None,frame:frame+1],homogeneous[:,None,:,None])[...,0]
                    c=transformed[...,:-1]/transformed[...,-1:]
                    z=c[:,0,2].cpu().numpy()
                    pixel=torch.matmul(ci[frame:frame+1],c[...,None])[...,0]
                    xy=(pixel[...,:-1]/torch.clip(pixel[...,-1:],min=1e-8)).round().to(torch.int32)[:,0].cpu().numpy()
                    pixel=torch.matmul(di[frame:frame+1],c[...,None])[...,0]
                    dp=(pixel[...,:-1]/torch.clip(pixel[...,-1:],min=1e-8)).round().to(torch.int32)[:,0].cpu().numpy()
                    x,y=xy[:,0],xy[:,1];dx,dy=dp[:,0],dp[:,1]
                    good=(z>0)&(x>=0)&(x<self.CW)&(y>=0)&(y<self.CH)&(dx>=0)&(dx<self.DW)&(dy>=0)&(dy<self.DH)
                    captured=depths[frame,dy.clip(0,self.DH-1),dx.clip(0,self.DW-1)]
                    visible=good&(captured>0)&np.isclose(z,captured,rtol=vis_dis)
                    tolerance=np.maximum(vis_dis*np.maximum(abs(z),abs(captured)),1e-6)
                    weights[lo:hi,frame]=np.where(visible,1-abs(z-captured)/tolerance,0)
                    labels[lo:hi,frame]=self.masks_2D[frame,y.clip(0,self.CH-1),x.clip(0,self.CW-1)]*visible
                    seen[lo:hi,frame]=visible
                    visible_rows=np.flatnonzero(visible)
                    if len(visible_rows):
                        sparse_rows.append((frame, visible_rows + lo))
                    # Later consumers only use clipped RGB indices; visibility
                    # above still uses the original signed coordinates.
                    color[lo:hi,frame,0]=x.clip(0,self.CW-1)
                    color[lo:hi,frame,1]=y.clip(0,self.CH-1)
                    del homogeneous,transformed,c,pixel,xy,dp
                if (frame+1)%(4 if low_memory_mode() else 16)==0 or frame+1==M:self._evict_maps(color,seen,labels,weights)
                if (frame+1)%50==0:print(json.dumps({'mv3dis_step':'projection_visibility','frames_done':frame+1,'frames':M}),flush=True)
        self._projected_color_pixels=color
        by_frame=[[] for _ in range(M)]
        for frame, rows in sparse_rows:
            by_frame[frame].append(rows)
        rows_by_frame=[np.concatenate(parts).astype(np.int64,copy=False) if parts else np.empty(0,np.int64)
                       for parts in by_frame]
        self._sparse_point_view={'n_points':self.N,'frames':M,'rows':rows_by_frame,
                                 'visible_observations':int(sum(len(x) for x in rows_by_frame)),
                                 'dense_observations':int(self.N*M)}
        self.scratch.sparse_point_observations=self._sparse_point_view['visible_observations']
        return labels,seen,weights

    def get_points_label_seen(self,depths,pts_cam,color_pixels,depth_pixels,vis_dis,M=0):
        if self._working_dir is None:
            return super().get_points_label_seen(depths,pts_cam,color_pixels,depth_pixels,vis_dis,M)
        if pts_cam is None and hasattr(self,'_streamed_projection'):
            return self._project_visibility_bounded(depths,vis_dis,M)
        seen=self._new_map('points_seen',np.bool_,(self.N,M))
        labels=self._new_map('point_masks',np.uint8,(self.N,M))
        weights=self._new_map('point_weights',np.float32,(self.N,M))
        for frame in range(M):
            for lo in range(0,self.N,131072):
                hi=min(lo+131072,self.N);cp=color_pixels[lo:hi,frame];dp=depth_pixels[lo:hi,frame]
                x,y=cp[:,0],cp[:,1];dx,dy=dp[:,0],dp[:,1];z=pts_cam[lo:hi,frame,2]
                good=(z>0)&(x>=0)&(x<self.CW)&(y>=0)&(y<self.CH)&(dx>=0)&(dx<self.DW)&(dy>=0)&(dy<self.DH)
                captured=depths[frame,dy.clip(0,self.DH-1),dx.clip(0,self.DW-1)]
                visible=good&(captured>0)&np.isclose(z,captured,rtol=vis_dis)
                tolerance=np.maximum(vis_dis*np.maximum(abs(z),abs(captured)),1e-6)
                weights[lo:hi,frame]=np.where(visible,1-abs(z-captured)/tolerance,0)
                labels[lo:hi,frame]=self.masks_2D[frame,y.clip(0,self.CH-1),x.clip(0,self.CW-1)]*visible
                seen[lo:hi,frame]=visible
            if (frame+1)%(4 if low_memory_mode() else 16)==0 or frame+1==M:self._evict_maps(pts_cam,color_pixels,depth_pixels,seen,labels,weights)
        self._discard_map(pts_cam);self._discard_map(depth_pixels)
        return labels,seen,weights

    def _split_and_clip_pixels(self,color_pixels):
        if self._working_dir is None:return super()._split_and_clip_pixels(color_pixels)
        if color_pixels is None:
            color_pixels=self._projected_color_pixels
            del self._projected_color_pixels
            self._streamed_color_pixels=color_pixels
            return color_pixels[...,0],color_pixels[...,1]
        # Visibility already consumed original coordinates. All later readers clip.
        for frame in range(self.M):
            np.clip(color_pixels[:,frame,0],0,self.CW-1,out=color_pixels[:,frame,0])
            np.clip(color_pixels[:,frame,1],0,self.CH-1,out=color_pixels[:,frame,1])
            if (frame+1)%16==0 or frame+1==self.M:self._evict_maps(color_pixels)
        return color_pixels[...,0],color_pixels[...,1]

    def update_all_label(self,color_pixels,all_seen_flag):
        if color_pixels is None:color_pixels=self._streamed_color_pixels
        if self._working_dir is None:return super().update_all_label(color_pixels,all_seen_flag)
        labels=self._new_map('updated_point_masks',self.masks_2D.dtype,(self.N,color_pixels.shape[1]))
        for frame in range(color_pixels.shape[1]):
            for lo in range(0,self.N,131072):
                hi=min(lo+131072,self.N);xy=color_pixels[lo:hi,frame]
                x=np.clip(xy[:,0],0,self.CW-1);y=np.clip(xy[:,1],0,self.CH-1)
                labels[lo:hi,frame]=self.masks_2D[frame,y,x]*all_seen_flag[lo:hi,frame]
            if (frame+1)%16==0 or frame+1==color_pixels.shape[1]:self._evict_maps(color_pixels,all_seen_flag,labels)
        return labels

    def calculate_visible_points_bounded(self,color_pixels,points_seen,seg_num,seg_members,weight_points,iou=0.3):
        if color_pixels is None:color_pixels=self._streamed_color_pixels
        frame_count=points_seen.shape[1]
        visible_counts=np.zeros((seg_num,frame_count),dtype=np.float64)
        visible_weight_counts=np.zeros((seg_num,frame_count),dtype=np.float64)
        visible_coords=np.empty((seg_num,frame_count),dtype=object);visible_coords.fill(None)
        visible_weight_coords=np.empty((seg_num,frame_count),dtype=object);visible_weight_coords.fill(None)
        point2seg=np.full(self.N,-1,np.int32);member_rank=np.zeros(self.N,np.int64)
        member_count=np.zeros(seg_num,np.int64)
        for sid,member in seg_members.items():
            ids=np.asarray(member['point_indices'],np.int64);point2seg[ids]=sid
            member_rank[ids]=np.arange(len(ids));member_count[sid]=len(ids)
        from realsg.progress import report
        valid=point2seg>=0
        sparse_view=getattr(self,'_sparse_point_view',None)
        use_sparse=(sparse_view is not None and sparse_view.get('n_points')==self.N
                    and sparse_view.get('frames')==frame_count
                    and len(sparse_view.get('rows',()))==frame_count)
        report(0,frame_count,'frames','mask_visibility_counts')
        for frame in range(frame_count):
            if use_sparse:
                seen=np.asarray(sparse_view['rows'][frame],np.int64)
                seen=seen[valid[seen]]
            else:
                seen=np.flatnonzero(np.asarray(points_seen[:,frame],bool)&valid)
            visible_counts[:,frame]=np.bincount(point2seg[seen],minlength=seg_num)
            visible_weight_counts[:,frame]=np.bincount(point2seg[seen],weights=np.asarray(weight_points[:,frame])[seen],minlength=seg_num)
            report(frame+1,frame_count,'frames','mask_visibility_counts')
            if (frame+1)%16==0 or frame+1==frame_count:self._evict_maps(points_seen,weight_points)
        selected_frames=visible_weight_counts/np.maximum(member_count[:,None],1)>iou
        total=int(visible_counts[selected_frames].sum())
        coords_map=self._new_map('selected_visible_coords',np.int32,(total,2)) if total else np.empty((0,2),np.int32)
        weights_map=self._new_map('selected_visible_weights',np.float32,(total,)) if total else np.empty((0,),np.float32)
        cursor=0
        report(0,frame_count,'frames','mask_visibility_coordinates')
        for frame in range(frame_count):
            ids=(np.asarray(sparse_view['rows'][frame],np.int64) if use_sparse
                 else np.flatnonzero(np.asarray(points_seen[:,frame],bool)))
            ids=ids[valid[ids]]
            ids=ids[selected_frames[point2seg[ids],frame]]
            if not len(ids):
                report(frame+1,frame_count,'frames','mask_visibility_coordinates')
                continue
            # Gather mmap pages in ascending point order before restoring the
            # original member order in RAM. Frame columns are contiguous in
            # the production Fortran maps; never revisit disk in region order.
            frame_coords=np.empty((len(ids),2),dtype=np.int32)
            for axis in range(2):frame_coords[:,axis]=color_pixels[ids,frame,axis]
            frame_weights=np.asarray(weight_points[ids,frame]).copy()
            sid=point2seg[ids]
            order=np.argsort(sid.astype(np.int64)*(self.N+1)+member_rank[ids],kind='stable')
            ids=ids[order];sid=sid[order]
            unique,starts,counts=np.unique(sid,return_index=True,return_counts=True)
            end=cursor+len(ids)
            coords_map[cursor:end]=frame_coords[order]
            weights_map[cursor:end]=frame_weights[order]
            for segment,start,count in zip(unique,starts,counts):
                visible_coords[segment,frame]=coords_map[cursor+start:cursor+start+count]
                visible_weight_coords[segment,frame]=weights_map[cursor+start:cursor+start+count]
            cursor=end
            report(frame+1,frame_count,'frames','mask_visibility_coordinates')
            if (frame+1)%16==0 or frame+1==frame_count:self._evict_maps(points_seen,weight_points,color_pixels,coords_map,weights_map)
        if cursor!=total:raise RuntimeError('Packed visibility coordinate count mismatch')
        active=np.flatnonzero(visible_counts.sum(axis=1)>0).astype(np.int32)
        offsets=np.zeros(frame_count+1,np.int64)
        super_ids=[]
        for frame in range(frame_count):
            ids=np.flatnonzero(visible_counts[:,frame]>0).astype(np.int32)
            super_ids.append(ids);offsets[frame+1]=offsets[frame]+len(ids)
        self._sparse_superpoint_view={'frame_offsets':offsets,
            'superpoint_indices':np.concatenate(super_ids) if super_ids else np.empty(0,np.int32),
            'visible_counts':visible_counts[np.concatenate(super_ids),np.repeat(np.arange(frame_count),np.diff(offsets))] if super_ids and offsets[-1] else np.empty(0,np.float64),
            'weight_sums':visible_weight_counts[np.concatenate(super_ids),np.repeat(np.arange(frame_count),np.diff(offsets))] if super_ids and offsets[-1] else np.empty(0,np.float64),
            'active_superpoints':int(len(active)),
            'dense_superpoint_observations':int(seg_num*frame_count)}
        self.scratch.sparse_superpoint_observations=int(offsets[-1])
        return visible_counts,visible_coords,visible_weight_counts,visible_weight_coords

    def update_masks_bounded(self,mask_list,keep_indices,mask_weights):
        height,width=mask_list[0].shape[1:]
        labels=self._new_map('masks_2d',np.uint8,(len(mask_list),height,width));labels[:]=0
        for frame,(masks,keep,weights) in enumerate(zip(mask_list,keep_indices,mask_weights)):
            indices=np.flatnonzero(keep)
            if not len(indices):continue
            order=np.lexsort((indices,-np.asarray(weights)[indices]))
            ordered=indices[order]
            if len(ordered)>255:
                raise ValueError('Too many selected masks for uint8 labels')
            # The highest priority mask has the largest label. Write it last
            # to preserve both the max reduction and the original tie break.
            for label,index in enumerate(ordered[::-1],1):
                np.copyto(labels[frame],label,where=np.asarray(masks[index],dtype=bool))
            self._evict_maps(masks)
            if (frame+1)%16==0 or frame+1==len(mask_list):self._evict_maps(labels)
        return labels

    def filter_masks_bounded(self,masks,weights,overlap_threshold=0.5,overlap_cache=None,return_overlap_cache=False):
        packed = isinstance(masks, PackedMasks)
        identity = (('packed', masks.shape, utils._mask_geometry_identity(masks.bits)) if packed
                    else utils._mask_geometry_identity(masks))
        count = len(masks)
        if overlap_cache is None:
            areas=np.zeros(count,dtype=np.float32);pairs=[]
            row_block_size=16;col_block_size=32
            # Transfer each binary plane once. Retain the original arithmetic,
            # block sizes and pair order when computing overlap.
            cached = None
            if count:
                def stage_masks():
                    if not packed:
                        return torch.as_tensor(np.asarray(masks), device=utils.device).to(torch.float32).reshape(count,-1)
                    # Decode bounded slices into the same dense GPU shape as the original.
                    result = torch.empty((count, masks.shape[1]*masks.shape[2]),
                                         dtype=torch.float32, device=utils.device)
                    for start in range(0,count,8):
                        block = masks[start:start+8]
                        device_block = torch.as_tensor(block.reshape(len(block),-1), device=utils.device)
                        result[start:start+8].copy_(device_block)
                        del device_block, block
                    return result
                cached = device_cache(stage_masks, masks.size*4, masks.nbytes + 64*1024**2)
                if cached is not None:
                    self.scratch.gpu_frames += 1
            def planes(start, stop):
                if cached is not None:
                    return cached[start:stop]
                return torch.as_tensor(np.asarray(masks[start:stop],dtype=np.float32).reshape(stop-start,-1),device=utils.device)
            for lo in range(0,count,row_block_size):
                hi=min(lo+row_block_size,count)
                block=planes(lo,hi)
                areas[lo:hi]=block.sum(dim=1).cpu().numpy()
                del block
            # Keep intersection and union on the same device. ``areas`` stays
            # host-side during accumulation to bound GPU memory, then this
            # small K-vector is copied once for the pairwise IoU blocks.
            device_areas=torch.as_tensor(areas,device=utils.device,dtype=torch.float32)
            for r0 in range(0,count,row_block_size):
                r1=min(r0+row_block_size,count)
                left=planes(r0,r1)
                for c0 in range(r0,count,col_block_size):
                    c1=min(c0+col_block_size,count)
                    right=planes(c0,c1)
                    intersection=torch.mm(left,right.T)
                    union=device_areas[r0:r1,None]+device_areas[None,c0:c1]-intersection
                    overlap=intersection/union
                    high=overlap>overlap_threshold
                    if c0==r0:high=torch.triu(high,diagonal=1)
                    indices=torch.nonzero(high,as_tuple=False).cpu().numpy()
                    if len(indices):
                        indices[:,0]+=r0;indices[:,1]+=c0;pairs.append(indices.astype(np.int64,copy=False))
                    del intersection,union,overlap,high,indices
                    del right
                del left
            pair_array=np.concatenate(pairs,axis=0) if pairs else np.empty((0,2),dtype=np.int64)
            overlap_cache={'geometry_identity':identity,'overlap_threshold':overlap_threshold,'mask_count':count,'high_overlap_indices':pair_array}
        else:
            if overlap_cache['geometry_identity']!=identity or overlap_cache['overlap_threshold']!=overlap_threshold or overlap_cache['mask_count']!=count:
                raise ValueError('overlap_cache does not match input masks')
            pair_array=overlap_cache['high_overlap_indices']
            if hasattr(pair_array,'detach'):pair_array=pair_array.detach().cpu().numpy()
        keep=np.ones(count,dtype=bool)
        pair_array=np.asarray(pair_array,dtype=np.int64).reshape(-1,2)
        if len(pair_array):
            weights=np.asarray(weights)
            losers=np.where(weights[pair_array[:,0]]<weights[pair_array[:,1]],pair_array[:,0],pair_array[:,1])
            keep[losers]=False
        self._evict_maps(masks)
        if return_overlap_cache:return keep,overlap_cache
        return keep

    def compute_mask_weights_bounded(self,top_k_frames_list,top_k_coords_list,top_k_weight_coords_list,mask_list,seg_counts,seg_member_count_union,points_seen,cw0,ch0,weight_points,threshold):
        """MV3DIS compute_mask_weights with bounded mask/point blocks and mmap vectors."""
        candidate_groups=len(top_k_frames_list);frame_count=len(mask_list)
        mask_w1=[np.zeros(len(m),dtype=np.float32) for m in mask_list]
        mask_w2=[np.zeros(len(m),dtype=np.float32) for m in mask_list]
        point_count=points_seen.shape[0];num_seg=len(seg_member_count_union)
        point2seg=np.full(point_count,-1,dtype=np.int32)
        for seg_id,member in seg_member_count_union.items():
            ids=np.asarray(member.get('point_indices',[]),dtype=np.int64)
            if len(ids):point2seg[ids]=int(seg_id)
        points_seen=points_seen.astype(bool)
        # int32 pixel indices remain exact; avoid full N-by-M int64 copies.
        super_point_mask_info={}
        pairs_by_frame={}
        # Read each mask plane once in frame order. The previous region-first
        # loop repeatedly faulted the same external-drive pages for each guide.
        from realsg.progress import report
        guides_by_frame={};selected_by_guide={}
        for super_idx in range(candidate_groups):
            super_point_mask_info[super_idx]=[]
            for position,(coords,frame_index) in enumerate(zip(top_k_coords_list[super_idx],top_k_frames_list[super_idx])):
                if coords.size:
                    guides_by_frame.setdefault(frame_index,[]).append((super_idx,position,coords))
        report(0,len(guides_by_frame),'frames','mask_guide_intersections')
        for completed,(frame_index,guides) in enumerate(sorted(guides_by_frame.items()),1):
            mask_data=mask_list[frame_index]
            for mask_start in range(0,len(mask_data),8):
                mask_end=min(mask_start+8,len(mask_data))
                # Bounded eight-plane block regardless of backing storage.
                block=np.array(mask_data[mask_start:mask_end],copy=True)
                for super_idx,position,coords in guides:
                    x_coords,y_coords=coords[:,0],coords[:,1]
                    visible_count=coords.shape[0]
                    intersections=np.asarray(block[:,y_coords,x_coords]).sum(axis=1).astype(np.float32)
                    valid_ids=np.flatnonzero(intersections/max(1,visible_count)>threshold)+mask_start
                    if len(valid_ids):
                        selected_by_guide.setdefault((super_idx,position),[]).extend(map(int,valid_ids))
                        mask_w1[frame_index][valid_ids]+=intersections[valid_ids-mask_start]
                        mask_w2[frame_index][valid_ids]+=visible_count
                del block
            self._evict_maps(mask_data)
            report(completed,len(guides_by_frame),'frames','mask_guide_intersections')
        # Restore original guide/frame order for trace and downstream sums.
        for super_idx in range(candidate_groups):
            for position,frame_index in enumerate(top_k_frames_list[super_idx]):
                selected_mask_ids=selected_by_guide.get((super_idx,position),[])
                if selected_mask_ids:
                    selected_mask_ids=np.asarray(sorted(set(selected_mask_ids)),dtype=np.int64)
                    super_point_mask_info[super_idx].append((frame_index,selected_mask_ids))
                    pairs_by_frame.setdefault(frame_index,set()).update(map(int,selected_mask_ids))
        pairs_by_frame={f:sorted(ids) for f,ids in pairs_by_frame.items() if ids}
        total_vectors=sum(len(ids) for ids in pairs_by_frame.values())
        if total_vectors:
            dist_map=self._new_map('mask_consistency_vectors',np.float32,(total_vectors,num_seg))
            dist_map[:]=0
        else:
            dist_map=np.empty((0,num_seg),dtype=np.float32)
        dist_cache={};dist_index_cache={};cursor=0
        report(0,len(pairs_by_frame),'frames','mask_consistency_vectors')
        for completed,(frame_index,mask_ids) in enumerate(sorted(pairs_by_frame.items()),1):
            mask_data=mask_list[frame_index]
            height,width=mask_data.shape[1:]
            visible=np.asarray(points_seen[:,frame_index],dtype=bool)
            point_ids=np.flatnonzero(visible & (point2seg>=0))
            if point_ids.size:
                x=np.asarray(cw0[point_ids,frame_index]);y=np.asarray(ch0[point_ids,frame_index])
                in_bounds=(x>=0)&(x<width)&(y>=0)&(y<height)
                point_ids=point_ids[in_bounds];x=x[in_bounds];y=y[in_bounds]
            if point_ids.size:
                weights=np.asarray(weight_points[point_ids,frame_index],dtype=np.float32)
                segment_ids=point2seg[point_ids].astype(np.int64)
                order=np.argsort(segment_ids,kind='mergesort')
                sorted_segments=segment_ids[order]
                unique_segments,start_indices=np.unique(sorted_segments,return_index=True)
                boundaries=np.concatenate([start_indices,[len(sorted_segments)]])
                group_sizes=np.diff(boundaries).astype(np.float32)
                sorted_weights=weights[order]
                for mask_id in mask_ids:
                    inside=np.asarray(mask_data[mask_id,y,x],dtype=bool)
                    inside_sorted=inside[order]
                    counts=np.add.reduceat(inside_sorted.astype(np.int32),boundaries[:-1],axis=0).astype(np.float32)
                    weighted_inside=inside_sorted.astype(np.float32)*sorted_weights
                    sums=np.add.reduceat(weighted_inside,boundaries[:-1],axis=0).astype(np.float32)
                    mean=np.divide(sums,np.maximum(counts,1.0),out=np.zeros_like(sums,dtype=np.float32),where=counts>0)
                    ratio=counts/group_sizes
                    dist_map[cursor]=0
                    dist_map[cursor,unique_segments]=ratio*mean
                    dist_cache[(frame_index,int(mask_id))]=dist_map[cursor]
                    dist_index_cache[(frame_index,int(mask_id))]=cursor
                    cursor+=1
            else:
                for mask_id in mask_ids:
                    dist_cache[(frame_index,int(mask_id))]=dist_map[cursor]
                    dist_index_cache[(frame_index,int(mask_id))]=cursor
                    cursor+=1
            self._evict_maps(mask_data,points_seen,cw0,ch0,weight_points,dist_map)
            report(completed,len(pairs_by_frame),'frames','mask_consistency_vectors')
        if cursor!=total_vectors:raise RuntimeError('Mask consistency vector count mismatch')
        normalized_map=self._new_map('mask_consistency_unit_vectors',np.float32,(total_vectors,num_seg)) if total_vectors else np.empty((0,num_seg),dtype=np.float32)
        report(0,total_vectors,'vectors','mask_consistency_normalization')
        for index in range(total_vectors):
            vector=np.asarray(dist_map[index],dtype=np.float32)
            norm=np.linalg.norm(vector)
            normalized_map[index]=vector/(norm if norm>0 else np.float32(1.0))
            if (index+1)%1024==0 or index+1==total_vectors:
                self._evict_maps(dist_map,normalized_map)
                report(index+1,total_vectors,'vectors','mask_consistency_normalization')
        A_dict={};cos_sim_avg_dict={};pairs_dict={}
        report(0,candidate_groups,'regions','mask_consistency_similarity')
        for super_idx,items in super_point_mask_info.items():
            report(super_idx+1,candidate_groups,'regions','mask_consistency_similarity')
            pairs=[(int(frame_index),int(mask_id)) for frame_index,ids in items for mask_id in ids]
            pairs_dict[super_idx]=pairs
            count=len(pairs)
            if count==0:
                A_dict[super_idx]=np.zeros((0,num_seg),dtype=np.float32)
                cos_sim_avg_dict[super_idx]=np.zeros((0,),dtype=np.float32)
                continue
            indices=np.asarray([dist_index_cache[pair] for pair in pairs],dtype=np.int64)
            if count==1:
                cos_sim_avg_dict[super_idx]=np.ones((1,),dtype=np.float32)
                A_dict[super_idx]=np.empty((0,num_seg),dtype=np.float32)
                continue
            averages=np.zeros(count,dtype=np.float32)
            for row_start in range(0,count,16):
                row_end=min(row_start+16,count)
                row_ids=indices[row_start:row_end]
                row_vectors=np.asarray(normalized_map[row_ids],dtype=np.float32)
                row_sums=np.zeros(row_end-row_start,dtype=np.float32)
                for col_start in range(0,count,128):
                    col_end=min(col_start+128,count)
                    col_ids=indices[col_start:col_end]
                    col_vectors=np.asarray(normalized_map[col_ids],dtype=np.float32)
                    similarities=row_vectors@col_vectors.T
                    same=row_ids[:,None]==col_ids[None,:]
                    similarities[same]=0
                    row_sums+=similarities.sum(axis=1,dtype=np.float32)
                averages[row_start:row_end]=row_sums/np.float32(count-1)
            cos_sim_avg_dict[super_idx]=averages
            A_dict[super_idx]=np.empty((0,num_seg),dtype=np.float32)
            if (super_idx+1)%16==0:self._evict_maps(normalized_map)
        self._evict_maps(normalized_map)
        mask_cos_collect={}
        for super_idx,averages in cos_sim_avg_dict.items():
            pos=0
            for frame_index,mask_ids in super_point_mask_info[super_idx]:
                for mask_id in mask_ids:
                    mask_cos_collect.setdefault((int(frame_index),int(mask_id)),[]).append(float(averages[pos]))
                    pos+=1
        mask_cos_avg=[np.zeros(len(mask_list[f]),dtype=np.float32) for f in range(frame_count)]
        for (frame_index,mask_id),values in mask_cos_collect.items():
            mask_cos_avg[frame_index][mask_id]=np.mean(values)
        return mask_cos_avg

    def get_neighbor_seg_similar_confidence_matrix(self,color_y,color_x,similar_metric,truncation_threshold,keep_indices,point_masks,point_weights):
        if self._working_dir is None:
            return super().get_neighbor_seg_similar_confidence_matrix(color_y,color_x,similar_metric,truncation_threshold,keep_indices,point_masks,point_weights)
        neighbors=self.seg_indirect_neighbors[self.max_neighbor_distance-1]
        cache_key=(id(color_y),id(color_x),id(self._current_points_seen),id(keep_indices),id(point_weights),id(self.mask_list))
        cache=self._point_visibility_cache
        # The final growth pass rebuilds seg_ids while reusing exactly the
        # same point projections and mask selection. Only point support is
        # invariant. Re-aggregate it with the current partition on every call.
        from realsg.progress import report
        reuse=cache is not None and cache[0]==cache_key
        if reuse:
            packed,=cache[1]
        else:
            if cache is not None:
                self._point_visibility_cache=None
                for value in cache[1]:self._discard_map(value)
            packed=self._new_map('packed_visibility',np.uint8,(self.M,(self.N+7)//8))
        segment_visibility=np.empty((self.seg_num,self.M),dtype=np.float32)
        for frame_id,masks in enumerate(self.mask_list):
            report(frame_id,self.M,'frames','superpoint_visibility' if reuse else 'visible_mask_support')
            if reuse:
                visible=np.unpackbits(packed[frame_id],count=self.N).view(bool)
            else:
                keep=np.asarray(keep_indices[frame_id],dtype=bool)
                if keep.shape!=(len(masks),):raise ValueError('NMS keep vector does not match frame mask count')
                kept=np.flatnonzero(keep)
                if isinstance(masks, PackedMasks):
                    frame_union=masks.union(kept)
                else:
                    frame_union=np.zeros((self.CH,self.CW),dtype=bool)
                    for start in range(0,len(kept),8):frame_union|=np.any(masks[kept[start:start+8]],axis=0)
                visible=np.zeros(self.N,dtype=bool)
                for lo in range(0,self.N,131072):
                    hi=min(lo+131072,self.N)
                    hit=frame_union[color_y[lo:hi,frame_id],color_x[lo:hi,frame_id]]
                    visible[lo:hi]=self._current_points_seen[lo:hi,frame_id]&hit
                packed[frame_id]=np.packbits(visible)
                self._evict_maps(masks)
            weight=visible*np.asarray(point_weights[:,frame_id],dtype=np.float32)
            visible_total=np.bincount(self.seg_ids[visible],minlength=self.seg_num)
            weight_total=np.bincount(self.seg_ids,weights=weight,minlength=self.seg_num)
            nonzero_total=np.bincount(self.seg_ids[weight!=0],minlength=self.seg_num)
            mean_weight=np.divide(weight_total,nonzero_total,out=np.zeros_like(weight_total),where=nonzero_total>0)
            segment_visibility[:,frame_id]=mean_weight*(visible_total/self.seg_member_count)
            if (frame_id+1)%16==0 or frame_id+1==self.M:
                self._evict_maps(packed,point_weights)
                if not reuse:self._evict_maps(color_y,color_x,self._current_points_seen)
        self._point_visibility_cache=(cache_key,(packed,))
        edges=neighbors.tocoo()
        edge_rows=edges.row.astype(np.int64,copy=False)
        edge_cols=edges.col.astype(np.int64,copy=False)
        edge_confidence=np.zeros(len(edge_rows),dtype=np.float32)
        edge_similarity=np.zeros(len(edge_rows),dtype=np.float32)
        fast_edges = automatic() and hardware()['available_bytes'] >= 2*GIB
        for view in range(self.M):
            report(view,self.M,'frames','neighbor_affinity')
            if view%50==0:print(json.dumps({'mv3dis_step':'neighbor_affinity','frames_done':view,'frames':self.M,'edges':len(edge_rows)}),flush=True)
            if similar_metric!='2-norm':raise NotImplementedError('Sparse MV3DIS path supports the production 2-norm metric')
            labels=np.asarray(point_masks[:,view],dtype=np.int64)
            valid=labels>0
            if np.any(valid):
                counts=sparse.coo_matrix((np.ones(int(valid.sum()),dtype=np.float32),
                    (self.seg_ids[valid],labels[valid]-1)),
                    shape=(self.seg_num,int(labels[valid].max())),dtype=np.float32).tocsr()
                norms=np.sqrt(np.asarray(counts.multiply(counts).sum(axis=1)).reshape(-1))
                normalized=sparse.diags(np.divide(1,norms,out=np.zeros_like(norms),where=norms>0)) @ counts
            else:normalized=sparse.csr_matrix((self.seg_num,0),dtype=np.float32)
            normalized_norm2=np.asarray(normalized.multiply(normalized).sum(axis=1)).reshape(-1)
            visibility=segment_visibility[:,view]
            # An edge with an invisible endpoint contributes exactly zero to
            # both accumulators. Preserve frame order and float32 operations.
            block = 262144 if fast_edges else 16384
            self.scratch.edges += len(edge_rows)
            for start in range(0,len(edge_rows),block):
                stop=min(start+block,len(edge_rows))
                indices=slice(start,stop)
                row_ids=edge_rows[indices];col_ids=edge_cols[indices]
                if fast_edges:
                    active = np.flatnonzero((visibility[row_ids]!=0) & (visibility[col_ids]!=0))
                    self.scratch.skipped += stop-start-len(active)
                    if not len(active):continue
                    if len(active) != stop-start:
                        row_ids, col_ids = row_ids[active], col_ids[active]
                        indices = active + start
                edge_confidence[indices]+=visibility[row_ids]*visibility[col_ids]
                # Dense views still need bounded sparse gathers.
                for begin in range(0,len(row_ids),16384):
                    sub = slice(begin,begin+16384)
                    r,c = row_ids[sub],col_ids[sub]
                    dst = (slice(start+begin,start+begin+len(r)) if isinstance(indices,slice)
                           else indices[sub])
                    dot=np.asarray(normalized[r].multiply(normalized[c]).sum(axis=1)).reshape(-1)
                    values=dot+1.0-.5*normalized_norm2[r]-.5*normalized_norm2[c]
                    if truncation_threshold>0:values[values<truncation_threshold]=0
                    edge_similarity[dst]+=values*visibility[r]*visibility[c]
            if (view+1)%16==0 or view+1==self.M:self._evict_maps(point_masks)
        confidence=sparse.coo_matrix((edge_confidence,(edge_rows,edge_cols)),shape=(self.seg_num,self.seg_num)).tocsr()
        similarity=sparse.coo_matrix((edge_similarity,(edge_rows,edge_cols)),shape=(self.seg_num,self.seg_num)).tocsr()
        return similarity,confidence

    def get_seg_adjacency(self,color_y,color_x,similar_metric,points_seen,keep_indices,point_masks,point_weights):
        self._current_points_seen=points_seen
        similar,confidence=self.get_neighbor_seg_similar_confidence_matrix(color_y,color_x,similar_metric,self.args.thres_trunc,keep_indices,point_masks,point_weights)
        adjacency=self.get_seg_adjacency_from_similar_confidence(similar,confidence)
        self._discard_map(similar);self._discard_map(confidence)
        return adjacency

    def get_seg_adjacency_from_similar_confidence(self,similar,confidence):
        if sparse.issparse(similar) and sparse.issparse(confidence):
            adjacency=similar.copy().tocsr()
            adjacency.data=np.divide(adjacency.data,confidence.data,
                out=np.zeros_like(adjacency.data),where=confidence.data!=0)
            adjacency=adjacency.maximum(adjacency.T).tocsr()
            adjacency.eliminate_zeros()
            if adjacency.nnz==0:raise AssertionError('No confident neighboring superpoint pairs')
            return adjacency
        nonzero=False
        for lo in range(0,self.seg_num,256):
            if np.any(similar[lo:min(lo+256,self.seg_num)]):nonzero=True;break
        assert nonzero
        adjacency=self._new_map('adjacency',np.float64,(self.seg_num,self.seg_num));adjacency[:]=0
        for lo in range(0,self.seg_num,128):
            hi=min(lo+128,self.seg_num);sim=np.asarray(similar[lo:hi]);conf=np.asarray(confidence[lo:hi]);block=np.zeros((hi-lo,self.seg_num),dtype=np.float64);valid=conf!=0
            block[valid]=sim[valid]/conf[valid];adjacency[lo:hi]=block
        for row0 in range(0,self.seg_num,128):
            row1=min(row0+128,self.seg_num)
            for col0 in range(row0,self.seg_num,128):
                col1=min(col0+128,self.seg_num)
                forward=np.asarray(adjacency[row0:row1,col0:col1]).copy()
                reverse=np.asarray(adjacency[col0:col1,row0:row1]).T.copy()
                symmetric=np.maximum(forward,reverse)
                adjacency[row0:row1,col0:col1]=symmetric
                adjacency[col0:col1,row0:row1]=symmetric.T
        return adjacency



def masks_npz_shape(npz_path):
    import zipfile
    with zipfile.ZipFile(npz_path) as archive, mask_stream(archive) as header:
        _, shape, fortran, dtype, _ = header
        return shape, bool(fortran), dtype

def load_masks_to_scratch(npz_path,destination,scratch,order,budget):
    import zipfile
    with zipfile.ZipFile(npz_path) as archive, mask_stream(archive) as header:
        stream, shape, fortran, dtype, packed = header
        if len(order)!=shape[0] or not np.array_equal(np.sort(order),np.arange(shape[0])):
            raise ValueError('Invalid mask row permutation')
        if shape[0]==0:return np.empty(shape,dtype=dtype)
        if dtype.hasobject:raise ValueError('Invalid mask dtype')
        mapped=budget.allocate('frame_masks',dtype,shape)
        if mapped is None:
            mapped=np.lib.format.open_memmap(destination,mode='w+',dtype=dtype,shape=shape)
        if fortran:
            with np.load(npz_path,allow_pickle=False) as data:
                source=np.asarray(data['masks'])
                if source.shape!=shape:raise ValueError('Mask header/data shape mismatch')
                mapped[:]=np.ascontiguousarray(source[np.asarray(order,dtype=np.int64)])
        else:
            inverse=np.empty(shape[0],dtype=np.int64);inverse[np.asarray(order,dtype=np.int64)]=np.arange(shape[0])
            for lo in range(0,shape[0],8):
                hi=min(lo+8,shape[0])
                block=read_mask_block(stream,hi-lo,*shape[1:],dtype,packed)
                mapped[inverse[lo:hi]]=block
        if not isinstance(mapped,np.memmap):return mapped
        mapped.flush()
        mapped._mmap.close()
    # Reopen the .npy file with its format header respected. A raw np.memmap
    # starting at byte zero would interpret the .npy header as mask data.
    value=np.load(destination,mmap_mode='r+',allow_pickle=False)
    if value.shape!=shape or value.dtype!=dtype:raise ValueError('Mapped mask array header mismatch')
    value=value.view(_ScratchMemmap)
    scratch[str(Path(destination))]=value
    return value

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-manifest',required=True);ap.add_argument('--mask-manifest',required=True);ap.add_argument('--superpoints',required=True);ap.add_argument('--output',required=True);ap.add_argument('--lineage-output');ap.add_argument('--contract-version',choices=['legacy_v1','v5'],default='legacy_v1');ap.add_argument('--region-growth-threshold',type=float,default=0.5);a=ap.parse_args()
    if not 0.0 <= a.region_growth_threshold <= 1.0:raise ValueError('region-growth-threshold must be in [0, 1]')
    s=json.loads(Path(a.source_manifest).read_text())
    mm=json.loads(Path(a.mask_manifest).read_text())
    use_packed=(automatic() and a.contract_version=='v5' and _packed_manifest(mm,s))
    if not use_packed:
        mm=validate_mask_manifest(a.mask_manifest,a.source_manifest,allow_named=True)
    out=Path(a.output)
    if out.exists():
        if not out.is_dir():raise FileExistsError('Segmentation output exists and is not a directory: '+str(out))
        if any(out.iterdir()):
            # MV3DIS is fully recomputable from frozen source/masks/superpoints.
            # An interrupted run leaves scratch arrays and partial proposals
            # without run_receipt.json. Clear that derived stage so resume can
            # restart segmentation instead of failing on stale scratch files.
            receipt=out/'run_receipt.json'
            if receipt.is_file():
                raise FileExistsError('Segmentation output exists and is nonempty: '+str(out))
            import shutil
            shutil.rmtree(out)
            out.mkdir(parents=True)
    else:out.mkdir(parents=True)
    if a.contract_version=='v5' and not a.lineage_output:a.lineage_output=str(out/'trace')
    np.random.seed(0);torch.manual_seed(0)
    gp=Path(s['source_geometry']['path']);assert sha(gp)==s['source_geometry']['sha256']
    source=np.load(gp);points=source['points'];sp=np.load(a.superpoints).astype(np.int64)
    assert sp.shape==(len(points),) and (sp>=0).all();sp=np.unique(sp,return_inverse=True)[1]
    from realsg.color_superpoints import refine_color_superpoints
    from realsg.progress import report
    report(0,1,'operation','color_superpoint_refinement',force=True)
    sp,color_audit=refine_color_superpoints(points,source['normals'],source['colors'],sp)
    np.save(out/'refined_superpoints.npy',sp)
    color_audit['output']={'path':str((out/'refined_superpoints.npy').resolve()),
                           'sha256':sha(out/'refined_superpoints.npy')}
    (out/'color_superpoints.json').write_text(json.dumps(color_audit,indent=2)+'\n')
    report(1,1,'operation','color_superpoint_refinement',force=True)
    superpoint_count=int(len(np.unique(sp)))
    # The production graph is sparse; vertex count alone is not a memory limit.
    import mv3dis_base
    mv3dis_base.REGION_GROWTH_THRESHOLD=a.region_growth_threshold
    args=build_argument_parser().parse_args([]);args.scene_id=s['scan_id'];args.scannetpp=False;args.thres_merge=0;args.view_freq=1
    core=MeasuredMV3DIS(points,args,sp);core.scene_id=s['scan_id']
    scratch_context=tempfile.TemporaryDirectory(prefix='.mv3dis-working-',dir=str(out))
    core._working_dir=Path(scratch_context.name)
    frames=s['frames'];mask_by_id={x['frame_id']:x for x in mm['frames']}
    masks=[];scores=[];poses=[];frame_mask_receipts=[];mask_uids=[];geometry_rows=[]
    depth_shape=tuple(frames[0]['depth_shape'][:2])
    core.scratch.plan_frames(len(points), len(frames))
    depth_stack=core._new_map('depth_images',np.float32,(len(frames),*depth_shape))
    ordered_rows=[mask_by_id[fr['frame_id']] for fr in frames]
    mask_stream=(_packed_frames(core,mm,ordered_rows) if use_packed else None)
    with contextlib.closing(mask_stream) if use_packed else contextlib.nullcontext():
        for frame_index,fr in enumerate(frames):
            mr=ordered_rows[frame_index]
            if use_packed:
                frame_masks,frame_scores,uids,order,raw_fortran,raw_dtype=next(mask_stream)
            else:
                if sha(mr['mask_path'])!=mr['mask_sha256']:raise ValueError('Mask asset hash mismatch')
                uids=ensure_mask_uids(mr,mm)
                with np.load(mr['mask_path'],allow_pickle=False) as archive:
                    frame_scores=np.asarray(archive['scores']).copy()
                    order=np.argsort(np.asarray(uids,dtype=str),kind='stable') if a.contract_version=='v5' else np.arange(len(uids),dtype=np.int64)
                raw_shape, raw_fortran, raw_dtype=masks_npz_shape(mr['mask_path'])
                if raw_shape[0] != len(uids):raise ValueError('Mask/UID row count mismatch')
                if len(frame_scores)!=len(uids) or len(order)!=len(uids):raise ValueError('Mask/score/UID row mismatch')
                if a.contract_version=='v5':
                    frame_scores=frame_scores[order]
                    uids=[uids[int(i)] for i in order]
                mask_path=Path(scratch_context.name)/('masks_'+str(frame_index)+'.npy')
                frame_masks=load_masks_to_scratch(mr['mask_path'],mask_path,core._working_maps,order,core.scratch)
                core._evict_maps(frame_masks)
            masks.append(frame_masks);scores.append(frame_scores);poses.append(np.loadtxt(fr['pose']))
            mask_uids.append(uids)
            geometry_rows.append({'frame_id':fr['frame_id'],'original_mask_path':mr['mask_path'],'original_mask_sha256':mr['mask_sha256'],
                'geometry_array_index_to_original_index':order.tolist(),'geometry_array_index_to_uid':uids,
                'q_range':([float(np.min(frame_scores)),float(np.max(frame_scores))]
                           if len(frame_scores) else [None,None]),
                'mask_storage_order':'F' if raw_fortran else 'C',
                'mask_dtype':str(raw_dtype)})
            raw_depth=cv2.imread(fr['depth'],cv2.IMREAD_UNCHANGED)
            if raw_depth is None or raw_depth.shape!=depth_shape:raise ValueError('Invalid/inconsistent depth image: '+fr['depth'])
            depth_frame=raw_depth.astype(np.float32)
            np.divide(depth_frame,s['depth_scale'],out=depth_frame)
            depth_stack[frame_index]=depth_frame
            if (frame_index+1)%16==0 or frame_index+1==len(frames):core._evict_maps(depth_stack)
            del raw_depth,depth_frame
            frame_mask_receipts.append(mr)
    core.M=len(frames);core.CW=frames[0]['rgb_shape'][1];core.CH=frames[0]['rgb_shape'][0]
    core.DH=frames[0]['depth_shape'][0];core.DW=frames[0]['depth_shape'][1]
    core.img_dim=[core.CW,core.CH];core.poses=np.stack(poses);core.depths=depth_stack
    core.color_intrinsics=np.repeat(np.array(s['intrinsics_rgb'])[None],core.M,0)
    core.depth_intrinsics=np.repeat(np.array(s['intrinsics_depth'])[None],core.M,0)
    core.mask_list=masks;core.pred_score=scores;core.masks_2D=None
    policy={'upstream_commit':subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip(),
      'official_core':'MV3DISBase.assign_label (initial region growth, 3D-guided mask matching, refined region growth)',
      'mask_provider':mm['provider'],'thres_dis_relative':args.thres_dis,'region_growth_threshold':a.region_growth_threshold,
      'max_neighbor_distance':args.max_neighbor_distance,'upstream_thres_merge':0,
      'postfilter_min_source_points':[50,200],'label_handling':'all official 0-based region roots +1; no ambiguous upstream root0/remove0 mixture',
      'projection':'official round pixels; adapter positive z, depth bounds and nonzero captured depth gates; isclose differs from paper alpha*d',
      'superpoint_count':int(len(np.unique(sp))),'superpoints':{'path':str(Path(a.superpoints).resolve()),'sha256':sha(a.superpoints)},
      'color_superpoint_refinement':color_audit,
      'source_manifest_sha256':sha(a.source_manifest),'mask_manifest_sha256':sha(a.mask_manifest),
      'adapter_sha256':sha(__file__),'GT_used':False,'v19_used':False,
      'lineage_output':str(Path(a.lineage_output).resolve()) if a.lineage_output else None,
      'mask_schema':mm['schema'],'mask_contract_validation':'shared_typed_asset_validator_v1',
      'mask_scratch_format':'packbits_x_big' if use_packed else 'dense',
      'contract_version':a.contract_version,'mask_order':'mask_uid_lexicographic' if a.contract_version=='v5' else 'historical_provider_order',
      'active_region_growth_threshold':a.region_growth_threshold,'ignored_compatibility_parameters':['thres_connect'],
      'resolved_core_arguments':vars(args),'numeric_policy':{'numpy_version':np.__version__,'torch_version':torch.__version__,
         'seed':0,'cuda_device':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
         'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
         'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
         'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32},
      'core_source_sha256':{str(p):sha(p) for p in [UPSTREAM/'mv3dis_base.py',UPSTREAM/'mv3dis_main.py',UPSTREAM/'helpers/mv3dis_utils.py']}}
    if a.contract_version=='v5':
        signature={'source_geometry':s['source_geometry'],'source_manifest_sha256':sha(a.source_manifest),
          'mask_geometry':geometry_rows,'superpoints':policy['superpoints'],
          'color_superpoint_refinement':{k:v for k,v in color_audit.items() if k!='elapsed_s'},'adapter_sha256':sha(__file__),
          'trace_code_sha256':sha(ROOT/'realsg/script/realsg/mv3dis_trace.py'),
          'core_source_sha256':policy['core_source_sha256'],'resolved_core_arguments':policy['resolved_core_arguments'],
          'numeric_policy':policy['numeric_policy'],'postfilter_min_source_points':[50,200],'contract_version':'v5'}
        policy['geometry_content_sha']=hashlib.sha256(json.dumps(signature,sort_keys=True,allow_nan=False).encode()).hexdigest()
        (out/'geometry_input_manifest.json').write_text(json.dumps({'schema':'realsg_mv_geometry_input_v5','geometry_content_sha':policy['geometry_content_sha'],
          'binding':signature,'frames':geometry_rows},indent=2,allow_nan=False)+'\n')
    (out/'frozen_run_policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    # Recording is scoped to this synchronous core call; third-party files stay unchanged.
    if a.contract_version=='v5':
        trace_context=capture_complete_mv_trace(core,masks,mask_uids,scores,a.lineage_output,
          frame_ids=[fr['frame_id'] for fr in frames],binding={'geometry_content_sha':policy['geometry_content_sha'],
          'source_manifest_sha256':sha(a.source_manifest),'source_geometry':s['source_geometry']})
    elif a.lineage_output:
        trace_context=capture_mask_updates(masks,mask_uids,a.lineage_output,frame_ids=[fr['frame_id'] for fr in frames])
    else:
        from realsg.mv3dis_lineage import guard_mask_updates
        trace_context=guard_mask_updates()
    original_filter=utils.filter_masks
    original_update=utils.update_masks
    original_visible=utils.calculate_visible_points_per_superpoint_numpy
    original_mask_weights=utils.compute_mask_weights
    utils.filter_masks=core.filter_masks_bounded
    utils.update_masks=core.update_masks_bounded
    utils.calculate_visible_points_per_superpoint_numpy=core.calculate_visible_points_bounded
    utils.compute_mask_weights=core.compute_mask_weights_bounded
    try:
        with trace_context as recorder:
            raw_labels=core.assign_label(points,thres_connect=args.thres_connect,vis_dis=args.thres_dis,
              max_neighbor_distance=args.max_neighbor_distance,similar_metric=args.similar_metric,scene_id=s['scan_id'])
            if a.contract_version=='v5':
                owner=np.zeros(len(points),np.int32)
                if automatic() and hardware()['available_bytes'] >= 2*GIB + 64*len(points):
                    counts = np.bincount(raw_labels)
                    remap = np.zeros(len(counts),np.int32)
                    accepted = counts >= 200
                    remap[accepted] = np.arange(1,1+np.count_nonzero(accepted))
                    owner[:] = remap[raw_labels]
                else:
                    next_id=1
                    for label in np.unique(raw_labels):
                        indices=np.flatnonzero(raw_labels==label)
                        if len(indices)>=200:owner[indices]=next_id;next_id+=1
                recorder.record_postfilter(owner,minimum=200)
    finally:
        utils.filter_masks=original_filter
        utils.update_masks=original_update
        utils.calculate_visible_points_per_superpoint_numpy=original_visible
        utils.compute_mask_weights=original_mask_weights
        core.cleanup_scratch()
        scratch_context.cleanup()
    elapsed=time.perf_counter()-start
    np.save(out/'official_labels_zero_based.npy',raw_labels)
    groups,counts=np.unique(raw_labels,return_counts=True);all_indices={};proposals=[]
    packed = None
    if automatic() and hardware()['available_bytes'] >= 2*GIB + 32*len(points):
        packed = np.argsort(raw_labels,kind='stable').astype(np.int32)
    cursor = 0
    for i,label in enumerate(groups):
        stop = cursor+counts[i]
        idx = packed[cursor:stop] if packed is not None else np.flatnonzero(raw_labels==label).astype(np.int32)
        cursor = stop
        key='indices_'+str(i+1);all_indices[key]=idx
        proposals.append({'proposal_id':str(i+1),'indices_key':key,'score':1.0,'provider':{'method':'MV3DIS official assign_label','score_semantics':'unscored mutually exclusive regions; uniform 1 is not calibrated confidence'},
                          'source_region_root':int(label),'name':'unknown','name_status':'unknown'})
    np.savez_compressed(out/'proposal_indices.npz',**all_indices)
    frontend_name = ('MV3DIS-UnSAMv2+-AMG' if mm.get('policy', {}).get('model') == 'UnSAMv2+'
                     else 'MV3DIS-' + str(mm['provider']))
    base={'schema':'realsg_frontend_proposals_v1','schema_version':1,'dataset':s['dataset'],'scan_id':s['scan_id'],'frontend':frontend_name,
      'run_id':s['run_id'],'length_unit':'m','coordinate_frame':s['coordinate_frame'],'source_geometry':s['source_geometry'],
      'proposal_indices':{'path':str(out/'proposal_indices.npz'),'sha256':sha(out/'proposal_indices.npz')},
      'source_assets':s['source_assets'],'source_manifest':str(Path(a.source_manifest).resolve()),
      'mask_manifest':str(Path(a.mask_manifest).resolve()),'raw_measurements':s['raw_measurements'],'policy':policy,
      'proposals':proposals,'elapsed_s':elapsed,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
      'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),'GT_used':False,'v19_used':False,
      'metadata':{'dataset':s['dataset'],'scan_id':s['scan_id'],'frontend':frontend_name,'run_id':s['run_id'],
         'length_unit':'m','coordinate_frame':s['coordinate_frame'],'GT_used_for_generation':False,'source_assets':s['source_assets']}}
    for minimum in (50,200):
        dest=out/('min'+str(minimum));dest.mkdir()
        selected=[r for r in proposals if len(all_indices[r['indices_key']])>=minimum]
        ids=np.zeros(len(points),np.int32)
        for j,r in enumerate(selected,1):ids[all_indices[r['indices_key']]]=j
        np.save(dest/'instance_labels.npy',ids)
        manifest=dict(base);manifest['proposals']=selected;manifest['profile']='min_source_points_'+str(minimum)
        manifest['selection']={'min_points':minimum,'accepted_count':len(selected),'assigned_source_points':int((ids>0).sum()),'residual_source_points':int((ids==0).sum())}
        (dest/'proposal_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(event='segmentation_memory', **core.scratch.report())),flush=True)
    (out/'run_receipt.json').write_text(json.dumps({'memory':core.scratch.report(),'elapsed_s':elapsed,'raw_regions':len(groups),'source_points':len(points),
       'superpoints':policy['superpoint_count'],'peak_cuda_allocated_bytes':base['peak_cuda_allocated_bytes'],
       'peak_cuda_reserved_bytes':base['peak_cuda_reserved_bytes'],'policies':policy},indent=2)+'\n')
    print(json.dumps({'elapsed_s':elapsed,'raw_regions':len(groups),'source_points':len(points),'output':str(out)}),flush=True)

if __name__=='__main__':main()
