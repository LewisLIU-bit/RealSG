"""Measured-source adapter around the official MV3DIS aggregation core.

No v19 predictions, labels, names, instances or tracks are consumed.
"""
from pathlib import Path
import sys,json,hashlib,argparse,time,subprocess,contextlib,gc
import numpy as np
import cv2
import torch
import tempfile

ROOT=Path(__file__).resolve().parents[4]
UPSTREAM=ROOT/'scannet/script/thirdparty/MV3DIS'
sys.path.insert(0,str(ROOT/'scannet/script'))
sys.path.insert(0,str(UPSTREAM))
from realsg.mask_entities import validate_mask_manifest, ensure_mask_uids
from realsg.mv3dis_lineage import capture_mask_updates
from realsg.mv3dis_trace import capture_complete_mv_trace, stable_geometry_order
from mv3dis_main import ScanNetMV3DIS,build_argument_parser
from helpers import mv3dis_utils as utils

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class _ScratchMemmap(np.memmap):
    """Disk-backed array; same-dtype astype is a read-only alias."""
    def astype(self,dtype,order='K',casting='unsafe',subok=True,copy=True):
        if np.dtype(dtype)==self.dtype:return self
        return super().astype(dtype,order=order,casting=casting,subok=subok,copy=copy)


class MeasuredMV3DIS(ScanNetMV3DIS):
    """Measured RGB-D MV3DIS adapter with run-scoped disk-backed intermediates."""
    def __init__(self,points,args,initial_superpoints):
        self.initial_superpoints=initial_superpoints
        self._working_dir=None
        self._working_maps={}
        self._map_counter=0
        self._graph_loaded=False
        super().__init__(points,args)

    def _new_map(self,name,dtype,shape):
        if self._working_dir is None:raise RuntimeError('MV3DIS scratch directory is not initialized')
        path=self._working_dir/(name+'_'+str(self._map_counter)+'.dat')
        self._map_counter+=1
        value=_ScratchMemmap(path,mode='w+',dtype=dtype,shape=shape)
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
        self._current_points_seen=None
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

    def get_seg_data(self,*a,**kw):
        if kw.get('seg_ids') is None:kw['seg_ids']=self.initial_superpoints
        if kw.get('members_only') or kw.get('point_level') or self._working_dir is None:
            return super().get_seg_data(*a,**kw)
        from scipy.spatial import KDTree
        base_kwargs=dict(kw);base_kwargs['members_only']=True
        seg_ids,seg_num,seg_members,_,counts,_=super().get_seg_data(*a,**base_kwargs)
        k_graph=int(kw.get('k_graph',8))
        max_neighbors=int(kw.get('max_neighbor_distance',a[2] if len(a)>2 else 1))
        tree=KDTree(self.points)
        direct=self._new_map('segment_direct',np.bool_,(seg_num,seg_num));direct[:]=False
        for lo in range(0,len(self.points),50000):
            hi=min(lo+50000,len(self.points))
            point_neighbors=tree.query(self.points[lo:hi],k=k_graph,workers=20)[1]
            source_segments=np.repeat(seg_ids[lo:hi],k_graph)
            neighbor_segments=seg_ids[np.asarray(point_neighbors).reshape(-1)]
            direct[source_segments,neighbor_segments]=True
            del point_neighbors,source_segments,neighbor_segments
        diagonal=np.arange(seg_num);direct[diagonal,diagonal]=False
        for lo in range(0,seg_num,256):
            hi=min(lo+256,seg_num)
            row_block=np.asarray(direct[lo:hi]).copy()
            col_block=np.asarray(direct[:,lo:hi]).T.copy()
            direct[lo:hi]=np.logical_or(row_block,col_block)
        layers=self._new_map('segment_neighborhoods',np.bool_,(max_neighbors,seg_num,seg_num));layers[:]=False
        layers[0]=direct
        for depth in range(1,max_neighbors):
            previous=layers[depth-1]
            for sid in range(seg_num):
                adjacent=np.flatnonzero(previous[sid])
                reached=np.zeros(seg_num,dtype=bool)
                for start in range(0,len(adjacent),256):
                    reached |= np.any(previous[adjacent[start:start+256]],axis=0)
                reached[sid]=False
                reached |= previous[sid]
                layers[depth,sid]=reached
        self._discard_map(direct)
        centroids=np.zeros((seg_num,self.points.shape[1]),dtype=np.float64)
        for sid,members in seg_members.items():
            centroids[sid]=np.mean(self.points[members['point_indices']],axis=0)
        distances=self._new_map('segment_distances',np.float64,(seg_num,seg_num))
        for lo in range(0,seg_num,128):
            hi=min(lo+128,seg_num)
            delta=centroids[lo:hi,None,:]-centroids[None,:,:]
            distances[lo:hi]=np.linalg.norm(delta,axis=2)
        return seg_ids,seg_num,seg_members,layers,counts,distances

    def _release_graph_maps(self):
        layers=getattr(self,'seg_indirect_neighbors',None)
        distances=getattr(self,'distance_matrix',None)
        self.seg_direct_neighbors=None;self.seg_indirect_neighbors=None;self.distance_matrix=None
        self._discard_map(layers);self._discard_map(distances)
        self._graph_loaded=False

    def _load_segment_data(self,*a,**kw):
        if self._graph_loaded:self._release_graph_maps()
        super()._load_segment_data(*a,**kw)
        self._graph_loaded=True

    def region_growth_scannet(self,adjacency,*a,**kw):
        try:return super().region_growth_scannet(adjacency,*a,**kw)
        finally:self._discard_map(adjacency)

    def parallel_world2cam_pixel(self,points,color_intrinsics,depth_intrinsics,poses):
        if self._working_dir is None:return super().parallel_world2cam_pixel(points,color_intrinsics,depth_intrinsics,poses)
        n,m=len(points),len(poses)
        cam=self._new_map('camera_points',np.float32,(n,m,3))
        color=self._new_map('color_pixels',np.int32,(n,m,2))
        depth=self._new_map('depth_pixels',np.int32,(n,m,2))
        for lo in range(0,n,1024):
            hi=min(lo+1024,n)
            c,xy,dxy=utils.torch_world2cam_pixel(points[lo:hi],color_intrinsics,depth_intrinsics,poses)
            cam[lo:hi]=c;color[lo:hi]=xy;depth[lo:hi]=dxy
            del c,xy,dxy
        return cam,color,depth

    def get_points_label_seen(self,depths,pts_cam,color_pixels,depth_pixels,vis_dis,M=0):
        if self._working_dir is None:
            return super().get_points_label_seen(depths,pts_cam,color_pixels,depth_pixels,vis_dis,M)
        seen=self._new_map('points_seen',np.bool_,(self.N,M))
        labels=self._new_map('point_masks',np.float32,(self.N,M))
        weights=self._new_map('point_weights',np.float32,(self.N,M))
        for lo in range(0,self.N,8192):
            hi=min(lo+8192,self.N);cp=color_pixels[lo:hi];dp=depth_pixels[lo:hi]
            x,y=cp[...,0],cp[...,1];dx,dy=dp[...,0],dp[...,1];z=pts_cam[lo:hi,...,2]
            good=(z>0)&(x>=0)&(x<self.CW)&(y>=0)&(y<self.CH)&(dx>=0)&(dx<self.DW)&(dy>=0)&(dy<self.DH)
            captured=depths[np.arange(M),dy.clip(0,self.DH-1),dx.clip(0,self.DW-1)]
            visible=good&(captured>0)&np.isclose(z,captured,rtol=vis_dis)
            tolerance=np.maximum(vis_dis*np.maximum(abs(z),abs(captured)),1e-6)
            weights[lo:hi]=np.where(visible,1-abs(z-captured)/tolerance,0)
            labels[lo:hi]=self.masks_2D[np.arange(M),y.clip(0,self.CH-1),x.clip(0,self.CW-1)]*visible
            seen[lo:hi]=visible
        return labels,seen,weights

    def _split_and_clip_pixels(self,color_pixels):
        if self._working_dir is None:return super()._split_and_clip_pixels(color_pixels)
        x=self._new_map('color_x',np.int64,(self.N,self.M));y=self._new_map('color_y',np.int64,(self.N,self.M))
        for lo in range(0,self.N,50000):
            hi=min(lo+50000,self.N)
            x[lo:hi]=np.clip(color_pixels[lo:hi,...,0],0,self.CW-1)
            y[lo:hi]=np.clip(color_pixels[lo:hi,...,1],0,self.CH-1)
        return x,y

    def update_all_label(self,color_pixels,all_seen_flag):
        if self._working_dir is None:return super().update_all_label(color_pixels,all_seen_flag)
        frames=np.arange(color_pixels.shape[1])[None,:]
        labels=self._new_map('updated_point_masks',self.masks_2D.dtype,(self.N,color_pixels.shape[1]))
        for lo in range(0,self.N,8192):
            hi=min(lo+8192,self.N);xy=color_pixels[lo:hi]
            x=np.clip(xy[...,0],0,self.CW-1);y=np.clip(xy[...,1],0,self.CH-1)
            labels[lo:hi]=self.masks_2D[frames,y,x]*all_seen_flag[lo:hi]
        return labels

    def calculate_visible_points_bounded(self,color_pixels,points_seen,seg_num,seg_members,weight_points,iou=0.3):
        frame_count=points_seen.shape[1]
        visible_counts=np.zeros((seg_num,frame_count),dtype=np.float64)
        visible_weight_counts=np.zeros((seg_num,frame_count),dtype=np.float64)
        visible_coords=np.empty((seg_num,frame_count),dtype=object);visible_coords.fill(None)
        visible_weight_coords=np.empty((seg_num,frame_count),dtype=object);visible_weight_coords.fill(None)
        selected_frames=np.zeros((seg_num,frame_count),dtype=bool);total=0
        for sid in range(seg_num):
            ids=seg_members[sid]['point_indices']
            counts=np.asarray(points_seen[ids],dtype=np.bool_).sum(axis=0)
            visible_counts[sid]=counts
            visible_weight_counts[sid]=np.asarray(weight_points[ids]).sum(axis=0)
            selected=counts/len(ids)>iou
            selected_frames[sid,selected]=True
            total+=int(counts[selected].sum())
        coords_map=self._new_map('selected_visible_coords',np.int32,(total,2)) if total else np.empty((0,2),np.int32)
        weights_map=self._new_map('selected_visible_weights',np.float32,(total,)) if total else np.empty((0,),np.float32)
        cursor=0
        for sid in range(seg_num):
            ids=seg_members[sid]['point_indices'];selected=selected_frames[sid]
            for frame in np.flatnonzero(selected):
                point_ids=ids[np.asarray(points_seen[ids,frame],dtype=np.bool_)]
                end=cursor+len(point_ids)
                coords_map[cursor:end]=color_pixels[point_ids,frame]
                weights_map[cursor:end]=weight_points[point_ids,frame]
                visible_coords[sid,frame]=coords_map[cursor:end]
                visible_weight_coords[sid,frame]=weights_map[cursor:end]
                cursor=end
        if cursor!=total:raise RuntimeError('Packed visibility coordinate count mismatch')
        return visible_counts,visible_coords,visible_weight_counts,visible_weight_coords

    def update_masks_bounded(self,mask_list,keep_indices,mask_weights):
        height,width=mask_list[0].shape[1:]
        labels=self._new_map('masks_2d',np.uint8,(len(mask_list),height,width));labels[:]=0
        for frame,(masks,keep,weights) in enumerate(zip(mask_list,keep_indices,mask_weights)):
            indices=np.flatnonzero(keep)
            if not len(indices):continue
            order=np.lexsort((indices,-np.asarray(weights)[indices]))
            ordered=indices[order]
            maximum=np.zeros((height,width),dtype=np.int64)
            candidate=np.empty((height,width),dtype=np.int64)
            for mask_index,class_id in zip(ordered,range(len(indices),0,-1)):
                np.multiply(masks[mask_index],class_id,out=candidate,casting='unsafe')
                np.maximum(maximum,candidate,out=maximum)
            labels[frame]=maximum.astype(np.uint8)
        return labels

    def filter_masks_bounded(self,masks,weights,overlap_threshold=0.5,overlap_cache=None,return_overlap_cache=False):
        identity=utils._mask_geometry_identity(masks);count=len(masks)
        if overlap_cache is None:
            areas=np.zeros(count,dtype=np.float32);pairs=[]
            row_block_size=16;col_block_size=32
            for lo in range(0,count,row_block_size):
                hi=min(lo+row_block_size,count)
                block=torch.as_tensor(np.asarray(masks[lo:hi],dtype=np.float32).reshape(hi-lo,-1),device=utils.device)
                areas[lo:hi]=block.sum(dim=1).cpu().numpy()
                del block
            # Keep intersection and union on the same device. ``areas`` stays
            # host-side during accumulation to bound GPU memory, then this
            # small K-vector is copied once for the pairwise IoU blocks.
            device_areas=torch.as_tensor(areas,device=utils.device,dtype=torch.float32)
            for r0 in range(0,count,row_block_size):
                r1=min(r0+row_block_size,count)
                left=torch.as_tensor(np.asarray(masks[r0:r1],dtype=np.float32).reshape(r1-r0,-1),device=utils.device)
                for c0 in range(r0,count,col_block_size):
                    c1=min(c0+col_block_size,count)
                    right=torch.as_tensor(np.asarray(masks[c0:c1],dtype=np.float32).reshape(c1-c0,-1),device=utils.device)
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
        cw0=cw0.astype(np.int64);ch0=ch0.astype(np.int64)
        super_point_mask_info={}
        pairs_by_frame={}
        for super_idx in range(candidate_groups):
            selected_frames=top_k_frames_list[super_idx]
            coords_list=top_k_coords_list[super_idx]
            super_point_mask_info[super_idx]=[]
            for coords,frame_index in zip(coords_list,selected_frames):
                if coords.size==0:continue
                mask_data=mask_list[frame_index]
                mask_count,height,width=mask_data.shape
                x_coords,y_coords=coords[:,0],coords[:,1]
                visible_count=coords.shape[0]
                selected_mask_ids=[]
                for mask_start in range(0,mask_count,8):
                    mask_end=min(mask_start+8,mask_count)
                    intersections=np.asarray(mask_data[mask_start:mask_end,y_coords,x_coords]).sum(axis=1).astype(np.float32)
                    valid_ids=np.flatnonzero(intersections/max(1,visible_count)>threshold)+mask_start
                    if len(valid_ids):
                        selected_mask_ids.extend(map(int,valid_ids))
                        mask_w1[frame_index][valid_ids]+=intersections[valid_ids-mask_start]
                        mask_w2[frame_index][valid_ids]+=visible_count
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
        for frame_index,mask_ids in sorted(pairs_by_frame.items()):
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
        if cursor!=total_vectors:raise RuntimeError('Mask consistency vector count mismatch')
        normalized_map=self._new_map('mask_consistency_unit_vectors',np.float32,(total_vectors,num_seg)) if total_vectors else np.empty((0,num_seg),dtype=np.float32)
        for index in range(total_vectors):
            vector=np.asarray(dist_map[index],dtype=np.float32)
            norm=np.linalg.norm(vector)
            normalized_map[index]=vector/(norm if norm>0 else np.float32(1.0))
        A_dict={};cos_sim_avg_dict={};pairs_dict={}
        for super_idx,items in super_point_mask_info.items():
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
        if cache is None or cache[0]!=cache_key:
            if cache is not None:
                for value in cache[1]:self._discard_map(value)
            point_masks_seen=self._new_map('points_with_mask',np.bool_,(self.N,self.M));point_masks_seen[:]=False
            visible_with_mask=self._new_map('visible_with_mask',np.bool_,(self.N,self.M))
            weighted_visibility=self._new_map('weighted_visibility',np.float32,(self.N,self.M))
            for frame_id,masks in enumerate(self.mask_list):
                keep=np.asarray(keep_indices[frame_id],dtype=bool)
                if keep.shape!=(len(masks),):raise ValueError('NMS keep vector does not match frame mask count')
                kept=np.flatnonzero(keep);frame_union=np.zeros((self.CH,self.CW),dtype=bool)
                for start in range(0,len(kept),8):frame_union|=np.any(masks[kept[start:start+8]],axis=0)
                for lo in range(0,self.N,50000):
                    hi=min(lo+50000,self.N)
                    point_masks_seen[lo:hi,frame_id]=frame_union[color_y[lo:hi,frame_id],color_x[lo:hi,frame_id]]
            for lo in range(0,self.N,50000):
                hi=min(lo+50000,self.N)
                visible_with_mask[lo:hi]=self._current_points_seen[lo:hi]&point_masks_seen[lo:hi]
                weighted_visibility[lo:hi]=visible_with_mask[lo:hi]*point_weights[lo:hi]
            self._point_visibility_cache=(cache_key,(point_masks_seen,visible_with_mask,weighted_visibility))
        else:point_masks_seen,visible_with_mask,weighted_visibility=cache[1]
        segment_visibility=np.zeros((self.seg_num,self.M),dtype=np.float32)
        for seg_id,member in self.seg_members.items():
            ids=member['point_indices'];visible_total=np.zeros(self.M,dtype=np.float64);weight_total=np.zeros(self.M,dtype=np.float64);nonzero_total=np.zeros(self.M,dtype=np.int64)
            for start in range(0,len(ids),8192):
                chunk=ids[start:start+8192];visible=np.asarray(visible_with_mask[chunk],dtype=np.bool_);weight=np.asarray(weighted_visibility[chunk],dtype=np.float32)
                visible_total+=visible.sum(axis=0,dtype=np.int64);weight_total+=weight.sum(axis=0,dtype=np.float64);nonzero_total+=np.count_nonzero(weight,axis=0)
            mean_weight=np.divide(weight_total,nonzero_total,out=np.zeros_like(weight_total),where=nonzero_total>0)
            segment_visibility[seg_id]=mean_weight*(visible_total/len(ids))
        similarity=self._new_map('similarity_sum',np.float32,(self.seg_num,self.seg_num));similarity[:]=0
        confidence=self._new_map('confidence_sum',np.float32,(self.seg_num,self.seg_num));confidence[:]=0
        gpu_seg_ids=torch.as_tensor(self.seg_ids,device=utils.device,dtype=torch.int32).to(torch.long)
        for view in range(self.M):
            labels=np.asarray(point_masks[:,view]);label_range=int(labels.max())+1
            if label_range<2:continue
            gpu_labels=torch.as_tensor(labels,device=utils.device,dtype=torch.float32)
            seglabels=utils._seglabels_from_bincount(gpu_labels,gpu_seg_ids,self.seg_num,label_range)
            normalized=seglabels[:,1:]
            if similar_metric=='2-norm':
                normalized=normalized/torch.clamp(torch.norm(normalized,dim=-1),1e-8)[:,None]
            else:raise NotImplementedError('MV3DIS memory-bounded path supports the production 2-norm metric')
            visibility=torch.as_tensor(segment_visibility[:,view],device=utils.device,dtype=torch.float32)
            # Match the official 200-segment row batch when forming the union of columns.
            for batch0 in range(0,self.seg_num,200):
                batch1=min(batch0+200,self.seg_num)
                cols=np.flatnonzero(np.any(neighbors[batch0:batch1],axis=0))
                for r0 in range(batch0,batch1,16):
                    r1=min(r0+16,batch1);rv=visibility[r0:r1]
                    row_visibility=visibility[r0:r1]
                    conf=(row_visibility[:,None]@visibility[None,:]).cpu().numpy()
                    confidence[r0:r1]+=conf
                    del conf,row_visibility
                    for c0 in range(0,len(cols),128):
                        col_ids=cols[c0:c0+128]
                        ct=torch.as_tensor(col_ids,device=utils.device,dtype=torch.long)
                        values=utils.torch_calcu_all_similar(normalized[r0:r1],normalized[ct],similar_metric=similar_metric,thres_trunc=truncation_threshold)
                        cv=visibility[ct]
                        weighted=(values*(rv[:,None]@cv[None,:])).cpu().numpy()
                        similarity[r0:r1,col_ids]+=weighted
                        del ct,values,cv,weighted
            del gpu_labels,seglabels,normalized,visibility
        return similarity,confidence

    def get_seg_adjacency(self,color_y,color_x,similar_metric,points_seen,keep_indices,point_masks,point_weights):
        self._current_points_seen=points_seen
        similar,confidence=self.get_neighbor_seg_similar_confidence_matrix(color_y,color_x,similar_metric,self.args.thres_trunc,keep_indices,point_masks,point_weights)
        adjacency=self.get_seg_adjacency_from_similar_confidence(similar,confidence)
        self._discard_map(similar);self._discard_map(confidence)
        return adjacency

    def get_seg_adjacency_from_similar_confidence(self,similar,confidence):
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
    with zipfile.ZipFile(npz_path) as archive, archive.open('masks.npy') as stream:
        version=np.lib.format.read_magic(stream)
        shape,fortran,dtype=np.lib.format._read_array_header(stream,version)
    if len(shape)!=3:raise ValueError('Expected KxHxW masks')
    return shape, bool(fortran), dtype

def load_masks_to_memmap(npz_path,destination,scratch,order):
    import zipfile
    with zipfile.ZipFile(npz_path) as archive, archive.open('masks.npy') as stream:
        version=np.lib.format.read_magic(stream)
        shape,fortran,dtype=np.lib.format._read_array_header(stream,version)
        if len(shape)!=3:raise ValueError('Expected KxHxW masks')
        if len(order)!=shape[0] or not np.array_equal(np.sort(order),np.arange(shape[0])):
            raise ValueError('Invalid mask row permutation')
        if shape[0]==0:return np.empty(shape,dtype=dtype)
        mapped=np.lib.format.open_memmap(destination,mode='w+',dtype=dtype,shape=shape)
        if fortran:
            with np.load(npz_path,allow_pickle=False) as data:
                source=np.asarray(data['masks'])
                if source.shape!=shape:raise ValueError('Mask header/data shape mismatch')
                mapped[:]=np.ascontiguousarray(source[np.asarray(order,dtype=np.int64)])
        else:
            inverse=np.empty(shape[0],dtype=np.int64);inverse[np.asarray(order,dtype=np.int64)]=np.arange(shape[0])
            row_bytes=int(np.prod(shape[1:],dtype=np.int64))*dtype.itemsize
            for lo in range(0,shape[0],8):
                hi=min(lo+8,shape[0]);raw=stream.read((hi-lo)*row_bytes)
                if len(raw)!=(hi-lo)*row_bytes:raise ValueError('Truncated masks array')
                block=np.frombuffer(raw,dtype=dtype).reshape((hi-lo,*shape[1:]))
                mapped[inverse[lo:hi]]=block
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
    ap=argparse.ArgumentParser();ap.add_argument('--source-manifest',required=True);ap.add_argument('--mask-manifest',required=True);ap.add_argument('--superpoints',required=True);ap.add_argument('--output',required=True);ap.add_argument('--lineage-output');ap.add_argument('--contract-version',choices=['legacy_v1','v5'],default='legacy_v1');a=ap.parse_args()
    s=json.loads(Path(a.source_manifest).read_text())
    mm=validate_mask_manifest(a.mask_manifest,a.source_manifest,allow_named=True)
    out=Path(a.output)
    if out.exists():
        if not out.is_dir() or any(out.iterdir()):raise FileExistsError('Segmentation output exists and is nonempty: '+str(out))
    else:out.mkdir(parents=True)
    if a.contract_version=='v5' and not a.lineage_output:a.lineage_output=str(out/'trace')
    np.random.seed(0);torch.manual_seed(0)
    gp=Path(s['source_geometry']['path']);assert sha(gp)==s['source_geometry']['sha256']
    source=np.load(gp);points=source['points'];sp=np.load(a.superpoints).astype(np.int64)
    assert sp.shape==(len(points),) and (sp>=0).all();sp=np.unique(sp,return_inverse=True)[1]
    if len(np.unique(sp))>10000:raise ValueError('superpoint quadratic memory budget exceeded (10000)')
    args=build_argument_parser().parse_args([]);args.scene_id=s['scan_id'];args.scannetpp=False;args.thres_merge=0;args.view_freq=1
    core=MeasuredMV3DIS(points,args,sp);core.scene_id=s['scan_id']
    scratch_context=tempfile.TemporaryDirectory(prefix='.mv3dis-working-',dir=str(out))
    core._working_dir=Path(scratch_context.name)
    frames=s['frames'];mask_by_id={x['frame_id']:x for x in mm['frames']}
    masks=[];scores=[];poses=[];frame_mask_receipts=[];mask_uids=[];geometry_rows=[]
    depth_shape=tuple(frames[0]['depth_shape'][:2])
    depth_stack=core._new_map('depth_images',np.float32,(len(frames),*depth_shape))
    for frame_index,fr in enumerate(frames):
        mr=mask_by_id[fr['frame_id']]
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
        frame_masks=load_masks_to_memmap(mr['mask_path'],mask_path,core._working_maps,order)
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
      'mask_provider':mm['provider'],'thres_dis_relative':args.thres_dis,'region_growth_threshold':0.5,
      'max_neighbor_distance':args.max_neighbor_distance,'upstream_thres_merge':0,
      'postfilter_min_source_points':[50,200],'label_handling':'all official 0-based region roots +1; no ambiguous upstream root0/remove0 mixture',
      'projection':'official round pixels; adapter positive z, depth bounds and nonzero captured depth gates; isclose differs from paper alpha*d',
      'superpoint_count':int(len(np.unique(sp))),'superpoints':{'path':str(Path(a.superpoints).resolve()),'sha256':sha(a.superpoints)},
      'source_manifest_sha256':sha(a.source_manifest),'mask_manifest_sha256':sha(a.mask_manifest),
      'adapter_sha256':sha(__file__),'GT_used':False,'v19_used':False,
      'lineage_output':str(Path(a.lineage_output).resolve()) if a.lineage_output else None,
      'mask_schema':mm['schema'],'mask_contract_validation':'shared_typed_asset_validator_v1',
      'contract_version':a.contract_version,'mask_order':'mask_uid_lexicographic' if a.contract_version=='v5' else 'historical_provider_order',
      'active_region_growth_threshold':0.5,'ignored_compatibility_parameters':['thres_connect'],
      'resolved_core_arguments':vars(args),'numeric_policy':{'numpy_version':np.__version__,'torch_version':torch.__version__,
         'seed':0,'cuda_device':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
         'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
         'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
         'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32},
      'core_source_sha256':{str(p):sha(p) for p in [UPSTREAM/'mv3dis_base.py',UPSTREAM/'mv3dis_main.py',UPSTREAM/'helpers/mv3dis_utils.py']}}
    if a.contract_version=='v5':
        signature={'source_geometry':s['source_geometry'],'source_manifest_sha256':sha(a.source_manifest),
          'mask_geometry':geometry_rows,'superpoints':policy['superpoints'],'adapter_sha256':sha(__file__),
          'trace_code_sha256':sha(ROOT/'scannet/script/realsg/mv3dis_trace.py'),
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
                owner=np.zeros(len(points),np.int32);next_id=1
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
    groups=np.unique(raw_labels);all_indices={};proposals=[]
    for i,label in enumerate(groups):
        idx=np.flatnonzero(raw_labels==label).astype(np.int32);key='indices_'+str(i+1);all_indices[key]=idx
        proposals.append({'proposal_id':str(i+1),'indices_key':key,'score':1.0,'provider':{'method':'MV3DIS official assign_label','score_semantics':'unscored mutually exclusive regions; uniform 1 is not calibrated confidence'},
                          'source_region_root':int(label),'name':'unknown','name_status':'unknown'})
    np.savez_compressed(out/'proposal_indices.npz',**all_indices)
    frontend_name='MV3DIS-SAM2.1-named-plus-AMG' if mm['schema']=='realsg_mask_entities_v1' else 'MV3DIS-SAM2.1-AMG'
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
    (out/'run_receipt.json').write_text(json.dumps({'elapsed_s':elapsed,'raw_regions':len(groups),'source_points':len(points),
       'superpoints':policy['superpoint_count'],'peak_cuda_allocated_bytes':base['peak_cuda_allocated_bytes'],
       'peak_cuda_reserved_bytes':base['peak_cuda_reserved_bytes'],'policies':policy},indent=2)+'\n')
    print(json.dumps({'elapsed_s':elapsed,'raw_regions':len(groups),'source_points':len(points),'output':str(out)}),flush=True)

if __name__=='__main__':main()
