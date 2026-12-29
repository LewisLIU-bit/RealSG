"""Raw RGB-D evidence, joint review-frame budget and transactional point review."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .fine_mask_inventory import parent_frames,mask_key
from .fine_point_growth import POLICY,ORIGIN
from .fine_mask_review import render_frames,IDENTITY_MERGE_PROTOCOL,IDENTITY_MERGE_PROMPT
from .frontend_contract import json_sha
from .stage_evidence import asset

POINT_PROMPT='''Assign EVERY requested source point to exactly ONE existing SAME-PARENT identity.
Do not create IDs or use unknown categories. Merge existing identities ONLY when
the explicit duplicate-identity correction protocol below is satisfied. Earlier seed
names and assignments are hypotheses: correct a requested point when the supplied
evidence supports another existing same-parent identity. Do not reserve a point just
to keep every identity nonempty. An identity left with zero points after completed
review will be retired by the code; its measured points remain with their reviewed
owners. Typed exterior-depth and clear mirror-reflection exclusions below are the only
POINT deletion exceptions.
Numbered colored dots are actual raw RGB-D observations
of the listed source points, not synthetic SAM masks. Use natural images, camera layout,
depths, known mask context, and all complementary seed views. Display groups can cross
object boundaries: split them point by point as needed; do NOT give an entire connected
region one forced identity. Only requested point_id values may be assigned. A 1cm fused
source point can have competing pure-mask measurements; choose its existing object owner
from the actual target evidence, even when an earlier seed label was wrong.
rgb_frontmost=false means the projected
RGB pixel may be occluded: do NOT treat that pixel's foreground color as this point's
object. An additional original-depth grayscale image marks the real depth-pixel sample;
use complementary visible views and fixed references to resolve it. Return ONLY JSON
with request_sha and assignments. Every assignment must contain exactly point_id,
entity_id and evidence_frame_ids. evidence_frame_ids must be a nonempty list of frames
actually shown for that point. Add outdoor_points or mirror_points only with clear
direct evidence.
Every cited frame must show that point or be an explicitly supplied reference.
Some requested points may be marked ROOT_CANDIDATE. Their original GPT-labeled
seed mask measured this fused source voxel, but overlapping masks or 1cm fusion
prevented an exclusive seed lock. Compare that seed identity against every listed
existing same-parent identity. Assign the point to the best supported existing
identity; do not trust a possibly incorrect name and do not guess from proximity.
A confirmed point becomes a fixed lock before same-parent geometric growth.
OUTDOOR EXCEPTION: the entities may include internal exclude_outdoor tracks; these
never become final objects. Clear exterior depth seen THROUGH a window/opening must
not be absorbed into indoor plants, sills, curtains or window leaves, even if tiny.
If a requested point itself is clearly exterior, add optional outdoor_points rows
{point_id,disposition_reason,evidence_frame_ids}. Still assign that point exactly
once to a same-parent candidate. Exclusion overrides only that measured source point
at final export, across coarse/fine/RGB and support indices. Cite at least one actual
observation of that requested point; a reference alone cannot authorize deletion.
Only clearly exterior surfaces qualify. Keep real indoor small contents/window
components and ambiguous points. Never exclude an entire mixed identity or parent.
MIRROR-REFLECTION EXCEPTION: an RGB-D point that is clearly a reflected copy seen
inside a mirror is not a physical point in the scanned scene. Add it to optional
mirror_points with point_id, a concise disposition_reason, evidence_frame_ids and
mirror_surface_frame_ids. Cite a direct observation of the requested point that
shows the mirror surface and reflected content. mirror_surface_frame_ids must name
one or more direct point-observation frames, not reference-only frames. Do not exclude the mirror plane,
its frame, or any real object in front of it. A shiny surface alone, uncertain
reflection, or object merely near a mirror is insufficient. Still return the
required provisional assignment; an accepted mirror_points entry overrides it
and removes only that measured source point from final geometry. The mirror_points
rows use {point_id,disposition_reason,evidence_frame_ids,mirror_surface_frame_ids}.'''+IDENTITY_MERGE_PROMPT


class RawIndex:
    """Bounded frame-at-a-time lookup; no scene-wide raw point copies."""
    def __init__(self,inventory):self.inventory=inventory
    def frame(self,fid):
        with np.load(self.inventory['frames'][fid]['raw_index']['path'],allow_pickle=False) as z:
            return {k:z[k].copy() for k in z.files}
    def candidates(self,rows,frames):
        wanted=np.asarray(rows,np.int64);result={}
        for fid in sorted(frames):
            data=self.frame(fid);hit=np.isin(data['source_rows'],wanted)&(data['pixel_index']>=0)&np.isfinite(data['depth_m'])&(data['depth_m']>0)
            if np.any(hit):result[fid]={k:v[hit] for k,v in data.items()}
        return result


def update_image_boundaries(graph,draft,inventory,parent_id,raw_index=None):
    """One raw-depth boundary update on competing/low-margin interfaces only.

    A lone occlusion edge never cuts the graph; repeated camera groups raise
    positive traversal costs. Missing co-visibility abstains.
    """
    matrix=graph.matrix.tocoo();local=draft['owner'];pending=draft['review_reason']>0
    select=(matrix.row<matrix.col)&((local[matrix.row]!=local[matrix.col])|pending[matrix.row]|pending[matrix.col])
    i=matrix.row[select];j=matrix.col[select]
    if not len(i):return {'candidate_edges':0,'updated_edges':0,'co_visible_edges':0,'raw_seconds':0.}
    import time
    started=time.perf_counter();index=raw_index or RawIndex(inventory)
    rows=graph.rows;lookup=np.full(inventory['source_row_count'],-1,np.int64);lookup[rows]=np.arange(len(rows))
    needed=np.zeros(len(rows),bool);needed[i]=True;needed[j]=True
    votes=np.zeros(len(i),np.uint16);visible=np.zeros(len(i),np.uint16)
    groups=inventory.get('view_groups',{}).get('frame_to_group',{})
    bygroup={}
    for fid in sorted(parent_frames(inventory,parent_id)):bygroup.setdefault(groups.get(fid,fid),[]).append(fid)
    for fids in bygroup.values():
        group_visible=np.zeros(len(i),bool);group_boundary=np.zeros(len(i),bool)
        for fid in fids:
            data=index.frame(fid);li=lookup[data['source_rows']]
            safe=(li>=0)&(data['pixel_index']>=0)&np.isfinite(data['depth_m'])&(data['depth_m']>0)
            safe&=data.get('visible',np.ones(len(safe),bool))
            safe&=needed[np.maximum(li,0)]
            if not np.any(safe):continue
            selected=np.flatnonzero(safe);li=li[selected]
            # Frontmost real sample per RGB pixel, and then per source row.
            pix=data['pixel_index'][selected];depth=data['depth_m'][selected]
            h,w=inventory['frames'][fid]['rgb_shape'];first=np.full(h*w,np.inf)
            np.minimum.at(first,pix,depth);front=depth<=first[pix]+.005
            selected=selected[front];li=li[front];depth=depth[front];pix=pix[front]
            order=np.lexsort((data['raw_row_ids'][selected],depth,li));li=li[order];selected=selected[order]
            _,first_index=np.unique(li,return_index=True);li=li[first_index];selected=selected[first_index]
            z=np.full(len(rows),np.nan);px=np.full(len(rows),-1,np.int64)
            z[li]=data['depth_m'][selected];px[li]=data['pixel_index'][selected]
            common=(px[i]>=0)&(px[j]>=0);ii=np.flatnonzero(common)
            if not len(ii):continue
            # Far image pixels are not local surface-boundary witnesses.
            dx=np.abs(px[i[ii]]%w-px[j[ii]]%w);dy=np.abs(px[i[ii]]//w-px[j[ii]]//w)
            ii=ii[(dx<=12)&(dy<=12)]
            group_visible[ii]=True
            dz=np.abs(z[i[ii]]-z[j[ii]])
            # Depth jump above local metric displacement; smooth slants abstain.
            distance=graph.geometric[i[ii],j[ii]].A1*graph.policy['spacing_m']
            depth_boundary=dz>np.maximum(.015,1.5*distance)
            rgb=np.asarray(Image.open(inventory['frames'][fid]['rgb']['path']).convert('RGB'),float)/255.
            # Detect a sharp measured image discontinuity along the segment,
            # not a global appearance match. Smooth illumination differences
            # are discounted; two independent camera groups are still needed.
            t=np.linspace(0,1,7)
            xa=px[i[ii]]%w;ya=px[i[ii]]//w;xb=px[j[ii]]%w;yb=px[j[ii]]//w
            xx=np.rint(xa[:,None]+(xb-xa)[:,None]*t).astype(int)
            yy=np.rint(ya[:,None]+(yb-ya)[:,None]*t).astype(int)
            samples=rgb[yy,xx];steps=np.linalg.norm(np.diff(samples,axis=1),axis=2)
            jump=steps.max(axis=1);variation=steps.sum(axis=1)
            image_boundary=(jump>.25)&(jump/np.maximum(variation,1e-8)>.6)
            group_boundary[ii[depth_boundary|image_boundary]]=True
        visible+=group_visible;votes+=group_boundary
    strength=np.where(votes>=2,votes/np.maximum(visible,1),0.)
    delta=graph.matrix[i,j].A1*graph.policy['boundary_weight']*strength
    extra=__import__('scipy.sparse',fromlist=['coo_matrix']).coo_matrix((np.r_[delta,delta],(np.r_[i,j],np.r_[j,i])),shape=graph.matrix.shape).tocsr()
    graph.matrix=(graph.matrix+extra).tocsr()
    return {'candidate_edges':len(i),'updated_edges':int(np.count_nonzero(delta)),
            'co_visible_edges':int(np.count_nonzero(visible)), 'missing_boundary_edges':int(np.count_nonzero(visible==0)),
            'raw_seconds':time.perf_counter()-started,'bounded_passes':1}


def joint_budget(inventory,pid,mask_frames,point_frames):
    frames=parent_frames(inventory,pid);mf=set(mask_frames);pf=set(point_frames)
    if not (mf|pf)<=frames:raise ValueError('Review frame outside parent raw domain')
    union=mf|pf
    return {'total_frames':len(frames),'mask_review_frames':sorted(mf),'point_review_frames':sorted(pf),
            'union_frames':sorted(union),'union_count':len(union),'frame_fraction':len(union)/max(1,len(frames)),
            'maximum_review_frames':max(0,(len(frames)-1)//5),'accepted':5*len(union)<len(frames)}


def plan_point_review(inventory,parent_id,draft,table,mask_review_frames=(),raw_index=None,
                      root_identity_by_row=None):
    rows=np.asarray(draft['review_rows'],np.int64);index=raw_index or RawIndex(inventory)
    frames=parent_frames(inventory,parent_id);evidence=index.candidates(rows,frames) if len(rows) else {}
    root_identity_by_row=root_identity_by_row or {}
    visible_root_rows=set()
    for data in evidence.values():
        visible=np.asarray(data.get('visible',np.ones(len(data['source_rows']),bool)),bool)
        visible_root_rows.update(map(int,data['source_rows'][visible]))
    root_identity_by_row={int(row):ids for row,ids in root_identity_by_row.items()
                          if int(row) in visible_root_rows}
    # Seed images are already shown; prefer them for supplementary point tasks.
    # Mask review union is retained; report repeated calls separately.
    byframe={fid:set(map(int,data['source_rows'])) for fid,data in evidence.items()}
    remaining=set(map(int,rows));chosen=[];seed=set(table['seed_frames']);prior=set(mask_review_frames)
    while remaining:
        available=[f for f in byframe if byframe[f]&remaining]
        if not available:raise ValueError('POINT_EVIDENCE_MISSING: no readable raw RGB-D observation')
        # Existing review frames cost no extra union slot. Otherwise maximize
        # coverage; seed status is only a tie break, never a one-point detour.
        existing=[f for f in available if f in prior]
        fid=max(existing or available,key=lambda f:(len(byframe[f]&remaining),f in seed,f))
        chosen.append(fid);remaining-=byframe[fid]
    # Remove redundant early choices after all required points are covered.
    for fid in list(chosen):
        other=set().union(*(byframe[f] for f in chosen if f!=fid)) if len(chosen)>1 else set()
        if set(map(int,rows))<=other:chosen.remove(fid)
    # Count every actual task frame, including reused seed images. References
    # alone are separate; repeated same-frame calls are never free.
    budget=joint_budget(inventory,parent_id,mask_review_frames,chosen)
    points=[];remaining=set(map(int,rows));allowed=[e['entity_id'] for e in table['entities']]
    # Build only the chosen-frame reverse maps once, avoiding point×raw scans.
    observations={}
    for fid in chosen:
        data=evidence[fid];sr=data['source_rows']
        front=data.get('visible',np.ones(len(sr),bool))
        order=np.lexsort((data['raw_row_ids'],data['depth_m'],~front,sr))
        sorted_sr=sr[order];_,first=np.unique(sorted_sr,return_index=True)
        for q in order[first]:
            observations.setdefault(int(sr[q]),[]).append({'frame_id':fid,'raw_row_id':int(data['raw_row_ids'][q]),
                'pixel_index':int(data['pixel_index'][q]),'depth_m':float(data['depth_m'][q]),
                'depth_pixel_index':int(data.get('depth_pixel_index',data['pixel_index'])[q]),
                'rgb_frontmost':bool(data.get('visible',np.ones(len(sr),bool))[q])})
    for fid in chosen:
        assigned=sorted(remaining&byframe[fid]);remaining-=set(assigned)
        for row in assigned:
            all_obs=observations[row];primary=next(o for o in all_obs if o['frame_id']==fid)
            # At most two complementary actual observations per requested point.
            # The raw index retains every omitted view for subsequent tasks.
            extra=[o for o in all_obs if o['frame_id']!=fid]
            groups=inventory.get('view_groups',{}).get('frame_to_group',{})
            othergroup=[o for o in extra if groups.get(o['frame_id'],o['frame_id'])!=groups.get(fid,fid)]
            shown=[primary]+((othergroup or extra)[:1] if extra else [])
            point={'point_id':'p'+str(parent_id)+'s'+str(row),'parent_id':int(parent_id),
                'source_row':row,'frame_id':fid,'candidates':allowed,'observations':shown}
            roots=(root_identity_by_row or {}).get(int(row),[])
            if roots:
                point['root_candidate']=True;point['root_identity_candidates']=sorted(set(roots))
                point['root_identity_labels']={e['entity_id']:e.get('name','') for e in table['entities']
                    if e['entity_id'] in point['root_identity_candidates']}
            points.append(point)
    points.sort(key=lambda p:(tuple(o['frame_id'] for o in p['observations']),p['source_row']))
    return {'schema':'fine_point_review_plan_v1','parent_id':int(parent_id),'points':points,
            'frames':chosen,'reference_frames':list(table['seed_frames']),
            'entities':table['entities'],'seed_labels':table['labels'],'budget':budget,
            'repeated_seed_task_frames':sorted(set(chosen)&seed),'pending_points':len(points),
            **({'separate_pairs':table['separate_pairs']} if table.get('separate_pairs') else {})}


def render_point_batch(inventory,request,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);images=[];views=[]
    colors=[(255,30,30),(0,255,80),(50,130,255),(255,180,0)]
    for fid in request['review_frames']:
        natural=Image.open(inventory['frames'][fid]['rgb']['path']).convert('RGB')
        pts=[p for p in request['points'] if any(o['frame_id']==fid for o in p['observations'])]
        # Separate overlapping labels (including distinct source rows at one
        # pixel) onto different pages; never overwrite a requested point marker.
        pages=[]
        for p in pts:
            obs=next(o for o in p['observations'] if o['frame_id']==fid)
            x,y=obs['pixel_index']%natural.width,obs['pixel_index']//natural.width
            chosen=None
            for page in pages:
                if len(page)<24 and all(abs(x-a)>34 or abs(y-b)>18 for _,a,b in page):chosen=page;break
            if chosen is None:chosen=[];pages.append(chosen)
            chosen.append((p,x,y))
        for page_index,page in enumerate(pages):
            block=[p for p,x,y in page];image=natural.copy();draw=ImageDraw.Draw(image);table=[]
            for k,p in enumerate(block):
                obs=next(o for o in p['observations'] if o['frame_id']==fid);px=obs['pixel_index'];x,y=px%image.width,px//image.width
                label=str(k+1);color=colors[k%len(colors)]
                draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
                tx=min(max(x+3,0),max(0,image.width-24));ty=min(max(y-8,0),max(0,image.height-12))
                draw.rectangle((tx,ty,tx+len(label)*7,ty+11),fill='black');draw.text((tx,ty),label,fill=color)
                table.append({'display_label':label,'point_id':p['point_id'],'pixel_xy':[x,y],
                              'depth_m':obs['depth_m']})
            path=out/(json_sha([request['batch_sha'],fid,page_index])+'.png');image.save(path)
            refs=[inventory['frames'][fid]['rgb'],asset(path)];images.extend(refs)
            standalone=[]
            if any(not next(o for o in p['observations'] if o['frame_id']==fid)['rgb_frontmost'] for p in block):
                frame=inventory['frames'][fid]
                if not frame.get('depth'):raise ValueError('Original depth evidence required for RGB-occluded raw samples')
                depth=np.asarray(Image.open(frame['depth']['path']),float)
                valid=depth>0
                high=float(np.percentile(depth[valid],98)) if np.any(valid) else 1.
                gray=np.uint8(np.clip(depth/max(high,1),0,1)*255)
                depth_image=Image.fromarray(gray).convert('RGB');dd=ImageDraw.Draw(depth_image)
                for k,p in enumerate(block):
                    obs=next(o for o in p['observations'] if o['frame_id']==fid)
                    dp=obs['depth_pixel_index'];x,y=dp%depth_image.width,dp//depth_image.width
                    if dp<0 or y>=depth_image.height:raise ValueError('Invalid original depth pixel')
                    dd.ellipse((x-2,y-2,x+2,y+2),fill=colors[k%len(colors)])
                    dd.text((max(0,min(x+3,depth_image.width-20)),max(0,min(y,depth_image.height-12))),str(k+1),fill=colors[k%len(colors)])
                dp=out/(json_sha([request['batch_sha'],fid,page_index,'depth'])+'.png');depth_image.save(dp)
                standalone=[asset(dp)];images+=standalone
            views.append({'frame_id':fid,'view_id':fid+'_points_'+str(page_index),'rgb':inventory['frames'][fid]['rgb']['path'],
                'bbox_xyxy':[0,0,natural.width,natural.height],'images':refs,'point_table':table,
                'standalone_images':standalone,
                'depth_display':{'kind':'original_depth_linear_grayscale_with_requested_raw_pixel_marks',
                    'source':inventory['frames'][fid].get('depth'),'RGB_occlusion_is_not_visible_object_evidence':True} if standalone else None})
    # Point review only needs the seed frames as identity/context references.
    # One lossless per-mask sheet per frame made large parents produce hundreds
    # of redundant images. Contact sheets preserve every frame and mask label,
    # paging masks eight at a time.
    from .fine_mask_review import _render_frames_legacy
    refs,refviews=_render_frames_legacy(inventory,request['reference_frames'],
                                        [request['parent_id']],out/'references')
    images+=refs;views+=refviews
    return list({a['sha256']:a for a in images}.values()),views


def build_point_batches(inventory,plan,maximum_points=24):
    batches=[];groups=[];block=[];frame_union=set()
    for point in plan['points']:
        frames={o['frame_id'] for o in point['observations']}
        if block and (len(block)>=maximum_points or len(frame_union|frames)>POLICY['review_batch_frames']):
            groups.append(block);block=[];frame_union=set()
        block.append(point);frame_union|=frames
    if block:groups.append(block)
    for block in groups:
        frames=sorted({o['frame_id'] for p in block for o in p['observations']})
        request={'kind':'fine_point_review','inventory_sha':inventory['inventory_sha'],
            'parent_id':plan['parent_id'],'points':block,'review_frames':frames,
            'reference_frames':plan['reference_frames'],'entities':plan['entities'],
            'seed_labels':plan['seed_labels'],'point_index_space':'final_source_geometry_row'}
        request['identity_merge_protocol']=IDENTITY_MERGE_PROTOCOL
        if plan.get('separate_pairs'):request['separate_pairs']=plan['separate_pairs']
        request['batch_sha']=json_sha(request);batches.append(request)
    return batches


def canonicalize_point_response(request,response):
    """Normalize harmless GPT formatting drift before strict validation.

    The point itself and its identity remain model-selected. Missing evidence
    citations are filled only from the direct observations already attached to
    that requested point. Extra explanatory fields are discarded because the
    public point schema is intentionally exact.
    """
    if not isinstance(response,dict) or not isinstance(response.get('assignments'),list):
        return response
    expected={p['point_id']:p for p in request.get('points',[])}
    assignments=[]
    for row in response['assignments']:
        if not isinstance(row,dict) or row.get('point_id') not in expected:
            assignments.append(row);continue
        point=expected[row['point_id']]
        evidence=row.get('evidence_frame_ids')
        if evidence is None:
            evidence=sorted({o['frame_id'] for o in point.get('observations',[])})
        assignments.append({'point_id':row['point_id'],'entity_id':row.get('entity_id'),
                            'evidence_frame_ids':evidence})
    return {**response,'assignments':assignments}


def split_point_batch_for_transport(batch):
    """Split an unpaid point task when its evidence set exceeds the relay cap.

    Point review is exact-once by point ID, so splitting is safe. First split the
    requested points, then reduce redundant seed references if a single point
    still carries too much evidence. Its own observed RGB-D views remain attached.
    """
    import copy
    points=list(batch.get('points',[])); refs=list(batch.get('reference_frames',[]))
    children=[]
    if len(points)>1:
        mid=max(1,len(points)//2)
        chunks=(points[:mid],points[mid:])
        for chunk in chunks:
            child=copy.deepcopy(batch);child['points']=chunk
            child['review_frames']=sorted({o['frame_id'] for p in chunk for o in p['observations']})
            child['batch_sha']=json_sha({k:v for k,v in child.items() if k!='batch_sha'})
            children.append(child)
        return children
    if refs:
        child=copy.deepcopy(batch)
        child['reference_frames']=refs[:1] if len(refs)>1 else []
        child['transport_reduced_reference_context']=len(refs)-len(child['reference_frames'])
        child['batch_sha']=json_sha({k:v for k,v in child.items() if k!='batch_sha'})
        return [child]
    raise ValueError('A single-point, single-reference task still exceeds the transport limit')


def validate_point_review(request,response):
    if not {'request_sha','assignments'}<=set(response) or set(response)-{'request_sha','assignments','outdoor_points','mirror_points','identity_merges'} or response['request_sha']!=request['request_sha']:
        raise ValueError('Point review binding/schema mismatch')
    from .fine_mask_review import validate_identity_merges
    validate_identity_merges(request,response)
    expected={p['point_id']:p for p in request['points']};found={}
    if len(expected)!=len(request['points']) or len({p['source_row'] for p in request['points']})!=len(expected):
        raise ValueError('Repeated point task source row')
    for a in response['assignments']:
        if set(a)!={'point_id','entity_id','evidence_frame_ids'}:raise ValueError('Invalid point review row')
        key=a['point_id'];p=expected.get(key)
        if p is None:raise ValueError('Unrequested point: '+str(key))
        if key in found:raise ValueError('Duplicate point: '+str(key))
        if a['entity_id'] not in p['candidates']:
            raise ValueError('Point identity outside same-parent candidates: '+str(key))
        evidence=a['evidence_frame_ids'];shown={o['frame_id'] for o in p['observations']}|set(request['reference_frames'])
        if not isinstance(evidence,list) or not evidence or not set(evidence)<=shown:
            raise ValueError('Point review cites unseen evidence')
        found[key]=a['entity_id']
    if set(found)!=set(expected):
        raise ValueError('Point review omitted requested IDs: '+','.join(k for k in expected if k not in found))
    excluded=response.get('outdoor_points',[]);seen=set()
    if not isinstance(excluded,list):raise ValueError('Invalid outdoor point evidence')
    for evidence in excluded:
        if set(evidence)!={'point_id','disposition_reason','evidence_frame_ids'}:raise ValueError('Invalid outdoor point fields')
        key=evidence['point_id'];point=expected.get(key)
        if point is None or key in seen:raise ValueError('Outdoor point duplicate/unrequested')
        seen.add(key);frames=evidence['evidence_frame_ids'];shown={o['frame_id'] for o in point['observations']}
        if (not isinstance(evidence['disposition_reason'],str) or not evidence['disposition_reason'].strip()
            or not isinstance(frames,list) or not frames or not set(frames)<=shown):
            raise ValueError('Outdoor point lacks actual displayed observation')
    mirrored=response.get('mirror_points',[]);seen_mirror=set()
    if not isinstance(mirrored,list):raise ValueError('Invalid mirror point evidence')
    for evidence in mirrored:
        if set(evidence)!={'point_id','disposition_reason','evidence_frame_ids','mirror_surface_frame_ids'}:
            raise ValueError('Invalid mirror point fields')
        key=evidence['point_id'];point=expected.get(key)
        if point is None or key in seen_mirror:raise ValueError('Mirror point duplicate/unrequested')
        seen_mirror.add(key)
        direct={o['frame_id'] for o in point['observations']}
        frames=evidence['evidence_frame_ids'];surface=evidence['mirror_surface_frame_ids']
        if (not isinstance(evidence['disposition_reason'],str) or not evidence['disposition_reason'].strip()
            or not isinstance(frames,list) or not frames or not set(frames)<=direct
            or not isinstance(surface,list) or not surface or not set(surface)<=direct or not set(surface)<=set(frames)):
            raise ValueError('Mirror point lacks direct mirror-surface evidence')
    return found


def apply_point_outdoor_review(tables,request,response):
    """Keep typed source-point exclusions separately from fixed owner assignments."""
    validate_point_review(request,response)
    points={p['point_id']:p for p in request['points']};updates=[]
    for evidence in response.get('outdoor_points',[]):
        point=points[evidence['point_id']];pid=str(point['parent_id'])
        if pid not in tables or int(pid)!=int(request['parent_id']):raise ValueError('Outdoor point foreign parent')
        updates.append((pid,str(point['source_row']),{**evidence,'parent_id':int(pid),
            'source_row':int(point['source_row']),'observed_frame_ids':sorted({o['frame_id'] for o in point['observations']})}))
    for pid,row,evidence in updates:tables[pid].setdefault('outdoor_points',{})[row]=evidence


def apply_point_mirror_review(tables,request,response):
    """Record typed reflection artifacts for final source-domain compaction."""
    validate_point_review(request,response)
    points={p['point_id']:p for p in request['points']};updates=[]
    for evidence in response.get('mirror_points',[]):
        point=points[evidence['point_id']];pid=str(point['parent_id'])
        if pid not in tables or int(pid)!=int(request['parent_id']):
            raise ValueError('Mirror point foreign parent')
        updates.append((pid,str(point['source_row']),{**evidence,'parent_id':int(pid),
            'source_row':int(point['source_row']),
            'observed_frame_ids':sorted({o['frame_id'] for o in point['observations']})}))
    for pid,row,evidence in updates:tables[pid].setdefault('mirror_points',{})[row]=evidence



def apply_point_review(owner,locked_owner,origin,request,response,metadata):
    labels=validate_point_review(request,response);numeric={v['entity_id']:int(k) for k,v in metadata.items()}
    points={p['point_id']:p for p in request['points']};updates=[]
    for key,eid in labels.items():
        p=points[key];r=p['source_row'];v=numeric[eid]
        if (r<0 or r>=len(owner) or metadata[str(v)]['parent_id']!=p['parent_id']
                or (locked_owner[r]>0 and (locked_owner[r]!=v or owner[r]!=v))):
            raise ValueError('Point review attempted protected/foreign point change')
        # A cached reply may confirm an existing lock; replay is idempotent.
        # Reassigning a locked point to another identity remains forbidden.
        updates.append((r,v))
    # Every validation above happens before the first write.
    for r,v in updates:owner[r]=v;origin[r]=ORIGIN['point_review']
    return [r for r,v in updates]



POINT_CORRECTION_BATCH_SIZE=24
MAXIMUM_POINT_CORRECTIONS=2
MAXIMUM_POINT_RESTART_CORRECTIONS=2
MAXIMUM_POINT_TOTAL_CORRECTIONS=(MAXIMUM_POINT_CORRECTIONS+
                                 MAXIMUM_POINT_RESTART_CORRECTIONS)


def point_correction_limit(out):
    """Allow two fresh correction rounds after replaying prior receipts."""
    corrections=Path(out)/'corrections';previous=[]
    if corrections.is_dir():
        for child in corrections.iterdir():
            if child.is_dir() and child.name.isdigit():previous.append(int(child.name))
    if not previous:return MAXIMUM_POINT_CORRECTIONS
    return min(MAXIMUM_POINT_TOTAL_CORRECTIONS,
               max(previous)+MAXIMUM_POINT_RESTART_CORRECTIONS)



def split_unpaid_point_batches(plans,folder,maximum=24):
    '''Bound legacy unpaid tasks without changing any dispatched batch address.'''
    import copy
    result=copy.deepcopy(plans);extra=[]
    for index,batch in enumerate(plans):
        target=Path(folder)/str(index)
        if len(batch['points'])<=maximum:continue
        # A bound request or any call receipt is immutable, including unknown dispatch.
        if (target/'request.json').exists() or any((target/'calls').glob('*.json')):continue
        chunks=[]
        for start in range(0,len(batch['points']),maximum):
            part=copy.deepcopy(batch);part['points']=batch['points'][start:start+maximum]
            part['batch_sha']=json_sha({k:v for k,v in part.items()
                if k not in {'batch_sha','adaptive_round','mandatory_root_review'}})
            chunks.append(part)
        result[index]=chunks[0];extra.extend(chunks[1:])
    for index in range(len(result),len(result)+len(extra)):
        target=Path(folder)/str(index)
        if (target/'request.json').exists() or any((target/'calls').glob('*.json')):
            raise ValueError('Cannot relocate legacy batch onto a paid request')
    return result+extra

def partition_point_reply(request,response):
    '''Retain individually validated assignments; conflicting rows need GPT.'''
    from .fine_mask_review import validate_identity_merges
    expected={p['point_id']:p for p in request['points']}
    empty={'assignments':{},'outdoor_points':{},'mirror_points':{},'identity_merges':[]}
    if (not isinstance(response,dict)
            or not {'request_sha','assignments'}<=set(response)
            or set(response)-{'request_sha','assignments','outdoor_points','mirror_points','identity_merges'}
            or response['request_sha']!=request['request_sha']
            or not isinstance(response['assignments'],list)
            or not isinstance(response.get('outdoor_points',[]),list)
            or not isinstance(response.get('mirror_points',[]),list)):
        return empty,list(expected),'Invalid reply binding/schema; all tasks require correction'
    try:merges=validate_identity_merges(request,response)
    except (ValueError,KeyError,TypeError):
        return empty,list(expected),'Invalid identity merge; all tasks require correction'
    groups={};outdoor={};mirror={};extra=[]
    for row in response['assignments']:
        if (not isinstance(row,dict) or not isinstance(row.get('point_id'),str)
                or row['point_id'] not in expected):
            extra.append('unrequested assignment');continue
        groups.setdefault(row['point_id'],[]).append(row)
    for row in response.get('outdoor_points',[]):
        if (not isinstance(row,dict) or not isinstance(row.get('point_id'),str)
                or row['point_id'] not in expected):
            extra.append('unrequested outdoor point');continue
        outdoor.setdefault(row['point_id'],[]).append(row)
    for row in response.get('mirror_points',[]):
        if (not isinstance(row,dict) or not isinstance(row.get('point_id'),str)
                or row['point_id'] not in expected):
            extra.append('unrequested mirror point');continue
        mirror.setdefault(row['point_id'],[]).append(row)
    kept={};excluded={};mirrored={};pending=[]
    for key,point in expected.items():
        rows=groups.get(key,[]);ext=outdoor.get(key,[])
        if not rows or any(row!=rows[0] for row in rows):
            pending.append(key);continue
        reflected=mirror.get(key,[])
        if (ext and any(row!=ext[0] for row in ext)) or (
                reflected and any(row!=reflected[0] for row in reflected)):
            pending.append(key);continue
        tiny={**request,'points':[point]}
        reply={'request_sha':request['request_sha'],'assignments':[rows[0]]}
        if ext:reply['outdoor_points']=[ext[0]]
        if reflected:reply['mirror_points']=[reflected[0]]
        try:validate_point_review(tiny,reply)
        except (ValueError,KeyError,TypeError):
            pending.append(key);continue
        kept[key]=rows[0]
        if ext:excluded[key]=ext[0]
        if reflected:mirrored[key]=reflected[0]
    message={'pending_point_ids':pending,'retained_assignments':len(kept),
             'identical_duplicates_removed':sum(max(0,len(rows)-1) for rows in groups.values()
                 if rows and all(row==rows[0] for row in rows)),
             'unrequested_rows':len(extra)}
    return {'assignments':kept,'outdoor_points':excluded,'mirror_points':mirrored,
            'identity_merges':merges},pending,json.dumps(message)


def _point_recovery_result(folder,request):
    '''Read a composed result whose paid components remain independently bound.'''
    from .stage_evidence import nested_assets
    folder=Path(folder);path=folder/'recovery_response.json'
    if not path.exists():return None
    saved=json.loads(path.read_text())
    if (saved.get('request_sha')!=request['request_sha']
            or saved.get('response_sha')!=json_sha(saved.get('response'))
            or saved.get('protocol')!='validated_point_reply_composition'
            or not saved.get('components')):
        raise ValueError('Point correction composition binding changed')
    nested_assets(saved['components']);nested_assets(saved['observations'])
    validate_point_review(request,saved['response'])
    observations=json.loads(Path(saved['observations']['path']).read_text())
    return request,saved['response'],observations


def request_point_review(settings,request,prompt,images,views,out):
    '''Resume a paid point reply; correct invalid tasks in bounded small batches.'''
    from .fine_mask_review import (_request_json_once,FineResponseInvalid,
                                   resolve_merge_decisions)
    from .gpt_vision import atomic_json
    out=Path(out)
    try:
        return _request_json_once(settings,request,prompt,images,views,out,
                                  validate_point_review,canonicalize_point_response)
    except FineResponseInvalid as exc:
        failure=exc
    original=failure.request
    cached=_point_recovery_result(out,original)
    if cached is not None:return cached
    state,pending,diagnostic=partition_point_reply(original,failure.response)
    observations=list(failure.observations)
    components=[{'request':asset(out/'request.json'),'call':failure.call_ref}]
    merges=list(state['identity_merges'])
    previous_call=failure.call_ref
    expected={p['point_id']:p for p in original['points']}
    # Retain original displayed point labels and full complementary images.
    correction_prompt=prompt+'''
CORRECTION: assign ONLY the requested points, exactly once each.
Copy point_id verbatim from points in request order. Do not repeat or omit IDs.
Previously accepted points are outside this task. Keep the same parent, fixed
identities and displayed evidence. Before returning, check that assignment IDs
equal the requested point IDs with no duplicates. Historical identity frame IDs
are not evidence unless those frames are actually displayed in this request.
'''
    correction_limit=point_correction_limit(out)
    for round_id in range(1,correction_limit+1):
        if not pending:break
        size=POINT_CORRECTION_BATCH_SIZE if round_id==1 else 8
        current_pending=list(pending);pending=[]
        for index,start in enumerate(range(0,len(current_pending),size)):
            keys=current_pending[start:start+size]
            folder=out/'corrections'/str(round_id)/str(index)
            current={k:v for k,v in original.items()
                     if k not in {'request_sha','model','protocol_code','views','batch_sha'}}
            current.update(kind='fine_point_review_correction',correction_number=round_id,
                points=[expected[key] for key in keys],original_request_sha=original['request_sha'],
                previous_call=previous_call,validation_error=diagnostic)
            bound=folder/'request.json'
            if bound.exists():
                frozen=json.loads(bound.read_text())['request']
                ignored={'request_sha','model','protocol_code','views','identity_merge_evidence'}
                if {k:v for k,v in frozen.items() if k not in ignored}!={k:v for k,v in current.items() if k not in ignored}:
                    raise ValueError('Point correction task changed on resume')
            try:
                req,res,obs=_request_json_once(settings,current,correction_prompt,images,views,
                                                folder,validate_point_review,canonicalize_point_response)
                part,remaining,detail=partition_point_reply(req,res)
                call_ref=json.loads((folder/'response.json').read_text())['call']
            except FineResponseInvalid as exc:
                req,res,obs=exc.request,exc.response,exc.observations
                part,remaining,detail=partition_point_reply(req,res)
                call_ref=exc.call_ref
            observations.extend(obs)
            components.append({'request':asset(folder/'request.json'),'call':call_ref})
            state['assignments'].update(part['assignments'])
            state['outdoor_points'].update(part['outdoor_points'])
            state['mirror_points'].update(part['mirror_points'])
            merges.extend(part['identity_merges'])
            pending.extend(remaining)
        previous_call=components[-1]['call']
        diagnostic=json.dumps({'pending_point_ids':pending,
                               'retained_assignments':len(state['assignments']),
                               'previous_round':round_id})
    if pending:
        atomic_json(out/'correction_exhausted.json',{'request_sha':original['request_sha'],
            'pending_point_ids':pending,'components':components,'maximum_rounds':correction_limit})
        raise ValueError('POINT_REVIEW_CORRECTION_EXHAUSTED: '+str(out)+
                         '; pending points: '+','.join(pending))
    response={'request_sha':original['request_sha'],
              'assignments':[state['assignments'][p['point_id']] for p in original['points']]}
    if state['outdoor_points']:
        response['outdoor_points']=[state['outdoor_points'][p['point_id']]
            for p in original['points'] if p['point_id'] in state['outdoor_points']]
    if state['mirror_points']:
        response['mirror_points']=[state['mirror_points'][p['point_id']]
            for p in original['points'] if p['point_id'] in state['mirror_points']]
    accepted_merges=resolve_merge_decisions(merges)
    if accepted_merges:response['identity_merges']=accepted_merges
    validate_point_review(original,response)
    atomic_json(out/'recovery_observations.json',observations)
    atomic_json(out/'recovery_response.json',{'protocol':'validated_point_reply_composition',
        'request_sha':original['request_sha'],'response':response,'response_sha':json_sha(response),
        'components':components,'observations':asset(out/'recovery_observations.json')})
    return original,response,observations

def completed_point_review(folder,batch):
    """Reuse a validated paid reply without rebinding its historical prompt.

    Current task content must be identical; only serialization metadata and
    renderer-added views belong to the original request, not the batch plan.
    Missing responses use the normal request path, never an inferred answer.
    """
    from .stage_evidence import nested_assets
    folder=Path(folder);path=folder/'response.json'
    recovery=folder/'recovery_response.json'
    if not path.exists() and not recovery.exists():return None
    binding=json.loads((folder/'request.json').read_text())
    request=binding['request']
    ignored={'model','protocol_code','request_sha','views','identity_merge_evidence'}
    if {k:v for k,v in request.items() if k not in ignored}!=batch:
        raise ValueError('Completed point review task changed')
    if recovery.exists():
        if request.get('request_sha')!=json_sha({k:v for k,v in request.items() if k!='request_sha'}):
            raise ValueError('Completed point review binding changed')
        nested_assets(binding['images'])
        return _point_recovery_result(folder,request)
    saved=json.loads(path.read_text())
    if (request.get('request_sha')!=json_sha({k:v for k,v in request.items() if k!='request_sha'})
            or saved.get('request_sha')!=request.get('request_sha')
            or saved.get('response_sha')!=json_sha(saved.get('response'))):
        raise ValueError('Completed point review binding changed')
    ignored={'model','protocol_code','request_sha','views','identity_merge_evidence'}
    if {k:v for k,v in request.items() if k not in ignored}!=batch:
        raise ValueError('Completed point review task changed')
    validate_point_review(request,saved['response'])
    nested_assets(binding['images']);nested_assets(saved['call'])
    observations=json.loads((folder/'observations.json').read_text())
    nested_assets(observations)
    return request,saved['response'],observations


def retire_reviewed_empty_identities(receipt,tables,records,owner,locked,coarse_owner,
                                     reviewed_rows,required_roots):
    """Retire only zero-point hypotheses after their mandatory review completed.

    This does not move or delete a point, or merge any surviving identities.
    Original seeds/paid replies stay immutable. A mask whose source support has
    several reviewed owners remains a point partition, never a majority label.
    """
    import copy
    from .fine_mask_inventory import rows_of
    owner=np.asarray(owner);locked=np.asarray(locked);coarse=np.asarray(coarse_owner)
    metadata=receipt['metadata'];present=set(map(int,np.unique(owner[owner>0])))
    reviewed=set(map(int,reviewed_rows));retired={};by_entity={}
    for identity,meta in metadata.items():
        value=int(identity)
        if meta.get('disposition')=='exclude_non_object':
            if value in present:
                raise ValueError('Excluded non-object received reviewed Fine points: '+str(identity))
            retired[str(identity)]={
                'entity_id':meta['entity_id'],'parent_id':int(meta['parent_id']),
                'name':meta.get('name',''),'reason':'manual_non_instance_exclusion',
                'disposition_reason':meta.get('disposition_reason',''),
                'evidence_frame_ids':list(meta.get('evidence_frame_ids',[])),
                'reviewed_source_rows':[],'measured_support_points':0,
                'support_owner_point_counts':{},
                'seed_mask_keys':sorted(k for k,e in tables[str(meta['parent_id'])].get('labels',{}).items()
                                        if e==meta['entity_id']),
                'support_mask_keys':sorted(k for k,e in receipt.get('labels',{}).items()
                                           if e==meta['entity_id'])}
            continue
        if value in present or meta.get('disposition')=='exclude_outdoor':continue
        if not by_entity:
            for m in records:by_entity.setdefault(receipt['labels'][mask_key(m)],[]).append(m)
        roots=set(map(int,required_roots.get(str(identity),required_roots.get(value,[]))))
        if not roots or not roots<=reviewed:
            raise ValueError('Empty identity lacks completed root review: '+str(identity))
        if (any(r<0 or r>=len(owner) for r in roots)
                or np.any(locked[list(roots)]!=owner[list(roots)])
                or np.any(owner[list(roots)]<=0) or np.any(locked==value)):
            raise ValueError('Empty identity root review lacks retained point locks')
        masks=by_entity.get(meta['entity_id'],[])
        if not masks:raise ValueError('Empty identity has no measured mask evidence')
        source=np.unique(np.concatenate([rows_of(m) for m in masks]))
        pid=int(meta['parent_id'])
        if (not roots<=set(map(int,source)) or np.any(owner[source]<=0)
                or np.any(coarse[source]!=pid)):
            raise ValueError('Retired identity point support is incomplete or foreign')
        destinations={}
        for target in np.unique(owner[source]):
            target_meta=metadata.get(str(int(target)))
            if target_meta is None or int(target_meta['parent_id'])!=pid:
                raise ValueError('Retired identity point owner crosses parent')
            destinations[str(int(target))]=int(np.count_nonzero(owner[source]==target))
        retired[str(identity)]={
            'entity_id':meta['entity_id'],'parent_id':pid,'name':meta.get('name',''),
            'reason':'zero_points_after_completed_GPT_root_review',
            'reviewed_source_rows':sorted(roots),'measured_support_points':len(source),
            'support_owner_point_counts':destinations,
            'seed_mask_keys':sorted(k for k,e in tables[str(pid)].get('labels',{}).items()
                                    if e==meta['entity_id']),
            'support_mask_keys':sorted(mask_key(m) for m in masks)}
    active={k:copy.deepcopy(v) for k,v in metadata.items() if k not in retired}
    from .fine_point_growth import validate_completed_owner
    validate_completed_owner(owner,locked,coarse,active)
    return active,{'retired':retired,'original_identity_count':len(metadata),
        'active_identity_count':len(active),'point_count_unchanged':True,
        'surviving_ids_unchanged':True}


def merge_point_identities(receipt,tables,drafts,groups,owner,locked,coarse_owner):
    """Relabel approved whole identities; preserve source geometry and parent."""
    import copy
    from .fine_mask_review import resolve_merge_decisions,apply_identity_merges
    groups=resolve_merge_decisions(groups)
    ts,ds,aliases=apply_identity_merges(tables,drafts,groups)
    r=copy.deepcopy(receipt);numeric={v['entity_id']:int(k) for k,v in r['metadata'].items()}
    mapping={numeric[e]:numeric[target] for e,target in aliases.items()}
    result=np.asarray(owner).copy();locks=np.asarray(locked).copy();coarse=np.asarray(coarse_owner)
    for old,new in mapping.items():
        if old==new:continue
        pid=int(r['metadata'][str(old)]['parent_id'])
        if pid!=int(r['metadata'][str(new)]['parent_id']) or np.any(coarse[result==old]!=pid):
            raise ValueError('Point identity merge crosses coarse parent')
        result[np.asarray(owner)==old]=new;locks[np.asarray(locked)==old]=new
    r['metadata']={k:v for k,v in r['metadata'].items() if mapping.get(int(k),int(k))==int(k)}
    r['labels']={k:aliases.get(e,e) for k,e in r['labels'].items()}
    r['table_sha']=json_sha(ts);r['assignment_sha']=json_sha(ds)
    r.pop('receipt_sha',None);r['receipt_sha']=json_sha(r)
    return r,ts,ds,result,locks,mapping,groups


def materialize_reviewed_identities(out,inventory,tables,drafts,receipt,owner,locked,
                                     coarse_owner,reviewed_rows,required_roots,merge_context=None):
    """Write derived final identities; never rewrite original labels or calls.

    Point-level replacements are materialized in support files for every affected
    mask, including the original seed masks. Split masks keep separate support
    records pointing at the same unchanged original contour.
    """
    import copy
    from .fine_mask_inventory import rows_of,write_npz,validate_inventory
    from .stage_evidence import nested_assets
    from .gpt_vision import atomic_json
    out=Path(out);marker=out/'point_review/identity_finalization.json'
    active,audit=retire_reviewed_empty_identities(receipt,tables,inventory.get('masks',[]),
        owner,locked,coarse_owner,reviewed_rows,required_roots)
    if not audit['retired'] and not merge_context:return active,audit
    if merge_context:audit['identity_merges']=merge_context
    binding={'receipt_sha':json_sha(receipt),'tables_sha':json_sha(tables),
        'drafts_sha':json_sha(drafts),'inventory_sha':inventory['inventory_sha'],
        'points':asset(out/'completed_point_owner.npz'),'audit':audit}
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved.get('binding')!=binding:raise ValueError('Reviewed identity finalization changed on resume')
        nested_assets(saved['assets']);return active,audit
    dest=out/'reviewed';dest.mkdir(exist_ok=True)
    retired_entities={v['entity_id'] for v in audit['retired'].values()}
    records=[];replacement={};all_labels={}
    for m in inventory['masks']:
        key=mask_key(m);eid=receipt['labels'][key]
        if eid not in retired_entities:
            records.append(copy.deepcopy(m));all_labels[key]=eid;replacement[key]=[(key,eid)]
            continue
        with np.load(m['support']['path'],allow_pickle=False) as z:
            support={k:z[k].copy() for k in z.files}
        source=rows_of(m);parts=[]
        for target in sorted(map(int,np.unique(owner[source]))):
            target_eid=active[str(target)]['entity_id'];selected=owner[source]==target
            raw_selected=owner[support['raw_source_rows']]==target
            piece={}
            for k,v in support.items():
                if k in {'source_rows','source_row_ids'}:piece[k]=v[selected]
                elif k in {'raw_row_ids','raw_source_rows','pixel_index'}:piece[k]=v[raw_selected]
                else:raise ValueError('Unsupported reviewed mask support array: '+k)
            item=copy.deepcopy(m)
            # Even a single-owner replacement has an explicit derived address.
            item['mask_uid']=m['mask_uid']+'_reviewed_'+str(target)
            item['original_mask_key']=key;item['assignment_basis']='completed_point_review'
            path=dest/'mask_support'/(json_sha([key,target])+'.npz')
            write_npz(path,**piece);item['support']=asset(path)
            item['source_count']=int(np.count_nonzero(selected))
            newkey=mask_key(item);records.append(item);all_labels[newkey]=target_eid
            parts.append((newkey,target_eid))
        replacement[key]=parts
    inv=copy.deepcopy(inventory);inv['masks']=records
    for frame in inv.get('frames',{}).values():
        if 'mask_keys' in frame:
            frame['mask_keys']=[newkey for key in frame['mask_keys']
                                for newkey,_ in replacement.get(key,[(key,None)])]
    inv.pop('inventory_sha',None);inv['inventory_sha']=json_sha(inv)
    validate_inventory(inv,coarse_owner)
    final_tables=copy.deepcopy(tables);final_drafts=copy.deepcopy(drafts)
    for pid,table in final_tables.items():
        old_entities=[e['entity_id'] for e in table['entities']]
        table['entities']=[e for e in table['entities'] if e['entity_id'] not in retired_entities]
        table['labels']={nk:ne for k,e in table['labels'].items()
                         for nk,ne in replacement.get(k,[(k,e)])}
        draft=final_drafts[pid]
        draft['labels']={nk:ne for k,e in draft['labels'].items()
                         for nk,ne in replacement.get(k,[(k,e)])}
        for field in ('seed_keys','review_keys','weak_keys','supplemental_anchor_keys'):
            if field in draft:
                draft[field]=[nk for k in draft[field] for nk,_ in replacement.get(k,[(k,None)])]
        for field in ('confidence','candidates','source_constraints'):
            if field in draft:
                draft[field]={k:v for k,v in draft[field].items()
                              if receipt['labels'].get(k) not in retired_entities}
        allowed={e['entity_id'] for e in table['entities']}
        for confidence in draft.get('confidence',{}).values():
            for field in ('identity_scores','distances_m'):
                if field in confidence:
                    confidence[field]=[v for e,v in zip(old_entities,confidence[field]) if e in allowed]
        if 'candidates' in draft:
            draft['candidates']={k:[e for e in values if e in allowed]
                                 for k,values in draft['candidates'].items()}
        # These are matching-time constraints, not final reviewed identities.
        draft.pop('raw_equivalence_groups',None)
    final_receipt=copy.deepcopy(receipt)
    final_receipt.update(metadata=active,labels=all_labels,inventory_sha=inv['inventory_sha'],
        table_sha=json_sha(final_tables),assignment_sha=json_sha(final_drafts))
    final_receipt.pop('receipt_sha',None);final_receipt['receipt_sha']=json_sha(final_receipt)
    for name,value in [('inventory.json',inv),('seed_tables.json',final_tables),
                        ('assignments.json',final_drafts),('mask_assignment_receipt.json',final_receipt)]:
        atomic_json(dest/name,value)
    assets=[asset(p) for p in sorted(dest.rglob('*')) if p.is_file()]
    atomic_json(marker,{'status':'complete','binding':binding,**audit,'assets':assets,
        'original_paid_evidence_unchanged':True,'source_points_deleted':0})
    return active,audit
