"""Joint complementary-view fixed identities and batched exact-once mask review."""
from __future__ import annotations
import json,time,datetime
from dataclasses import replace
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
from .fine_mask_inventory import POLICY,mask_key,validate_seed_response,rows_of
from .frontend_contract import json_sha
from .stage_evidence import asset,json_transport_text,nested_assets
from .gpt_vision import atomic_json

LEGACY_SEED_PROTOCOL_SHA='74e87bb028499610fc2aead573e7525a07649e7600404009a9a5411432e2b9ce'
# Audited address-only reader upgrade; existing request content stays exact.
SEED_ADDRESS_PROTOCOL_SHA='a103290b627e212b829159e7ac9dbd151ad07342a4dab910b3761e5110cbaa52'
MAXIMUM_SEED_CORRECTIONS=2
# Seed calls are paid requests, so retries stay bounded and are recorded as
# separate immutable call receipts. A transport failure can happen after the
# relay accepted the request, but without a complete response there is no
# usable artifact. Two additional attempts give transient proxy/relay breaks a
# chance to recover while preventing an unbounded replay loop.
MAXIMUM_SEED_TRANSPORT_RETRIES=2
# Patch corrections are semantic validation retries. Keep the original two
# corrections and allow two additional bounded attempts for malformed owner
# indices or empty patch responses.
MAXIMUM_SEED_PATCH_RETRIES=4
SEED_DISPLAY_PROTOCOL='parent_target_individual_zoom_v3'
OUTDOOR_DISPOSITION_PROTOCOL='explicit_indoor_or_outdoor_v2'

_SEED_TASK='''Establish the fixed physical object identity table within this FINAL coarse parent.
Consider ALL supplied complementary views jointly. {mask_instruction}
Assign EVERY listed mask EXACTLY ONCE. One physical object keeps ONE entity_id across all
views, including its body and all visible fragments; disconnected visibility can be occlusion.
Many masks per identity per frame are allowed. Two similar or identically named objects at
different measured locations need DIFFERENT IDs. Use context, camera views and spatial layout.
Do not split one object by viewpoint or fragment. Main body and small independent objects
both receive real mask assignments. Only objects visible in these views define the fixed K;
do not invent hidden objects. Every identity needs measured mask support. No unassigned mask,
unknown/remain/unresolved/mixed/uncertain identity, or same-name ID merging.
Use entity_id p<PARENT>:e01, e02, ... . Return ONLY JSON:
{"request_sha":"...","entities":[{"entity_id":"...","name":"...","description":"..."}],
 "assignments":[{"frame_id":"...","mask_uid":"...","entity_id":"..."}]}.
The short display labels map to full mask_uid in the table below.'''
LEGACY_SEED_PROMPT=_SEED_TASK.replace('{mask_instruction}', 'The original minimal masks are pure.')
INSTANCE_CHECK='''
PHYSICAL INSTANCE CHECK (apply in both directions):
Use the full RGB views to align fixed landmarks before comparing marked crops.
One physical item must keep one ID across views. A reverse view can swap image
left and right. A different crop, occlusion, open/closed pose, or a view of the
back rather than the front does not by itself establish a different object.
Conversely, separate items visible together or at distinct fixed locations need
separate IDs even if identical. Check both directions: is one item split across
IDs, or does one ID describe multiple items? For example, do not reuse the pair
of door IDs under a hob for another pair around the corner beside a sink.
Use stable neighbors, hinges, and visible seams, not image-side or category alone.
Multiple fragments of one item are not separate instances. A broad mask spanning
several items is not evidence that their individually visible parts are one item.
ARCHITECTURAL FINISHES: a separate mask does not mean a separate identity.
Avoid naming a region "beam". A beam-like projection running against a wall or ceiling belongs to ONE visibly supported host: name it "wall" or "ceiling", even if very thick or projecting far out. Use "beam" only for a clearly exposed, independent structural span whose body is visibly free of the wall and ceiling between its supports. Thickness alone is never enough.
Thin crown molding at a
wall-ceiling corner shares ONE wall or ceiling ID. A baseboard (skirting board)
shares ONE wall or floor ID. Other integral finishing strips share the ID of the
architectural element they finish. Check mounting and continuity across views.
Never give the strip its own ID or join two surfaces through it. Do not confuse
trim with a radiator, curtain rail, light, picture or rug. Stay within this frozen
parent and the allowed candidates. Prefer the supported local surface over nearby
objects; if the host is outside this parent, follow the existing edge-spill rules.
CABINET HARDWARE: a drawer pull belongs to that exact drawer front; a cabinet
handle or knob belongs to the exact door it is mounted on. Use ONE ID for the
panel and its hardware, never a separate handle ID or the fixed cabinet body.
If one view shows the panel with its pull and another separates them, keep the
combined mask intact and give both separate masks that same panel ID. Locate the
mounting panel by seams and the full stack across views, not visible row number.
Do not merge different panels or absorb loose objects such as game controllers.
'''
SEED_PROMPT=_SEED_TASK.replace('{mask_instruction}',
    'Check each mask against the other views before assigning it.')+INSTANCE_CHECK+'''
Only the listed masks define the identity table. Unmasked objects in the RGB context
MUST NOT receive an entity row. Every entity must be used by at least one assignment.
Each separate labeled image shows a full-frame location, an explicitly enlarged
natural crop, and the SAME crop with the exact parent depth pixels tinted MAGENTA.
Only magenta pixels are the target. A nearby object in the natural context is not
the target; the arrow and crop rectangle are location aids, not segmentations.
Read the frame_id and short display_label printed outside each image. Never use
image order as an address. Read small targets with the coarse-domain boundary
convention below; do not select an unrelated interesting object elsewhere in the scene.
Several near-duplicate contours can show the SAME surface: do not infer different
identities from label positions or contour colors.
same_frame_raw_overlap lists shared depth measurements. Only must_agree=true
near-duplicate masks require the same identity. Small boundary overlaps do not
merge whole objects; distinguish them using the images and other views.
Use physical object identity, not arbitrary material, viewpoint, or surface patches.'''
SEED_PROMPT+='''
CROSS-VIEW IDENTITY CHECK BEFORE RETURNING:
Compare each proposed entity against ALL other entities and ALL supplied views.
The same physical item may look different in color, shape, scale or orientation
across views. Reuse ONE entity_id for that item; never give it a second identity
because one view is less clear or its mask is smaller. Check the EXACT tinted
target pixels against the proposed name, not a nearby object in the crop.
Before adding a new entity, verify visible evidence that it is a distinct item
at a different physical location, rather than another view of an existing one.
Audit the full table and assignments together: descriptions, cited frames and
assigned target masks must refer to the SAME item. Resolve duplicate hypotheses
now, while the table is still being established.'''
SEED_PROMPT+='''
COARSE AND FINE GRANULARITY:
This final coarse parent may intentionally group several whole objects. Its coarse union
does not make them one physical instance. Independently establish identities over ALL these
views, ignoring old geometry region boundaries and former temporary fragment IDs.
A table and a freely placed bottle keep separate fine IDs even if one coarse parent;
a chair seat, back, arms and fixed legs share ONE fine ID across every view and mask.
Independent shelf/table contents, loose pillows and accessories keep their own fine IDs.
Fitted sofa seat/back cushions stay with the sofa; one laptop includes screen and base.
BED AND PILLOW RULE: a bed may be one coarse parent while its loose pillows remain
separate fine objects. If two or more pillows are visibly distinct by seams, gaps,
different contours, separate supports or stable positions, assign each pillow its own
entity_id even when they have the same color, fabric, size or name. Do not collapse
multiple visible pillows into "pillows" or into the bed merely because they touch or
overlap in one view. Use complementary views to keep each pillow's identity stable.
Maintain the existing explicit fine exceptions: cabinet doors/drawers and each closet/door
leaf remain independent even when closed; door frames/handles/inset glazing are fixed parts.
Never turn a viewpoint, surface patch, minor boundary spill or former geometry fragment
into a new fine object. Assign an incidental neighboring boundary sliver to the supported
dominant body identity within THIS parent, according to the boundary convention below. Use and/many only for an actually visible
collection whose independent members cannot be reliably distinguished, never to hide a split
of one identifiable object. A shared coarse parent alone proves neither identity nor separation.
'''
SEED_PROMPT+='''
COARSE-DOMAIN BOUNDARY CONVENTION (priority for incidental fragments):
The coarse stage has already separated the approximate physical object domains. Fine
identification should describe the meaningful bodies and contents INSIDE this parent;
it should not re-enumerate every neighboring object touched by a few boundary pixels.
Judge the actual parent target extent jointly across ALL supplied views, not the size of
the surrounding object in RGB or the apparent size of an enlarged target crop.
If the supplied targets clearly contain only a very, very small incidental sliver of
a neighboring object, absorb those masks into the visually supported dominant body
identity of this coarse parent. Do NOT create a separate entity for that sliver, even
when you can recognize the neighboring object. Do not use an and/collection name for it.
For example, a rug parent containing only negligible edge slivers of a chair, desk leg,
floor, wall or radiator should keep those incidental masks with the rug identity;
their recognizability alone does not establish additional fine objects in that parent.
This is a semantic boundary-absorption convention, not a claim that the sliver's physical
surface is actually part of the dominant object. It overrides literal fragment identity
ONLY for clearly negligible neighboring boundary spill.
Smallness alone is insufficient: a genuinely independent small object represented as
content of this parent (for example a bottle on a desk) still receives its own identity.
A substantial second object in an intentional coarse collection must also remain separate.
Do not decide by a fixed pixel/point cutoff, one partial view, or the coarse name alone.
Assign EVERY supplied mask exactly once; retain its points, stay within this parent,
and establish K only from meaningful bodies/contents after applying this convention.

PURE ARCHITECTURAL TARGETS: if a target mask is essentially only a continuous floor,
wall or ceiling surface and contains no meaningful movable object, identify it directly
as "floor", "wall" or "ceiling" under the architectural naming rule. Do not defer it,
call it unknown, or treat it as background merely because it has no object on it.
Small incidental object or boundary pixels do not prevent the dominant pure surface
identity when the supplied views show the surface clearly.
'''

SEED_PARENT_CONTEXT_PROMPT='''
COARSE PARENT IDENTITY CONTEXT:
The following name and description were established for this exact final coarse parent:
{name}: {description}
Use this as context for what the parent represents, not as a command to split its
support. For a continuous floor, wall, ceiling, or other single structural surface,
nearby tiny edge patches, narrow strips, and disconnected boundary fragments belong
to that same structural identity unless the supplied views show a substantial,
independent physical object with its own clear extent. A patch is not a new object
merely because it is visually recognizable, differently colored, or disconnected
in the mask. Keep genuinely separate objects represented by substantial masks.
'''

def seed_prompt(request):
    context=request.get('coarse_parent')
    if not context:return SEED_PROMPT
    return SEED_PROMPT+'\n'+SEED_PARENT_CONTEXT_PROMPT.format(
        name=context['name'],description=context['description'])

SEED_PROMPT+='''
For assignments return frame_id + display_label + entity_id, using exact short
labels in mask_table, instead of the opaque mask_uid in the legacy example above.
For a correction, previous_response and validation_error are diagnostic history.
Return a complete corrected table and ALL assignments using the CURRENT request_sha.
The identity table is frozen only after validation succeeds; do not preserve a bad
split solely because an earlier rejected response gave it a different ID.'''
SEED_PROMPT+='''
OUTDOOR EXCLUSION (overrides the retain-all-points/boundary-absorption convention ONLY
for CLEAR exterior targets): identify depth belonging to outdoor objects or surfaces
seen THROUGH a window/opening, such as a shed, exterior roof or outside vegetation.
Give every entity the additional fields disposition ('indoor' or 'exclude_outdoor'),
disposition_reason (visible evidence), and evidence_frame_ids (supplied seed frames).
Retain the usual entity_id and assign EVERY listed mask exactly once, including
outdoor masks. An exclude_outdoor row is an INTERNAL cross-view exclusion track;
it will never become a final fine object. Track the same exterior target across views.
A coarse parent may consist entirely of exclusion tracks. Do not invent an indoor ID
for it. In a mixed parent exclude only clearly outdoor targets, not the entire parent.
CLASSIFY EACH EXACT TARGET BEFORE applying the small-fragment/body convention:
clearly exterior fragments MUST stay separate from indoor identities, even if tiny,
disconnected, close in depth to the window, or formerly grouped with an indoor plant.
For example, an orchid pot/leaves and an exterior roof behind them are DIFFERENT
tracks: keep the orchid indoor and assign the roof masks to an exclude_outdoor track.
Never absorb exterior masks into the plant, sill, curtain or window-leaf identity.
The target pixels may show the scene THROUGH glazing; that does not make those
pixels the glass or window leaf. Inspect the actual marked surface in every view.
Do not mark a mixed indoor/outdoor identity wholly exterior: separate its original
pure masks first. An outdoor exclusion track does not increase the final indoor K.
Indoor plants, windows, glazing, curtains, frames, sills and real indoor small contents
remain indoor. Do not decide exterior status from a coarse name, smallness, depth
proximity to the room boundary, or uncertainty alone. If not clearly exterior, retain it.
'''
SEED_PROMPT+='''
ARCHITECTURAL SURFACE NAMING:
When a fine identity is a continuous wall, floor, or ceiling surface, its name MUST be
exactly one of "wall", "floor", or "ceiling", or that exact word followed by
" made of <material>". Examples are "wall", "floor made of wood", and
"ceiling made of plaster". Do not use "wood floor", "paneled wall", "wall with
window", "wall and window recess", or any other adjective, attachment, compound,
or "with" form for these structural surfaces. Put visible material in the
"made of" phrase and put attached trim or a recess in the description. This rule
does not apply to independent objects whose names contain these words, such as
"wall lamp", "floor lamp", "ceiling fan", "wall mirror", or "wall clock". Do not
rename those objects as architectural surfaces.
'''
IDENTITY_MERGE_PROTOCOL='explicit_same_parent_multiview_group'
IDENTITY_MERGE_PROMPT=INSTANCE_CHECK+'''
OPTIONAL DUPLICATE-IDENTITY CORRECTION (only when identity_merge_protocol is supplied):
The initial table can mistakenly assign two IDs to the SAME physical object across
views. You may explicitly correct this with identity_merges. This is not ordinary
mask reassignment. Propose a complete group ONLY when the displayed target masks
and at least TWO supplied views clearly establish ONE physical item and rule out
separate instances. Similar names, appearance, adjacency or shared fused voxels
are insufficient. Different drawers/doors, similar neighboring contents and an
object plus its support remain separate. If unsure, omit the merge.
Each group must remain within ONE parent and use existing IDs. Return optional
identity_merges:[{parent_id:17,members:["p17:e01","p17:e02"],
keep_entity_id:"p17:e01",same_physical_object:true,
separate_instances_ruled_out:true,reason:"visible cross-view explanation",
evidence_masks:[{entity_id:"p17:e01",frame_id:"...",mask_uid:"..."},
{entity_id:"p17:e02",frame_id:"...",mask_uid:"..."}]}].
Cite only actual displayed labeled target masks with their PRIOR identity; each
member must have its own displayed evidence, and the group needs two frames.
List the whole supported group together, never overlapping pairwise merge chains.
Still assign every requested mask/point exactly once using its listed candidates.
The code validates and applies accepted merges globally, including seed masks and
point locks. Never invent an identity or merge across coarse parents.
'''
REVIEW_PROMPT='''Resolve every requested original mask into its SAME-PARENT identity table.
Use all doubtful views jointly, seed references, already assigned contextual masks and measured
source conflicts. Assign every requested key exactly once using existing IDs;
no cross-parent assignment, new identity or unknown category. Duplicate identity
correction is allowed ONLY under the explicit protocol below.
An entity explicitly marked exclude_outdoor is an internal exclusion track, never a final
object. A requested mask clearly showing outdoor depth may be assigned to that SAME-parent
track; indoor plants/window frames/sills/curtains must remain with indoor identities.
Do not interpret a missing disposition as outdoor. Final export deletes only confirmed
exclusion-track support across coarse/fine/RGB and final measured-mask indices.
A single identity can occupy several disconnected masks in one frame. Same names need not
mean same object. Seed labels are protected except for an accepted explicit identity
merge. Explicit near-duplicate raw-mask constraints
require agreement; partial boundary overlaps and shared fused voxels do NOT merge identities. Candidates
include all same-parent identities when geometry cannot exclude them. Return ONLY JSON:
{"request_sha":"...","assignments":[{"parent_id":17,"frame_id":"...","mask_uid":"...",
 "entity_id":"p17:e01","evidence_frame_ids":["..."]}]}.
Do not output assignments for unrequested context/reference masks.
BED PILLOWS: when the parent contains a bed, separately visible loose pillows remain
separate fine identities. Distinct pillow contours, seams, gaps, supports or stable
positions are evidence for separate IDs even when pillows match in fabric or color.
Do not collapse several visible pillows into the bed or a single plural identity.
PURE STRUCTURE: a requested mask whose actual target is essentially only floor, wall
or ceiling should be assigned to the corresponding existing structural identity, or
named as that structure when the identity table is being established. Do not turn a
clear pure architectural surface into unknown/background just because it has no object.
If these views newly prove that an EXISTING same-parent identity is clearly outdoor,
you may add an optional outdoor_entities array, with rows {parent_id,entity_id,
disposition_reason,evidence_frame_ids}. This changes disposition, not identity count.
Only mark the identity if its target itself is clearly exterior; small indoor objects,
window components and uncertainty are never grounds for deletion. Cite views showing
the identity's assigned masks. Omit outdoor_entities when there is no such evidence.
If only a particular requested mask is clearly outside (rather than the WHOLE fixed
identity), use optional outdoor_masks rows {parent_id,frame_id,mask_uid,
disposition_reason,evidence_frame_ids}. Still give its usual exact-once assignment;
the typed exclusion overrides that assignment for the target's measured points only.
Classify each exact target separately before considering the identity name or coarse
name. Exterior roof/wall pixels seen through glass are not the window leaf. Even a
tiny exterior fragment must not be absorbed into an indoor plant or sill. If some
masks of an identity are indoor, use outdoor_masks for the exterior masks and keep
the indoor masks; never use outdoor_entities to delete that mixed identity wholesale.
This never creates an additional identity. Cite its displayed target frame.'''+IDENTITY_MERGE_PROMPT

def _render_frames_legacy(inventory,frame_ids,parent_ids,out):
    from .amg_backtracking import mapped_masks
    out=Path(out);out.mkdir(parents=True,exist_ok=True);images=[];views=[]
    colors=[(255,30,30),(0,220,30),(40,100,255),(255,150,0),(200,30,255),(0,190,190),(255,255,0),(250,100,180)]
    for fid in dict.fromkeys(frame_ids):
        frame=inventory['frames'][fid];natural=Image.open(frame['rgb']['path']).convert('RGB')
        records=sorted([m for m in inventory['masks'] if m['frame_id']==fid and int(m['parent_id']) in parent_ids],key=mask_key)
        refs=[frame['rgb']];lookup=[]
        for start in range(0,len(records),POLICY['mask_page_size']):
            block=records[start:start+POLICY['mask_page_size']];array=np.asarray(natural).copy();marks=[]
            # All masks in one frame reference the same original AMG archive.
            with mapped_masks(block[0]['mask_source']['path']) as masks:
                for n,m in enumerate(block):
                    mask=np.asarray(masks[m['amg_index']],bool);edge=mask&~binary_erosion(mask)
                    array[edge]=colors[n];yy,xx=np.nonzero(mask)
                    label='p'+str(m['parent_id'])+'m'+str(start+n+1)
                    if len(xx):marks.append((int(np.median(xx)),int(np.median(yy)),label,colors[n]))
                    lookup.append({'display_label':label,'parent_id':m['parent_id'],'frame_id':fid,
                                   'mask_uid':m['mask_uid'],'source_count':m['source_count']})
            image=Image.fromarray(array);draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,min(image.width,400),20),fill=(0,0,0));draw.text((4,3),'frame '+fid+'  page '+str(start//8+1),fill='white')
            for x,y,label,color in marks:
                x=min(max(0,x),max(0,image.width-90));y=min(max(20,y),max(20,image.height-18))
                draw.rectangle((x,y,x+90,y+16),fill=(0,0,0));draw.text((x,y),label,fill=color)
            path=out/(json_sha([fid,parent_ids,start,inventory['inventory_sha']])+'.png');image.save(path)
            refs.append(asset(path))
        images.extend(refs);views.append({'frame_id':fid,'rgb':frame['rgb']['path'],
             'bbox_xyxy':[0,0,natural.width,natural.height],'images':refs,'mask_table':lookup})
    # Exact same original image across several parents is transmitted once.
    unique={r['sha256']:r for r in images}
    return list(unique.values()),views


def render_frames(inventory,frame_ids,parent_ids,out):
    """One bounded image per exact measured target, with explicitly upscaled crops."""
    from .amg_backtracking import mapped_masks
    out=Path(out);out.mkdir(parents=True,exist_ok=True);images=[];views=[]
    try:font=ImageFont.truetype('DejaVuSans.ttf',16)
    except OSError:font=ImageFont.load_default()
    for fid in dict.fromkeys(frame_ids):
        frame=inventory['frames'][fid];natural=Image.open(frame['rgb']['path']).convert('RGB')
        rgb=np.asarray(natural);h,w=rgb.shape[:2]
        records=sorted([m for m in inventory['masks'] if m['frame_id']==fid and int(m['parent_id']) in parent_ids],key=mask_key)
        refs=[frame['rgb']];lookup=[]
        with mapped_masks(records[0]['mask_source']['path']) if records else _empty_masks() as masks:
            for n,m in enumerate(records):
                original=np.asarray(masks[m['amg_index']],bool)
                if original.shape!=(h,w):raise ValueError('Displayed mask/RGB coordinate mismatch')
                with np.load(m['support']['path'],allow_pickle=False) as support:
                    if 'pixel_index' not in support.files:raise ValueError('Exact parent display pixels required')
                    pixels=np.unique(support['pixel_index'].astype(np.int64))
                if not len(pixels) or np.any(pixels<0) or np.any(pixels>=h*w):
                    raise ValueError('Empty or invalid parent display pixels')
                hit=np.zeros(h*w,bool);hit[pixels]=True;hit=hit.reshape(h,w)
                if np.any(hit&~original):raise ValueError('Displayed parent support exceeds original mask')
                yy,xx=np.nonzero(hit)
                box=(max(0,int(xx.min())-16),max(0,int(yy.min())-16),
                     min(w,int(xx.max())+17),min(h,int(yy.max())+17))
                label='p'+str(m['parent_id'])+'m'+str(n+1)
                marked=rgb.copy();marked[hit]=(.25*rgb[hit]+.75*np.array([255,0,255])).astype(np.uint8)
                page=Image.new('RGB',(768,340),(24,24,24));draw=ImageDraw.Draw(page)
                draw.text((7,5),fid+' '+label+' | MAGENTA = exact target',font=font,fill='white')
                context=Image.fromarray(marked);d=ImageDraw.Draw(context)
                # Arrow ends at a real measured pixel, including disconnected/occluded masks.
                index=int(np.argmin((xx-np.median(xx))**2+(yy-np.median(yy))**2));x,y=int(xx[index]),int(yy[index])
                tx=max(2,min(w-16,x+30));ty=max(2,min(h-12,y+30))
                d.line((tx,ty,x,y),fill=(255,0,255),width=max(1,round(w/128)))
                d.text((tx,ty),label,fill='white')
                factor=min(256/w,270/h);context=context.resize((max(1,round(w*factor)),max(1,round(h*factor))),Image.Resampling.NEAREST)
                page.paste(context,(0,45))
                for j,im in enumerate((natural,Image.fromarray(marked))):
                    crop=im.crop(box);factor=min(246/crop.width,270/crop.height)
                    crop=crop.resize((max(1,round(crop.width*factor)),max(1,round(crop.height*factor))),Image.Resampling.NEAREST)
                    page.paste(crop,(264+j*252,45))
                draw.text((264,317),'NATURAL TARGET CROP',font=font,fill='white')
                draw.text((516,317),'EXACT TARGET MARKED',font=font,fill=(255,0,255))
                path=out/(json_sha([SEED_DISPLAY_PROTOCOL,fid,parent_ids,mask_key(m),inventory['inventory_sha']])+'.png')
                page.save(path);ref=asset(path);refs.append(ref)
                lookup.append({'display_label':label,'parent_id':m['parent_id'],'frame_id':fid,
                    'mask_uid':m['mask_uid'],'source_count':m['source_count'],'measured_pixel_count':len(pixels),
                    'target_bbox_xyxy':list(box),'image':ref})
        images.extend(refs);views.append({'frame_id':fid,'rgb':frame['rgb']['path'],
             'bbox_xyxy':[0,0,w,h],'images':refs[:1],'standalone_images':refs[1:],'mask_table':lookup})
    return list({r['sha256']:r for r in images}.values()),views


def _empty_masks():
    from contextlib import nullcontext
    return nullcontext([])


def seed_raw_overlap(records):
    """Sparse exact same-frame raw equality pairs; source voxel overlap is not equality."""
    from .fine_mask_inventory import raw_rows_of
    from .fine_mask_assignment import RAW_EQUIVALENCE_FRACTION
    byframe={};result=[]
    for m in records:byframe.setdefault(m['frame_id'],[]).append(m)
    for fid,items in byframe.items():
        supports=[np.unique(raw_rows_of(m)) for m in items]
        for i,a in enumerate(items):
            for j in range(i+1,len(items)):
                shared=np.intersect1d(supports[i],supports[j],assume_unique=True)
                if len(shared):result.append({'frame_id':fid,'mask_uids':[a['mask_uid'],items[j]['mask_uid']],
                     'shared_raw_count':len(shared),'raw_counts':[len(supports[i]),len(supports[j])],
                     'must_agree':len(shared)/max(len(supports[i]),len(supports[j]))>=RAW_EQUIVALENCE_FRACTION})
    return result


def canonical_seed_response(request,response):
    """Map exact visual addresses and remove only unused context entity rows."""
    if request.get('display_protocol')==SEED_DISPLAY_PROTOCOL:
        lookup={}
        for view in request['views']:
            for m in view['mask_table']:
                key=(m['frame_id'],m['display_label'])
                if key in lookup:raise ValueError('Duplicate visual address')
                lookup[key]=m['mask_uid']
        assignments=[]
        expected={(m['frame_id'],m['mask_uid']) for m in request['masks']}
        for a in response['assignments']:
            fields=set(a)
            address_fields=fields-{'frame_id','entity_id'}
            if fields >= {'frame_id','entity_id'} and len(address_fields)==1 and address_fields <= {'display_label','mask_label','mask_uid'}:
                field=next(iter(address_fields));value=a[field];key=(a['frame_id'],value)
                if field=='mask_uid' and key in expected:
                    uid=value
                else:
                    if key not in lookup:raise ValueError('Unknown visual mask address')
                    uid=lookup[key]
                assignments.append({'frame_id':a['frame_id'],'mask_uid':uid,'entity_id':a['entity_id']})
            else:assignments.append(a)
        response={**response,'assignments':assignments}
    try:validate_seed_response(request,response);return response
    except ValueError as exc:
        if str(exc)!='Incomplete seed coverage or unsupported identity':raise
    used={a['entity_id'] for a in response['assignments']}
    value={**response,'entities':[e for e in response['entities'] if e['entity_id'] in used]}
    validate_seed_response(request,value)
    return value


class FineResponseInvalid(ValueError):
    """Completed paid response failed validation; a distinct correction may be needed."""
    def __init__(self,error,request,response,observations,call_ref):
        super().__init__(str(error));self.request=request;self.response=response
        self.observations=observations;self.call_ref=call_ref

def _transient(exc):
    text=str(exc).lower();status=getattr(exc,'status_code',None)
    return bool(getattr(exc,'retryable',False)) or status in {429,500,502,503,504} or any(x in text for x in ('rate_limit','upstream_error','connection error','timed out','gateway_queue_full'))

MAXIMUM_REVIEW_CORRECTIONS=2
MAXIMUM_REVIEW_RESTART_CORRECTIONS=2
MAXIMUM_REVIEW_TOTAL_CORRECTIONS=(MAXIMUM_REVIEW_CORRECTIONS+
                                 MAXIMUM_REVIEW_RESTART_CORRECTIONS)


def review_correction_limit(out):
    """Allow two fresh corrections after replaying a prior failed review."""
    corrections = Path(out) / 'corrections'
    previous = []
    if corrections.is_dir():
        for child in corrections.iterdir():
            if child.is_dir() and child.name.isdigit():
                previous.append(int(child.name))
    if not previous:
        return MAXIMUM_REVIEW_CORRECTIONS
    return min(MAXIMUM_REVIEW_TOTAL_CORRECTIONS,
               max(previous) + MAXIMUM_REVIEW_RESTART_CORRECTIONS)


def request_json(settings,request,prompt,images,views,out,validator,normalizer=None):
    """Correct invalid reviews on the same images, with a persistent finite budget."""
    if request.get('kind')=='fine_point_review':
        from .fine_point_review import request_point_review
        return request_point_review(settings,request,prompt,images,views,out)
    if request.get('kind')!='fine_mask_review':
        return _request_json_once(settings,request,prompt,images,views,out,validator,normalizer)
    out=Path(out);history=[];failure=None
    correction_limit=review_correction_limit(out)
    accepted=[n for n in range(correction_limit+1)
              if ((out if n==0 else out/'corrections'/str(n))/'response.json').is_file()]
    start=max(accepted) if accepted else 0
    correction_prompt=prompt+'\nCORRECTION: use ONLY the images sent in this request. '+(
        'evidence_frame_ids MUST be a nonempty subset of review_frames + reference_frames. '
        'Historical frame IDs in identity metadata are NOT displayed evidence. '
        'Keep the same requested masks, fixed identities and source constraints; return a complete corrected answer.')
    if start:
        for n in range(start):
            folder=out if n==0 else out/'corrections'/str(n)
            if (folder/'observations.json').is_file():history.extend(json.loads((folder/'observations.json').read_text()))
    for attempt in range(start,correction_limit+1):
        folder=out if attempt==0 else out/'corrections'/str(attempt)
        current=dict(request)
        if attempt:
            if failure is None:
                saved=json.loads((folder/'request.json').read_text())['request']
                diagnostics={k:saved[k] for k in ('previous_call','previous_response','validation_error')}
            else:diagnostics={'previous_call':failure.call_ref,'previous_response':failure.response,'validation_error':str(failure)}
            current.update(kind='fine_mask_review_correction',correction_number=attempt,**diagnostics)
        try:
            req,res,obs=_request_json_once(settings,current,prompt if attempt==0 else correction_prompt,
                                          images,views,folder,validator,normalizer)
            history.extend(obs)
            return req,res,history
        except FineResponseInvalid as exc:
            history.extend(exc.observations);failure=exc
            if attempt==correction_limit:
                raise ValueError('REVIEW_CORRECTION_EXHAUSTED: '+str(out)+'; '+str(exc)) from exc


def _seed_output_retry(settings, raw):
    """Only an explicit output cap permits a larger, separately recorded answer."""
    if (getattr(settings, 'protocol', None) != 'responses' or not isinstance(raw, dict)
            or raw.get('status') != 'incomplete' or raw.get('error') is not None):
        return None
    details = raw.get('incomplete_details')
    if not isinstance(details, dict) or details.get('reason') != 'max_output_tokens':
        return None
    limit = settings.max_output_tokens
    if limit >= 32768:
        return None
    return replace(settings, max_output_tokens=min(32768, limit * 2))


def _request_json_once(settings,request,prompt,images,views,out,validator,normalizer=None):
    """Paid receipts are immutable. Unknown dispatch is never silently reissued."""
    from .stages.target_recognition import call,extract
    from .multiview_targets import prepare_transport
    out=Path(out);out.mkdir(parents=True,exist_ok=True);path=out/'request.json'
    protocol=asset(__file__)
    if path.exists():
        prior_binding=json.loads(path.read_text())
        old_code=prior_binding.get('request',{}).get('protocol_code',{})
    request=identity_merge_context(request,views)
    request={**request,'model':settings.public(),'protocol_code':protocol}
    request.setdefault('views',[{k:v for k,v in view.items() if k!='images'} for view in views])
    if path.exists():
        frozen={k:v for k,v in prior_binding['request'].items() if k!='request_sha'}
        # A source file identifies historical execution. It does not change
        # the paid task. Actual request, complete prompt and images stay exact.
        from .cache_contract import completed_reuse
        if completed_reuse(request,frozen):request=frozen
        if old_code.get('sha256')==SEED_ADDRESS_PROTOCOL_SHA and request!=frozen:
            raise ValueError('Frozen seed request content changed')
        # Equality checks all nested content. Reuse the original nested key order
        # too: set-built constraint dictionaries can reorder between processes.
        # The complete prompt, image and transport binding remains checked below.
        if request==frozen:request=frozen
    request['request_sha']=json_sha(request)
    seed_request='seed_transport' in request
    if seed_request:
        from .fine_seed_pages import body_bound, public_text
        text=public_text(request)
        transport=images
        receipt={**request['seed_transport'],'body_bytes_upper_bound':body_bound(images,text)}
        if receipt['body_bytes_upper_bound']>receipt['maximum_body_bytes']:
            raise ValueError('Seed request exceeds --seed-max-mib; no request sent')
        nested_assets(views)
    else:
        public_request=dict(request)
        public_request['masks']=[{k:v for k,v in m.items() if k in {'parent_id','frame_id','mask_uid','source_count','candidates'}} for m in request.get('masks',[])]
        text=prompt+'\n'+json.dumps(public_request,ensure_ascii=False)
        from .runtime_profile import PROFILE
        with PROFILE.span('local.fine_gpt_transport_prepare',kind=request.get('kind','fine_request')):
            # Frozen pre-sheet requests must use their recorded encoding budget.
            if path.exists() and request.get('kind') in ('fine_seed_identities','fine_seed_correction'):
                limit=prior_binding['transport'].get('maximum_body_bytes',16*1024**2)
                transport,receipt=prepare_transport(images,text,out,maximum=limit)
            else:
                transport,receipt=prepare_transport(images,text,out)
    originals=[ref for v in views for ref in v['images']] if seed_request else images
    binding={'request':request,'prompt':text,'images':originals,'transport':receipt,'request_images':transport}
    if path.exists():
        saved_binding=json.loads(path.read_text())
        if saved_binding!=binding:
            # A frozen seed request owns its exact encoded evidence. Reusing
            # that evidence is safe when the canonical request hash is the
            # same, even if a later implementation regenerated equivalent
            # local image metadata. Never apply this relaxation to non-seed
            # requests or to a changed semantic request.
            saved_request=saved_binding.get('request',{})
            if (not seed_request or saved_request.get('request_sha')!=request.get('request_sha')):
                raise ValueError('Fixed identity request changed on resume')
            binding=saved_binding
            request=saved_request
            text=binding['prompt']
            receipt=binding['transport']
            transport=binding['request_images']
    if not path.exists():atomic_json(path,binding)
    nested_assets(images);nested_assets(request.get('masks',[]))
    def observations_for(call_ref):
        return [{'observation_id':'fixed_'+request['request_sha'][:16]+'_'+v.get('view_id',v['frame_id']),
            'frame_id':v['frame_id'],'rgb':v['rgb'],'bbox_xyxy':v['bbox_xyxy'],
            'images':v['images'],'call':call_ref,'request':asset(path),
            'transport_receipt':receipt,'provider':'GPT_fixed_parent_mask_identity',
            'group_id':'seed_or_review_'+v['frame_id'],
            **({'standalone_images':v['standalone_images'],
                **({'depth_display':v['depth_display']} if v.get('depth_display') else {})} if v.get('standalone_images') else {})}
            for v in views]
    def accept(raw,call_ref):
        response=None
        try:
            response=json.loads(json_transport_text(extract(raw,settings.protocol)))
            original_sha=json_sha(response)
            if normalizer is not None:response=normalizer(request,response)
            validator(request,response)
        except (ValueError,KeyError,TypeError) as exc:
            obs=observations_for(call_ref)
            for o in obs:o['semantic_response_valid']=False;o['validation_error']=str(exc)
            atomic_json(out/'validation_failure.json',{'request_sha':request['request_sha'],
                'call':call_ref,'error':str(exc),'validator':asset(__file__)})
            atomic_json(out/'observations.json',obs)
            raise FineResponseInvalid(exc,request,response,obs,call_ref) from exc
        normalization={'original_response_sha':original_sha,'accepted_response_sha':json_sha(response),
                       'rule':('grouped_objects_to_exact_mask_keys' if seed_request else 'exact_display_address_mapping_and_unused_entity_rows' if request.get('display_protocol')==SEED_DISPLAY_PROTOCOL else 'remove_unused_entity_rows_only')} if original_sha!=json_sha(response) else None
        return response,normalization
    completed=out/'response.json'
    if completed.exists():
        saved=json.loads(completed.read_text())
        if saved['request_sha']!=request['request_sha'] or saved['response_sha']!=json_sha(saved['response']):raise ValueError('Response cache SHA mismatch')
        response=saved['response'];validator(request,response)
        call_ref=saved['call']
        nested_assets(call_ref)
    else:
        attempts=out/'calls';attempts.mkdir(exist_ok=True);call_ref=None;response=None
        prior=sorted(attempts.glob('*.json'));retry_count=0
        dispatch_settings = settings
        if seed_request and [p.name for p in prior] != [f'{i:03d}.json' for i in range(len(prior))]:
            raise ValueError('Noncontiguous seed call receipts')
        for p in prior:
            saved=json.loads(p.read_text())
            if saved['request_sha']!=request['request_sha']:raise ValueError('Call request mismatch')
            if saved['status']=='dispatched':
                if seed_request:raise RuntimeError('Unknown seed dispatch; no automatic replay: '+str(p))
                from .stages.target_recognition import transport_wait_state
                if transport_wait_state(settings,transport,text) is not None:continue
                raise RuntimeError('Previous paid dispatch has no response receipt; refusing duplicate payment: '+str(p))
            if saved['status']=='response':
                from .multiview_targets import remote_failure,transient_remote_failure
                if remote_failure(saved['response']):
                    if seed_request:
                        larger = _seed_output_retry(dispatch_settings, saved['response'])
                        if larger is not None:
                            if saved.get('model') != dispatch_settings.public() or saved.get('request') != asset(path):
                                raise ValueError('Truncated seed call does not match frozen request')
                            dispatch_settings = larger
                            continue
                    if transient_remote_failure(saved['response']):continue
                    raise RuntimeError('Previous fine API response was incomplete: '+str(p))
                call_ref=asset(p);response,normalization=accept(saved['response'],call_ref);break
            if seed_request:
                # A failed transport receipt is replayable within the explicit
                # bounded seed retry budget. Unknown dispatches and validation
                # failures remain protected against duplicate payment.
                if (saved.get('error_type') in {
                        'APIConnectionError', 'APITimeoutError', 'ConnectError',
                        'ConnectTimeout', 'ReadTimeout', 'ReadError',
                        'WriteError', 'WriteTimeout', 'RemoteProtocolError',
                        'PoolTimeout'} or saved.get('status_code') in {408,409,429,500,502,503,504}):
                    continue
                raise RuntimeError('Previous seed call failed; inspect receipt before retry: '+str(p))
            if (saved.get('error_type')=='ValueError' and saved.get('error')=='Incomplete response'
                    and p.name=='000.json' and len(prior)==1):
                # Legacy call() lost the returned envelope. Allow one counted
                # recovery; never relabel the immutable receipt as transient.
                continue
            if not saved.get('retryable'):raise RuntimeError('Previous non-retryable fine request failed: '+str(p))
        if response is None:
            if seed_request:
                # Transport and output-limit retries share a budget across resumes. A request
                # gets the original dispatch plus two retries in total.
                if len(prior) >= MAXIMUM_SEED_TRANSPORT_RETRIES + 1:
                    raise RuntimeError('Seed transport retry budget exhausted; inspect receipts: '
                                       + str(attempts))
                attempt_range = range(len(prior), MAXIMUM_SEED_TRANSPORT_RETRIES + 1)
            else:
                attempt_range = range(len(prior), len(prior)+3 if len(prior)>=6 else min(len(prior)+3,6))
            if len(prior)>=6:
                from .stages.target_recognition import retryable_transport_record,transport_wait_state
                if not all(retryable_transport_record(j) or (j.get('status')=='dispatched'
                           and transport_wait_state(settings,transport,text) is not None)
                           for j in (json.loads(p.read_text()) for p in prior)):
                    raise RuntimeError('Fine transport retry budget exhausted')
            for attempt in attempt_range:
                cp=attempts/('%03d.json'%attempt)
                record={'request_sha':request['request_sha'],'status':'dispatched','model':dispatch_settings.public(),
                    'request':asset(path),'phase_group':'gpt','kind':request.get('kind','fine_request'),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
                atomic_json(cp,record)
                print(json.dumps({'phase_group':'gpt','operation':request.get('kind','fine_request'),'status':'running','attempt':attempt}),flush=True)
                started=time.perf_counter()
                try:
                    from .runtime_profile import PROFILE
                    with PROFILE.span('gpt.fine_request',kind=request.get('kind','fine_request'),request_sha=request['request_sha']):
                        raw=call(dispatch_settings,transport,text,retry_transport=False) if seed_request else call(settings,transport,text)
                except Exception as exc:
                    if seed_request:
                        from .stages.target_recognition import temporary_transport_failure
                        transient=temporary_transport_failure(exc)
                    else:
                        transient=_transient(exc)
                    print(json.dumps({'phase_group':'gpt','operation':request.get('kind','fine_request'),'status':'failed','elapsed_s':time.perf_counter()-started,'retryable':transient}),flush=True)
                    atomic_json(cp,{**record,'status':'failed','error_type':type(exc).__name__,'status_code':getattr(exc,'status_code',None),
                        'error':settings.redact(str(exc)),'retryable':transient,'elapsed_s':time.perf_counter()-started,'phase_group':'gpt','kind':request.get('kind','fine_request')})
                    if not transient or (seed_request and attempt >= MAXIMUM_SEED_TRANSPORT_RETRIES) or (not seed_request and attempt==min(len(prior)+2,5)):
                        raise
                    time.sleep(15*(retry_count+1));retry_count+=1;continue
                atomic_json(cp,{**record,'status':'response','response':raw,'elapsed_s':time.perf_counter()-started,'phase_group':'gpt','kind':request.get('kind','fine_request')})
                print(json.dumps({'phase_group':'gpt','operation':request.get('kind','fine_request'),'status':'response','elapsed_s':time.perf_counter()-started}),flush=True)
                from .multiview_targets import remote_failure,transient_remote_failure
                failure=remote_failure(raw)
                if failure:
                    if seed_request and attempt < MAXIMUM_SEED_TRANSPORT_RETRIES:
                        larger = _seed_output_retry(dispatch_settings, raw)
                        if larger is not None:
                            dispatch_settings = larger
                            continue
                    if not seed_request and transient_remote_failure(raw) and attempt < min(len(prior)+2,5):
                        time.sleep(15);continue
                    raise RuntimeError(failure)
                call_ref=asset(cp);response,normalization=accept(raw,call_ref);break
        if response is None:raise RuntimeError('No complete fine identity response')
        atomic_json(completed,{'request_sha':request['request_sha'],'response':response,
            'response_sha':json_sha(response),'call':call_ref,
            **({'normalization':normalization} if normalization else {})})
    observations=observations_for(call_ref)
    for o in observations:o['semantic_response_valid']=True
    atomic_json(out/'observations.json',observations)
    return request,response,observations

def _bound_seed_request(request,folder,views):
    """Keep paid correction diagnostics byte-exact after an address-reader upgrade."""
    path=folder/'request.json'
    if not path.exists():return request
    saved=json.loads(path.read_text())['request']
    if saved.get('protocol_code',{}).get('sha256')!=SEED_ADDRESS_PROTOCOL_SHA:return request
    expected={**request,'views':[{k:v for k,v in x.items() if k!='images'} for x in views]}
    omitted={'model','protocol_code','request_sha','previous_response','validation_error'}
    if 'coarse_parent' not in saved:omitted.add('coarse_parent')
    if {k:v for k,v in saved.items() if k not in omitted}!={k:v for k,v in expected.items() if k not in omitted}:
        raise ValueError('Frozen seed request changed beyond diagnostic history')
    if saved.get('request_sha')!=json_sha({k:v for k,v in saved.items() if k!='request_sha'}):
        raise ValueError('Frozen seed request SHA mismatch')
    return {k:v for k,v in saved.items() if k not in {'model','protocol_code','request_sha'}}


def _seed_semantics(inventory, parent_id):
    ref=inventory.get('coarse_semantics')
    if not ref:raise ValueError('Fine seed request lacks established coarse parent semantics')
    from .stage_evidence import nested_assets
    nested_assets(ref)
    semantics=json.loads(Path(ref['path']).read_text())
    parent_semantics=semantics.get(str(int(parent_id)).zfill(8),semantics.get(str(int(parent_id))))
    if not parent_semantics or not parent_semantics.get('name') or not parent_semantics.get('description'):
        raise ValueError('Fine seed request lacks established coarse parent name/description')
    return parent_semantics


def prepare_joint_seed(inventory, parent_id, out, seed_max_mib):
    """Local work only. Never prepare over an existing attempt or open a model client."""
    from .fine_seed_pages import plan
    from .fine_view_selection import select_views
    if Path(out).exists() or int(parent_id) in inventory.get('maskless_parent_ids', []):
        return None
    entry = _seed_semantics(inventory, parent_id)
    context = {k:entry[k] for k in ('name', 'description')}
    _, selection = select_views(inventory, parent_id)
    pages = plan(inventory, parent_id, selection, context, out, seed_max_mib * 1024**2)
    return selection, pages


def request_fixed_identities(inventory,parent_id,settings,out,*,seed_max_mib=None,adaptive=True,prepared=None):
    out=Path(out)
    parent_semantics=_seed_semantics(inventory,parent_id)
    parent_context={'name':parent_semantics['name'],'description':parent_semantics['description']}
    if int(parent_id) in inventory.get('maskless_parent_ids',[]):
        if any(int(m['parent_id'])==int(parent_id) for m in inventory['masks']):
            raise ValueError('Preserved parent unexpectedly has AMG support')
        entry=parent_semantics
        if not entry or not entry.get('name') or not entry.get('description') or not entry.get('evidence_refs'):
            raise ValueError('Preserved parent lacks established coarse semantic evidence')
        table={'parent_id':int(parent_id),'seed_frames':[],'entities':[{
            'entity_id':'p'+str(int(parent_id))+':e1','name':entry['name'],'description':entry['description']}],
            'labels':{},'observations':[],'parent_preservation':{
                'reason':'no_original_amg_support','coarse_semantics':inventory['coarse_semantics'],
                'evidence_refs':entry['evidence_refs']}}
        table['request_sha']=json_sha(table)
        return table
    from .fine_view_selection import select_views
    pages = None
    if prepared is None:
        frames,selection=select_views(inventory,parent_id,adaptive=adaptive and seed_max_mib is not None)
    else:
        selection, pages = prepared
        request = pages[0]
        if (not adaptive or seed_max_mib is None or request['parent_id'] != int(parent_id)
                or request['inventory_sha'] != inventory['inventory_sha']
                or request['coarse_parent'] != parent_context
                or request['seed_transport']['configured_maximum_body_bytes'] != seed_max_mib * 1024**2
                or (out/'request.json').exists()):
            raise ValueError('Prepared seed evidence no longer matches this parent')
    if seed_max_mib is not None:
        from .fine_seed_pages import request_objects
        return request_objects(inventory,parent_id,settings,out,selection,parent_context,seed_max_mib*1024**2,
                               prepared=pages)
    atomic_json(out/'view_selection.json',selection)
    masks=[m for m in inventory['masks'] if int(m['parent_id'])==int(parent_id) and m['frame_id'] in frames]
    old=json.loads((out/'request.json').read_text()) if (out/'request.json').exists() else {}
    legacy=old.get('request',{}).get('protocol_code',{}).get('sha256')==LEGACY_SEED_PROTOCOL_SHA
    renderer=_render_frames_legacy if legacy else render_frames
    from .runtime_profile import PROFILE
    with PROFILE.span('local.fine_seed_render',parent_id=int(parent_id)):
        images,views=renderer(inventory,frames,[int(parent_id)],out/'images')
    request={'kind':'fine_seed_identities','parent_id':int(parent_id),'inventory_sha':inventory['inventory_sha'],
             'seed_frames':frames,'masks':masks,'views':[{k:v for k,v in x.items() if k!='images'} for x in views],
             'coarse_parent':parent_context}
    if not legacy:request['same_frame_raw_overlap']=seed_raw_overlap(masks)
    if not legacy:
        request['display_protocol']=SEED_DISPLAY_PROTOCOL
        request['outdoor_disposition_protocol']=OUTDOOR_DISPOSITION_PROTOCOL
    history=[];failure=None;previous=None
    # A reader fix must not replace a previously accepted identity table with
    # an earlier answer that has only now become parseable.
    completed=[(n,out if n==0 else out/'corrections'/str(n)) for n in range(MAXIMUM_SEED_CORRECTIONS+1)
               if ((out if n==0 else out/'corrections'/str(n))/'response.json').exists()]
    if completed:
        accepted_number,folder=completed[-1]
        saved=json.loads((folder/'request.json').read_text())['request']
        if saved.get('protocol_code',{}).get('sha256')==SEED_ADDRESS_PROTOCOL_SHA:
            for n in range(accepted_number):
                earlier=out if n==0 else out/'corrections'/str(n)
                history.extend(json.loads((earlier/'observations.json').read_text()))
            images,views=renderer(inventory,frames,[int(parent_id)],folder/'images')
            expected={**request}
            if accepted_number:
                expected={k:v for k,v in expected.items() if k!='views'}
                expected.update(kind='fine_seed_correction',correction_number=accepted_number,
                    previous_call=saved.get('previous_call'),previous_response=saved.get('previous_response'),
                    validation_error=saved.get('validation_error'))
            frozen=_bound_seed_request(expected,folder,views)
            req,res,obs=request_json(settings,frozen,seed_prompt(frozen),images,views,folder,
                                     validate_seed_response,canonical_seed_response)
            history.extend(obs)
            return {'parent_id':int(parent_id),'seed_frames':frames,'entities':res['entities'],
                    'labels':validate_seed_response(req,res),'request_sha':req['request_sha'],'observations':history}
    for attempt in range(MAXIMUM_SEED_CORRECTIONS+1):
        folder=out if attempt==0 else out/'corrections'/str(attempt)
        if attempt:
            images,views=render_frames(inventory,frames,[int(parent_id)],folder/'images')
            request={'kind':'fine_seed_correction','parent_id':int(parent_id),'inventory_sha':inventory['inventory_sha'],
                'seed_frames':frames,'masks':masks,'same_frame_raw_overlap':seed_raw_overlap(masks),
                'previous_call':previous,'previous_response':failure.response,'validation_error':str(failure),
                'correction_number':attempt,'display_protocol':SEED_DISPLAY_PROTOCOL,
                'outdoor_disposition_protocol':OUTDOOR_DISPOSITION_PROTOCOL}
        request=_bound_seed_request(request,folder,views)
        try:
            req,res,obs=request_json(settings,request,LEGACY_SEED_PROMPT if legacy and attempt==0 else seed_prompt(request),
                                    images,views,folder,validate_seed_response,canonical_seed_response)
            history.extend(obs);break
        except FineResponseInvalid as exc:
            history.extend(exc.observations);failure=exc;previous=exc.call_ref
            if attempt==MAXIMUM_SEED_CORRECTIONS:
                raise ValueError('SEED_CORRECTION_EXHAUSTED: '+str(folder)+'; '+str(exc)) from exc
    labels=validate_seed_response(req,res)
    return {'parent_id':int(parent_id),'seed_frames':frames,'entities':res['entities'],
            'labels':labels,'request_sha':req['request_sha'],'observations':history}

def build_review_batches(inventory,tables,drafts,maximum_frames=5):
    bykey={mask_key(m):m for m in inventory['masks']};byframe={}
    for pid,draft in drafts.items():
        allowed=[e['entity_id'] for e in tables[pid]['entities']]
        for key in draft['review_keys']:
            m=bykey[key];byframe.setdefault(m['frame_id'],[]).append({'parent_id':int(pid),'frame_id':m['frame_id'],
                 'mask_uid':m['mask_uid'],'candidates':draft['candidates'].get(key,allowed)})
    # Exact source equality can connect doubtful frames. Keep that component in
    # one joint request so decisions cannot disagree across independent batches.
    pending=set(byframe);components=[]
    adjacent={f:set() for f in pending}
    for draft in drafts.values():
        for key,constraint in draft.get('source_constraints',{}).items():
            if key not in bykey:continue
            f=bykey[key]['frame_id']
            for other in constraint.get('must_agree_with_mask_keys',[]):
                if other in bykey:
                    g=bykey[other]['frame_id']
                    if f in adjacent and g in adjacent:adjacent[f].add(g);adjacent[g].add(f)
    while pending:
        todo=[min(pending)];component=set()
        while todo:
            f=todo.pop()
            if f in component:continue
            component.add(f);todo.extend(adjacent[f]-component)
        pending-=component;components.append(sorted(component))
    groups=[];current=[]
    for component in components:
        if current and len(current)+len(component)>maximum_frames:groups.append(current);current=[]
        current+=component
        if len(current)>=maximum_frames:groups.append(current);current=[]
    if current:groups.append(current)
    batches=[]
    for chosen in groups:
        items=[m for f in chosen for m in byframe[f]]
        pids=sorted({m['parent_id'] for m in items});refs=sorted({f for p in pids for f in tables[str(p)]['seed_frames']})
        relevant={mask_key(m) for m in items}
        batches.append({'kind':'fine_mask_review','identity_merge_protocol':IDENTITY_MERGE_PROTOCOL,'inventory_sha':inventory['inventory_sha'],
            'review_frames':chosen,'reference_frames':refs,'masks':items,
            'parents':{str(p):{'entities':tables[str(p)]['entities'],
                'seed_labels':tables[str(p)]['labels'],
                **({'separate_pairs':tables[str(p)]['separate_pairs']} if tables[str(p)].get('separate_pairs') else {})} for p in pids},
            'source_constraints':{str(p):{k:v for k,v in drafts[str(p)].get('source_constraints',{}).items() if k in relevant} for p in pids},
            'context_labels':{k:v for p in pids for k,v in drafts[str(p)]['labels'].items()
                              if bykey[k]['frame_id'] in set(chosen+refs)}})
    return batches

def identity_merge_context(request,views):
    """Bind merge evidence to exact masks actually pictured, never text-only refs."""
    if request.get('identity_merge_protocol')!=IDENTITY_MERGE_PROTOCOL:return request
    if 'parents' in request:
        labels={k:e for p in request['parents'].values() for k,e in p.get('seed_labels',{}).items()}
        labels.update(request.get('context_labels',{}))
    else:labels=dict(request.get('seed_labels',{}))
    evidence={}
    for view in views:
        for m in view.get('mask_table',[]):
            key=mask_key(m)
            if key not in labels:continue
            evidence[key]={'parent_id':int(m['parent_id']),'frame_id':m['frame_id'],
                'mask_uid':m['mask_uid'],'entity_id':labels[key]}
    return {**request,'identity_merge_evidence':list(evidence.values())}


def validate_identity_merges(request,response):
    groups=response.get('identity_merges',[])
    if not isinstance(groups,list):raise ValueError('Identity merges must be a list')
    if not groups:return []
    if request.get('identity_merge_protocol')!=IDENTITY_MERGE_PROTOCOL:
        raise ValueError('Identity merge protocol was not requested')
    parents=request.get('parents',{str(request.get('parent_id')):{
        'entities':request.get('entities',[]),'separate_pairs':request.get('separate_pairs',[])}})
    evidence={(str(m['parent_id']),m['frame_id'],m['mask_uid'],m['entity_id'])
              for m in request.get('identity_merge_evidence',[])}
    shown=set(request.get('review_frames',[])+request.get('reference_frames',[]))
    seen=set();accepted=[]
    for group in groups:
        if not isinstance(group,dict) or set(group)!={'parent_id','members','keep_entity_id',
                'same_physical_object','separate_instances_ruled_out','reason','evidence_masks'}:
            raise ValueError('Invalid identity merge fields')
        pid=str(group['parent_id']);members=group['members']
        known={e['entity_id']:e for e in parents.get(pid,{}).get('entities',[])}
        if (not isinstance(members,list) or len(members)<2 or len(set(members))!=len(members)
                or not set(members)<=set(known) or group['keep_entity_id'] not in members
                or any((pid,e) in seen for e in members)):
            raise ValueError('Identity merge is unknown, overlapping or cross-parent')
        if (group['same_physical_object'] is not True
                or group['separate_instances_ruled_out'] is not True
                or not isinstance(group['reason'],str) or not group['reason'].strip()):
            raise ValueError('Identity merge lacks explicit physical confirmation')
        if len({known[e].get('disposition','indoor') for e in members})!=1:
            raise ValueError('Identity merge mixes indoor and outdoor tracks')
        for pair in parents[pid].get('separate_pairs',[]):
            if set(pair)<=set(members):raise ValueError('Identity merge contradicts explicit separation')
        support=group['evidence_masks'];found=set();frames=set();unique=set()
        if not isinstance(support,list):raise ValueError('Invalid merge mask evidence')
        for m in support:
            if not isinstance(m,dict) or set(m)!={'entity_id','frame_id','mask_uid'}:
                raise ValueError('Invalid merge mask evidence fields')
            token=(pid,m['frame_id'],m['mask_uid'],m['entity_id'])
            if (token not in evidence or token in unique or m['entity_id'] not in members
                    or m['frame_id'] not in shown):
                raise ValueError('Identity merge cites unseen or unrelated target')
            unique.add(token);found.add(m['entity_id']);frames.add(m['frame_id'])
        if found!=set(members) or len(frames)<2:
            raise ValueError('Identity merge requires every member and two displayed frames')
        seen.update((pid,e) for e in members);accepted.append(group)
    # Disposition changes in this response cannot be hidden by an identity merge.
    for group in accepted:
        marked={e['entity_id'] for e in response.get('outdoor_entities',[])
                if str(e['parent_id'])==str(group['parent_id'])}
        if marked&set(group['members']) and not set(group['members'])<=marked:
            raise ValueError('Identity merge conflicts with partial outdoor disposition')
    return accepted


def resolve_merge_decisions(groups):
    """Overlapping nonidentical groups abstain; never infer transitive unions."""
    unique={}
    for group in groups:
        key=(str(group['parent_id']),tuple(sorted(group['members'])))
        if key not in unique or group['keep_entity_id']<unique[key]['keep_entity_id']:
            unique[key]=group
    blocked=set();keys=list(unique)
    for n,a in enumerate(keys):
        for b in keys[n+1:]:
            if a[0]==b[0] and set(a[1])&set(b[1]):blocked.update((a,b))
    return [unique[k] for k in sorted(unique) if k not in blocked]


def apply_identity_merges(tables,drafts,groups):
    """Map whole validated same-parent groups, keeping stable representative IDs."""
    import copy
    groups=resolve_merge_decisions(groups);ts=copy.deepcopy(tables);ds=copy.deepcopy(drafts)
    aliases={}
    for group in groups:
        p=str(group['parent_id']);known={e['entity_id']:e for e in ts[p]['entities']}
        if not set(group['members'])<=set(known):raise ValueError('Merge member absent from identity table')
        if len({known[e].get('disposition','indoor') for e in group['members']})!=1:
            raise ValueError('Identity merge crosses disposition')
        if group['keep_entity_id'] not in group['members']:
            raise ValueError('Merge representative absent from members')
        for pair in ts[p].get('separate_pairs',[]):
            if set(pair)<=set(group['members']):
                raise ValueError('Identity merge contradicts explicit separation')
        for e in group['members']:aliases[e]=group['keep_entity_id']
    for p,table in ts.items():
        old=[e['entity_id'] for e in table['entities']]
        if not any(e in aliases for e in old):continue
        table['entities']=[e for e in table['entities'] if aliases.get(e['entity_id'],e['entity_id'])==e['entity_id']]
        table['labels']={k:aliases.get(e,e) for k,e in table['labels'].items()}
        if table.get('separate_pairs'):
            table['separate_pairs']=[list(pair) for pair in sorted({
                tuple(sorted(aliases.get(e,e) for e in pair)) for pair in table['separate_pairs']})]
        for entity in table['entities']:
            merged=[e for e in tables[p]['entities']
                    if aliases.get(e['entity_id'],e['entity_id'])==entity['entity_id']]
            for field in ('evidence_frame_ids',):
                if any(field in e for e in merged):
                    entity[field]=sorted({f for e in merged for f in e.get(field,[])})
        d=ds[p];d['labels']={k:aliases.get(e,e) for k,e in d['labels'].items()}
        active=[e['entity_id'] for e in table['entities']]
        for field in ('confidence','audit'):
            for c in d.get(field,{}).values():
                if not isinstance(c,dict):continue
                for k in ('entity_id','appearance_winner_entity','direct_anchor_entity','joint_winner_entity'):
                    if k in c:c[k]=aliases.get(c[k],c[k])
                for k in ('identity_scores','distances_m','appearance','score',
                          'median_seed_distances_m','relative_proximity','spatial_support','spatial_competition'):
                    if k not in c or not isinstance(c[k],list) or len(c[k])!=len(old):continue
                    values=[]
                    for e in active:
                        candidates=[v for eid,v in zip(old,c[k]) if aliases.get(eid,eid)==e and v is not None]
                        values.append((sum(candidates) if k=='identity_scores' else
                            min(candidates) if 'distance' in k else max(candidates)) if candidates else None)
                    c[k]=values
        if 'candidates' in d:d['candidates']={k:sorted({aliases.get(e,e) for e in v}) for k,v in d['candidates'].items()}
        for c in d.get('source_constraints',{}).values():
            if 'must_agree_with_seed_entities' in c:c['must_agree_with_seed_entities']=sorted({aliases.get(e,e) for e in c['must_agree_with_seed_entities']})
        if isinstance(d.get('audit'),dict) and 'fixed_K' in d['audit']:
            d['audit']['fixed_K']=len(active)
    return ts,ds,aliases


def validate_review(request,response):
    if not {'request_sha','assignments'}<=set(response) or set(response)-{'request_sha','assignments','outdoor_entities','outdoor_masks','identity_merges'} or response['request_sha']!=request['request_sha']:raise ValueError('Review binding/schema mismatch')
    merges=validate_identity_merges(request,response)
    aliases={e:g['keep_entity_id'] for g in merges for e in g['members']}
    canonical=lambda e:aliases.get(e,e)
    expected={mask_key(m):m for m in request['masks']};found={}
    for a in response['assignments']:
        if set(a)!={'parent_id','frame_id','mask_uid','entity_id','evidence_frame_ids'}:raise ValueError('Invalid review row')
        key=mask_key(a)
        if key not in expected or key in found or a['entity_id'] not in expected[key]['candidates']:raise ValueError('Review duplicate/unknown key or forbidden identity')
        if not isinstance(a['evidence_frame_ids'],list) or not a['evidence_frame_ids'] or not set(a['evidence_frame_ids'])<=set(request['review_frames']+request['reference_frames']):raise ValueError('Review references unseen evidence')
        found[key]=a['entity_id']
    if set(found)!=set(expected):raise ValueError('Review did not cover every requested mask')
    for constraints in request.get('source_constraints',{}).values():
        for key,c in constraints.items():
            if key not in found:continue
            seeds=c.get('must_agree_with_seed_entities',[])
            if any(canonical(found[key])!=canonical(eid) for eid in seeds):raise ValueError('Review contradicts protected measured seed')
            for other in c.get('must_agree_with_mask_keys',[]):
                other_label=found.get(other,request.get('context_labels',{}).get(other))
                if other_label is None or canonical(found[key])!=canonical(other_label):raise ValueError('Review source-equality inconsistency')
    validate_review_outdoors(request,response,found)
    return found


def validate_review_outdoors(request,response,labels):
    seen=set();expected={mask_key(m):m for m in request['masks']}
    if not isinstance(response.get('outdoor_masks',[]),list):raise ValueError('Invalid outdoor mask evidence')
    for m in response.get('outdoor_masks',[]):
        if set(m)!={'parent_id','frame_id','mask_uid','disposition_reason','evidence_frame_ids'}:raise ValueError('Invalid outdoor mask fields')
        k=mask_key(m);frames=m['evidence_frame_ids']
        if k not in expected or k in seen:raise ValueError('Outdoor mask duplicate/unknown/cross-parent')
        seen.add(k)
        if not isinstance(m['disposition_reason'],str) or not m['disposition_reason'].strip() or not isinstance(frames,list) or not frames or m['frame_id'] not in frames or not set(frames)<=set(request['review_frames']+request['reference_frames']):raise ValueError('Outdoor mask lacks displayed evidence')
    seen=set()
    if not isinstance(response.get('outdoor_entities',[]),list):raise ValueError('Invalid outdoor review evidence')
    for e in response.get('outdoor_entities',[]):
        if set(e)!={'parent_id','entity_id','disposition_reason','evidence_frame_ids'}:raise ValueError('Invalid outdoor review fields')
        p=str(e['parent_id']);eid=e['entity_id'];key=(p,eid)
        if p not in request['parents'] or key in seen or eid not in {v['entity_id'] for v in request['parents'][p]['entities']}:raise ValueError('Outdoor review names unknown identity')
        seen.add(key);frames=e['evidence_frame_ids']
        if not isinstance(e['disposition_reason'],str) or not e['disposition_reason'].strip() or not isinstance(frames,list) or not frames:raise ValueError('Outdoor review needs evidence')
        if not set(frames)<=set(request['review_frames']+request['reference_frames']):raise ValueError('Outdoor review cites unseen frame')
        context={**request['parents'][p].get('seed_labels',{}),**request.get('context_labels',{}),**labels}
        actual={json.loads(k)[1] for k,v in context.items() if v==eid and str(json.loads(k)[0])==p}
        if not set(frames)<=actual:raise ValueError('Outdoor review evidence lacks assigned target')


def apply_outdoor_review(tables,request,response):
    labels=validate_review(request,response)
    for m in response.get('outdoor_masks',[]):
        table=tables[str(m['parent_id'])];k=mask_key(m)
        table.setdefault('outdoor_masks',{})[k]=m
    for e in response.get('outdoor_entities',[]):
        table=tables[str(e['parent_id'])]
        identity=next(v for v in table['entities'] if v['entity_id']==e['entity_id'])
        identity.update(disposition='exclude_outdoor',disposition_reason=e['disposition_reason'],evidence_frame_ids=e['evidence_frame_ids'])
        # Evidence can come from supplemental views, retained separately from seed frames.
        table['outdoor_review_frames']=sorted(set(table.get('outdoor_review_frames',[]))|set(e['evidence_frame_ids']))
    return labels


def apply_review(drafts,request,response):
    labels=validate_review(request,response)
    # Validate entire transaction before any mutation.
    for key,eid in labels.items():
        pid=str(json.loads(key)[0]);draft=drafts[pid]
        if key in draft['seed_keys'] or key not in draft['review_keys']:raise ValueError('Review attempted protected/unrequested change')
    for key,eid in labels.items():
        pid=str(json.loads(key)[0]);drafts[pid]['labels'][key]=eid;drafts[pid]['review_keys'].remove(key)
    return drafts
