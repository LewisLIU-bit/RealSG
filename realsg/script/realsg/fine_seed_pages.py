"""Object-centric, frame-atomic evidence for joint fine seed identification."""
from __future__ import annotations
import json
from pathlib import Path
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from .amg_backtracking import mapped_masks
from .fine_mask_inventory import mask_key, validate_seed_response
from .gpt_vision import atomic_json
from .stage_evidence import asset

PROTOCOL = 'object_contact_sheets_surface_evidence'
QUALITIES = (None, 95, 90, 85, 80)
COLORS = [(0, 232, 255), (255, 97, 194), (255, 190, 36), (128, 248, 95)]


@lru_cache(maxsize=4)
def font(size):
    try:
        return ImageFont.truetype('DejaVuSans-Bold.ttf', size)
    except OSError:
        return ImageFont.load_default()


def fit(image, size, *, pixelated=False):
    scale = min(size[0] / image.width, size[1] / image.height)
    shape = tuple(max(1, round(d * scale)) for d in image.size)
    return image.resize(shape, Image.Resampling.NEAREST if pixelated and scale >= 1 else Image.Resampling.LANCZOS)


def tile(canvas, image, x, y, width, height):
    canvas.paste(image, (x + (width-image.width)//2, y + (height-image.height)//2))


def parent_evidence(inventory, targets):
    """Frame-local neighbours and exact same-contour measurements, never fine predictions.

    Count unique RGB pixels per parent, not depth samples, repeated proposals
    or all pixels in a crop. Equal class names do not imply equal parent IDs.
    """
    from collections import defaultdict
    ref = inventory.get('coarse_semantics')
    if not ref or not targets:
        return {}
    semantics = json.loads(Path(ref['path']).read_text())
    names = {int(pid):row['name'] for pid,row in semantics.items() if str(pid).isdigit()}
    frames = {m['frame_id'] for m in targets}
    requested = {(m['frame_id'],m['mask_uid']) for m in targets}
    visible = defaultdict(set)
    counts = defaultdict(dict)
    for record in inventory['masks']:
        fid = record['frame_id']
        if fid not in frames:
            continue
        pid = int(record['parent_id'])
        visible[fid].add(pid)
        key = (fid, record['mask_uid'])
        if key in requested:
            counts[key][pid] = record
    # No additional support reads for unshared contours.
    shared = {}
    for key, records in counts.items():
        if len(records) < 2:
            continue
        shared[key] = {}
        for pid, record in records.items():
            with np.load(record['support']['path'],allow_pickle=False) as data:
                shared[key][pid] = int(np.unique(data['pixel_index']).size)
    result = {}
    for target in targets:
        pid, fid = int(target['parent_id']), target['frame_id']
        context = result.setdefault((pid,fid), {
            'other_parents': {str(k):names[k] for k in sorted(visible[fid]-{pid})},
            'shared': {}})
        uid = target['mask_uid']
        pixels = shared.get((fid,uid))
        if pixels:
            context['shared'][uid] = {
                'here_px':pixels[pid],
                'elsewhere_px':{str(k):pixels[k] for k in sorted(pixels) if k!=pid}}
    return result


# Applies after physical-instance instructions, including in correction calls.
PARENT_RULE = """
FIXED PARENT BOUNDARY — priority over literal object recognition for indoor edge spill:
other_parents lists other coarse parent IDs and names measured in this frame, NOT
objects to add. shared links a target to the SAME original AMG mask in other parents.
here_px and elsewhere_px count measured RGB pixels per parent, not 3-D point counts.
These are context, not a partition of every image pixel. An absent entry proves nothing.
Coarse boundaries are frozen. You cannot move a target to another parent, merge it
with that parent's object, or create a local duplicate to compensate. If the object
is mainly supported elsewhere and only an incidental rim is inside THIS parent,
assign that rim to the existing local body it borders. Do not defer or start a new
identity for it, even if recognizable, repeated across views or magnified in a tile.
Example: in a radiator parent, if the armrest mask is mostly in the office-chair
parent, assign its tiny local edge to the radiator, NOT a new chair. Treat
an incidental wall sliver beside that radiator the same way. This is an ownership
convention, not a claim that the chair or wall physically belongs to the radiator.
Check all views: shared masks can genuinely span several objects. Never absorb on
pixel count, name or overlap alone. Preserve an independent small item with its own
local extent (even in one view), real contents and separate movable panels.
Retain explicit outdoor rules. Audit each proposed object:
if its ONLY evidence is incidental spill, move those targets to the local body and
omit the duplicate object. Other parent IDs are never valid answer IDs.
"""


def read_targets(records, rgb):
    h, w = rgb.shape[:2]
    targets = []
    with mapped_masks(records[0]['mask_source']['path']) as masks:
        if masks.shape[1:] != (h, w):
            raise ValueError('Seed mask/RGB coordinate mismatch')
        for record in records:
            with np.load(record['support']['path'], allow_pickle=False) as support:
                pixels = np.unique(support['pixel_index'].astype(np.int64))
                rows = support['source_rows']
            if not len(pixels) or pixels[0] < 0 or pixels[-1] >= h*w:
                raise ValueError('Invalid parent target pixels')
            if record['mask_source'] != records[0]['mask_source'] or not np.all(
                    masks[record['amg_index']].reshape(-1)[pixels]):
                raise ValueError('Seed target exceeds original mask')
            y, x = np.divmod(pixels, w)
            box = tuple(map(int, (x.min(), y.min(), x.max()+1, y.max()+1)))
            targets.append((box, pixels, rows, record))
    # Nearby pieces share a page, never a painted pixel or a label.
    return sorted(targets, key=lambda t: (t[0][1]//max(1,h//6), t[0][0], mask_key(t[3])))


def marked(rgb, hit, color):
    data = rgb.copy()
    data[hit] = .48 * data[hit] + .52 * np.array(color)
    data[hit & ~binary_erosion(hit)] = color
    return Image.fromarray(data)


def page(natural, overview, targets, fid, start, total, shared=None):
    # The unmarked native frame is sent separately. Each tile pairs a location
    # map with an enlarged exact target. Overlapping masks get separate tiles.
    w, h = natural.size
    canvas = Image.new('RGB', (1440, 330 + 208*((len(targets)+3)//4)), '#101924')
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 28), 'FRAME  '+fid, font=font(29), fill='white')
    draw.text((22, 86), f'TARGETS  {start} - {start+len(targets)-1}  /  {total}', font=font(23), fill='#9edcff')
    draw.text((22, 154), 'RGB     /     PARENT SUPPORT', font=font(19), fill='white')
    draw.text((22, 201), 'Box: location only', font=font(19), fill='#c3d3e5')
    draw.text((22, 231), 'Tint: measured pixels', font=font(19), fill='#c3d3e5')
    for i, image in enumerate((natural, overview)):
        tile(canvas, fit(image,(508,304),pixelated=bool(i)), 374+i*524, 10, 508, 304)
    thumb = fit(natural, (126, 156))
    for i, (box, pixels, _, record) in enumerate(targets):
        x, y = 8+356*(i%4), 324+208*(i//4)
        color = COLORS[i%4]
        draw.rectangle((x,y,x+347,y+199), fill='#223244')
        draw.text((x+10,y+3), f'{start+i:02d}', fill=color, font=font(25))
        draw.text((x+68,y+8), f'{len(pixels)} px', fill='#d4e0ed', font=font(16))
        split = (shared or {}).get(record['mask_uid'])
        if split:
            other, count = max(split['elsewhere_px'].items(), key=lambda kv:kv[1])
            note = f'P{other}: {count}px'
            draw.text((x+338,y+8), note, fill='#ffd591', font=font(15), anchor='ra')
        a,b,c,d = box
        pad = max(5, round(max(c-a,d-b)*.16))
        left,top,right,bottom = max(0,a-pad),max(0,b-pad),min(w,c+pad),min(h,d+pad)
        locate = thumb.copy()
        rect = (int(a*thumb.width/w),int(b*thumb.height/h),int((c-1)*thumb.width/w),int((d-1)*thumb.height/h))
        u,v,s,t = rect
        marker = ImageDraw.Draw(locate)
        marker.rectangle((u-2,v-2,s+2,t+2),outline='black',width=2)
        marker.rectangle((u-1,v-1,s+1,t+1),outline=color,width=2)
        tile(canvas, locate, x+6,y+38,126,156)
        hit = np.zeros((bottom-top,right-left),bool)
        py,px = np.divmod(pixels,w)
        hit[py-top,px-left] = True
        crop = np.asarray(natural.crop((left,top,right,bottom)))
        if crop.shape[1] > 204 or crop.shape[0] > 156:
            # Downsampling an already tinted image could erase sparse measured pixels.
            resized = fit(Image.fromarray(crop),(204,156))
            yy,xx = np.nonzero(hit)
            projected = np.zeros((resized.height,resized.width),bool)
            projected[yy*resized.height//hit.shape[0],xx*resized.width//hit.shape[1]] = True
            zoom = marked(np.asarray(resized),projected,color)
        else:
            zoom = fit(marked(crop,hit,color),(204,156),pixelated=True)
        tile(canvas,zoom,x+138,y+38,204,156)
    return canvas


def sibling_hints(inventory, fid, labels):
    """Filter to the displayed same-parent subset. Never leak hidden reference IDs."""
    return [[labels[a], labels[b], together, apart, unknown]
            for a, b, together, apart, unknown in inventory['frames'][fid].get('sibling_votes', [])
            if a in labels and b in labels]


def review_sibling_hints(inventory, records):
    displayed = {}
    for record in records:
        key = int(record['parent_id']), record['frame_id']
        uid = record['mask_uid']
        displayed.setdefault(key, {})[uid] = uid
    result = []
    for (pid, fid), labels in sorted(displayed.items()):
        pairs = sibling_hints(inventory, fid, labels)
        if pairs:
            result.append(dict(parent_id=pid, frame_id=fid, pairs=pairs))
    return result


SIBLING_RULE = """
sibling_votes are [target A, target B, together, apart, unknown] for two pieces
cut from one mask in the same frame. Counts are other camera positions where
both regions were visible: one mask covered both, distinct masks separated them,
or neither was clear. These are observations, NOT identity constraints. Check RGB,
seams and function: reunite fragments of one panel, but keep separate drawers
or doors distinct even if originally joined. A texture edge alone is not an object.
Missing votes give no evidence. Never override must_agree or frozen parents.
"""


def render_view(inventory, fid, records, out, ownership=None):
    ref = inventory['frames'][fid]['rgb']
    with Image.open(ref['path']) as im:
        natural = im.convert('RGB')
    rgb = np.asarray(natural)
    targets = read_targets(records, rgb)
    hit = np.zeros(rgb.shape[:2], bool)
    table = []
    for n, (box,pixels,_,record) in enumerate(targets,1):
        hit.flat[pixels] = True
        table.append(dict(parent_id=record['parent_id'], frame_id=fid, mask_uid=record['mask_uid'],
                          display_label=n, pixel_count=len(pixels), bbox_xyxy=list(box)))
    overview = marked(rgb, hit, COLORS[0])
    images = [ref]
    for offset in range(0,len(targets),32):
        sheet = page(natural,overview,targets[offset:offset+32],fid,offset+1,len(targets),
                     (ownership or {}).get('shared'))
        path = out / f'{fid}_{offset//32:02d}.png'
        sheet.save(path, compress_level=4)
        images.append(asset(path))
    view = dict(frame_id=fid, rgb=ref['path'], bbox_xyxy=[0,0,*natural.size], images=images, mask_table=table)
    votes = sibling_hints(inventory, fid, {m['mask_uid']:m['display_label'] for m in table})
    if votes:
        view['sibling_votes'] = votes
    if ownership:
        view['other_parents'] = ownership['other_parents']
        view['shared'] = {str(t['display_label']):ownership['shared'][t['mask_uid']]
                          for t in table if t['mask_uid'] in ownership['shared']}
    return view, np.unique(np.concatenate([t[2] for t in targets]))


PROMPT = """Identify physical objects WITHIN this final coarse parent, jointly across all frames.
Each frame has an unmarked full-resolution RGB first, then one or more numbered sheets.
The cyan overview is the union of measured targets, not one object. For each numbered
cell the left box only locates the crop. ONLY tinted pixels on the right are the target.
Numbers restart per frame; colors are reused and NEVER indicate identity. px is native
pixel count, not object size. Zoom adds no evidence. Use the RGB to see true appearance.
surface_pairs are [[frame,target],[frame,target],mutual_3D_coverage]. Check these
against the full photos first. They suggest the same physical surface, not necessarily
the whole object. Do not renumber repeated parts when the first one leaves view:
use the complete stack, seams and hardware to identify each drawer across views.
Absence of a pair says nothing. Keep distinct small items even in a single view.
inside_hint lists [small target, larger target] in the SAME frame sharing at least
95% of the smaller target's raw samples. If RGB confirms a pull and its single
mounting panel, check that both have the SAME panel ID before returning. This is
NOT must_agree: overlap alone proves nothing; a broad mask can span several panels.
Group by object, not mask: collect ALL fragments belonging to one item under one entry,
even across frames or disconnected regions. A chair includes its legs, back and seat;
a laptop includes screen and base. Separate movable contents, individual cabinet doors,
drawers and door leaves. Keep fitted cushions with their sofa. Absorb negligible
neighboring edge spill into the dominant parent body, not real small objects.
Do not invent identities for context, patches or hidden objects.
Track clearly exterior surfaces seen through openings separately as exclude_outdoor even
for tiny fragments. Windows, glazing, indoor plants and curtains themselves stay indoor.
For mixed targets spanning different objects or genuinely insufficient evidence, use
deferred instead of guessing an identity. Never defer merely because a target is small.
Each [frame_id, [target numbers]] group uses the exact frame string and integers.
Cover each listed number exactly once across objects and deferred. Every object needs
measured support. must_agree pairs in each frame are near duplicates: keep together.
Return ONLY JSON. Array order defines stable object IDs; no output mask IDs or paths.
Example structure (replace all values):
{"request_sha":"...","objects":[{"name":"chair","description":"by shelf",
"disposition":"indoor","disposition_reason":"on room floor",
"masks":[["000001",[1,3]],["000012",[2]]]}],"deferred":[["000001",[2]]]}
If retrying, correct the validation error and return the entire answer with the current SHA.
"""


def surface_pairs(records, points, load_rows, min_rows=16, radius=.015, min_cover=.65):
    """Mutual-best, bidirectional 3-D surface matches between two seed views.

    Never chain the pairs or infer negative evidence from missing observations.
    This is a hint for visual verification, not a fixed ID or a seed admission test.
    """
    from scipy.spatial import cKDTree
    if len({int(m['parent_id']) for m in records}) > 1:
        raise ValueError('Seed surface hints cross coarse parents')
    clouds, trees, boxes = {}, {}, {}
    for record in records:
        key = mask_key(record)
        rows = load_rows(record)
        if len(rows) < min_rows:
            continue
        xyz = points[rows]
        trees[key] = cKDTree(xyz)
        boxes[key] = (xyz.min(0), xyz.max(0))
        clouds[key] = xyz[np.linspace(0,len(rows)-1,min(len(rows),192),dtype=int)]
    best = {}
    pairs = []
    for i, a in enumerate(records):
        ka = mask_key(a)
        if ka not in clouds:
            continue
        for b in records[:i]:
            if a['frame_id'] == b['frame_id']:
                continue
            kb = mask_key(b)
            if kb not in clouds:
                continue
            lo, hi = boxes[ka]
            other_lo, other_hi = boxes[kb]
            if np.any(lo > other_hi + radius) or np.any(other_lo > hi + radius):
                continue
            def coverage(src,dst):
                d = trees[dst].query(clouds[src],distance_upper_bound=radius)[0]
                return np.isfinite(d).mean()
            fraction = min(coverage(ka,kb),coverage(kb,ka))
            if fraction < min_cover:
                continue
            key_a, key_b = (ka,b['frame_id']), (kb,a['frame_id'])
            pairs.append((key_a,key_b,fraction))
            for key,peer in ((key_a,kb),(key_b,ka)):
                best[key] = max(best.get(key,(-1,'')), (fraction,peer))
    return [(a[0],b[0],round(float(score),3)) for a,b,score in pairs
            if best[a] == (score,b[0]) and best[b] == (score,a[0])]


def display_pairs(views, pairs):
    by_key = {mask_key(m):[m['frame_id'],m['display_label']]
              for view in views for m in view['mask_table']}
    return [[by_key[a],by_key[b],score] for a,b,score in pairs if a in by_key and b in by_key]


def public_text(request):
    from .fine_mask_review import INSTANCE_CHECK
    frames = []
    for view in request['views']:
        fid = view['frame_id']
        ids = {m['mask_uid']:m['display_label'] for m in view['mask_table']}
        pairs, inside = [], []
        for pair in request['same_frame_raw_overlap']:
            if pair['frame_id'] != fid:
                continue
            u,v = (ids[k] for k in pair['mask_uids'])
            if pair['must_agree']:
                pairs.append([u,v])
                continue
            # One-way containment is a visual hint, not raw equivalence.
            a,b = pair['raw_counts']
            if max(a,b) >= 2*min(a,b) and pair['shared_raw_count'] >= .95*min(a,b):
                inside.append([u,v] if a < b else [v,u])
        frames.append(dict(frame_id=fid, targets_1_through=len(ids), must_agree=pairs, inside_hint=inside,
                           other_parents=view.get('other_parents',{}),shared=view.get('shared',{})))
        if view.get('sibling_votes'):
            frames[-1]['sibling_votes'] = view['sibling_votes']
    sibling_rule = SIBLING_RULE if any('sibling_votes' in frame for frame in frames) else ''
    data = dict(request_sha=request['request_sha'], parent_id=request['parent_id'],
                coarse_parent=request['coarse_parent'], frames=frames)
    data['surface_pairs'] = request.get('surface_pairs', [])
    if 'validation_error' in request:
        data.update(validation_error=request['validation_error'][:512], retry=request['correction_number'])
    return (PROMPT + INSTANCE_CHECK + PARENT_RULE + sibling_rule +
            'In each frame shared is keyed by the displayed target number. The amber '
            'P-number on a tile shows the largest other contribution, not the answer.\n' +
            json.dumps(data, separators=(',',':')))


def normalize(request, response):
    if not isinstance(response,dict) or set(response) != {'request_sha','objects','deferred'}:
        raise ValueError('Expected request_sha, objects and deferred')
    if response['request_sha'] != request['request_sha'] or not isinstance(response['objects'],list):
        raise ValueError('Invalid seed binding or objects array')
    lookup = {(m['frame_id'],m['display_label']):m for v in request['views'] for m in v['mask_table']}
    entities, assignments, deferred = [], [], []
    owners = {}

    def consume(groups, eid):
        if not isinstance(groups,list):
            raise ValueError('Expected a list of [frame_id, [numbers]] groups')
        frames = set()
        for group in groups:
            if not isinstance(group,list) or len(group)!=2 or not isinstance(group[0],str):
                raise ValueError('Invalid frame group')
            fid, numbers = group
            if not isinstance(numbers,list) or not numbers:
                raise ValueError('Missing target numbers for '+fid)
            frames.add(fid)
            for number in numbers:
                if type(number) is not int or (fid,number) not in lookup:
                    raise ValueError(f'Unknown target {fid}:{number}')
                m = lookup[fid,number]
                key = (fid,m['mask_uid'])
                if key in owners:
                    raise ValueError(f'Duplicate target {fid}:{number}')
                owners[key] = eid
                if eid is None:
                    deferred.append(mask_key(m))
                else:
                    assignments.append(dict(frame_id=fid, mask_uid=m['mask_uid'], entity_id=eid))
        return sorted(frames)

    for n,obj in enumerate(response['objects'],1):
        if not isinstance(obj,dict) or set(obj)!={'name','description','disposition','disposition_reason','masks'}:
            raise ValueError('Invalid object fields')
        eid = f"p{request['parent_id']}:e{n:02d}"
        frames = consume(obj['masks'], eid)
        entities.append({**{k:v for k,v in obj.items() if k!='masks'},
                         'entity_id':eid, 'evidence_frame_ids':frames})
    consume(response['deferred'], None)
    missing = [f'{fid}:{n}' for (fid,n),m in lookup.items() if (fid,m['mask_uid']) not in owners]
    if missing:
        raise ValueError('Missing targets: '+', '.join(missing[:20]))
    for pair in request['same_frame_raw_overlap']:
        if pair['must_agree'] and len({owners[pair['frame_id'],uid] for uid in pair['mask_uids']})!=1:
            raise ValueError('Keep near duplicates together in frame '+pair['frame_id'])
    return dict(request_sha=response['request_sha'],entities=entities,assignments=assignments,deferred=deferred)


def validate(request, response):
    deferred = set(response['deferred'])
    if len(deferred)!=len(response['deferred']) or not deferred <= {mask_key(m) for m in request['masks']}:
        raise ValueError('Invalid deferred mask keys')
    anchors = [m for m in request['masks'] if mask_key(m) not in deferred]
    return validate_seed_response({**request,'masks':anchors},
                                  {k:v for k,v in response.items() if k!='deferred'})


def body_bound(images, text):
    # JSON-escaped text, per-image data URL/metadata, model and envelope allowance.
    return len(json.dumps(text).encode()) + 16384 + sum(4*((r['bytes']+2)//3)+256 for r in images)


def encode(ref, quality, folder):
    if quality is None:
        return ref
    dst = folder / f"{ref['sha256']}_q{quality}.jpg"
    with Image.open(ref['path']) as im:
        buf = BytesIO()
        im.convert('RGB').save(buf,format='JPEG',quality=quality,subsampling=0,optimize=True)
    if buf.tell() >= ref['bytes']:
        return ref
    dst.write_bytes(buf.getvalue())
    return asset(dst)


def least_useful(frames, supports, quality):
    # Recompute marginal loss after every removal; never discard the initial anchor.
    unique, counts = np.unique(np.concatenate([supports[f] for f in frames]), return_counts=True)
    def score(fid):
        hits = counts[np.searchsorted(unique, supports[fid])]
        loss = np.count_nonzero(hits==1) + .5*np.count_nonzero(hits==2)
        return loss*quality[fid], quality[fid], -frames.index(fid)
    return min(frames[1:], key=score)


def plan(inventory, parent_id, selection, context, out, maximum):
    from .fine_mask_review import OUTDOOR_DISPOSITION_PROTOCOL, seed_raw_overlap
    images_dir = out/'images'
    images_dir.mkdir(parents=True,exist_ok=True)
    frames = list(selection['frames'])
    records = [m for m in inventory['masks'] if int(m['parent_id'])==int(parent_id) and m['frame_id'] in frames]
    overlap = seed_raw_overlap(records)
    from .fine_mask_inventory import rows_of
    with np.load(inventory['source_geometry']['path'], allow_pickle=False) as source:
        pairs = surface_pairs(records, source['points'], rows_of)
    ownership = parent_evidence(inventory,records)
    views, supports, encoded = {}, {}, {}
    for fid in frames:
        views[fid],supports[fid] = render_view(inventory,fid,[m for m in records if m['frame_id']==fid],
                                                images_dir,ownership.get((int(parent_id),fid)))
    dropped = []
    while frames:
        selected = [views[f] for f in frames]
        request = dict(kind='fine_seed_identities',parent_id=int(parent_id),inventory_sha=inventory['inventory_sha'],
                       seed_frames=list(frames), coarse_parent=context,display_protocol=PROTOCOL,
                       surface_pairs=display_pairs(selected,pairs),
                       outdoor_disposition_protocol=OUTDOOR_DISPOSITION_PROTOCOL,
                       views=[{k:v for k,v in view.items() if k!='images'} for view in selected],
                       masks=[m for m in records if m['frame_id'] in frames],
                       same_frame_raw_overlap=[p for p in overlap if p['frame_id'] in frames])
        # Reserve enough escaped bytes for the bounded correction diagnostic.
        text = public_text({**request,'request_sha':'0'*64})
        originals = [ref for v in selected for ref in v['images']]
        native_paths = {v['rgb'] for v in selected}
        for q in QUALITIES:
            images = []
            for ref in originals:
                key = (ref['path'],q)
                if key not in encoded:
                    encoded[key] = encode(ref,q,images_dir)
                images.append(encoded[key])
            # Spend any headroom restoring original RGB pixels before marked pages.
            bound = body_bound(images,text)+8192
            if q is not None and bound <= maximum:
                for i,ref in enumerate(originals):
                    if ref['path'] not in native_paths:
                        continue
                    delta = body_bound([ref],'') - body_bound([images[i]],'')
                    if bound + delta <= maximum:
                        images[i] = ref
                        bound += delta
            if bound <= maximum:
                receipt = dict(maximum_body_bytes=maximum,jpeg_quality=q,dimensions_preserved=True,
                               image_count=len(images),lossy_transport=images!=originals,
                               original_sha256=[r['sha256'] for r in originals],
                               all_views_preserved=not dropped, dropped_frames=dropped,
                               original_rgb_count=sum(r==src and src['path'] in native_paths
                                                      for r,src in zip(images,originals)))
                request['seed_transport'] = receipt
                atomic_json(out/'view_selection.json', {**selection, 'sent_frames':frames,
                    'sent_covered_points':len(np.unique(np.concatenate([supports[f] for f in frames]))),
                    'transport':receipt, 'reserved_body_bytes':bound})
                used = {r['path'] for r in images}
                for (source,quality),ref in encoded.items():
                    if quality and ref['path'] != source and ref['path'] not in used:
                        Path(ref['path']).unlink(missing_ok=True)
                return request, images, selected
        if len(frames)==1:
            raise ValueError(f'Anchor {frames[0]} alone needs {bound} bytes including reserves at JPEG 80; '
                             f'increase --seed-max-mib (limit {maximum} bytes); no request sent')
        remove = least_useful(frames,supports,selection['selected_quality'])
        dropped.append(remove)
        frames.remove(remove)
    raise ValueError('No seed frames for supported parent')


def request_objects(inventory,parent_id,settings,out,selection,context,maximum):
    from .fine_mask_review import request_json, FineResponseInvalid, MAXIMUM_SEED_CORRECTIONS
    base,images,views = plan(inventory,parent_id,selection,context,out,maximum)
    history, current = [], base
    for attempt in range(MAXIMUM_SEED_CORRECTIONS+1):
        folder = out if not attempt else out/'corrections'/str(attempt)
        try:
            req,res,obs = request_json(settings,current,PROMPT,images,views,folder,validate,normalize)
        except FineResponseInvalid as exc:
            history.extend(exc.observations)
            if attempt==MAXIMUM_SEED_CORRECTIONS:
                raise ValueError(f'SEED_CORRECTION_EXHAUSTED: {folder}; {exc}') from exc
            current = {**base,'kind':'fine_seed_correction','correction_number':attempt+1,
                       'previous_call':exc.call_ref,'validation_error':str(exc)}
            continue
        return dict(parent_id=int(parent_id),seed_frames=req['seed_frames'],entities=res['entities'],
                    labels=validate(req,res),deferred=res['deferred'],request_sha=req['request_sha'],
                    observations=history+obs)
