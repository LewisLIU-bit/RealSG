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
MAXIMUM_SEED_PATCH_RESTART_RETRIES = 2
MAXIMUM_SEED_PATCH_RETRIES = 6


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


def millimetres(xyz):
    return np.rint(np.asarray(xyz, dtype=np.float64) * 1000).astype(np.int64).tolist()


def observed_geometry(points, rows, pose):
    """Summarize only the displayed, parent-clipped support, not the entire AMG mask."""
    if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or not len(rows)
            or rows.min() < 0 or rows.max() >= len(points)):
        raise ValueError('Invalid seed geometry support')
    xyz = points[rows].astype(np.float64, copy=False)
    if xyz.shape != (len(rows), 3) or not np.isfinite(xyz).all():
        raise ValueError('Invalid seed world coordinates')
    low, median, high = np.percentile(xyz, [5, 50, 95], axis=0)
    depth = (xyz - pose[:3, 3]) @ pose[:3, 2]
    return dict(median=millimetres(median), p05=millimetres(low), p95=millimetres(high),
                points=len(rows), depth=millimetres(np.median(depth)))


def render_view(inventory, fid, records, out, ownership=None, *, points):
    ref = inventory['frames'][fid]['rgb']
    with Image.open(ref['path']) as im:
        natural = im.convert('RGB')
    rgb = np.asarray(natural)
    targets = read_targets(records, rgb)
    pose = np.loadtxt(inventory['frames'][fid]['pose']['path'])
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('Invalid seed camera pose')
    camera = dict(position_mm=millimetres(pose[:3, 3]), right=pose[:3, 0].round(4).tolist(),
                  forward=pose[:3, 2].round(4).tolist())
    hit = np.zeros(rgb.shape[:2], bool)
    table = []
    for n, (box,pixels,rows,record) in enumerate(targets,1):
        hit.flat[pixels] = True
        table.append(dict(parent_id=record['parent_id'], frame_id=fid, mask_uid=record['mask_uid'],
                          display_label=n, pixel_count=len(pixels), bbox_xyxy=list(box),
                          geometry_mm=observed_geometry(points, rows, pose)))
    overview = marked(rgb, hit, COLORS[0])
    images = [ref]
    for offset in range(0,len(targets),32):
        sheet = page(natural,overview,targets[offset:offset+32],fid,offset+1,len(targets),
                     (ownership or {}).get('shared'))
        path = out / f'{fid}_{offset//32:02d}.png'
        sheet.save(path, compress_level=4)
        images.append(asset(path))
    view = dict(frame_id=fid, rgb=ref['path'], bbox_xyxy=[0,0,*natural.size], images=images, mask_table=table, camera=camera)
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
Each frame has geometry_mm rows [target number, median XYZ, p05 XYZ, p95 XYZ,
point count, median camera depth]. All positions use ONE world coordinate system
in millimetres (1000 mm = 1 m), not crop coordinates. camera.position_mm uses the
same axes; right and forward are unit directions. Depth is along that camera's
forward axis, NOT world Z. Compare world positions across frames, not depths.
The XYZ values are per-axis percentiles of the measured points on the tinted
part only. p05 to p95 describes visible extent, NOT full size. Sparse observations
and occlusion can shift the median; close or overlapping boxes do not prove identity.
Before returning, check the most widely separated observations of EACH proposed
ID against its plausible physical size, RGB landmarks and visible extent. Could
these really be parts of the same item? Do not assign a large distant surface to
a compact item just because their colors match. Distant fragments of a long object
can still belong together. Never split on distance alone. If a target is mixed
or the conflict cannot be resolved, use deferred rather than force it into an ID.
surface_pairs are [[frame,target],[frame,target],mutual_3D_coverage]. Check these
against the full photos first. They suggest the same physical surface, not necessarily
the whole object. Do not renumber repeated parts when the first one leaves view:
use the complete stack, seams and hardware to identify each drawer across views.
Absence of a pair says nothing. Keep distinct small items even in a single view.
inside_hint lists [small target, larger target] in the SAME frame sharing at least
95% of the smaller target's raw samples. If RGB confirms a pull and its single
mounting panel, check that both have the SAME panel ID before returning. This is
NOT must_agree: overlap alone proves nothing; a broad mask can span several panels.
Identify as many distinct items as the evidence supports, including those that exist separately, serve an independent function, or can be moved or operated independently, without stopping at whole pieces of furniture or needlessly splitting every component into its own object.
Group by object, not mask: collect ALL fragments belonging to one item under one entry,
even across frames or disconnected regions. A chair includes its legs, back and seat;
a laptop includes screen and base. Separate movable contents, individual cabinet doors,
drawers and door leaves. Keep fitted cushions with their sofa. Absorb negligible
neighboring edge spill into the dominant parent body, not real small objects.
BED AND PILLOW RULE: a bed can be one coarse parent while each loose pillow remains a
separate fine object. When seams, gaps, contours, separate support, or stable positions
show multiple pillows, give every pillow its own entity_id. Do not merge distinct
visible pillows into one "pillows" identity or into the bed just because they match in
fabric, color, size, or touch. Compare all views to keep each pillow identity stable.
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
ARCHITECTURAL SURFACE NAMING:
If a target is a continuous wall, floor, or ceiling surface, name it exactly "wall",
"floor", or "ceiling", or use that exact word followed by " made of <material>".
Use names such as "floor made of wood" and "wall made of brick". Do not use
"wood floor", "paneled wall", "wall with window", "wall and window recess", or a
"with" form for these surfaces. Describe trim, recesses, and attached details in
the description. Keep independent objects such as "wall lamp", "floor lamp",
"ceiling fan", "wall mirror", and "wall clock" as object names.
If a target is essentially only a continuous floor, wall, or ceiling with no meaningful
movable object on it, identify that target directly as "floor", "wall", or "ceiling".
Do not defer a clear pure architectural surface as unknown or background.
"""


def surface_pairs(records, points, load_rows, min_rows=16, radius=.015, min_cover=.65):
    """Mutual-best, bidirectional 3-D surface matches between two seed views.

    Never chain the pairs or infer negative evidence from missing observations.
    This is a hint for visual verification, not a fixed ID or a seed admission test.
    """
    from scipy.spatial import cKDTree
    if len({int(m['parent_id']) for m in records}) > 1:
        raise ValueError('Seed surface hints cross coarse parents')
    clouds, trees = {}, {}
    keys, frames, lower, upper = [], [], [], []
    for record in records:
        rows = load_rows(record)
        if len(rows) < min_rows:
            continue
        key = mask_key(record)
        xyz = points[rows]
        trees[key] = cKDTree(xyz)
        keys.append(key)
        frames.append(record['frame_id'])
        lower.append(xyz.min(0))
        upper.append(xyz.max(0))
        clouds[key] = xyz[np.linspace(0,len(rows)-1,min(len(rows),192),dtype=int)]
    if len(keys) < 2:
        return []
    lower = np.asarray(lower)
    upper = np.asarray(upper) + radius
    frame_ids = np.asarray(frames, dtype=object)

    def coverage(src, dst):
        d = trees[dst].query(clouds[src], distance_upper_bound=radius)[0]
        return np.isfinite(d).mean()

    best = {}
    pairs = []
    for i, ka in enumerate(keys):
        # Test one row of bounding boxes at a time. flatnonzero preserves
        # original pair order, including the order of equal-score candidates.
        separate = (np.any(lower[i] > upper[:i], axis=1) |
                    np.any(lower[:i] > upper[i], axis=1))
        for j in np.flatnonzero((frame_ids[:i] != frames[i]) & ~separate):
            kb = keys[j]
            forward = coverage(ka, kb)
            if forward < min_cover:
                continue
            fraction = min(forward, coverage(kb, ka))
            if fraction < min_cover:
                continue
            key_a, key_b = (ka, frames[j]), (kb, frames[i])
            pairs.append((key_a,key_b,fraction))
            for key,peer in ((key_a,kb),(key_b,ka)):
                best[key] = max(best.get(key,(-1,'')), (fraction,peer))
    return [(a[0],b[0],round(float(score),3)) for a,b,score in pairs
            if best[a] == (score,b[0]) and best[b] == (score,a[0])]


def display_pairs(views, pairs):
    by_key = {mask_key(m):[m['frame_id'],m['display_label']]
              for view in views for m in view['mask_table']}
    return [[by_key[a],by_key[b],score] for a,b,score in pairs if a in by_key and b in by_key]


CLOUD_RULE = """
The LAST image is a fused spatial reference for this parent, not another frame.
It shows only the union of the listed targets' measured 3D points in source RGB,
not predicted labels. The three orthographic panels look from +Z, -Y and +X;
the oblique view is for context only. Each geometry_mm row ends with a THREE-DIGIT
XYZ grid address of its median, one digit per axis. For example, "724" is column
7 row 2 in XY, column 7 row 4 in XZ, and column 2 row 4 in YZ. Rows increase UP.
Use the other projections to check apparent overlaps. A cell is a locator, NOT an
ID. A median can fall in a gap; holes and occlusions do not prove objects differ.
"""


def cloud_sheet(points, colors, rows, path):
    """Three registered orthographic grids plus a natural-color oblique view."""
    xyz = points[rows].astype(np.float64) * 1000
    rgb = colors[rows]
    low, high = xyz.min(0), xyz.max(0)
    cell = max(1, int(np.ceil((high - low).max() / 9.5)))
    origin = np.floor((low + high) / 2 - 5 * cell).astype(np.int64)
    center = origin + 5 * cell
    canvas = Image.new('RGB', (1100, 1150), '#101923')
    draw = ImageDraw.Draw(canvas, 'RGBA')
    draw.text((22, 12), f'SEED CLOUD   /   {len(rows):,} points   /   grid cell = {cell} mm',
              fill='white', font=font(23))
    # The largest coordinate toward the viewer wins at each pixel.
    diagonal = np.array([[1,1,0], [-1,1,2], [1,-1,1]], dtype=float)
    diagonal /= np.linalg.norm(diagonal, axis=1, keepdims=True)
    axes = np.eye(3)
    panels = [('XY', axes), ('XZ', axes[[0,2,1]] * [[1],[1],[-1]]),
              ('YZ', axes[[1,2,0]]), ('Oblique  /  no grid', diagonal)]
    side = 460
    for i, (name, basis) in enumerate(panels):
        x, y = 64 + (i % 2)*550, 92 + (i // 2)*550
        draw.text((x, y-34), name, fill='#d7edf8', font=font(21))
        cloud = (xyz - center) @ basis.T
        scale = side / (10 * cell)
        if i == 3:
            cloud[:, :2] -= (cloud[:, :2].max(0) + cloud[:, :2].min(0)) / 2
            scale = (side-16) / max(1, np.ptp(cloud[:, :2], axis=0).max())
        uv = np.floor(cloud[:, :2] * [scale, -scale] + side / 2).astype(int)
        # Small point splats retain sparse regions without drawing connecting surfaces.
        z = np.full((side, side), -np.inf)
        pixels = np.empty((side, side, 3), dtype=np.uint8)
        pixels[:] = [33, 47, 60]
        for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
            u,v = (uv + [dx,dy]).clip(0,side-1).T
            np.maximum.at(z, (v,u), cloud[:,2])
            visible = z[v,u] == cloud[:,2]
            pixels[v[visible],u[visible]] = rgb[visible]
        canvas.paste(Image.fromarray(pixels), (x,y))
        if i == 3:
            continue
        step = side // 10
        for n in range(10):
            cx, cy = x+n*step, y+side-n*step
            draw.line((cx,y,cx,y+side), fill=(167,217,240,95))
            draw.line((x,cy,x+side,cy), fill=(167,217,240,95))
            draw.text((cx+step//2, y+15+side), name[0]+str(n), font=font(16), fill='white', anchor='mm')
            draw.text((x-24, cy-step//2), name[1]+str(n), font=font(16), fill='white', anchor='mm')
        draw.rectangle((x,y,x+side,y+side), outline='#adcbd9')
    canvas.save(path, compress_level=4)
    return dict(points=len(rows), origin_mm=origin.tolist(), cell_mm=cell), asset(path)


def grid_address(median, grid):
    digits = (np.asarray(median) - grid['origin_mm']) // grid['cell_mm']
    return ''.join(map(str, digits.clip(0, 9)))


CABINET_DOOR_CHECK = (
    'For rows of adjoining, similar-looking cabinet doors, use seams, hinges and handles '
    'across all views to count the distinct visible doors and give each one a stable ID '
    'without merging neighbors or counting any door twice.\n')


def public_text(request):
    from .fine_mask_review import INSTANCE_CHECK
    instance_check = INSTANCE_CHECK + (CABINET_DOOR_CHECK if request.get('cabinet_door_check') else '')
    grid = request.get('seed_cloud')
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
        frames[-1]['camera'] = view['camera']
        geometry = []
        for target in view['mask_table']:
            g = target['geometry_mm']
            geometry.append([target['display_label'], g['median'], g['p05'], g['p95'],
                             g['points'], g['depth']])
            if grid:
                geometry[-1].append(grid_address(g['median'], grid))
        frames[-1]['geometry_mm'] = geometry
        if view.get('sibling_votes'):
            frames[-1]['sibling_votes'] = view['sibling_votes']
    sibling_rule = SIBLING_RULE if any('sibling_votes' in frame for frame in frames) else ''
    data = dict(request_sha=request['request_sha'], parent_id=request['parent_id'],
                coarse_parent=request['coarse_parent'], frames=frames)
    if grid:
        data['seed_cloud'] = grid
    data['surface_pairs'] = request.get('surface_pairs', [])
    if 'validation_error' in request:
        data.update(validation_error=request['validation_error'][:512], retry=request['correction_number'])
    if 'seed_patch' in request:
        patch = request['seed_patch']
        data.update(pending=patch['pending'], locked_objects=patch['objects'],
                    locked_deferred=patch['deferred'])
        # Keep the original sheets and their addresses. Limit repeated geometry
        # to the disputed targets; the locked groups already give visual anchors.
        pending = {(f, n) for f, n in patch['pending']}
        for frame in frames:
            fid = frame['frame_id']
            frame['geometry_mm'] = [g for g in frame['geometry_mm'] if (fid, g[0]) in pending]
        data.pop('surface_pairs')
        return (PATCH_PROMPT + (CLOUD_RULE if grid else '') + instance_check + PARENT_RULE +
                sibling_rule + json.dumps(data, separators=(',', ':')))
    return (PROMPT + (CLOUD_RULE if grid else '') + instance_check + PARENT_RULE + sibling_rule +
            'In each frame shared is keyed by the displayed target number. The amber '
            'P-number on a tile shows the largest other contribution, not the answer.\n' +
            json.dumps(data, separators=(',',':')))


PATCH_PROMPT = """Repair ONLY pending [frame_id, target_number] entries within this parent.
Full RGB images and numbered sheets provide context. The tinted pixels on the right
are the target; numbers restart in each frame. Geometry rows give number, median
XYZ, p05, p95, point count and depth in mm, optionally a grid address.
The locked_objects list is numbered from 1 in array order. Its masks and
locked_deferred are read-only [frame_id,[target numbers]] groups. Keep each
must_agree pair together. Return exactly one row per pending entry, never repeat
locked targets. Choose an existing object by its 1-based index, or the string
"deferred" for mixed, ambiguous or unsupported targets. Do not invent a match.
For a clearly distinct new object, use the next index and append its metadata
to new_objects in order: name, description, disposition (indoor or exclude_outdoor)
and disposition_reason. Only explicitly exterior objects may be excluded.
Owner integers are one-based indices in the combined object list after appending
new_objects. If there are K locked_objects and N new_objects, valid integer owners
are exactly 1 through K+N. The first new object is K+1. Never emit an index larger
than K+N. If an owner is uncertain, use "deferred" instead of inventing an index.
Return ONLY JSON, with exact frame strings and integer target numbers. Example:
{"request_sha":"...","updates":[["000001",3,1],["000003",5,"deferred"]],"new_objects":[]}
"""


def _valid_object(obj):
    fields = {'name', 'description', 'disposition', 'disposition_reason'}
    return (isinstance(obj, dict) and set(obj) == fields
            and all(isinstance(obj[k], str) and obj[k].strip() for k in fields)
            and obj['disposition'] in ('indoor', 'exclude_outdoor')
            and obj['name'].lower() not in {'remain', 'unresolved', 'mixed', 'uncertain', 'unknown'})


def _canonical_patch_object(obj):
    """Accept the ordered four-field representation requested for patch replies.

    Patch prompts describe new-object metadata as four ordered values. Some
    valid model replies use that representation while older replies use the
    named-object form accepted by the original parser.
    """
    fields = ('name', 'description', 'disposition', 'disposition_reason')
    if isinstance(obj, list) and len(obj) == len(fields):
        obj = dict(zip(fields, obj))
    if not _valid_object(obj):
        raise ValueError('Invalid new seed object')
    return obj


def _seed_patch_retry_limit(out):
    """Allow two fresh semantic corrections after replaying prior receipts."""
    patches = Path(out) / 'patches'
    previous = []
    if patches.is_dir():
        for child in patches.iterdir():
            if child.is_dir() and child.name.isdigit():
                previous.append(int(child.name))
    if not previous:
        return 4
    return min(MAXIMUM_SEED_PATCH_RETRIES,
               max(previous) + MAXIMUM_SEED_PATCH_RESTART_RETRIES)


def _pending_targets(request, claims):
    """Detect conflicting owners even across a missing link in a must-agree chain."""
    address = {(m['frame_id'], m['mask_uid']): (m['frame_id'], m['display_label'])
               for view in request['views'] for m in view['mask_table']}
    neighbors = {key: set() for key in address.values()}
    for pair in request['same_frame_raw_overlap']:
        if pair['must_agree']:
            a, b = (address[pair['frame_id'], uid] for uid in pair['mask_uids'])
            neighbors[a].add(b)
            neighbors[b].add(a)
    pending = {key for key, ids in claims.items() if len(ids) != 1}
    seen = set()
    for key, links in neighbors.items():
        if not links or key in seen:
            continue
        component, stack = set(), [key]
        while stack:
            node = stack.pop()
            if node not in component:
                component.add(node)
                stack.extend(neighbors[node] - component)
        seen.update(component)
        if len({claims[k][0] for k in component if len(claims[k]) == 1}) > 1:
            pending.update(component)
    return pending


def _seed_patch(request, response):
    """Keep unambiguous claims from one bound reply, never from unrelated retries."""
    if (not isinstance(response, dict) or set(response) != {'request_sha','objects','deferred'}
            or response['request_sha'] != request['request_sha']
            or not isinstance(response['objects'], list)):
        return None
    claims = {(m['frame_id'], m['display_label']): []
              for view in request['views'] for m in view['mask_table']}
    objects = response['objects']
    for index, obj in enumerate(objects + [{'masks': response['deferred']}], 1):
        if not isinstance(obj, dict) or not isinstance(obj.get('masks'), list):
            return None
        if index <= len(objects) and not _valid_object({k:v for k,v in obj.items() if k!='masks'}):
            return None
        for group in obj['masks']:
            if (not isinstance(group,list) or len(group)!=2 or not isinstance(group[0],str)
                    or not isinstance(group[1],list) or not group[1]):
                return None
            for n in group[1]:
                key = (group[0], n)
                if type(n) is not int or key not in claims:
                    return None
                claims[key].append(index)
    pending = _pending_targets(request, claims)
    if 'seed_patch' in request:
        # An inconsistent new answer cannot reopen a previously locked target.
        pending.intersection_update(map(tuple, request['seed_patch']['pending']))
    if not pending:
        return None

    def locked(groups):
        return [[fid, keep] for fid, nums in groups
                if (keep := [n for n in nums if (fid,n) not in pending])]
    return {'pending': [list(k) for k in sorted(pending)],
            'objects': [{**obj, 'masks': locked(obj['masks'])} for obj in objects],
            'deferred': locked(response['deferred'])}


def _merge_patch(request, response, *, partial=False):
    from copy import deepcopy
    if (not isinstance(response, dict) or set(response) != {'request_sha','updates','new_objects'}
            or response['request_sha'] != request['request_sha']
            or not isinstance(response['updates'],list) or not isinstance(response['new_objects'],list)):
        raise ValueError('Invalid seed patch binding or schema')
    patch = deepcopy(request['seed_patch'])
    pending = set(map(tuple, patch['pending']))
    objects = patch['objects']
    for raw_obj in response['new_objects']:
        obj = _canonical_patch_object(raw_obj)
        objects.append({**obj, 'masks':[]})
    for row in response['updates']:
        if (not isinstance(row,list) or len(row)!=3 or not isinstance(row[0],str)
                or type(row[1]) is not int or tuple(row[:2]) not in pending):
            raise ValueError('Expected a pending address exactly once; locked targets cannot change')
        fid, n, owner = row
        if not partial:
            pending.remove((fid,n))
        if owner == 'deferred':
            groups = patch['deferred']
        elif type(owner) is int and 1 <= owner <= len(objects):
            groups = objects[owner-1]['masks']
        else:
            raise ValueError('Unknown seed patch owner')
        groups.append([fid,[n]])
    if pending and not partial:
        raise ValueError('Missing seed patch targets: '+str(sorted(pending)[:20]))
    # Reject ungrounded new IDs; keep original index slots until normalization.
    if any(not o['masks'] for o in objects[len(request['seed_patch']['objects']):]):
        raise ValueError('Unsupported new seed object')
    return {'request_sha': request['request_sha'], 'objects':objects,
            'deferred':patch['deferred']}


def _next_patch(request, response):
    previous = request.get('seed_patch')
    if previous is None:
        patch = _seed_patch(request, response)
        if patch is not None:
            return patch
        # No trustworthy partition (e.g. malformed JSON or wrong SHA). Never
        # infer owners or silently defer masks; use the same bounded update API.
        return dict(objects=[], deferred=[], pending=sorted(
            [m['frame_id'], m['display_label']] for v in request['views'] for m in v['mask_table']))
    try:
        merged = _merge_patch(request, response, partial=True)
    except ValueError:
        return previous
    patch = _seed_patch(request, merged)
    if patch is None or len(patch['pending']) >= len(previous['pending']):
        return previous
    # Only new, supported identities may become anchors. The prior ID slots
    # (including disputed, empty ones) always keep their original numbering.
    n = len(previous['objects'])
    patch['objects'][n:] = [o for o in patch['objects'][n:] if o['masks']]
    return patch


def normalize(request, response):
    if 'seed_patch' in request:
        response = _merge_patch(request, response)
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
        if 'seed_patch' in request and not frames:
            # Its only claims were disputed. Do not renumber other locked IDs.
            continue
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


def least_useful(frames, supports, quality, protected=1):
    # Recompute marginal loss after every removal; never discard the initial anchor.
    unique, counts = np.unique(np.concatenate([supports[f] for f in frames]), return_counts=True)
    def score(fid):
        hits = counts[np.searchsorted(unique, supports[fid])]
        loss = np.count_nonzero(hits==1) + .5*np.count_nonzero(hits==2)
        return loss*quality[fid], quality[fid], -frames.index(fid)
    return min(frames[protected:], key=score)


def plan(inventory, parent_id, selection, context, out, maximum):
    from .fine_mask_review import OUTDOOR_DISPOSITION_PROTOCOL, seed_raw_overlap
    configured_maximum=int(maximum)
    # Requests bound before adaptive selection used the historical 8 MiB ceiling.
    adaptive=selection.get('policy',{}).get('adaptive',False)
    maximum=min(configured_maximum,(48 if adaptive else 8)*1024**2)
    from .fine_view_selection import ADAPTIVE_POLICY
    minimum = ADAPTIVE_POLICY['minimum_views'] if adaptive else 1
    frames = list(selection['frames'])
    if len(frames) < minimum or len(set(frames)) != len(frames):
        raise ValueError(f'Parent {parent_id} requires at least {minimum} distinct seed frames. No request sent.')
    # Large parents need a bounded request before dispatch. Keep the original
    # evidence order, preserve the minimum complementary views, and recompute
    # the transport plan from the reduced set. This is data-driven and applies
    # to every scene, while leaving completed receipts immutable.
    images_dir = out/'images'
    images_dir.mkdir(parents=True,exist_ok=True)
    records = [m for m in inventory['masks'] if int(m['parent_id'])==int(parent_id) and m['frame_id'] in frames]
    overlap = seed_raw_overlap(records)
    from .fine_mask_inventory import rows_of
    from .fine_view_selection import seed_geometry
    points, colors = seed_geometry(inventory, colors=True)
    pairs = surface_pairs(records, points, rows_of)
    ownership = parent_evidence(inventory,records)
    views, supports, encoded = {}, {}, {}
    for fid in frames:
        views[fid],supports[fid] = render_view(inventory,fid,[m for m in records if m['frame_id']==fid],
                                                images_dir,ownership.get((int(parent_id),fid)), points=points)
    # Quantize the same unique supported rows as the selector, once per parent.
    if adaptive:
        union = np.unique(np.concatenate(list(supports.values())))
        _, cell = np.unique(np.floor(points[union] / selection['policy']['cell_size_m']).astype(np.int64),
                            axis=0, return_inverse=True)
        cells = {f:np.unique(cell.ravel()[np.searchsorted(union, r)]) for f,r in supports.items()}
    # Keep the original prompt when reopening a bound request and its corrections.
    prior = out/'request.json'
    check_doors = not prior.exists() or json.loads(prior.read_text())['request'].get('cabinet_door_check')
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
        if check_doors:
            request['cabinet_door_check'] = True
        rows = np.unique(np.concatenate([supports[f] for f in frames]))
        grid, sheet = cloud_sheet(points, colors, rows, images_dir/f'seed_cloud_{len(frames)}.png')
        # Keep the RGB and numbered sheets at the best available quality. Omit the
        # optional map before reducing their quality or dropping a frame for it.
        originals = [ref for v in selected for ref in v['images']]
        native_paths = {v['rgb'] for v in selected}
        variants = [({**request, 'seed_cloud':grid}, originals + [sheet]), (request, originals)]
        options = [(payload, refs, public_text({**payload, 'request_sha':'0'*64}))
                   for payload, refs in variants]
        for q in QUALITIES:
            for payload, refs, text in options:
                images = []
                for ref in refs:
                    key = (ref['path'],q)
                    if key not in encoded:
                        encoded[key] = encode(ref,q,images_dir)
                    images.append(encoded[key])
                # Reserve enough escaped bytes for the bounded correction diagnostic.
                bound = body_bound(images,text)+8192
                if bound > maximum:
                    continue
                if q is not None:
                    for i,ref in enumerate(refs):
                        if ref['path'] not in native_paths:
                            continue
                        delta = body_bound([ref],'') - body_bound([images[i]],'')
                        if bound + delta <= maximum:
                            images[i] = ref
                            bound += delta
                if 'seed_cloud' in payload:
                    selected[-1] = {**selected[-1], 'images':selected[-1]['images']+[sheet]}
                receipt = dict(maximum_body_bytes=maximum,configured_maximum_body_bytes=configured_maximum,
                               jpeg_quality=q,dimensions_preserved=True,
                               image_count=len(images),lossy_transport=images!=refs,
                               original_sha256=[r['sha256'] for r in refs],
                               all_views_preserved=not dropped, dropped_frames=dropped,
                               original_rgb_count=sum(r==src and src['path'] in native_paths
                                                      for r,src in zip(images,refs)))
                payload['seed_transport'] = receipt
                if adaptive:
                    sent_cells = len(np.unique(np.concatenate([cells[f] for f in frames])))
                    selection = {**selection, 'sent_covered_cells':sent_cells,
                                 'sent_coverage':sent_cells/selection['available_cells']}
                atomic_json(out/'view_selection.json', {**selection, 'sent_frames':frames,
                    'sent_covered_points':len(rows), 'seed_cloud_sent':'seed_cloud' in payload,
                    'transport':receipt, 'reserved_body_bytes':bound})
                used = {r['path'] for r in images}
                for (source,quality),ref in encoded.items():
                    if quality and ref['path'] != source and ref['path'] not in used:
                        Path(ref['path']).unlink(missing_ok=True)
                return payload, images, selected
        if len(frames) <= minimum:
            raise ValueError(f'Parent {parent_id} cannot fit the minimum {minimum} seed frame(s) '
                             f'at JPEG 80 ({bound} bytes including reserves, limit {maximum}). No request sent.')
        # Preserve the anchor and both complementary detail views under size pressure.
        remove = least_useful(frames, cells if adaptive else supports,
                              selection['selected_quality'], protected=minimum)
        dropped.append(remove)
        frames.remove(remove)


def _has_full_reply(folder):
    """Only replay a legacy correction if dispatch can consume a saved answer."""
    from .multiview_targets import remote_failure
    if not (folder/'request.json').is_file():
        return False
    if (folder/'response.json').is_file():
        return True
    for path in sorted((folder/'calls').glob('*.json')):
        receipt = json.loads(path.read_text())
        if receipt['status'] == 'dispatched':
            raise RuntimeError('Unresolved paid seed correction; refusing duplicate payment: '+str(path))
        if receipt['status'] == 'response' and not remote_failure(receipt['response']):
            return True
    return False


def request_objects(inventory,parent_id,settings,out,selection,context,maximum,*,prepared=None):
    """Back off only after a recorded, explicit HTTP 413 on the initial request."""
    # Adaptive seed pages are immutable once a normalized response is sealed.
    # Reconstructing the contact sheet on resume can change transport metadata
    # or image bindings even when the paid response is complete. Reuse the
    # verified response directly and reserve planning for unfinished parents.
    out=Path(out)
    request_path=out/'request.json'; response_path=out/'response.json'
    if request_path.is_file() and response_path.is_file():
        request_binding=json.loads(request_path.read_text())
        saved=json.loads(response_path.read_text())
        request=request_binding.get('request',{})
        response=saved.get('response')
        from .frontend_contract import json_sha
        from .cache_contract import verify_data_assets
        request_sha=request.get('request_sha')
        if (not isinstance(request_sha,str)
                or request_sha!=json_sha({k:v for k,v in request.items() if k!='request_sha'})
                or saved.get('request_sha') != request_sha
                or saved.get('response_sha') != json_sha(response)):
            raise ValueError('Completed seed response cache SHA mismatch')
        verify_data_assets(request)
        labels=validate(request,response)
        observations=[]
        if (out/'observations.json').is_file():
            observations=json.loads((out/'observations.json').read_text())
        return dict(parent_id=int(parent_id),seed_frames=request['seed_frames'],
                    entities=response['entities'],labels=labels,
                    deferred=response['deferred'],request_sha=request['request_sha'],
                    observations=observations)
    if not selection.get('policy',{}).get('adaptive'):
        return _request_at_limit(inventory,parent_id,settings,out,selection,context,maximum)
    from .stage_evidence import nested_assets
    limits=[maximum]+[n*1024**2 for n in (40,32,24,16,8) if n*1024**2<maximum]
    for cap in limits:
        folder=out if cap==maximum else out/'lower_budget'/str(cap//1024**2)
        failed=folder/'calls'/'000.json'
        if failed.exists():
            record=json.loads(failed.read_text())
            if record['status']=='failed' and record.get('status_code')==413:
                nested_assets(record['request'])
                request=json.loads((folder/'request.json').read_text())['request']
                if (record['request']!=asset(folder/'request.json') or request['parent_id']!=parent_id
                        or request['request_sha']!=record['request_sha']
                        or request['seed_transport']['configured_maximum_body_bytes']!=cap
                        or len(list(failed.parent.glob('*.json')))!=1 or (folder/'response.json').exists()):
                    raise ValueError('Ambiguous seed size rejection')
                continue
        try:
            # A lower budget after HTTP 413 must be planned again in its own directory.
            if cap == maximum and prepared is not None:
                table=_resolve_pages(settings, folder, prepared)
            else:
                table=_request_at_limit(inventory,parent_id,settings,folder,selection,context,cap)
        except Exception as exc:
            if getattr(exc,'status_code',None)!=413 or not failed.exists():raise
            record=json.loads(failed.read_text())
            if record['status']!='failed' or record.get('status_code')!=413:raise
            continue
        atomic_json(out/'accepted_budget.json',dict(parent_id=parent_id,budget=min(cap,48*1024**2),
                    seed_frames=table['seed_frames'],request_sha=table['request_sha']))
        return table
    raise RuntimeError('Seed request rejected at every configured size')


def _request_at_limit(inventory,parent_id,settings,out,selection,context,maximum):
    pages = plan(inventory,parent_id,selection,context,out,maximum)
    return _resolve_pages(settings, out, pages)


def _resolve_pages(settings, out, pages):
    from .fine_mask_review import (request_json, FineResponseInvalid,
        MAXIMUM_SEED_CORRECTIONS)
    base,images,views = pages
    parent_id = base['parent_id']
    out = Path(out)
    patch_retry_limit = _seed_patch_retry_limit(out)
    history, current, folder = [], base, out
    # Old full replies are replay-only. Never start another full correction.
    full_retries = patch_retries = 0
    while True:
        try:
            req,res,obs = request_json(settings,current,PROMPT,images,views,folder,validate,normalize)
        except FineResponseInvalid as exc:
            history.extend(exc.observations)
            previous = current.get('seed_patch')
            current = {**base,'kind':'fine_seed_correction',
                       'previous_call':exc.call_ref,'validation_error':str(exc)}
            legacy = out/'corrections'/str(full_retries+1)
            if (previous is None and full_retries < MAXIMUM_SEED_CORRECTIONS
                    and _has_full_reply(legacy)):
                full_retries += 1
                current['correction_number'] = full_retries
                folder = legacy
                continue
            if patch_retries >= patch_retry_limit:
                raise ValueError(f'SEED_PATCH_EXHAUSTED: {folder}; {exc}') from exc
            patch_retries += 1
            folder = out/'patches'/str(patch_retries)
            patch = _next_patch(exc.request, exc.response)
            # Older second patches re-asked the entire first pending set. Only
            # reproduce that exact state for an already bound request on disk.
            if previous is not None and (folder/'request.json').is_file():
                saved = json.loads((folder/'request.json').read_text())['request']
                if saved.get('seed_patch') == previous:
                    patch = previous
            current.update(seed_patch=patch, correction_number=patch_retries)
            continue
        return dict(parent_id=int(parent_id),seed_frames=req['seed_frames'],entities=res['entities'],
                    labels=validate(req,res),deferred=res['deferred'],request_sha=req['request_sha'],
                    observations=history+obs)
