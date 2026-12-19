"""Explicit small/large candidate batches; GPT reviews every proposed union."""
from __future__ import annotations
import copy
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from .frontend_contract import json_sha
from .stage_evidence import asset, json_transport_text
from .runtime_profile import PROFILE,timed
from .review_index import GeometryIndex,VisibilityIndex,RemappedFrames
from .review_images import PAIR_LAYOUT,LEGACY_LAYOUT,RGBPool,prepare_images,atomic_json
from .object_domain import normalize_structure_name,structure_parent

POLICY = {"version": "coverage_identity_review_v12_adjacent_plants", "proposal_distance_m": .20,
          "visual_similarity_threshold": .85, "visual_dimensions": 384, "small_points": 2000,
          "small_distance_m": .10, "minimum_view_groups": 2,
          "maximum_request_side": 1024, "shelf_review_views": 6, "maximum_members": 6, "max_attempts": 3}
RELATIONS = {"same_object_fragments", "continuous_wall", "continuous_floor", "continuous_ceiling", "shelf_contents", "storage_contents",
             "adjacent_storage_group", "seating_contents", "bed_contents", "workstation_equipment",
             "tabletop_clutter", "table_contents", "window_assembly", "adjacent_seating_group",
             "same_opening_door_leaves", "same_door_assembly", "modular_assembly", "piano_contents", "adjacent_plant_group"}
ATTACHMENT_RULE = """STRUCTURAL SURFACE EXCEPTION (takes precedence over completeness, contact and interleaving):
Distinguish integral finishes from separate attachments using all views and the marked 3D extent.
Avoid naming a region "beam". A beam-like projection running against a wall or ceiling belongs to ONE visibly supported host: name it "wall" or "ceiling", even if very thick or projecting far out. Use "beam" only for a clearly exposed, independent structural span whose body is visibly free of the wall and ceiling between its supports. Thickness alone is never enough.
Never use such a projection to join a wall to a ceiling.
Thin crown molding at a wall-ceiling corner belongs to ONE wall or ceiling; a baseboard
(skirting board) belongs to ONE wall or floor. Other integral finishing strips belong to the
architectural element they finish. Follow mounting and surface continuity, not the nearest object.
Even raised or separately segmented trim is not an independent subject. Use only the host name.
Never bridge wall and ceiling, wall and floor, or two walls through trim. If the host is unclear,
leave the grouping unresolved. Door/window casing stays with its own opening.
Keep each wall separate from independent decorations and attachments, including flat posters, calendars,
frames, pictures, hangings, hooks and mounted fixtures. Keep each ceiling separate from lights,
fixtures and other attached objects. Keep the floor separate from rugs, mats, runners, coverings
placed on top and attached objects. Thin, flush, strongly overlapping or interleaved marks are not
permission to absorb an attachment into its supporting surface. Paint, surface pattern, integral
floor material and integral ceiling/wall finish are part of the surface. Inspect the actual marked
surfaces; prior category names alone are not proof. If unsure, keep the structure and attachment
separate.
"""

PROMPT = """Review a proposed COARSE scene-graph assembly for robot localization.
Natural RGB, cyan UNION support and separately colored MEMBER support are supplied for each view.
Decide about the ENTIRE displayed group, not a subset. Earlier names may be wrong.
COARSE RELATION POLICY:
""" + ATTACHMENT_RULE + """Only ACCEPT a visibly supported relationship from the following explicit coarse policy:
- same_object_fragments: fragments/parts of one physical object or furniture item. Also use this
  for an integral finishing strip and its single visibly supported host when both are active.
  The strip may project slightly; do not require it to be coplanar with the host.
- adjacent_plant_group: adjacent nearby potted plants forming one local arrangement
  may share a coarse group, including DIFFERENT physical plants/pots/species. Prefer
  a supported complete local group over retaining each nearby pot as a coarse node.
  They need not have similar foliage, touch, or be one physical object. Fine identities
  will distinguish the plants. Name it "potted plants" or "many potted plants".
  Do not gather distant plants across a room or absorb the supporting sill/window/wall.
Name a structural primary subject only as "wall", "floor", "ceiling", or (only as above) "beam", optionally followed
by " made of <material>". A wall clock, floor lamp, ceiling fan,
wall-mounted device, door, window or furniture is named as that object.
For geometry evidence, different views may show complementary portions of one object/group. Do not
require the entire proposed group to co-occur in two views. Each member must be clearly visible in
at least one cited view, and the relation can be established by complementary views plus shared-scale
3D context. A candidate edge schedules review; distance or shared color alone is not proof.
- continuous_wall: only one wall face, including pieces around openings. NEVER turn a corner
  onto a different wall or join parallel walls across a partition.
- continuous_floor: one perceived floor zone. Separate steps, distinct levels, separately
  enclosed rooms and rugs. Furniture can hide the continuation of a floor.
- continuous_ceiling: keep EVERY distinct tier of a stepped, recessed or dropped ceiling
  separate, including its return face. A projection against the ceiling can be called ceiling
  without sharing an ID with a different level. Lights or occlusion need not break one tier.
STRUCTURAL BOUNDARIES: judge the surface as a person walking through the space would.
Within one wall face or one floor/ceiling level, same-material connected patches MUST be
one ID, even around a bend in a floor or ceiling. Where materials change, either merge or
separate as appropriate for regular coherent boundaries; avoid tiny leftover strips.
Do not split for shadows, glare, white balance, paint shade, grain, grout, ordinary panel
seams, isolated trim, mask borders, occlusion or a change of camera alone. Review actual RGB
on both sides. Coplanarity and a shared name do not establish continuity. Keep ambiguous
cases unresolved rather than merging by default. Never merge across separate enclosures.
- shelf_contents: the SHELVING STRUCTURE PLUS its stored/placed contents, including independent
  boxes/books/supplies, items projecting beyond the shelf top, temporary cups/phones/backpacks,
  and items on the floor INSIDE its footprint even if the shelf has no bottom board. They do not
  need to be attached, visually similar, or one physical object. Different levels need not touch.
  Objects outside and merely leaning against/beside/behind the shelf stay separate.
  A cabinet wholly within the shelf's range may join; a long cabinet with only one part beneath
  the shelf should stay separate. Judge the WHOLE cabinet extent, not one close patch.
- storage_contents: drawer cabinet plus things on top, display cabinet plus exhibits, cabinet
  plus its connected open door/pulled drawer. Contents may include large printers, lamps or other
  equipment on top of a cabinet. A shelf whose level is used as a computer/work surface may include
  that entire working level AND its computer/equipment in the SAME coarse shelf. Do not reject this
  permitted shelf assembly just because one level functions as a desk.
- adjacent_storage_group: tightly adjacent matching storage shelves forming a clear local group,
  even if they are independent units; include the supported contents of BOTH shelves. Mere same
  category or distant placement is insufficient.
- seating_contents: sofa with its cushions, pillows, blankets AND books, phones, backpacks or other
  items resting on it at coarse level. Coarse inclusion does not imply fixed physical attachment.
  Fine level may separate independent objects; fitted sofa seat/back cushions stay with the sofa. A nearby matching upholstered
  footstool/ottoman arranged with the sofa may also join; name this accepted coarse sofa+footstool
  assembly simply "sofa" as explicitly requested. Unrelated nearby furniture stays separate.
- adjacent_seating_group: visibly adjacent sofas or chairs arranged as one local group;
  distinct adjacent chairs can share a coarse node and use an honest name with 'and'.
  A sofa and separate armchair arranged around a coffee table WITH A CLEAR AISLE between them
  stay separate even if matching. A whole room's seating arrangement is not one coarse assembly.
- piano_contents: piano body with small objects visibly resting on its top, such as a lamp, metronome, music books or small ornaments. This is coarse support grouping, not fixed attachment. A nearby object, another large furniture item, wall or floor must not join merely through contact.
- bed_contents: bed with mattress, pillows, duvet and bedding.
- workstation_equipment: monitor(s), keyboard, mouse and associated computer equipment can form
  one computer group. A tower BESIDE the computer may join; a tower UNDER THE DESK stays separate.
  For equipment-only groups the desk is context, not a member. The separate table_contents rule
  below permits SMALL desktop items to join a table, not an automatic whole workstation union.
  Do not infer equipment association solely from category.
- tabletop_clutter: nearby items in the SAME tabletop work area may form a many/and group WITHOUT
  the table. Large equipment may stay independent OR join an honest 'and' group with nearby items;
  small clutter may form 'many <items>'/'and'. Items stacked on a printer or another device in this
  same tabletop area are also eligible: direct contact with the tabletop is NOT required. Size is
  PHYSICAL/RELATIVE TO THE TABLE seen in RGB, not a point-count threshold. Two separate workstation
  zones must not be merged solely because they occupy one desk; judge the actual local grouping.
- table_contents: a table/desk with SMALL objects on/over its working surface may share a coarse
  parent; small items may alternatively form a separate many/and group. Large equipment should stay
  separate from the table, but may form an equipment-only and group. Never apply the obsolete
  blanket ban on table-plus-object: this explicit small-item permission OVERRIDES that ban.
- same_opening_door_leaves / same_door_assembly: favor complete merging of all supported masks
  of the SAME connected entrance: leaves, frame/trim, glass, louvers, handles, hinges and coverings.
  Include floor-length curtains covering this doorway even if their rail is mounted on the wall;
  a wall-mounted rail alone is not a reason to reject the door/curtain group. Wood+screen doors,
  glass+roller doors at the SAME entrance may join. Open leaves connect via hinges/shared frame;
  do not demand point overlap. Different hems, materials or handles do not disprove one assembly.
  Disconnected doors/different openings stay separate. Door and surrounding wall NEVER merge.
- window_assembly: frame, glass and curtains serving the SAME window opening may join.
- modular_assembly: clearly joined/aligned modules of one furniture assembly.
LATEST COARSE GRANULARITY:
- STRUCTURE ATTACHMENTS (not integral finishes): keep any attachment/object with a visibly distinct 3D profile or meaningful measured depth relief SEPARATE from its wall, ceiling or floor. Examples include a wall clock, framed/protruding artwork, shelf, radiator, ceiling light and rug. Do not decide by material alone or invent a numerical depth threshold. Never use a structural "with" name to absorb a separate wall decoration or floor attachment, even when flush. If a member already mixes the structure and an attachment, flag it unresolved rather than treating a merge as a split.
- COMPLETE SUBJECTS: actively reunite complementary fragments of the SAME rug or other object despite initial oversegmentation, different names, materials, point counts or views. Keep different rugs and exposed floor separate; check the actual rug/floor boundary.
- POOR SAME-OBJECT SPLITS: if two active coarse regions are visibly parts of the SAME curtain, drape, blind, window covering or other indivisible object, merge them when the split is incomplete, jagged, or assigns a small amount of wall/background to one region. Do not preserve two bad coarse regions merely because their masks have different shapes or one region contains incidental wall spill. Merge the complete marked supports as one coarse group and describe the object honestly. Keep them separate only when the views show different physical objects, different openings, or a substantial independent wall region rather than incidental contamination. Fine-level review can clean minor boundary spill after the coarse object has been reunited.
- LOCAL COARSE GROUPS: outside wall decorations and structural attachments, actively favor the largest visibly justified LOCAL coarse group under the allowed relationships instead of needless fragments. Do not impose a small-point-count prerequisite on a valid group. Use "A and B" only for genuinely distinct complete objects within a supported group; integral parts take their one object name and incidental boundary fragments go to one recipient. A coarse group can contain multiple independent fine objects: coarse union does not assert a single physical instance. Use honest "A and B" or "many objects" names; this is coarse grouping, not a claim of one fine physical instance. A common surface, host or visible local arrangement must support the group. Do not collect unrelated furniture, different support areas or a whole room merely to reduce node count. Keep explicit separations and the structure-attachment rule above.
For small-object groups, choose an existing supported allowed relation; never invent a new relation or label several independent items same_object_fragments.
A wall is NOT a generic host: wall-mounted electrical cabinets, AC units, lights and radiators
remain independent of the wall. Explicit small desktop contents and shelf-workstation inclusion
above override older/general furniture-separation cautions. Specific user-approved relations take
precedence over conservative wording; conservatism means verifying the relation, not refusing it.
Every substantial spatial/semantic part of an indivisible component belongs to this decision.
A tiny touching patch cannot represent a large component. RGB coverage and historical identity images
are supplied in addition to relationship views. If the proposed relation explains only a subset, keep separate.
GPT only accepts/rejects whole existing groups and cannot cut masks, select pixels or clean points.
This is not permission to merge explicitly forbidden door+wall groups or large equipment INTO a table.
Candidate sources/host_kind are FALLIBLE PROPOSAL CUES, not the answer. Allowed relations reflect
measured evidence routes. If same_object_fragments is included, ALWAYS consider it even when host_kind
is seating/shelf/storage/bed/workstation/table. Wrong prior names such as sofa/chair/panel must not
block a visibly SAME object. This fixes the previous host-only restriction. Never reject a SAME-chair
seat/arm/back union just because it is neither loose contents nor separate adjacent chairs.
For shelf_host / assembly_host
Use complementary views together: the whole group need not appear in any single view. Every member
must be clearly visible in at least one cited view, and different members/relationship cues may be
supported by different views. Cite all views that contribute evidence; do not demand repeated
co-occurrence of every member or edge.
Use only allowed_relations for a host request; if a generic route is absent, do not invent it.
Context nodes are shown for spatial interpretation ONLY, never members of the proposed union.
For tabletop_clutter, the separately colored table context must be visible in the supporting groups.
Never infer a merge from a host label, proximity or a high DINOv3 cosine alone.
The request supplies a CODE-ASSIGNED review batch and per-member size roles below.
Do NOT determine, change or guess the batch yourself. Follow its specific instructions.
Large-large decisions remain conservative about whether the EXPLICIT relation is supported;
independent physical identity is allowed for the coarse groups listed above, not grounds for rejection.
Reject unsupported chains or separate furniture without one of these explicit relationships.
Use every relevant supplied view; cite the views that actually support the relation. A member may be
visible in a different view than the other members; do not reject a same-object fragment merge only
because the entire object was never visible in one frame.
Unseen, occluded and a missed detection are not contradictions. Specify genuine conflicting views.
Do not invent objects, pixels or IDs. Accepted names must honestly describe the whole group;
use 'and' or 'many' when appropriate, not a false single-object name. Rejected/unclear groups retain
original nodes, names and points. Return JSON with EXACT keys:
{"decision":"accept|reject|unclear","relation":"one allowed relation or null",
"name":"English name or null","description":"visible evidence",
"support_views":["frame ID"],"conflict_views":["frame ID"],"reason":"explanation"}.
"""


@timed('review.json_write')
def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def build_member_evidence(points,owner,semantics,observations,support,frames):
    """Compact pre-union measured cues; no duplicated source arrays or inferred masks."""
    ids=sorted(int(i) for i in np.unique(owner) if i>0)
    evidence={}
    for member in ids:
        xyz=points[owner==member];semantic=semantics[str(member)]
        evidence[str(member)]={'member_id':member,'name':semantic.get('name'),
            'description':semantic.get('description') or semantic.get('reason') or '',
            'point_count':len(xyz),'centroid':xyz.mean(0).tolist(),
            'bounds':[xyz.min(0).tolist(),xyz.max(0).tolist()],
            'source_observation_ids':[o['observation_id'] for o in observations.get(str(member),[])],
            'views':[],'role':'historical_region_cue_not_confirmed_instance'}
    for fid,fs in support['frames'].items():
        labels=np.asarray(fs['owner']);pixels=np.asarray(fs['pixel_index'])
        if len(labels)!=len(pixels):raise ValueError('Member projection lengths differ')
        if not len(labels):continue
        order=np.argsort(labels,kind='stable');labels=labels[order];pixels=pixels[order]
        members,start,counts=np.unique(labels,return_index=True,return_counts=True)
        h,w=map(int,frames[str(fid)]['rgb_shape'][:2]);y,x=np.divmod(pixels,w)
        if np.any(pixels<0) or np.any(pixels>=h*w):raise ValueError('Member pixel outside frame')
        xmin=np.minimum.reduceat(x,start);xmax=np.maximum.reduceat(x,start)
        ymin=np.minimum.reduceat(y,start);ymax=np.maximum.reduceat(y,start)
        for i,member in enumerate(members):
            if str(member) not in evidence or counts[i]<32:continue
            evidence[str(member)]['views'].append({'frame_id':str(fid),
                'group_id':str(support['view_groups']['frame_to_group'][fid]),'projected_samples':int(counts[i]),
                'box_frame':[int(xmin[i]),int(ymin[i]),int(xmax[i])+1,int(ymax[i])+1]})
    return evidence


def coarse_partition_rules():
    """Share the full relation policy, excluding the legacy per-proposal output schema."""
    return PROMPT[:PROMPT.index('For shelf_host / assembly_host')]+'\n- boundary_assignment: an incidental boundary fragment between existing subjects belongs to exactly\n  ONE displayed recipient. Compare natural RGB, surface continuation and metric 3D context, choose\n  the better-supported side, and include the fragment with that recipient. Name only that recipient,\n  never "floor and chair" or "floor and rug" for incidental contact/boundary contamination.\n  This is actual whole-component assignment, not just a label change. Do not include the other full\n  independent subject. Do not use this route to hide a broad mixed region or consume a whole rug\n  into floor. Permitted furniture/contents assemblies still use their original relations.\n'


def final_coarse_lineage(plan,old_to_final):
    mapping={str(m):int(old_to_final[int(c)]) for m,c in plan['member_to_coarse'].items() if int(c) in old_to_final}
    return {'schema':'coarse_member_cues_v1','member_id_namespace':plan['member_id_namespace'],
        'joint_proposal_to_member':plan['joint_proposal_to_member'],'member_to_coarse':mapping,
        'member_evidence':{m:copy.deepcopy(cue) for m,cue in plan.get('member_evidence',{}).items() if m in mapping}}


def category_family(name):
    if structure_parent({'name':name}):return normalize_structure_name(name).split()[0]
    name=str(name or '').lower().replace('_',' ')
    if re.search(r'\b(?:rugs?|carpets?)\b',name): return 'rug'
    if re.search(r'\b(?:(?:house)?plants?|orchids?|succulents?|ferns?|cact(?:us|i))\b',name): return 'plant'
    if re.search(r'\b(?:sofas?|couches|couch|settees?|seating|chairs?)\b',name): return 'seating'
    if re.search(r'\b(?:desks?|tables?|workbench(?:es)?)\b',name): return 'table'
    if re.search(r'\bdoors?\b',name): return 'door'
    if re.search(r'\b(?:shelf|shelves|shelving|racks?|bookcases?)\b',name): return 'shelf'
    if re.search(r'\b(?:cabinets?|dressers?|cupboards?)\b',name): return 'storage'
    if re.search(r'\b(?:beds?|mattress(?:es)?)\b',name): return 'bed'
    if enclosing_name(name) and re.search(r'\bwalls?\b',name): return 'wall'
    return name


def host_kind(semantic):
    """Lexical cues only propose review; images establish actual containment/function."""
    family=category_family(semantic.get('name'))
    if family=='wall' or enclosing_name(semantic.get('name')):return None
    if shelf_host_hint(semantic):return 'shelf'
    if family=='table':return 'table'
    if family=='storage':return 'storage'
    if re.search(r'\b(?:sofas?|couch(?:es)?|settees?)\b',str(semantic.get('name') or '').lower()):return 'seating'
    if family=='bed':return 'bed'
    if re.search(r'\bpianos?\b',str(semantic.get('name') or '').lower()):return 'piano'
    if re.search(r'\b(?:computers?|monitors?|keyboards?|mice|mouse|screens?|desktop towers?|pc)\b',str(semantic.get('name') or '').lower()):return 'workstation'
    return None


HOST_RELATIONS={'shelf':['shelf_contents','adjacent_storage_group'],
                'storage':['storage_contents','shelf_contents'], 'seating':['seating_contents','adjacent_seating_group'],
                'piano':['piano_contents'], 'bed':['bed_contents'], 'workstation':['workstation_equipment'], 'table':['table_contents']}


def architectural_device(name):
    return re.search(r'\b(?:cabinets?|radiators?|lights?|lamps?|air condition(?:er|ing)(?: unit)?s?|ac units?|electrical (?:boxes|box|panels?))\b',str(name or '').lower()) is not None


def opening_hint(semantic):
    text=' '.join(str(semantic.get(k) or '') for k in ('name','description')).lower()
    return re.search(r'\b(?:windows?|windowframes?|curtains?|drapes?|glass|blinds?|frames?)\b',text) is not None


def door_assembly_hint(semantic):
    """Broad proposal cues only; actual shared-door membership must be reviewed."""
    if category_family(semantic.get('name')) == 'wall': return False
    text=' '.join(str(semantic.get(key) or '') for key in ('name','description')).lower().replace('_',' ')
    return re.search(r'\b(?:doors?|doorways?|doorframes?|curtains?|drapes?|glaz(?:ing|ed)|glass|louvers?|louvres?|panels?|frames?|trim|handles?|hinges?|doorknobs?|blinds?)\b',text) is not None


def shelf_host_hint(semantic):
    """Host cue proposes a review; it is never proof that a mixed region is a shelf."""
    text=' '.join(str(semantic.get(k) or '') for k in ('name','description')).lower()
    return re.search(r'\b(?:shel(?:f|ves|ving)|bookcases?|storage racks?)\b',text) is not None


def enclosing_name(name):
    return structure_parent({'name':name}) or re.fullmatch(r'(?:(?:interior|painted|wooden|tiled|concrete) )*(?:walls?|floors?|ceilings?)',str(name or '').lower().strip()) is not None


def forbidden_names(left,right):
    a,b=category_family(left),category_family(right)
    # Table/shelf contents require image review; old names cannot block them.
    return (
            (a=='wall' and door_assembly_hint({'name':right})) or
            (b=='wall' and door_assembly_hint({'name':left})) or
            (a=='wall' and architectural_device(right)) or
            (b=='wall' and architectural_device(left)))


def surface_distance(a,b):
    if len(a)>len(b): a,b=b,a
    return float(cKDTree(b).query(a,k=1,workers=4)[0].min())


def _visual_feature(feature):
    """Invalid/missing vectors cannot silently become visual proposals."""
    visual=feature.get('visual',{})
    if not isinstance(visual,dict) or visual.get('valid') is not True: return None
    space=visual.get('feature_space_id')
    if not isinstance(space,str) or not space: return None
    try: vector=np.asarray(visual.get('values'),dtype=np.float64)
    except (TypeError,ValueError): return None
    if vector.shape!=(POLICY['visual_dimensions'],) or not np.isfinite(vector).all(): return None
    norm=float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm<=0: return None
    return space,vector/norm


@timed('review.planning')
def plan_coarse_assemblies(points,owner,semantics,semantic_groups,*,features,geometry_index=None,components=None,pairs_only=False,changed_ids=None,required_pairs=()):
    ids=sorted(int(x) for x in np.unique(owner) if x>0)
    rows={i:np.flatnonzero(owner==i) for i in ids}
    sets={i:points[rows[i]] for i in ids}
    bounds={i:(sets[i].min(0),sets[i].max(0)) for i in ids}
    vectors={i:_visual_feature(features.get(str(i),{})) for i in ids}
    distances={}; similarities={}; plans={}
    changed=None if changed_ids is None else set(changed_ids)
    required={tuple(sorted(p)) for p in required_pairs}
    def eligible(a,b,context=None):
        return changed is None or a in changed or b in changed or tuple(sorted((a,b))) in required or context in changed

    def distance(a,b):
        key=tuple(sorted((a,b)))
        if key not in distances: distances[key]=(geometry_index.distance(components[a],components[b]) if geometry_index is not None else surface_distance(sets[a],sets[b]))
        return distances[key]

    def similarity(a,b):
        key=tuple(sorted((a,b)))
        if key not in similarities:
            va,vb=vectors[a],vectors[b]
            similarities[key]=(float(np.clip(va[1] @ vb[1],-1.,1.))
                               if va is not None and vb is not None and va[0]==vb[0] else None)
        return similarities[key]

    def add(group,source):
        group=tuple(sorted(group))
        row=plans.setdefault(group,{'members':list(group),'source':source,'sources':[],
                                   'distance_m':max(distance(a,b) for k,a in enumerate(group) for b in group[k+1:])})
        if source not in row['sources']: row['sources'].append(source)

    # Context dependencies must be known before filtering unchanged endpoint pairs.
    table_candidates=[]
    for table in ids:
        if category_family(semantics[str(table)].get('name'))!='table':continue
        nearby=[]
        for node in ids:
            if node==table or enclosing_name(semantics[str(node)].get('name')):continue
            if category_family(semantics[str(node)].get('name')) in {'table','wall','door','shelf','storage','seating','bed'}:continue
            lower=np.maximum(bounds[table][0]-bounds[node][1],bounds[node][0]-bounds[table][1])
            if np.linalg.norm(np.maximum(lower,0))<=POLICY['proposal_distance_m'] and distance(table,node)<=POLICY['proposal_distance_m']:nearby.append(node)
        for pos,a in enumerate(nearby):
            for b in nearby[pos+1:]:
                if distance(a,b)<=POLICY['proposal_distance_m']:
                    table_candidates.append((table,a,b))
                    if changed is not None and table in changed:required.add(tuple(sorted((a,b))))

    if changed is not None and not pairs_only:raise ValueError('Incremental planning only supports pair proposals')
    if pairs_only:
        semantic_groups=[list(pair) for group in semantic_groups for pair in __import__('itertools').combinations(group,2)]
    for group in semantic_groups:
        group=tuple(sorted(map(int,group)))
        if len(group)>1 and (not pairs_only or len(group)==2) and not any(forbidden_names(semantics[str(a)].get('name'),semantics[str(b)].get('name'))
                   or (category_family(semantics[str(a)].get('name'))=='wall' and door_assembly_hint(semantics[str(b)]))
                   or (category_family(semantics[str(b)].get('name'))=='wall' and door_assembly_hint(semantics[str(a)]))
                   for k,a in enumerate(group) for b in group[k+1:]):
            if max(distance(a,b) for k,a in enumerate(group) for b in group[k+1:])<=POLICY['proposal_distance_m']:
                add(group,'semantic_candidate')
    for pos,a in enumerate(ids):
        for b in ids[pos+1:]:
            if not eligible(a,b):continue
            na,nb=semantics[str(a)].get('name'),semantics[str(b)].get('name')
            if forbidden_names(na,nb) and not pairs_only: continue
            fa,fb=category_family(na),category_family(nb)
            small=min(len(rows[a]),len(rows[b]))<POLICY['small_points']
            related=(fa==fb and fa not in ('unknown','unresolved','')) or 'shelf' in (fa,fb) or 'table' in (fa,fb)
            door_candidate=door_assembly_hint(semantics[str(a)]) and door_assembly_hint(semantics[str(b)])
            opening_candidate=opening_hint(semantics[str(a)]) and opening_hint(semantics[str(b)])
            if not pairs_only and ((fa=='wall' and door_assembly_hint(semantics[str(b)])) or (fb=='wall' and door_assembly_hint(semantics[str(a)]))): continue
            score=similarity(a,b)
            visual=score is not None and score>POLICY['visual_similarity_threshold']
            if not small and not related and not visual and not door_candidate and not opening_candidate: continue
            limit=POLICY['proposal_distance_m'] if related or visual or door_candidate or opening_candidate else POLICY['small_distance_m']
            lower=np.maximum(bounds[a][0]-bounds[b][1],bounds[b][0]-bounds[a][1])
            if np.linalg.norm(np.maximum(lower,0))>limit: continue
            gap=distance(a,b)
            if gap>limit: continue
            if (related or small) and gap<=(POLICY['proposal_distance_m'] if related else POLICY['small_distance_m']):
                add((a,b),'local_assembly_candidate')
            if fa==fb=='plant':add((a,b),'adjacent_plant_candidate')
            if visual: add((a,b),'visual_similarity_candidate')
            if door_candidate: add((a,b),'door_assembly_candidate')
            if opening_candidate: add((a,b),'window_assembly_candidate')
    # Explicit host assemblies require direct edges to ONE host, not leaf-leaf contact.
    for host in ids:
        if enclosing_name(semantics[str(host)].get('name')) or category_family(semantics[str(host)].get('name')) =='wall':continue
        kind=host_kind(semantics[str(host)])
        if kind is None:continue
        leaves=[]
        for node in ids:
            if node==host or not eligible(host,node) or enclosing_name(semantics[str(node)].get('name')):continue
            if forbidden_names(semantics[str(host)].get('name'),semantics[str(node)].get('name')):continue
            lower=np.maximum(bounds[host][0]-bounds[node][1],bounds[node][0]-bounds[host][1])
            if np.linalg.norm(np.maximum(lower,0))>POLICY['proposal_distance_m']:continue
            if distance(host,node)>POLICY['proposal_distance_m']:continue
            leaves.append(node)
            add((host,node),kind+'_host_candidate')
            plans[tuple(sorted((host,node)))].setdefault('host_ids',[]).append(host)
        leaves.sort(key=lambda node:(distance(host,node),node))
        # Overlapping bounded windows allow whole-union rechecks, never automatic absorption.
        for offset in ([] if pairs_only else range(0,len(leaves),POLICY['maximum_members']-1)):
            group=tuple(sorted([host]+leaves[offset:offset+POLICY['maximum_members']-1]))
            if len(group)>1:
                add(group,kind+'_host_candidate')
                plans[group].setdefault('host_ids',[]).append(host)
    # Emit every applicable context for locally affected pairs, not only the changed table.
    for table,a,b in table_candidates:
        if eligible(a,b,table):
            add((a,b),'tabletop_clutter_candidate')
            plans[tuple(sorted((a,b)))].setdefault('context_ids',[]).append(table)
    # Keep the equipment/clutter-only alternative even when the same table can host
    # small objects. A greedy generic clique can otherwise add the table first.
    clutter_pairs={g:row for g,row in plans.items() if len(g)==2 and row.get('context_ids')}
    for seed,row in ([] if pairs_only else list(clutter_pairs.items())):
        group=list(seed);common=set(row['context_ids'])
        for node in ids:
            if node in group or node in common or len(group)>=POLICY['maximum_members']:continue
            edges=[clutter_pairs.get(tuple(sorted((node,m)))) for m in group]
            if any(e is None for e in edges):continue
            shared=common.intersection(*(set(e.get('context_ids',[])) for e in edges))
            if not shared:continue
            group.append(node);common=shared
        if len(group)>2:
            add(group,'tabletop_clutter_candidate')
            plans[tuple(sorted(group))]['context_ids']=sorted(common)[:3]
    # A generic larger candidate still needs all pair gates.

    pairs={tuple(g):row for g,row in plans.items() if len(g)==2}
    for seed in ([] if pairs_only else sorted(pairs)):
        group=list(seed)
        for node in ids:
            if node in group or len(group)>=6: continue
            if all(tuple(sorted((node,member))) in pairs for member in group): group.append(node)
        if len(group)>2:
            add(group,'complete_link_local_candidate')
            shared=None
            for k,a in enumerate(group):
                for b in group[k+1:]:
                    context=set(pairs[tuple(sorted((a,b)))].get('context_ids',[]))
                    shared=context if shared is None else shared & context
            if shared:plans[tuple(sorted(group))]['context_ids']=sorted(shared)[:3]
    for row in plans.values():
        group=row['members']
        if row.get('host_ids'):
            priority={'shelf':0,'table':1,'storage':2,'seating':3,'bed':4,'workstation':5,'piano':6}
            row['host_id']=min(row['host_ids'],key=lambda h:(priority[host_kind(semantics[str(h)])],h))
            kind=host_kind(semantics[str(row['host_id'])])
            row['host_kind']=kind
            row['proposal_kind']='shelf_host' if kind=='shelf' else 'assembly_host'
            row['allowed_relations']=list(HOST_RELATIONS[kind])
            row['host_edges']=[[row['host_id'],i] for i in group if i!=row['host_id']]
        if row.get('context_ids'):
            row['context_ids']=sorted(set(row['context_ids'])-set(group))[:3]
            if row.get('allowed_relations') and all(tuple(sorted((a,b))) in pairs and
                set(row['context_ids']) & set(pairs[tuple(sorted((a,b)))].get('context_ids',[]))
                for k,a in enumerate(group) for b in group[k+1:]):
                row['allowed_relations']=row['allowed_relations']+['tabletop_clutter']
        row['generic_complete_link']=all(tuple(sorted((a,b))) in pairs and distance(a,b)<=POLICY['proposal_distance_m']
            for k,a in enumerate(group) for b in group[k+1:])
        if row['generic_complete_link'] and all(category_family(semantics[str(i)].get('name'))=='plant' for i in group):
            row['allowed_relations']=sorted(set(row.get('allowed_relations',[]))|{'adjacent_plant_group','same_object_fragments'})
        if row.get('allowed_relations') and row['generic_complete_link']:
            row['allowed_relations']=sorted(set(row['allowed_relations'])|{'same_object_fragments'})
        row['member_point_counts']={str(i):len(rows[i]) for i in group}
        row['small_member_ids']=[i for i in group if len(rows[i])<POLICY['small_points']]
        row['large_member_ids']=[i for i in group if len(rows[i])>=POLICY['small_points']]
        # A small third member must never relax the review of two large objects.
        row['review_batch']=('large_object_similarity' if len(row['large_member_ids'])>=2 else 'small_object_merge')
        row['pair_evidence']=[{'members':[a,b],'distance_m':distance(a,b),
            'visual_similarity':similarity(a,b),
            'visual_candidate':similarity(a,b) is not None and similarity(a,b)>POLICY['visual_similarity_threshold']}
            for k,a in enumerate(group) for b in group[k+1:]]
    return sorted(plans.values(),key=lambda g:(g['review_batch']!='small_object_merge',
                  -len(g['members']),g['distance_m'],g['members']))


def review_prompt(proposal,semantics,chosen,*,image_layout=LEGACY_LAYOUT):
    group=proposal['members']
    counts=proposal['member_point_counts']
    small=[i for i in group if counts[str(i)]<POLICY['small_points']]
    large=[i for i in group if counts[str(i)]>=POLICY['small_points']]
    batch='large_object_similarity' if len(large)>=2 else 'small_object_merge'
    if (proposal['review_batch']!=batch or proposal['small_member_ids']!=small
            or proposal['large_member_ids']!=large):
        raise ValueError('Coarse review batch disagrees with code-assigned sizes')
    instruction=(
        'CODE-ASSIGNED BATCH: SMALL OBJECT MERGE (small_object_merge). '
        'This is the small-object merge batch, not the large-object similarity batch. '
        'Actively favor merging small fragments into a supported whole or an allowed coarse assembly '
        'when the supplied views show that relationship. Do not demand independent object identity '
        'for each small fragment. Still reject unrelated nearby objects and all forbidden combinations.'
        if batch=='small_object_merge' else
        'CODE-ASSIGNED BATCH: LARGE OBJECT SIMILARITY REVIEW (large_object_similarity). '
        'This is the conservative large-object batch, not the aggressive small-object merge batch. '
        'High visual similarity is only a reason to inspect these masks, not evidence of identity. '
        'Accept only a clearly visible same-object continuation or an explicitly allowed assembly '
        'using complementary evidence across the supplied views. Similar upholstery, color, material or category '
        'is insufficient. If uncertain, keep the large objects separate. Any small member in this '
        'group must NOT make the large-large decision more aggressive.')
    members=[{'id':i,'point_count':counts[str(i)],'size_role':'small' if i in small else 'large',
              'name':semantics[str(i)].get('name'),'description':semantics[str(i)].get('description'),
              'member_color_rgb':([0,255,255],[255,0,255],[255,255,0],[0,128,255],[128,255,0],[255,128,0])[index%6]}
             for index,i in enumerate(group)]
    component_note=('\nThese are CURRENT COMPLETE COMPONENTS, each shown in its own member color. '
        'Their earlier accepted unions are preserved; judge the ENTIRE proposed new union, not only '
        'their touching patches. Internal original fragments need not all touch one another. '
        'Accepting earlier local unions does NOT prove this larger union. Original membership: '
        +json.dumps(proposal['component_members'])) if proposal.get('component_members') else ''
    extra=('\nCUMULATIVE SOURCE COVERAGE: '+json.dumps(proposal['coverage_receipt'])+'\nHISTORICAL MEMBER IDENTITIES: '+json.dumps(proposal.get('historical_identities',[]))+'\nClassify EACH historical identity as compatible, corrected, or unresolved. Corrected needs both its clear identity frame and current relation frames, plus an explanation. Unresolved prevents acceptance. Do not erase a glass door by inspecting only sofa closeups. The LAST supplied image is a shared-scale metric 3D context sheet; it is not an extra camera vote. Earlier images are ordered natural/union/member triplets for View order. Return identity_checks=[{original_member_id,status,evidence_frames,reason}] and accepted_member_ids=[IDs] in addition to the usual keys. A host batch may accept the HOST plus a supported subset of leaves, exclude unsupported leaves; judge the WHOLE accepted subset and every included host edge. Rejected/unclear decisions use accepted_member_ids=[]. A non-host request accepts all members or none. Never let excluded leaves justify accepted members.' if proposal.get('coverage_receipt') else '')
    prompt=(PROMPT+'\n'+instruction+component_note+extra+'\nMembers: '+json.dumps(members)
            +'\nProposal relationship: '+json.dumps({k:proposal[k] for k in ('proposal_kind','host_id','host_kind','host_edges','allowed_relations','generic_complete_link') if k in proposal})
            +'\nCONTEXT ONLY, NEVER MERGE: '+json.dumps([{'id':i,'name':semantics[str(i)].get('name'),'description':semantics[str(i)].get('description'),'context_color_rgb':([255,64,64],[64,255,64],[255,200,0])[j]} for j,i in enumerate(proposal.get('context_ids',[]))])
            +'\nCandidate sources: '+json.dumps(proposal['sources'])
            +'\nPair evidence (cosine, not a probability): '+json.dumps(proposal['pair_evidence'])
            +'\nView order: '+json.dumps(chosen))
    if image_layout==PAIR_LAYOUT:
        prompt=prompt.replace('Natural RGB, cyan UNION support and separately colored MEMBER support are supplied for each view.',
            'Each view supplies TWO pictures: unchanged natural RGB, then separately colored MEMBER support on the SAME crop. The union is exactly the set of member colors; no extra union picture is supplied. CONTEXT-only nodes have the distinct context colors listed below, are not members, and must never be absorbed.')
        prompt=prompt.replace('natural/union/member triplets','natural/member pairs')
    return prompt


def parse_review(text,view_groups,identity_members=None):
    value=json.loads(json_transport_text(text))
    if isinstance(value,dict):value.pop('structure_type',None)
    keys={'decision','relation','name','description','support_views','conflict_views','reason'}
    if identity_members is not None:keys.update({'identity_checks','accepted_member_ids'})
    if not isinstance(value,dict) or set(value)!=keys: raise ValueError('Invalid coarse review schema')
    if identity_members is not None:
        subset=value['accepted_member_ids']
        if not isinstance(subset,list) or any(type(i) is not int for i in subset) or len(subset)!=len(set(subset)):raise ValueError('Invalid accepted member IDs')
        if value['decision']=='accept' and len(subset)<2:raise ValueError('Accepted subset needs at least two members')
        if value['decision']!='accept' and subset:raise ValueError('Nonaccepting decision cannot claim members')
        checks=value['identity_checks']
        if not isinstance(checks,list) or any(not isinstance(x,dict) or set(x)!={'original_member_id','status','evidence_frames','reason'} for x in checks):raise ValueError('Invalid historical identity checks')
        ids=[x['original_member_id'] for x in checks]
        if len(ids)!=len(set(ids)) or set(ids)!=set(identity_members):raise ValueError('Historical identity IDs must be covered exactly')
        for x in checks:
            if x['status'] not in {'compatible','corrected','unresolved'} or not isinstance(x['reason'],str) or not x['reason'].strip():raise ValueError('Invalid identity conflict explanation')
            if not isinstance(x['evidence_frames'],list) or any(fid not in view_groups for fid in x['evidence_frames']):raise ValueError('Unprovided identity evidence')
    if value['decision'] not in {'accept','reject','unclear'}: raise ValueError('Invalid coarse decision')
    if value['relation'] is not None and value['relation'] not in RELATIONS: raise ValueError('Invalid assembly relation')
    for key in ('description','reason'):
        if not isinstance(value[key],str) or not value[key].strip(): raise ValueError('Missing coarse explanation')
    for key in ('support_views','conflict_views'):
        if not isinstance(value[key],list) or any(not isinstance(fid,str) or fid not in view_groups for fid in value[key]):
            raise ValueError('Review cited a view not supplied')
    if value['decision']=='accept':
        if value['relation'] is None or not isinstance(value['name'],str) or not value['name'].strip():
            raise ValueError('Accepted assembly needs relation and name')
        normalized=normalize_structure_name(value['name'])
        if value['name'].strip().lower() in {'unknown','unresolved','room','null'}: raise ValueError('Invalid assembly name')
        if value['conflict_views']:
            value={**value,'decision':'unclear','reason':'Explicit visual conflict; '+value['reason']}
            if identity_members is not None:value['accepted_member_ids']=[]
        elif len({view_groups[fid] for fid in value['support_views']})<POLICY['minimum_view_groups']:
            value={**value,'decision':'unclear','reason':'A coarse merge needs evidence from two distinct view groups; '+value['reason']}
            if identity_members is not None:value['accepted_member_ids']=[]
    return value


def expand_review_proposal(proposal,active,pairs,counts):
    """Expand to complete prior assemblies; never infer a union from accepted edges."""
    group=set(proposal['members'])
    for old in active:
        if group.intersection(old['members']):group.update(old['members'])
    group=sorted(group)
    if any(set(group)<=set(old['members']) for old in active):return None
    if group==proposal['members']:return copy.deepcopy(proposal)
    if len(group)>POLICY['maximum_members']:return None
    pair_rows=[]
    host=proposal.get('host_id') if proposal.get('proposal_kind') in {'shelf_host','assembly_host'} else None
    required=([(min(host,i),max(host,i)) for i in group if i!=host] if host is not None
              else [(a,b) for pos,a in enumerate(group) for b in group[pos+1:]])
    for a,b in required:
        pair=pairs.get((a,b))
        if pair is None or (host is not None and host not in pair.get('host_ids',[])):return None
        pair_rows.extend(e for e in pair['pair_evidence'] if e['members']==[a,b])
    complete=all((a,b) in pairs and pairs[(a,b)]['distance_m']<=POLICY['proposal_distance_m']
        for pos,a in enumerate(group) for b in group[pos+1:])
    contexts=set(proposal.get('context_ids',[]))
    # Table context must support ALL pair relationships even for a host expansion.
    all_pairs=[(a,b) for pos,a in enumerate(group) for b in group[pos+1:]]
    for a,b in all_pairs:contexts &= set(pairs.get((a,b),{}).get('context_ids',[]))
    allowed=list(proposal.get('allowed_relations',[]))
    if host is not None:
        allowed=[r for r in allowed if r!='same_object_fragments']
        if complete:allowed.append('same_object_fragments')
    if contexts:
        pair_rows=[e for a,b in all_pairs for e in pairs[(a,b)]['pair_evidence'] if e['members']==[a,b]]
    elif 'tabletop_clutter' in allowed:allowed.remove('tabletop_clutter')
    small=[i for i in group if counts[str(i)]<POLICY['small_points']]
    large=[i for i in group if counts[str(i)]>=POLICY['small_points']]
    return {**copy.deepcopy(proposal),'members':group,
        'sources':sorted(set(proposal['sources'])|{'expanded_whole_assembly_recheck'}),
        'member_point_counts':{str(i):counts[str(i)] for i in group},
        'small_member_ids':small,'large_member_ids':large,
        'review_batch':'large_object_similarity' if len(large)>=2 else 'small_object_merge',
        'pair_evidence':[e for a,b in all_pairs for e in pairs[(a,b)]['pair_evidence'] if e['members']==[a,b]] if complete else pair_rows,
        'generic_complete_link':complete,'context_ids':sorted(contexts-set(group)),
        **({'allowed_relations':allowed} if 'allowed_relations' in proposal else {}),
        'distance_m':max(pairs[(a,b)]['distance_m'] for a,b in required),
        **({'host_edges':[[host,i] for i in group if i!=host]} if host is not None else {})}


def restrict_review_subset(proposal,subset):
    """Only a displayed host subset; never construct a union from independent API answers."""
    value=copy.deepcopy(proposal);value['review_supplied_members']=list(value['members']);value['members']=list(subset)
    value['member_point_counts']={str(i):value['member_point_counts'][str(i)] for i in subset}
    value['small_member_ids']=[i for i in subset if value['member_point_counts'][str(i)]<POLICY['small_points']]
    value['large_member_ids']=[i for i in subset if i not in value['small_member_ids']]
    value['review_batch']='large_object_similarity' if len(value['large_member_ids'])>=2 else 'small_object_merge'
    value['host_edges']=[e for e in value.get('host_edges',[]) if set(e)<=set(subset)]
    value['pair_evidence']=[e for e in value['pair_evidence'] if set(e['members'])<=set(subset)]
    if value.get('component_members'):value['component_members']={str(i):value['component_members'][str(i)] for i in subset}
    return value


@timed('review.view_selection')
def select_review_views(proposal,support):
    """Select complementary frames whose union visibly covers every proposed member."""
    members=proposal['members']
    frame_groups=support['view_groups']['frame_to_group'];frames={}
    for fid in support['frames']:
        counts=support.get('review_counts',{}).get(fid)
        if counts is None:
            ids,counts=np.unique(support['frames'][fid]['owner'],return_counts=True);counts=dict(zip(ids.tolist(),counts.tolist()))
        visible={i for i in members if counts.get(i,0)>=32}
        if visible:frames[fid]=(visible,sum(counts.get(i,0) for i in visible))
    chosen=[];covered=set();used=set()
    limit=max(POLICY['shelf_review_views'],len(members)) if proposal.get('proposal_kind') in {'shelf_host','assembly_host'} else max(3,len(members))
    while frames and len(chosen)<limit and (covered!=set(members) or len(chosen)<2):
        def gain(fid):
            visible,total=frames[fid];group=frame_groups[fid]
            return (len(visible-covered),int(group not in used),
                    sum(min(support.get('review_counts',{}).get(fid,{}).get(i,0),512) for i in visible-covered),
                    total,str(fid))
        fid=max(frames,key=gain);visible,_=frames.pop(fid)
        group=frame_groups[fid]
        if group in used:continue
        chosen.append(fid);covered.update(visible);used.add(group)
    missing=set(members)-covered
    return chosen,{'members':list(members),'visible_members':sorted(covered),
                   'unobservable_members':sorted(missing),'groups_per_member':{
                       str(i):sum(i in value[0] for value in frames.values()) for i in members},
                   'sufficient':not missing}


@timed('review.validate')
def validate_relation_support(decision,proposal,chosen,support):
    if decision['decision']!='accept':return decision
    if proposal.get('coverage_receipt'):
        if not proposal['coverage_receipt']['sufficient']:return {**decision,'decision':'unclear','reason':'Incomplete source coverage'}
        checks={x['original_member_id']:x for x in decision.get('identity_checks',[])}
        accepted_original={int(m) for group in (proposal.get('component_members') or {str(i):[i] for i in proposal['members']}).values() for m in group}
        for item in proposal.get('historical_identities',[]):
            if item['original_member_id'] not in accepted_original:continue
            check=checks.get(item['original_member_id'])
            if check is None or check['status']=='unresolved' or item['identity_frame'] not in check['evidence_frames']:
                return {**decision,'decision':'unclear','reason':'Historical identity evidence not resolved; '+decision['reason']}
            if check['status']=='corrected' and not set(check['evidence_frames'])&set(decision['support_views']):
                return {**decision,'decision':'unclear','reason':'Identity correction lacks relationship evidence; '+decision['reason']}
    if proposal.get('proposal_kind') in {'shelf_host','assembly_host'}:
        if decision['relation'] not in proposal.get('allowed_relations',['shelf_contents']):
            return {**decision,'decision':'unclear','reason':'Host-star proposal requires its explicit allowed relation; '+decision['reason']}
        approved={fid:support['frames'][fid] for fid in decision['support_views']}
        _,audit=select_review_views(proposal,{**support,'frames':approved})
        if not audit['sufficient']:
            return {**decision,'decision':'unclear','reason':'Every accepted member needs one clear supporting view; '+decision['reason']}
        if decision['relation']=='same_object_fragments':
            if not proposal.get('generic_complete_link',False):
                return {**decision,'decision':'unclear','reason':'Same-object route requires complete-link pair gates; '+decision['reason']}
            generic={k:v for k,v in proposal.items() if k not in {'host_id','host_edges','proposal_kind','context_ids'}}
            sufficient=select_review_views(generic,{**support,'frames':approved})[1]['sufficient']
            if not sufficient:
                return {**decision,'decision':'unclear','reason':'Every accepted member needs one clear supporting view; '+decision['reason']}
    if decision['relation']=='tabletop_clutter':
        contexts=proposal.get('context_ids',[])
        common=set(contexts)
        if not common:return {**decision,'decision':'unclear','reason':'Tabletop clutter requires a displayed table context; '+decision['reason']}
        for fid in decision['support_views']:
            counts=support.get('review_counts',{}).get(fid)
            if counts is None:
                ids,n=np.unique(support['frames'][fid]['owner'],return_counts=True);counts=dict(zip(ids.tolist(),n.tolist()))
            common &= {i for i in contexts if counts.get(i,0)>=32}
        if not common:return {**decision,'decision':'unclear','reason':'Same table context not visible in all cited groups; '+decision['reason']}
        if any(e['distance_m']>POLICY['proposal_distance_m'] for e in proposal['pair_evidence']):
            return {**decision,'decision':'unclear','reason':'Tabletop clutter requires bounded complete-link distances; '+decision['reason']}
        approved={fid:support['frames'][fid] for fid in decision['support_views']}
        generic={k:v for k,v in proposal.items() if k not in {'host_id','host_edges','proposal_kind'}}
        sufficient=select_review_views(generic,{**support,'frames':approved})[1]['sufficient']
        if not sufficient:
            return {**decision,'decision':'unclear','reason':'Every member needs at least one clear supporting view; '+decision['reason']}
    return decision


TRANSPORT_POLICY={'version':'bounded_png_review_v2_scaled_fallback','maximum_body_bytes':8*1024**2,
                  'minimum_side':512,'minimum_palette_colors':64}

def prepare_review_transport(images,prompt,out,key):
    """One decode and at most three encodes per unique image, immutable receipt reuse."""
    import io
    from .stage_evidence import nested_assets
    original=[dict(a) for a in images]
    def body_bytes(payloads):
        return len(prompt.encode('utf-8'))+16384+sum(4*((len(b)+2)//3)+256 for b in payloads)
    unique={a['sha256']:a for a in original};lengths={}
    for sha,a in unique.items():
        ref=asset(a['path'])
        if ref['sha256']!=sha:raise ValueError('Review transport input changed')
        lengths[sha]=ref['bytes']
    before=len(prompt.encode('utf-8'))+16384+sum(4*((lengths[a['sha256']]+2)//3)+256 for a in original)
    signature=json_sha({'images':original,'prompt':prompt,'policy':TRANSPORT_POLICY,'encoder':'minimum_and_predicted_v6'})
    folder=Path(out)/'request_transport'/signature[:24];receipt=folder/'receipt.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['binding']!=signature:raise ValueError('Transport receipt binding changed')
        nested_assets(saved['audit']);nested_assets(saved['images'])
        return saved['images'],saved['audit']
    if before<=TRANSPORT_POLICY['maximum_body_bytes']:
        return original,{'policy':TRANSPORT_POLICY,'before_body_bytes':before,'body_bytes_upper_bound':before,
                         'image_count':len(images),'changed':False,'sufficient':True}
    budget=TRANSPORT_POLICY['maximum_body_bytes']
    # PNG at 512/64 is the existing quality floor. Also encode the intermediate color tier and at most ONE predicted
    # higher-quality tier in the same decode. Never run six full-image passes.
    ratio=before/max(1,budget)
    tier=(1024,256) if ratio<4 else (768,256) if ratio<8 else (512,128)
    encoded={};upgraded={};medium={}
    levels=[(512,64,encoded),(512,128,medium)]+([] if tier==(512,128) else [(*tier,upgraded)])
    counts={sha:sum(a['sha256']==sha for a in original) for sha in unique}
    minimum_size=len(prompt.encode('utf-8'))+16384
    impossible=minimum_size+256*len(images)>budget
    for sha,a in unique.items():
        if impossible:break
        for side,colors,store in levels:
            variant=json_sha({'sha256':sha,'side':side,'colors':colors,'encoder':'bounded_png_v5'})
            path=Path(out)/'transport_store'/(variant+'.png')
            meta=path.with_suffix('.json')
            if meta.exists():
                ref=json.loads(meta.read_text());nested_assets(ref)
                store[sha]=path.read_bytes()
        missing=any(sha not in store for _,_,store in levels)
        if missing:
            with Image.open(a['path']) as im:
                decoded=im.convert('RGB')
                for side,colors,store in levels:
                    if sha in store:continue
                    image=decoded.copy();image.thumbnail((side,side),Image.Resampling.LANCZOS)
                    image=image.quantize(colors=colors,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE)
                    buf=io.BytesIO()
                    # Preserve the old minimum-tier encoding feasibility exactly;
                    # the predicted higher tier uses fast lossless PNG encoding.
                    image.save(buf,format='PNG',compress_level=1,optimize=side==512);store[sha]=buf.getvalue()
                    variant=json_sha({'sha256':sha,'side':side,'colors':colors,'encoder':'bounded_png_v5'})
                    path=Path(out)/'transport_store'/(variant+'.png');path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(store[sha]);atomic_json(path.with_suffix('.json'),asset(path))
        minimum_size+=counts[sha]*(4*((len(encoded[sha])+2)//3)+256)
        # A lower bound: processed minimum-tier images already exceed the whole budget.
        impossible=minimum_size>budget
    audit={'policy':TRANSPORT_POLICY,'before_body_bytes':before,'image_count':len(images),
        'changed':False,'sufficient':False,'body_bytes_upper_bound':minimum_size,
        'encoder':'minimum_and_predicted_v6','processed_unique_images':len(encoded)}
    if impossible:
        # Preserve every selected view, falling back to compact full-color JPEG
        # only after the preferred palette-preserving tier exceeds the cap.
        from .multiview_targets import prepare_transport
        result,fallback=prepare_transport(original,prompt,out,maximum=TRANSPORT_POLICY['maximum_body_bytes'])
        if fallback.get('body_bytes_upper_bound',budget+1)<=budget:
            audit.update(fallback,policy=TRANSPORT_POLICY,changed=True,
                         fallback='all_views_full_color_scaled_jpeg')
            atomic_json(receipt,{'binding':signature,'images':result,'audit':audit});return result,audit
        audit.update(reason='all preserved-view encodings exceed request budget; no request sent',
            size_is_lower_bound=len(encoded)<len(unique),fallback=fallback)
        atomic_json(receipt,{'binding':signature,'images':[],'audit':audit});return [],audit
    selected=(512,64,encoded,minimum_size)
    for side,colors,store in levels[1:]:
        size=body_bytes([store[a['sha256']] for a in original])
        if size<=budget:selected=(side,colors,store,size)
    side,colors,chosen,selected_size=selected
    result=[]
    for a in original:
        variant=json_sha({'sha256':a['sha256'],'side':side,'colors':colors,'encoder':'bounded_png_v5'})
        result.append(asset(Path(out)/'transport_store'/(variant+'.png')))
    audit.update(sufficient=True,changed=True,body_bytes_upper_bound=selected_size,
        maximum_side=side,palette_colors=colors,resize='LANCZOS',quantization='FASTOCTREE, no dither',
        original_images=original,request_images=result)
    atomic_json(receipt,{'binding':signature,'images':result,'audit':audit})
    return result,audit


def _review_fixed_assemblies(plan,source,support,semantics,settings,out,*,prompt_builder=None):
    from .stages.final_object_refinement import crop_observation
    from .stages.target_recognition import call,extract
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frames={str(f['frame_id']):f for f in source['frames']}
    frame_groups=support['view_groups']['frame_to_group']
    PROFILE.configure(out)
    if 'review_counts' not in support:
        support={**support,'review_counts':VisibilityIndex(support).counts}
    results=[];reviewed=set();skipped=[];rgb_pool=RGBPool()
    pairs={tuple(p['members']):p for p in plan if len(p['members'])==2}
    all_counts={k:v for p in plan for k,v in p['member_point_counts'].items()}
    for original in plan:
        active=[r for r in results if r.get('active_for_partition')]
        if prompt_builder is not None:
            # Fine identities have already been assembled in the first round.
            # Legacy fine pair API stays pair-only. Evidence-backed multi-group
            # review uses the bounded local partition executor.
            consumed={i for row in active for i in row['members']}
            if len(original['members'])!=2 or consumed.intersection(original['members']):
                skipped.append({'members':original['members'],'reason':'fine_pair_already_repaired_or_not_pair'})
                continue
            proposal=copy.deepcopy(original)
        else:
            proposal=expand_review_proposal(original,active,pairs,all_counts)
        if proposal is None:
            skipped.append({'members':original['members'],'reason':'already_contained_or_expanded_relation_gate_failed'})
            continue
        group=proposal['members'];group_key=tuple(group)
        if group_key in reviewed:
            skipped.append({'members':original['members'],'expanded_members':group,'reason':'duplicate_whole_group'})
            continue
        reviewed.add(group_key)
        key=json_sha({'proposal':proposal,'policy':POLICY,'owner':support['owner_partition_sha256']})[:24]
        chosen,view_audit=select_review_views(proposal,support)
        if support.get('coverage_index') is not None and prompt_builder is None:
            from .review_coverage import select_coverage_views
            from .review_evidence import historical_identity_evidence
            historical=historical_identity_evidence(proposal,support['coverage_index'],support['original_semantics'])
            proposal['identity_member_ids']=[x['original_member_id'] for x in historical]
            chosen,coverage=select_coverage_views(proposal,support['coverage_index'],chosen)
            # Always transport strongest original-identity views, even when aggregate coverage is reached.
            chosen=list(dict.fromkeys(chosen+[x['identity_frame'] for x in historical]))
            chosen,coverage=select_coverage_views(proposal,support['coverage_index'],chosen)
            proposal['coverage_receipt']=coverage;proposal['historical_identities']=historical
            view_audit={**view_audit,'coverage':coverage,'sufficient':view_audit['sufficient'] and coverage['sufficient']}
        if not view_audit['sufficient']:
            results.append({**proposal,'decision':{'decision':'unclear','reason':'insufficient distinct visible view groups'},
                            'observations':[],'view_audit':view_audit,'active_for_partition':False})
            continue
        # Existing paid records keep their exact old images/prompt. New requests
        # use pairs; a layout change must never invalidate/relabel a paid decision.
        cp=out/('gpt_'+key+'.json')
        prior=json.loads(cp.read_text()) if cp.exists() else None
        layout=prior.get('image_layout',LEGACY_LAYOUT) if prior else PAIR_LAYOUT
        if prompt_builder:
            prompt=prompt_builder(proposal,semantics,chosen)
            if layout==PAIR_LAYOUT:
                prompt=prompt.replace('natural, cyan-union and individually colored member pictures',
                    'natural and individually colored member pictures; the member colors together define the union')
        else:prompt=review_prompt(proposal,semantics,chosen,image_layout=layout)
        from .review_evidence import render_component_context
        with PROFILE.span('review.evidence_prepare',request=key,views=len(chosen)):
            images,observations=prepare_images(proposal,chosen,source,support,frames,settings,out,key,prompt,
                layout,rgb_pool,crop_observation,render_component_context)
        binding=json_sha({'prompt':prompt,'images':images,'settings':settings.public(),'policy':POLICY})
        cp=out/('gpt_'+key+'.json')
        record=json.loads(cp.read_text()) if cp.exists() else {'binding':binding,'attempts':[], 'model':settings.public(),'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'policy':POLICY,'review_batch':proposal['review_batch'],'image_layout':layout}
        # Completed legacy reviews reuse their exact paid evidence. Failed/new
        # reviews get a bounded transport without changing selected source views.
        legacy_binding=binding
        parsed=record.get('decision')
        if parsed is not None:
            if record['binding']!=binding and record.get('source_binding')!=binding:
                raise ValueError('Coarse review cache changed; use a fresh run')
            if record.get('transport'):
                from .stage_evidence import nested_assets
                nested_assets(record['transport'])
                for obs in observations:obs['transport_receipt']=record['transport']
        else:
            with PROFILE.span("review.transport_prepare",request=key,images=len(images)):
                images,transport=prepare_review_transport(images,prompt,out,key)
            if not transport['sufficient']:
                results.append({**proposal,'decision':{'decision':'unclear','reason':transport['reason']},
                    'observations':[],'view_audit':{**view_audit,'transport':transport},'active_for_partition':False})
                continue
            binding=json_sha({'prompt':prompt,'images':images,'settings':settings.public(),'policy':POLICY})
            if record['binding'] not in {legacy_binding,binding} or record.get('source_binding',legacy_binding)!=legacy_binding:
                raise ValueError('Coarse review cache changed; use a fresh run')
            if record['binding']!=binding and cp.exists():
                raw=cp.read_bytes();digest=hashlib.sha256(raw).hexdigest()
                archive=out/'request_transport'/('failed_'+key+'_'+digest+'.json')
                archive.parent.mkdir(parents=True,exist_ok=True)
                if not archive.exists():
                    with archive.open('xb') as f:f.write(raw)
                record['previous_transport_failure']=asset(archive)
            for attempt in record['attempts']:attempt.setdefault('transport_binding',record['binding'])
            record.update(binding=binding,source_binding=legacy_binding,transport=transport)
            for obs in observations:obs['transport_receipt']=transport
        parsed=record.get('decision')
        if parsed is not None:
            parsed=copy.deepcopy(parsed)
            if parsed.get('decision')!='accept' and parsed.get('accepted_member_ids'):
                parsed['accepted_member_ids']=[]
            parsed=parse_review(json.dumps(parsed),{fid:frame_groups[fid] for fid in chosen},proposal.get('identity_member_ids'))
        for _ in range(POLICY['max_attempts']-sum(a.get('transport_binding',record['binding'])==record['binding'] for a in record['attempts'])):
            if parsed is not None: break
            attempt={'transport_binding':record['binding']}
            try:
                api_started=__import__('time').perf_counter()
                try:
                    with PROFILE.span('review.client_call',request=key):attempt['response']=call(settings,images,prompt)
                finally:attempt['client_elapsed_s']=__import__('time').perf_counter()-api_started
                parsed=parse_review(extract(attempt['response'],settings.protocol),{fid:frame_groups[fid] for fid in chosen},proposal.get('identity_member_ids'))
            except Exception as exc: attempt['error']=settings.redact(str(exc))
            record['attempts'].append(attempt);record['decision']=parsed;record['members']=group;record['views']=chosen;write_json(cp,record)
            if '413' in attempt.get('error','') and 'too large' in attempt['error'].lower():break
        if parsed is None: raise ValueError('Required coarse assembly review failed: '+key)
        for obs in observations: obs['call']=asset(cp)
        if proposal.get('coverage_receipt') and parsed['decision']=='accept':
            subset=sorted(parsed['accepted_member_ids']);supplied=list(proposal['members'])
            host=proposal.get('host_id')
            if not set(subset)<=set(supplied) or (host is None and subset!=sorted(supplied)) or (host is not None and host not in subset):
                parsed={**parsed,'decision':'unclear','reason':'Invalid accepted subset for supplied host/group; '+parsed['reason']}
            elif subset!=sorted(supplied):
                proposal=restrict_review_subset(proposal,subset)
                _,coverage=select_coverage_views(proposal,support['coverage_index'],chosen)
                proposal['coverage_receipt']=coverage
        parsed=validate_relation_support(parsed,proposal,chosen,support)
        if prompt_builder is not None and parsed.get('decision')=='accept' and parsed.get('relation') not in proposal.get('allowed_relations',[]):
            parsed={**parsed,'decision':'unclear','reason':'Relation outside fine same-instance policy; '+parsed['reason']}
        accepted=parsed['decision']=='accept'
        group=proposal['members']
        if accepted:
            for old in results:
                if old.get('active_for_partition') and set(old['members']).intersection(group):
                    if not set(old['members'])<=set(group):raise AssertionError('Partial accepted assembly overwrite')
                    old['active_for_partition']=False;old['superseded_by']=list(group)
        results.append({**proposal,'decision':parsed,'observations':observations,'active_for_partition':accepted,'view_audit':view_audit})
    write_json(out/'review_audit.json',{'planned':len(plan),'reviewed_groups':len(reviewed),
        'skipped_groups':len(skipped),'skipped':skipped,'view_insufficient':sum(not r.get('view_audit',{}).get('sufficient',False) for r in results),
        'accepted_active':sum(r.get('active_for_partition',False) for r in results),
        'rejected':sum(r['decision']['decision']=='reject' for r in results),'policy':POLICY})
    write_json(out/'decisions.json',results)
    PROFILE.flush()
    return results


@timed('review.component_state')
def _current_components(owner,semantics,features,results):
    """Exact current partition; representative IDs are original minimum member IDs."""
    active=[r for r in results if r.get('active_for_partition')]
    used=set();components={};current_semantics={};current_features={}
    for result in active:
        members=sorted(result['members'])
        if used.intersection(members):raise AssertionError('Current assemblies overlap')
        used.update(members);representative=members[0];components[representative]=members
        decision=result['decision']
        current_semantics[str(representative)]={k:decision.get(k) for k in ('name','description')}
    for member in np.unique(owner):
        member=int(member)
        if member>0 and member not in used:
            components[member]=[member]
            current_semantics[str(member)]=copy.deepcopy(semantics[str(member)])
    counts=dict(zip(*np.unique(owner,return_counts=True)))
    remap=np.arange(int(owner.max())+1,dtype=np.int64)
    for representative,members in components.items():
        remap[members]=representative
        if len(members)==1:
            current_features[str(representative)]=features.get(str(representative),{})
            continue
        vectors=[(_visual_feature(features.get(str(m),{})),int(counts[m])) for m in members]
        # A partial/different-space aggregate cannot supply a visual proposal.
        if any(v is None for v,n in vectors) or len({v[0] for v,n in vectors})!=1:continue
        vector=sum(v[1]*n for v,n in vectors);norm=float(np.linalg.norm(vector))
        if norm>0:
            current_features[str(representative)]={'visual':{'valid':True,
                'feature_space_id':vectors[0][0][0],'values':(vector/norm).tolist(),
                'usage':'candidate_only_point_weighted_component_aggregate'}}
    return components,remap,current_semantics,current_features


def review_coarse_assemblies(plan,source,support,semantics,settings,out,*,prompt_builder=None,geometry=None,batch_mode=False):
    """Coarse only: re-propose exact whole components until no new union is accepted.

    Fine supplies prompt_builder and no geometry, retaining its original pair gates.
    Whole components are displayed as two colored members; output membership remains
    flattened in the ORIGINAL owner namespace for existing export/lineage consumers.
    """
    if geometry is not None and prompt_builder is None and batch_mode:
        from .local_partition_review import review_regions
        return review_regions(plan,source,support,semantics,settings,out,geometry)
    if geometry is not None and prompt_builder is not None:
        raise ValueError('Current-component reproposal is coarse-only')
    out=Path(out)
    PROFILE.configure(out)
    visibility=VisibilityIndex(support)
    support={**support,'review_counts':visibility.counts}
    if geometry is not None:
        from .observation_index import ObservationIndex
        support={**support,'coverage_index':ObservationIndex(geometry['owner'],support,out/'coverage_index'),
                 'coverage_geometry':geometry,'original_semantics':semantics}
    results=_review_fixed_assemblies(plan,source,support,semantics,settings,out,prompt_builder=prompt_builder)
    if geometry is None:return results
    points=np.asarray(geometry['points']);owner=np.asarray(geometry['owner'])
    features=geometry['features']
    geometry_index=GeometryIndex(points,owner)
    if len(points)!=len(owner):raise ValueError('Component geometry/owner lengths differ')
    expected=json_sha(owner.astype(np.int64).tolist())
    if expected!=support['owner_partition_sha256']:raise ValueError('Component geometry/support partition differs')
    initial_audit=json.loads((out/'review_audit.json').read_text())
    original_counts=dict(zip(*np.unique(owner,return_counts=True)))
    initial_components=len(original_counts)-(0 in original_counts)
    initial_reviewed={json_sha({'members':sorted(r.get('review_supplied_members',r['members'])),
        'context_members':[[int(i)] for i in r.get('context_ids',[])]}) for r in results if r.get('observations')}
    attempted=set();audit=[];round_index=0
    while True:
        components,remap,current_semantics,current_features=_current_components(owner,semantics,features,results)
        if not any(len(m)>1 for m in components.values()):break
        current_owner=remap[owner]
        with PROFILE.span('review.component_planning'):
            candidates=plan_coarse_assemblies(points,current_owner,current_semantics,[],features=current_features,geometry_index=geometry_index,components=components)
        candidates=[p for p in candidates if (len(p['members'])==2 or p.get('proposal_kind') in {'shelf_host','assembly_host'}) and
                    any(len(components[i])>1 for i in p['members'])]
        current_support=None;changed=False
        for candidate in candidates:
            member_sets=[components[i] for i in candidate['members']]
            original_members=sorted(m for members in member_sets for m in members)
            context_members=[components[i] for i in candidate.get('context_ids',[])]
            # Same exact union/context is not paid for twice, even if regrouped.
            signature=json_sha({'members':original_members,'context_members':context_members})
            if signature in attempted or signature in initial_reviewed:continue
            attempted.add(signature)
            if current_support is None:
                current_support={**support,'owner_partition_sha256':json_sha(current_owner.astype(np.int64).tolist()),
                    'frames':RemappedFrames(support['frames'],remap),
                    'review_counts':visibility.remapped(components)}
            local=copy.deepcopy(candidate)
            local['sources']=sorted(set(local['sources'])|{'current_whole_component_reproposal'})
            local['component_members']={str(i):components[i] for i in local['members']}
            result=_review_fixed_assemblies([local],source,current_support,current_semantics,settings,
                out/'components'/signature)[0]
            reviewed_members=sorted(m for i in result['members'] for m in components[i])
            flattened={**result,'members':reviewed_members,'component_members':{str(i):components[i] for i in result['members']},
                'review_member_ids':list(result['members']),'review_round':round_index+1}
            # View audits and member colors refer to complete displayed components.
            flattened['member_point_counts']={str(m):int(original_counts[m]) for m in reviewed_members}
            if result.get('active_for_partition'):
                for old in results:
                    if old.get('active_for_partition') and set(old['members']).intersection(reviewed_members):
                        if not set(old['members'])<=set(reviewed_members):raise AssertionError('Partial component replacement')
                        old['active_for_partition']=False;old['superseded_by']=reviewed_members
                changed=True
            results.append(flattened)
            audit.append({'round':round_index+1,'members':original_members,
                'component_members':local['component_members'],'distance_m':local['distance_m'],
                'review_batch':local['review_batch'],'decision':result['decision'],
                'view_audit':result['view_audit'],'request_key':signature})
            if changed:break  # Recompute proposals on the NEW exact partition.
        if not changed:break
        round_index+=1
        if round_index>=initial_components:raise AssertionError('Non-decreasing component iteration')
    active=[r for r in results if r.get('active_for_partition')]
    members=[m for r in active for m in r['members']]
    if len(members)!=len(set(members)):raise AssertionError('Final coarse assemblies overlap')
    write_json(out/'component_review_audit.json',{'policy':POLICY,'accepted_updates':round_index,
        'attempted_unions':len(attempted),'converged':True,'reviews':audit,
        'termination':'no unreviewed eligible union accepted; unchanged unions not retried',
        'source_membership_changed':False})
    write_json(out/'review_audit.json',{**initial_audit,'initial_fixed_plan':initial_audit,
        'component_attempted_unions':len(attempted),'component_accepted_updates':round_index,
        'reviewed_groups':initial_audit['reviewed_groups']+len(audit),
        'view_insufficient':sum(not r.get('view_audit',{}).get('sufficient',False) for r in results),
        'accepted_active':len(active),'rejected':sum(r['decision']['decision']=='reject' for r in results)})
    write_json(out/'decisions.json',results)
    PROFILE.flush()
    return results
