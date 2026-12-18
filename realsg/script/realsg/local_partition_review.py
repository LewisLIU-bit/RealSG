"""Frozen spatial regions, bounded evidence, concurrent remote review and local boundary repair.

No recursive full-scene component growth. Candidate edges schedule evidence, never
constitute accepted unions. Only explicitly reviewed complete groups are committed.
"""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import copy,json,time,threading
import numpy as np
from .frontend_contract import json_sha
from .stage_evidence import asset,nested_assets,json_transport_text,source_dependency_assets
from .review_images import RGBPool,PAIR_LAYOUT,prepare_images,atomic_json,MEMBER_PALETTE
from .review_index import VisibilityIndex,RemappedFrames
from .runtime_profile import PROFILE
from .progress import report

POLICY={'schema':'frozen_local_partition_v3','remote_concurrency':3,'soft_members':12,
        'maximum_members':18,'initial_views':4,'maximum_region_views':8,'supplement_views':3,
        'maximum_attempts':2,'maximum_boundary_passes':2,'minimum_visible_samples':32,
        'spatial_span_m':2.0,'maximum_output_tokens':8192}

# Transport retries do not change images, semantic attempts, or candidate gates.
TRANSPORT_POLICY={'rate_limit_retries':2,'rate_limit_delays_s':[15.,30.],
                  'connection_retries':2}
def is_rate_limit(record):
    text=str(record.get('error','')).lower()
    response=record.get('response',{})
    code=(response.get('error') or {}).get('code') if isinstance(response,dict) else None
    return (record.get('error_type')=='RateLimitError' or code=='rate_limit_exceeded'
            or 'rate_limit_exceeded' in text or ('429' in text and 'rate' in text))


def is_upstream_busy(record):
    response=record.get('response');error=response.get('error') if isinstance(response,dict) else None
    return (record.get('error_type')=='InternalServerError' or
            isinstance(error,dict) and error.get('type')=='upstream_error')


class RateLimitGate:
    """After a 429, drain concurrent requests and use one caller for this batch."""
    def __init__(self):
        self.condition=threading.Condition();self.active=0;self.serial=False;self.until=0.
    def enter(self):
        with self.condition:
            while True:
                delay=self.until-time.monotonic()
                if delay>0:self.condition.wait(delay)
                elif self.serial and self.active:self.condition.wait()
                else:self.active+=1;return
    def leave(self,delay=None):
        with self.condition:
            self.active-=1
            if delay is not None:
                self.serial=True;self.until=max(self.until,time.monotonic()+delay)
            self.condition.notify_all()


def retain_transport_binding(out,phase,inputs):
    """Freeze task inputs separately from the historical creator fingerprint."""
    from .cache_contract import completed_reuse,verify_data_assets
    binding=json_sha(inputs);root=Path(out);path=root/(phase+'_inputs.json')
    if not path.exists():
        # A legacy hash alone cannot establish that task data are unchanged.
        plan=root/(phase+'_plan.json')
        if plan.exists() and json.loads(plan.read_text()).get('binding')!=binding:
            raise ValueError('Legacy review has no comparable inputs; prepare an explicit restart')
        atomic_json(path,{'binding':binding,'inputs':inputs})
        return binding
    old=json.loads(path.read_text());prior=old.get('inputs',{})
    if old.get('binding')!=json_sha(prior) or not completed_reuse(prior,inputs):
        raise ValueError('Spatial review inputs changed; prepare an explicit restart')
    verify_data_assets(inputs)
    return old['binding']


def load_frozen_phase_plan(path,generated,binding,component_ids,frame_ids):
    """Resume the exact task plan after transport failure; never re-plan a frozen phase."""
    path=Path(path)
    if not path.exists():
        atomic_json(path,generated)
        return generated
    frozen=json.loads(path.read_text())
    if frozen.get('phase')!=generated['phase'] or frozen.get('binding')!=binding:
        raise ValueError('Frozen spatial review binding changed')
    expected={str(i):list(map(int,g)) for i,g in generated['components'].items()}
    saved={str(i):list(map(int,g)) for i,g in frozen.get('components',{}).items()}
    if saved!=expected:
        raise ValueError('Frozen spatial review components differ from replayed prior decisions')
    if not isinstance(frozen.get('tasks'),list) or not isinstance(frozen.get('cross_edges'),list):
        raise ValueError('Frozen spatial review plan is malformed')
    active=set(map(int,component_ids));frames=set(map(str,frame_ids));used=set()
    for task in frozen['tasks']:
        members=task.get('members')
        if not isinstance(members,list) or len(members)<2 or len(members)!=len(set(members)) or not set(members)<=active:
            raise ValueError('Frozen spatial review task has invalid component membership')
        if used.intersection(members):
            raise ValueError('Frozen spatial review tasks overlap')
        used.update(members)
        if any(not set(e.get('members',[]))<=set(members) for e in task.get('edges',[])):
            raise ValueError('Frozen spatial review task edge escapes its members')
        chosen=task.get('chosen')
        if not isinstance(chosen,list) or not set(map(str,chosen))<=frames:
            raise ValueError('Frozen spatial review task references unavailable frames')
    for edge in frozen['cross_edges']:
        if not set(edge.get('members',[]))<=active:
            raise ValueError('Frozen spatial review cross-edge references unknown components')
    return frozen


def edge_key(e):return tuple(sorted(map(int,e['members'])))


def plan_regions(pairs,centers,counts,semantics):
    """Disjoint spatial neighbourhoods; every omitted cross edge stays explicit."""
    from .coarse_assemblies import category_family,enclosing_name
    edges={edge_key(e):e for e in pairs};adj=defaultdict(dict)
    def strength(a,b,e):
        gap=e.get('distance_m',.2);shared=sum(min(v.get(a,0),v.get(b,0)) for v in counts.values())
        best=min(sum(v.get(a,0) for v in counts.values()),sum(v.get(b,0) for v in counts.values()))
        common=shared/max(1,best)
        return 1/(1+gap/.1)+min(common,1)+1.5*bool(e.get('host_ids'))
    for (a,b),e in edges.items():adj[a][b]=adj[b][a]=strength(a,b,e)
    remaining=set(adj);regions=[]
    while remaining:
        seed=max(remaining,key=lambda i:(sum(adj[i].get(j,0) for j in remaining),-i))
        group=[seed];remaining.remove(seed)
        while len(group)<POLICY['maximum_members']:
            candidates=[]
            for node in remaining:
                linked=[i for i in group if node in adj[i]]
                if not linked:continue
                family=category_family(semantics[str(node)].get('name'))
                seed_family=category_family(semantics[str(seed)].get('name'))
                # Structural surfaces do not turn furniture batches into whole-room batches.
                if enclosing_name(semantics[str(node)].get('name')) != enclosing_name(semantics[str(seed)].get('name')) and len(group)>=4:continue
                structural=enclosing_name(semantics[str(seed)].get('name'))
                if structural and family!=seed_family:continue
                span=max(float(np.linalg.norm(centers[node]-centers[i])) for i in group)
                host=seed in edges.get(tuple(sorted((seed,node))),{}).get('host_ids',[])
                if span>POLICY['spatial_span_m'] and not host and len(group)>1 and not structural:continue
                affinity=sum(adj[node].get(i,0) for i in group)/len(group)
                # Keep one supported host footprint together; weak fringe stays for boundary review.
                if len(group)>=POLICY['soft_members'] and not host:continue
                candidates.append((affinity+.5*host,-span,-node,node))
            if not candidates:break
            node=max(candidates)[3];group.append(node);remaining.remove(node)
        regions.append(sorted(group))
    mapping={i:k for k,r in enumerate(regions) for i in r}
    tasks=[]
    for group in regions:
        local=[e for (a,b),e in edges.items() if a in group and b in group]
        if len(group)>1:tasks.append({'members':group,'edges':local})
    cross=[e for (a,b),e in edges.items() if mapping[a]!=mapping[b]]
    return tasks,cross


def readable_members(fid,members,counts,best=None):
    # Visibility threshold scales down for genuinely tiny measured nodes.
    best=best or {i:max(v.get(i,0) for v in counts.values()) for i in members}
    return {i for i in members if counts[fid].get(i,0)>=min(POLICY['minimum_visible_samples'],max(1,.25*best[i]))}


def select_evidence(members,support,*,initial=(),target=None,extra_limit=None):
    counts=support['review_counts'];groups=support['view_groups']['frame_to_group']
    wanted=set(members if target is None else target);best={i:max((v.get(i,0) for v in counts.values()),default=0) for i in members}
    visible={fid:readable_members(fid,members,counts,best) for fid in counts}
    chosen=list(dict.fromkeys(initial));covered=set().union(*(visible[f] for f in chosen)) if chosen else set();used={groups[f] for f in chosen}
    added=0
    while True:
        if extra_limit is not None and added>=extra_limit:break
        need=wanted-covered;options=[]
        for fid in counts:
            if fid in chosen or not visible[fid]:continue
            gain=len(visible[fid]&need)
            quality=sum(min(counts[fid].get(i,0)/max(1,best[i]),1.) for i in members)
            diversity=groups[fid] not in used
            if not need and (len(chosen)>=POLICY['initial_views'] or not diversity):continue
            options.append((gain,int(diversity),quality,str(fid)))
        if not options:break
        fid=max(options)[3]
        if need and not max(options)[0]:break
        chosen.append(fid);covered|=visible[fid];used.add(groups[fid]);added+=1
    # Reverse delete only redundant frames without reducing represented members or camera diversity.
    if not initial:
        for fid in list(reversed(chosen)):
            others=[f for f in chosen if f!=fid]
            if len(others)<min(POLICY['initial_views'],len(chosen)):break
            other_cover=set().union(*(visible[f] for f in others))
            if covered<=other_cover and len({groups[f] for f in others})>=len(used):chosen=others
    return chosen,{'policy':'readable_members_complementary_views_v1','displayed_members':sorted(covered),
        'unobservable_members':sorted(wanted-covered),'selected_frames':chosen,'point_coverage_is_diagnostic_only':True}


def refine_tasks(tasks,support):
    """Split a visually incoherent region rather than preparing dozens of views."""
    pending=deque(tasks);result=[];deferred=[]
    while pending:
        task=pending.popleft();chosen,audit=select_evidence(task['members'],support)
        if len(chosen)>POLICY['maximum_region_views'] and len(task['members'])>2:
            # Partition by best observation, preserving the old edge graph for boundary repair.
            counts=support['review_counts'];order=sorted(task['members'],key=lambda i:(max(counts,key=lambda f:(counts[f].get(i,0),f)),i))
            cut=len(order)//2;halves=[set(order[:cut]),set(order[cut:])]
            for half in halves:
                if len(half)>1:pending.append({'members':sorted(half),'edges':[e for e in task['edges'] if set(e['members'])<=half]})
            deferred += [e for e in task['edges'] if not any(set(e['members'])<=h for h in halves)]
        else:
            result.append({**task,'chosen':chosen,'evidence_audit':audit})
    return result,deferred


def structural_prompt(task, semantics, chosen, active, errors, needs):
    """A surface-only contract avoids furniture rules and quadratic edge metadata."""
    family = task['surface_family']
    rows = [{'id':i, 'color_rgb':MEMBER_PALETTE[n], 'prior_name':semantics[str(i)].get('name'),
             'center_m':task['centers_m'][str(i)], 'size_m':np.round(task['member_extents_m'][str(i)],3).tolist(),
             'readable_frames':task['member_readable_frames'][str(i)]} for n,i in enumerate(task['members'])]
    return f'''GLOBAL STRUCTURAL REVIEW: partition the active {family} patches into natural, regular surfaces.
Each view is FULL natural RGB followed by its colored measured crop. The last sheet shows the
whole scene in XY/XZ/YZ at one scale. Gray is context, not another camera vote. Judge the full
colored extent, use real RGB for material, not overlay colors. Prior labels are fallible.
ORDER OF DECISIONS:
1. Keep different structural levels, EVERY tier and return face of stepped ceilings, different
wall directions at a corner, parallel but distinct walls, and separated rooms independent.
Never combine a blocked pair even through other members. A tight projection against a wall or
ceiling belongs to ONE host even if thick; only a clearly exposed independent span is a beam.
2. Within the same surface and level, SAME MATERIAL + CONTINUITY MUST MERGE. A continuous floor
or ceiling turning around a corner still belongs together. Reunite fragments around openings,
furniture or other occluders when continuation is supported. Neither a large gap nor lack of a
single joint view alone proves separation. Never merge on name, proximity or coplanarity alone.
3. For different materials or a change in layout, either join or separate: prefer coherent
extents and simple natural boundaries, without slivers. Shadows, reflection, paint variation,
ordinary tile joints, grain, camera changes and mask seams do not establish different material.
Never absorb rugs, furniture or separate fixtures. Uncertain continuity stays unresolved.
Return JSON only. Partition every active ID exactly once into groups, unchanged or unresolved.
Only merge whole active members. Cite readable RGB evidence for every member, from two or more
camera groups overall per union. Give a short reason about continuity, material and levels.
For each required pair of active IDs below, report [id1,id2,status] in surface_checks. Use
"same_connected" for same material and continuity on the same surface (MUST share one group;
continuity can be supported through other patches, not just direct edge contact),
"different_material" for a real change within one continuous surface (either decision),
"separate" for a physical boundary
(must stay apart), or "uncertain" for insufficient continuity evidence (do not join).
Use integer IDs. For unresolved IDs request missing views in needs_evidence as objects with
members and reason. For explicit physical boundaries, separations entries have members (two IDs),
reason and support_views. No singleton groups. Other displayed IDs are context.
''' + json.dumps({'response_format':{'groups':[{'members':['IDs'], 'relation':'continuous_'+family,
        'name':family, 'description':'brief', 'support_views':['frame ID'], 'conflict_views':[],
        'reason':'visual evidence'}], 'unchanged':[], 'unresolved':[], 'needs_evidence':[],
        'separations':[], 'surface_checks':[['ID','ID','status']]},
        'members':rows, 'frame_order':chosen, 'camera_groups':task['camera_groups'],
        'blocked_pairs':[p['members'] for p in task['blocked_pairs']],
        'required_pairs':[pair for pair in task['check_pairs'] if set(pair)<=set(active)],
        'validation_errors':list(errors), 'missing_evidence':list(needs)},separators=(',',':')) + '\nACTIVE IDs: '+json.dumps(active)


def parse_structural_partition(raw, task, active, views):
    """Validate the entire answer before locking any subset of a mandatory union."""
    data = json.loads(json_transport_text(raw))
    if not isinstance(data, dict) or not isinstance(data.get('surface_checks'), list):
        raise ValueError('Missing structural continuity checks')
    checks = data.pop('surface_checks')
    result = parse_partition(json.dumps(data), active, views)
    required = {tuple(pair) for pair in task['check_pairs'] if set(pair)<=set(active)}
    groups = [set(g['members']) for g in result['groups']]
    for check in checks:
        if (not isinstance(check,list) or len(check)!=3 or not all(type(i) is int for i in check[:2])
                or check[2] not in ('same_connected','different_material','separate','uncertain')):
            raise ValueError('Invalid surface check')
        pair = tuple(sorted(check[:2]))
        if pair not in required:
            raise ValueError('Duplicate or unexpected structural pair')
        required.remove(pair)
        together = any(set(pair)<=group for group in groups)
        if check[2]=='same_connected' and not together:
            raise ValueError(f'Same-material connected pair {pair} must merge')
        if check[2] in ('separate','uncertain') and together:
            raise ValueError(f'Unsupported structural bridge {pair}')
    if required:
        raise ValueError('Missing structural pair checks: '+str(sorted(required)))
    result['surface_checks'] = checks
    return result


def prompt_for(task,semantics,components,chosen,active,errors=(),needs=()):
    if task.get('global_structure'):
        return structural_prompt(task, semantics, chosen, active, errors, needs)
    from .coarse_assemblies import coarse_partition_rules,RELATIONS
    rules=coarse_partition_rules()
    rules += '\nCOARSE GROUPING: Prefer one coarse node for visibly related nearby similar small items (for example several balloons), and complementary upper/lower portions of one appliance. Keep unrelated furniture and distinct openings separate. Appearance and proximity propose a group; inspect the complete marked support before accepting.\n'
    rules += '\nCOARSE COMPLETENESS: prefer the largest visibly justified complete subject or permitted assembly in this local region. Check backing, side panels, doors, dividers, base and complementary surfaces of the SAME furniture. Mask boundaries, different old names, point counts and different views are not evidence of independent identity. Connection or an explicitly permitted support relationship is required; proximity and appearance alone are insufficient. Correct mistaken wall/furniture names using visible evidence and explain briefly. A whole component containing unrelated wall/floor/ceiling cannot be cleaned or cut by merging.\n'
    rules=rules.replace('Natural RGB, cyan UNION support and separately colored MEMBER support are supplied for each view.',
        'Each camera view has natural RGB then colored MEMBER support; last image is shared-scale 3D context only.')
    rules=rules.replace('Decide about the ENTIRE displayed group, not a subset.',
        'Partition this frozen local region ONCE into final disjoint coarse groups; judge each returned WHOLE group.')
    rules=rules.replace('Allowed relations reflect\nmeasured evidence routes.', 'Candidate relationship routes are fallible cues, not restrictions on a visible valid coarse group.')
    rules=rules.replace('If same_object_fragments is included, ALWAYS consider it even when host_kind', 'ALWAYS consider visibly same_object_fragments even when host_kind')
    rules=rules.replace('RGB coverage and historical identity images\nare supplied in addition to relationship views.','Representative multi-view images and historical member names are supplied.')
    rules += '\nSTRUCTURE NAMES: a wall/floor/ceiling subject is named only as the exact structure word or that word plus " made of <material>"; keep distinct wall decorations and floor attachments separate, even when flush. Do not call a structural subject "wood floor"; say "floor made of wood". Keep "wall clock", "floor lamp", and "ceiling fan" as object names.\n'
    rules=rules.replace('Use the supplied complementary images to judge whole objects and visible relationships. A candidate edge is a fallible scheduling cue, never acceptance evidence.',
        'Use complementary images together: every member needs one clear view, while different members and relationship cues may be supported by different views. Do not require every candidate edge to co-occur in two views. A candidate edge is a fallible scheduling cue, never acceptance evidence.')
    rules += '\nVIEW EVIDENCE: use at least two independent camera groups overall. Each member needs one clear supporting view; different members and relation cues may be supported by complementary views. Do not require every edge or member combination to co-occur in two views.\n'
    rules += '\nBOUNDARY OWNERSHIP: for relation boundary_assignment, add integer recipient to that group; it must be one of its members. Absorb only incidental boundary fragments into this existing recipient. Do not combine both full independent sides. Name the recipient subject alone. Integral trim is NOT incidental spill: use the supported architectural host as instructed above, never nearby furniture, a radiator or a rug. For other incidental fragments between a wall, ceiling or floor and an object, FIRST prefer the visibly supported NON-wall/NON-ceiling/NON-floor object as recipient. For those other fragments, choose a structural recipient only when no object recipient is supported by the marked RGB and 3D surface continuation. Between supported object recipients, choose the better-supported side. This priority applies only to incidental boundary fragments; it does not merge two substantial independent subjects, absorb a complete raised attachment into structure, or permit a context-only recipient. Do not create a mixed boundary identity.\n'
    if task.get('surface_subject_review'):
        rules += '\nRUG REVIEW: reunite only visibly continuous pieces of the same rug, never floor or distinct rugs.\n'
    else:
        rules += '\nReserve unions of two or more wall/floor/ceiling IDs for the global structure pass. Keep them unchanged here. A clearly supported trim or incidental fragment can still join ONE host.\n'
    if task.get('strong_closure_review'):
        rules += '\nBOUNDED CROSS-BATCH COMPLETENESS: inspect the full RGB image followed by the colored MEMBER crop for each frame. The full image supplies scene context; only colored IDs are active. Strong similarity, contact and small size are scheduling cues, not proof. Judge the complete host and every fragment together; correct old names only with visible support. Preserve independent small objects unless an allowed coarse assembly is visibly established.\n'
    rows=[{'id':i,'name':semantics[str(i)].get('name'),'description':semantics[str(i)].get('description'),
        'original_members':components[i],'color_rgb':MEMBER_PALETTE[n],'point_count':task['node_counts'][str(i)]} for n,i in enumerate(task['members'])]
    rules += '\nCOMPLETE COLORED EXTENT: an ID denotes ALL its colored points, including any broad background surface. You cannot declare the wall context when it has the MEMBER color of the proposed group. If an indivisible member spans a wall and its decoration or a floor and its covering, leave it unresolved; do not rename only the salient foreground. Uncolored wall may be context. Broad mixed components require mixed_nodes (unresolved IDs only). Incidental boundary fragments instead use boundary_assignment into one supported recipient; never create an and identity for that boundary. Check natural RGB AND metric context, including distant colored support.\nPer-member readable supplied frame IDs: '+json.dumps(task.get('member_readable_frames',{}))+'\nWhole-member axis-aligned extents in metres (fallible geometry cue): '+json.dumps(task.get('member_extents_m',{}))+'\nCite enough provided support_views to represent EVERY member, not just the clearest foreground close-up.\n'
    allowed = sorted(RELATIONS|{'boundary_assignment'})
    return rules+'\nFINAL PARTITION, NOT RECURSIVE GROWTH:\nEvery active ID appears exactly once in groups/unchanged/unresolved. Several independent accepted groups are allowed.\nDo not require all members in one frame, 80% point coverage, historical reference frames, or two views for every candidate edge.\nUse the supplied complementary images to judge whole objects and visible relationships. A candidate edge is a fallible scheduling cue, never acceptance evidence.\nUse RELATION-BASED completeness for all point counts; large fragments may still belong to one furniture subject.\nDo not merge unrelated furniture merely through proximity. Never merge door with wall, sofa with rug/coffee table, or contents outside a shelf footprint.\nEarlier names may be mistaken, but explicitly explain an identity correction in the group reason. Keep every complete component indivisible.\nIf a member/relationship is unclear, keep it unresolved and request specific missing evidence; do not guess and do not request more images for already clear groups.\nUnseen, occluded and missed detections are not contradictions. Use honest and/many names for permitted composite groups.\nOnce accepted, a group is locked. Only ACTIVE IDs may occur in this response. Other displayed IDs are context, never absorb them.\nReturn exactly {"groups":[{"members":[IDs],"relation":"allowed relation","name":"English whole-group name","description":"brief",\n"support_views":[provided frame IDs],"conflict_views":[],"reason":"whole-group evidence"}],"unchanged":[IDs],"unresolved":[IDs],\n"needs_evidence":[{"members":[unresolved IDs],"reason":"specific unseen member or relationship"}],"separations":[{"members":[two active IDs],"reason":"explicit visual evidence of different subjects or forbidden combination","support_views":[provided frame IDs]}]}.\nUse separations only for explicit decisions on supplied candidate pairs, not all possible pairs; unchanged alone does not reject every other member. Keep reasons concise. No overlaps, unknown IDs, omitted active IDs or automatic transitive union. No singleton merge groups; use unchanged instead.\n'+ '\nMembers: '+json.dumps(rows)+'\nACTIVE IDs: '+json.dumps(active)+'\nAllowed relations: '+json.dumps(allowed)+ \
        '\nCandidate relationships (not required to form a complete graph): '+json.dumps(task['edges'])+ \
        '\nCONTEXT ONLY: '+json.dumps([{'id':i,'name':semantics[str(i)].get('name'),'color_rgb':[[255,64,64],[64,255,64],[255,200,0]][j]} for j,i in enumerate(task.get('context_ids',[]))])+'\nFrame order: '+json.dumps(chosen)+'\nValidation errors: '+json.dumps(list(errors))+'\nMissing evidence requests: '+json.dumps(list(needs))


def parse_partition(raw,members,views):
    value=json.loads(json_transport_text(raw))
    mixed_nodes=value.pop('mixed_nodes',[]) if isinstance(value,dict) else []
    if not isinstance(mixed_nodes,list) or any(type(i) is not int or i not in members for i in mixed_nodes) or len(mixed_nodes)!=len(set(mixed_nodes)):raise ValueError('Invalid mixed-node IDs')
    if isinstance(value,dict) and mixed_nodes:
        if not set(mixed_nodes)<=set(value.get('unresolved',[])):raise ValueError('Mixed nodes must remain unresolved')
    node_names=value.pop('node_names',None) if isinstance(value,dict) else None
    if node_names is not None:
        if not isinstance(node_names,list):raise ValueError('Invalid node naming list')
        seen=set()
        for row in node_names:
            if not isinstance(row,dict) or set(row)!={'id','name','description'} or type(row['id']) is not int or row['id'] not in members or row['id'] in seen:raise ValueError('Invalid node naming identity')
            if row['name'] is not None and (not isinstance(row['name'],str) or not row['name'].strip()):raise ValueError('Invalid node name')
            if not isinstance(row['description'],str):raise ValueError('Invalid node description')
            seen.add(row['id'])
    if not isinstance(value,dict) or set(value) not in ({'groups','unchanged','unresolved','needs_evidence'},{'groups','unchanged','unresolved','needs_evidence','separations'}):raise ValueError('Invalid frozen-region partition schema')
    if any(not isinstance(v,list) for v in value.values()):raise ValueError('Partition fields must be lists')
    # Both statuses retain the whole node. Explicit uncertainty takes precedence;
    # never repair any overlap involving a merge group or duplicate within a list.
    unchanged,unresolved=value['unchanged'],value['unresolved']
    if (all(type(i) is int for i in unchanged+unresolved)
            and len(unchanged)==len(set(unchanged)) and len(unresolved)==len(set(unresolved))):
        value['unchanged']=[i for i in unchanged if i not in set(unresolved)]
    ids=[]
    for g in value['groups']:
        required={'members','relation','name','description','support_views','conflict_views','reason'}
        if not isinstance(g,dict) or set(g)!=(required|{'recipient'} if g.get('relation')=='boundary_assignment' else required):raise ValueError('Invalid group fields')
        if not isinstance(g['members'],list) or len(g['members'])<2:raise ValueError('Merge group requires multiple complete components')
        if g.get('relation')=='boundary_assignment' and (type(g['recipient']) is not int or g['recipient'] not in g['members']):raise ValueError('Boundary recipient must be a supplied member')
        ids+=g['members']
    ids+=value['unchanged']+value['unresolved']
    if any(type(i) is not int for i in ids) or sorted(ids)!=sorted(members):raise ValueError('Active IDs must be covered exactly once without context absorption')
    for need in value['needs_evidence']:
        if not isinstance(need,dict) or set(need)!={'members','reason'} or not isinstance(need['members'],list) or not need['members']:raise ValueError('Invalid missing-evidence request')
        if any(type(i) is not int or i not in value['unresolved'] for i in need['members']) or not isinstance(need['reason'],str) or not need['reason'].strip():raise ValueError('Evidence request must name unresolved active members')
    grouped=[set(g['members']) for g in value['groups']]
    for sep in value.get('separations',[]):
        if (not isinstance(sep,dict) or set(sep)!={'members','reason','support_views'}
                or not isinstance(sep['members'],list) or len(sep['members'])!=2
                or any(type(i) is not int or i not in members for i in sep['members'])
                or len(set(sep['members']))!=2 or not isinstance(sep['reason'],str) or not sep['reason'].strip()
                or not isinstance(sep['support_views'],list) or not sep['support_views'] or any(f not in views for f in sep['support_views'])):
            raise ValueError('Invalid explicit separation')
        if any(set(sep['members'])<=g for g in grouped):raise ValueError('Separation contradicts accepted group')
    if node_names is not None:value['node_names']=node_names
    if mixed_nodes:value['mixed_nodes']=mixed_nodes
    return value


def validate_group(group,task,chosen,support,semantics,components,node_counts,*,identity_only=False,interleaved=False):
    from .coarse_assemblies import RELATIONS,forbidden_names
    members=group['members']
    if group['relation']=='boundary_assignment' and (type(group.get('recipient')) is not int or group['recipient'] not in members):
        raise ValueError('Boundary recipient must be a supplied member')
    allowed = {'same_object_fragments'} if identity_only else RELATIONS | {'boundary_assignment'}
    if interleaved:
        allowed = {'interleaved_assembly'}
    if group['relation'] not in allowed:
        raise ValueError('Unsupported identity relationship' if identity_only else 'Unsupported coarse relationship')
    if any(not isinstance(group[k],str) or not group[k].strip() for k in ['name','description','reason']):raise ValueError('Missing group semantics')
    if group['name'].strip().lower() in {'unknown','unresolved','room','object'}:raise ValueError('Accepted group needs actual name')
    if not isinstance(group['support_views'],list) or not group['support_views'] or any(v not in chosen for v in group['support_views']):raise ValueError('Unprovided or absent support view')
    if not isinstance(group['conflict_views'],list) or group['conflict_views']:raise ValueError('Explicit visual conflict prevents merge')
    if not identity_only:
        from .coarse_completion import structural_members
        from .coarse_assemblies import category_family
        structural = structural_members(members, semantics)
        if task.get('global_structure'):
            family = task['surface_family']
            from .object_domain import structure_parent
            if (not structure_parent(group) or group['relation'] != 'continuous_'+family or category_family(group['name']) != family
                    or any(category_family(semantics[str(i)].get('name')) != family for i in members)):
                raise ValueError('Incompatible structural subjects or name')
            if any(set(pair['members']) <= set(members) for pair in task['blocked_pairs']):
                raise ValueError('Cannot bridge a structural level, wall corner or prior separation')
            groups = support['view_groups']['frame_to_group']
            visible_groups = {groups[f] for f in group['support_views']
                              if readable_members(f, members, support['review_counts'])}
            if len(visible_groups) < 2:
                raise ValueError('Structural continuity requires two independent camera groups')
        elif len(structural) >= 2:
            raise ValueError('Multiple architectural surfaces require global structure review')
    represented=set().union(*(readable_members(fid,members,support['review_counts']) for fid in group['support_views']))
    if not set(members)<=represented:raise ValueError('Included complete member not visibly represented in cited evidence')
    if group['relation']=='tabletop_clutter':
        from .coarse_assemblies import category_family
        tables=[i for i in task['members']+task.get('context_ids',[]) if i not in members and category_family(semantics[str(i)].get('name'))=='table']
        if not any(support['review_counts'][fid].get(i,0)>=32 for fid in group['support_views'] for i in tables):raise ValueError('Tabletop group lacks displayed visible table context')
    # Candidate graph supplies physical locality, not all-pairs/two-view proofs.
    adj={i:set() for i in members}
    for edge in task['edges']:
        a,b=edge['members']
        if a in adj and b in adj:adj[a].add(b);adj[b].add(a)
    visited=set();stack=[members[0]]
    while stack:
        i=stack.pop()
        if i not in visited:visited.add(i);stack.extend(adj[i]-visited)
    # Local task is already bounded; missing proposal edges are not semantic vetoes.
    for n,a in enumerate(members):
        for b in members[n+1:]:
            pass  # Historical names are fallible; GPT judges the complete displayed union.
    counts={str(i):node_counts[i] for i in members};small=[i for i in members if node_counts[i]<2000]
    proposal={'members':sorted(m for i in members for m in components[i]),'component_members':{str(i):components[i] for i in members},
        'sources':['frozen_local_partition'],'context_ids':[], 'member_point_counts':counts,'small_member_ids':small,
        'large_member_ids':[i for i in members if i not in small],'review_batch':'relation_based_completeness'}
    decision={k:v for k,v in group.items() if k!='members'};decision.update(decision='accept',accepted_member_ids=members,identity_checks=[])
    if group['relation']=='boundary_assignment':
        decision['recipient_members']=list(components[group['recipient']])
    proposal['decision']=decision
    return proposal


def review_fixed_tasks(tasks,source,support,semantics,components,node_counts,points,original,out,settings,phase,binding,*,prompt_builder=None,group_validator=None,maximum_attempts=None,retry_transport=True,dispatch_budget_s=None):
    """Prepare one bounded task at a time; overlap remote I/O only, commit later in order."""
    from .coarse_batch import compact_observation_rows,prepare_batch_transport
    from .stages.final_object_refinement import crop_observation
    from .review_evidence import render_component_context
    from .stages.target_recognition import call,extract
    frames={str(f['frame_id']):f for f in source['frames']};rgb=RGBPool();pending=deque();done={};events=[]
    build_prompt=prompt_builder or prompt_for;validate=group_validator or validate_group;gate=RateLimitGate()
    budget_phase = 'surface_completion' if phase == 'surface_bridge' else phase
    budget_path=Path(out)/(budget_phase+'_dispatch_budget.json')
    budget=None
    if dispatch_budget_s is not None:
        budget=json.loads(budget_path.read_text()) if budget_path.exists() else {'spent_s':0.}
        if budget.get('active_since') is not None:
            budget['spent_s']+=max(0.,time.time()-budget['active_since'])
        budget['active_since']=time.time();atomic_json(budget_path,budget)
    deadline=None if budget is None else time.monotonic()+max(0.,dispatch_budget_s-budget['spent_s'])
    attempts=POLICY['maximum_attempts'] if maximum_attempts is None else maximum_attempts
    for n,task in enumerate(tasks):
        task={**task,'ordinal':n,'context_ids':sorted({i for e in task['edges'] for i in e.get('context_ids',[])}-set(task['members']))[:3],'node_counts':{str(i):node_counts[i] for i in task['members']},'components':{str(i):components[i] for i in task['members']}}
        task['member_readable_frames']={str(i):[f for f in task['chosen'] if i in readable_members(f,task['members'],support['review_counts'])] for i in task['members']}
        task['member_extents_m']={str(i):(np.ptp(points[np.isin(original,components[i])],axis=0).tolist()) for i in task['members']}
        key=json_sha({'task':task,'phase':phase,'binding':binding,'semantics':{str(i):semantics[str(i)] for i in task['members']+task['context_ids']}})
        cp=Path(out)/'tasks'/key/'resolved.json'
        if cp.exists():
            with PROFILE.span('local.validated_cache_check',request=key):
                value=json.loads(cp.read_text());nested_assets(value)
            done[n]=value;report(len(done),len(tasks),'regions',phase);continue
        pending.append({'task':task,'key':key,'path':cp,'attempt':0,'active':list(task['members']),
            'locked':[],'settled_unchanged':[],'separations':[],'observations':[],'errors':[],'needs':[],'chosen':task['chosen'],'call_refs':[]})
    def prepare(state):
        task=state['task'];key=state['key'];attempt=state['attempt'];chosen=state['chosen']
        if state['needs']:
            target={i for n in state['needs'] for i in n['members']}
            chosen,_=select_evidence(task['members'],support,initial=chosen,target=target,extra_limit=POLICY['supplement_views'])
            # A deficiency may concern relation/occlusion, not an entirely unseen member.
            if chosen==state['chosen']:
                counts=support['review_counts'];oldgroups={support['view_groups']['frame_to_group'][f] for f in chosen}
                extra=sorted((f for f in counts if f not in chosen and any(counts[f].get(i,0)>0 for i in target)),
                    key=lambda f:(support['view_groups']['frame_to_group'][f] not in oldgroups,sum(counts[f].get(i,0) for i in target),f),reverse=True)
                chosen=chosen+extra[:POLICY['supplement_views']]
            state['chosen']=chosen[:POLICY['maximum_region_views']];chosen=state['chosen']
        if task.get('global_structure'):
            task = dict(task)
            task['camera_groups'] = {f:support['view_groups']['frame_to_group'][f] for f in chosen}
            task['member_readable_frames'] = {str(i):[f for f in chosen if i in readable_members(
                f, task['members'], support['review_counts'])] for i in task['members']}
        prompt=build_prompt(task,semantics,components,chosen,state['active'],state['errors'],state['needs'])
        proposal={'members':task['members'],'component_members':task['components'],'context_ids':task['context_ids'],'sources':['frozen_local_region'],'shared_batch':True}
        if task.get('global_structure'):
            proposal['global_structure'] = True
        fs={**support,'coverage_geometry':{'points':points,'owner':original}}
        pixel_key=key+'_pixels_'+json_sha(chosen)[:12]
        crop_for_task=crop_observation
        if task.get('full_frame_context'):
            def crop_for_task(frame,frame_support,*args,**kwargs):
                obs=crop_observation(frame,frame_support,*args,**kwargs)
                if obs is not None and kwargs.get('render',True):
                    obs['natural']=rgb.load(frame['rgb']).copy()
                    if task.get('confirmation'):
                        # Sparse RGB-D hits disappear on downsampling. Widen the
                        # display dots only; measured indices remain untouched.
                        from scipy.ndimage import maximum_filter
                        marked=obs['members_marked']
                        x0,y0,x1,y1=obs['bbox_xyxy']
                        radius=max(1,round(max(marked.shape[:2])/850))
                        masks=[]
                        for member in task['members']:
                            samples=frame_support['pixel_index'][frame_support['owner']==member]
                            yy,xx=np.divmod(samples,obs['natural'].shape[1])
                            dots=np.zeros(marked.shape[:2],bool)
                            dots[yy-y0,xx-x0]=True
                            masks.append(maximum_filter(dots,size=2*radius+1))
                        for mask,color in zip(masks,MEMBER_PALETTE):
                            marked[mask & ~(masks[0] & masks[1])]=color
                return obs
        with PROFILE.span('local.evidence_prepare',request=key,views=len(chosen)):
            images,obs=prepare_images(proposal,chosen,source,fs,frames,settings,out,pixel_key,'frozen_region_pixels_v1',PAIR_LAYOUT,rgb,crop_for_task,render_component_context)
            compact_observation_rows(obs,out)
            manifest=Path(out)/'prepared_requests'/(pixel_key+'.json')
            if manifest.exists():
                saved=json.loads(manifest.read_text());saved['observations']=obs;atomic_json(manifest,saved)
        prepared_images=images
        with PROFILE.span('local.transport_prepare',request=key):images,transport=prepare_batch_transport(prepared_images,prompt,settings,out,key+'_'+str(attempt))
        if not transport['sufficient']:
            if phase in {'interleaved', 'interleaved_confirm'}:
                from .multiview_targets import prepare_transport
                images,transport=prepare_transport(prepared_images,prompt,out)
                transport['sufficient']=True
            else:raise ValueError('Frozen local evidence exceeds transport budget; no views silently removed')
        payload={'task':task,'components':{str(i):g for i,g in components.items()},'phase':phase,'prompt':prompt,'images':images,'model':settings.public(),'binding':binding}
        request=json_sha(payload);path=Path(out)/('gpt_'+key[:24]+'_'+str(attempt)+'.json')
        state.update(images=images,obs=obs,transport=transport,prompt=prompt,request=request,call_path=path)
        input_path=Path(out)/'tasks'/key/('request_'+str(attempt)+'.json')
        if input_path.exists():
            if json.loads(input_path.read_text())!=payload:raise ValueError('Frozen local request changed')
        else:atomic_json(input_path,payload)
        return state
    def remote(state):
        base=state['call_path'];path=base;rate_failures=0
        while True:
            cached=path.exists();limited=False;record=None
            if cached:record=json.loads(path.read_text())
            else:
                gate.enter();start=time.monotonic()
                try:
                    # A crash in a bounded fine dispatch must not buy another try.
                    if not retry_transport:
                        atomic_json(path,{'error':'Prior bounded dispatch has no terminal receipt; leave unresolved',
                            'error_type':'UncertainDispatch','request_sha':state['request']})
                    try:
                        with PROFILE.span('local.client_call',request=state['key']):response=call(settings,state['images'],state['prompt'])
                        record={'response':response,'elapsed_s':time.monotonic()-start,'request_sha':state['request'],
                            'prompt':state['prompt'],'image_sha256':[x['sha256'] for x in state['images']],
                            'task_inputs':{'members':state['task']['members'],'components':state['task']['components'],'edges':state['task']['edges'],'views':state['chosen'],'phase':phase},
                            'member_names':{str(i):semantics[str(i)] for i in state['task']['members']},'model':settings.public()}
                    except Exception as exc:
                        record={'error':settings.redact(str(exc)),'error_type':type(exc).__name__,
                            'elapsed_s':time.monotonic()-start,'request_sha':state['request']}
                    limited=is_rate_limit(record) or is_upstream_busy(record)
                    atomic_json(path,record)
                finally:
                    delay=TRANSPORT_POLICY['rate_limit_delays_s'][min(rate_failures,1)] if limited and retry_transport else None
                    gate.leave(delay)
            state['call_path']=path
            if not retry_transport or not (is_rate_limit(record) or is_upstream_busy(record)):
                if 'response' in record or not retry_transport:return record
                kind=record.get('error_type','');message=record.get('error','').lower()
                if kind not in {'APIConnectionError','APITimeoutError','ConnectError','ConnectTimeout','ReadTimeout'} and 'connection' not in message and 'timed out' not in message:return record
                retries=sorted(base.parent.glob(base.stem+'_transport_retry_*.json'))
                for retry in retries:
                    rec=json.loads(retry.read_text())
                    if 'response' in rec and not (is_rate_limit(rec) or is_upstream_busy(rec)):state['call_path']=retry;return rec
                if len(retries)>=TRANSPORT_POLICY['connection_retries']:return record
                path=base.with_name(base.stem+'_transport_retry_'+str(len(retries))+'.json')
                # A transport failure has no usable model decision. Retry the
                # exact frozen request now; bounded retry receipts make this
                # run and a later resume idempotent.
                continue
            if rate_failures>=TRANSPORT_POLICY['rate_limit_retries']:return record
            rate_failures+=1
            path=base.with_name(base.stem+'_rate_retry_'+str(rate_failures)+'.json')
            if cached and not path.exists():
                with gate.condition:
                    gate.serial=True;gate.until=max(gate.until,time.monotonic()+TRANSPORT_POLICY['rate_limit_delays_s'][rate_failures-1])
                    gate.condition.notify_all()
    def consume(state,record):
        if retry_transport and (is_rate_limit(record) or is_upstream_busy(record)):
            raise RuntimeError('GPT rate limit or upstream failure persisted after bounded retries: '+str(record.get('error') or record.get('response')))
        if 'response' not in record and retry_transport:raise RuntimeError(record['error'])
        call_ref=asset(state['call_path']);state['call_refs'].append(call_ref)
        obs=copy.deepcopy(state['obs'])
        for o in obs:o.update(call=call_ref,transport_receipt=state['transport'])
        state['observations']+=obs;invalid=[];value=None
        try:
            raw=record['response']
            if isinstance(raw,dict) and raw.get('status') in {'failed','incomplete','cancelled'}:raise ValueError('Incomplete API response')
            text = extract(raw,settings.protocol)
            if state['task'].get('global_structure'):
                value = parse_structural_partition(text, state['task'], state['active'], state['chosen'])
            else:
                value = parse_partition(text,state['active'],state['chosen'])
            for group in value['groups']:
                try:
                    accepted=validate(group,state['task'],state['chosen'],support,semantics,components,node_counts)
                    accepted.update(observations=obs,active_for_partition=True);state['locked'].append(accepted)
                except (ValueError,KeyError,TypeError) as exc:invalid.append({'members':group['members'],'reason':str(exc)})
        except (ValueError,KeyError,TypeError) as exc:
            invalid=[{'members':state['active'],'reason':str(exc)}]
        state['errors']=[e['reason'] for e in invalid]
        state['needs']=(value['needs_evidence'] if value else [])
        if value:state['separations']+=value.get('separations',[])
        if value:state['settled_unchanged']=sorted(set(state['settled_unchanged'])|set(value['unchanged']))
        state['needs'] += [{'members':e['members'],'reason':e['reason']} for e in invalid if 'visibly represented' in e['reason']]
        locked={m for g in state['locked'] for m in g['component_members']}
        locked=set(map(int,locked));state['active']=[i for i in state['active'] if i not in locked and i not in state['settled_unchanged']]
        retry=bool(state['active']) and bool(invalid or state['needs']) and state['attempt']+1<attempts
        if phase in {'completion','surface_completion','surface_bridge'} and retry and state['needs'] and not invalid:
            targets={i for need in state['needs'] for i in need['members']}
            if len(state['chosen'])>=POLICY['maximum_region_views'] or not any(
                    fid not in state['chosen'] and any(support['review_counts'][fid].get(i,0)>0 for i in targets)
                    for fid in support['review_counts']):retry=False
        events.append({'task':state['key'],'phase':phase,'attempt':state['attempt'],'views':len(state['chosen']),
            **({'surface_checks':value['surface_checks']} if value and 'surface_checks' in value else {}),
            'image_count':len(state['images']),'frame_ids':list(state['chosen']),'status':'supplement' if retry else 'frozen','errors':invalid,'needs_evidence':state['needs']})
        if retry:
            state['attempt']+=1;return False
        # Deduplicate repeated evidence IDs while retaining all distinct actual calls.
        evidence={o['observation_id']+'_'+o['call']['sha256'][:12]:{**o,'observation_id':o['observation_id']+'_'+o['call']['sha256'][:12]} for o in state['observations']}
        result={'task_members':state['task']['members'],'components':state['task']['components'],'phase':phase,
            'groups':state['locked'],'observations':list(evidence.values()),'calls':state['call_refs'],
            'unresolved':sorted(set(i for e in invalid for i in e['members'])|set(value['unresolved'] if value else state['active'])),
            'unchanged':state['settled_unchanged'],'separations':state['separations'],'node_names':value.get('node_names',[]) if value else [],'mixed_nodes':value.get('mixed_nodes',[]) if value else [],'events':[e for e in events if e['task']==state['key']]}
        atomic_json(state['path'],result);done[state['task']['ordinal']]=result;return True
    with ThreadPoolExecutor(max_workers=POLICY['remote_concurrency']) as pool:
        running={}
        while pending or running:
            while pending and len(running)<POLICY['remote_concurrency']:
                state=pending.popleft()
                if deadline is not None and time.monotonic()>=deadline:
                    result={'task_members':state['task']['members'],'components':state['task']['components'],'phase':phase,
                            'groups':state['locked'],'observations':state['observations'],'calls':state['call_refs'],
                            'unresolved':state['active'],'unchanged':state['settled_unchanged'],'separations':state['separations'],
                            'events':[e for e in events if e['task']==state['key']]+[{'status':'budget_deferred','frame_ids':state['chosen']}],
                            'budget_deferred':True}
                    atomic_json(state['path'],result);done[state['task']['ordinal']]=result;continue
                state=prepare(state);running[pool.submit(remote,state)]=state
            if not running:break
            finished,_=wait(running,return_when=FIRST_COMPLETED)
            for future in finished:
                state=running.pop(future)
                if not consume(state,future.result()):pending.appendleft(state)
                report(len(done),len(tasks),'regions',phase)
    if budget is not None:
        budget['spent_s']+=max(0.,time.time()-budget['active_since']);budget['active_since']=None
        atomic_json(budget_path,budget)
    return [done[i] for i in range(len(tasks))]


def commit(results,groups):
    for g in groups:
        flattened=g['members']
        for old in results:
            if old.get('active_for_partition') and set(old['members']) & set(flattened):
                if not set(old['members'])<=set(flattened):raise ValueError('Boundary review splits an accepted complete component')
                old['active_for_partition']=False;old['superseded_by']=flattened
        results.append(g)


def boundary_edges(pairs,components,reviewed,unresolved,*,include_unresolved=False):
    mapping={m:cid for cid,group in components.items() for m in group};edges={}
    for e in pairs:
        a,b=edge_key(e);ca,cb=mapping[a],mapping[b]
        if ca==cb:continue
        versions=tuple(sorted((tuple(components[ca]),tuple(components[cb]))))
        if versions in reviewed and not (include_unresolved and versions in unresolved):continue
        key=tuple(sorted((ca,cb)))
        row=copy.deepcopy(e);row['members']=list(key)
        # Original candidate facts remain only cues. Complete current components are shown.
        row['original_candidate_members']=[a,b]
        row['host_ids']=sorted({mapping[h] for h in e.get('host_ids',[])})
        row['context_ids']=sorted({mapping[i] for i in e.get('context_ids',[]) if i in mapping}-set(key))
        if key in edges:
            edges[key]['sources']=sorted(set(edges[key].get('sources',[])+e.get('sources',[])))
            for field in ('host_ids','context_ids'):edges[key][field]=sorted(set(edges[key].get(field,[])+row.get(field,[])))
        else:edges[key]=row
    return list(edges.values())


def completion_timing(out,audits):
    from .coarse_completion import POLICY as CP
    values=[]
    for path in Path(out).glob('gpt_*.json'):
        row=json.loads(path.read_text())
        if row.get('task_inputs',{}).get('phase') in {'local_partition','boundary_1','boundary_2'} and 'elapsed_s' in row:
            values.append(float(row['elapsed_s']))
    tasks=sum(a['regions'] for a in audits);calls=sum(len(r.get('events',[])) for a in audits for r in a.get('results',[]))
    return {'mean_call_s':float(np.mean(values)) if values else CP['default_call_s'],
            'p90_call_s':float(np.percentile(values,90)) if values else CP['default_call_s']*2,
            'mean_prepare_s':CP['default_prepare_s'],'supplement_fraction':max(0.,calls/max(1,tasks)-1),
            'concurrency':POLICY['remote_concurrency']}




def interleaved_prompt(task, semantics, components, chosen, active, errors=(), needs=()):
    from .coarse_assemblies import ATTACHMENT_RULE
    rows = [{'id': i, 'color_rgb': MEMBER_PALETTE[j], 'prior_name': semantics[str(i)].get('name'),
             'extent_m': task['member_extents_m'][str(i)]} for j, i in enumerate(active)]
    return """Review the two WHOLE marked coarse nodes. Each frame shows full natural RGB then
its two-color measured crop. The last image is metric 3D context, not a camera vote.
Look at the full extent of both colors, not just their closest contact. Old names can be wrong.
When ownership is severely interleaved across a substantial visible surface, combine the entire
pair as one coarse assembly and name all major subjects honestly. For example, a dining tabletop
split broadly across the table and seating IDs can become 'dining table and chairs'. Fine identities
will be recovered within the assembly. Never split either node or request a transfer of points.
A clean boundary, contact, occlusion, similar color or overlapping boxes alone are NOT interleaving.
Do not swallow a room surface into furniture. If the marks do not establish extensive mixing, keep
both nodes. If uncertain, leave both unresolved.
""" + ATTACHMENT_RULE + """
Return only JSON. For a merge use {"groups":[{"members":[ID1,ID2],"relation":"interleaved_assembly",
"name":"English whole assembly name","description":"brief","support_views":["frame ID"],
"conflict_views":[],"reason":"where the two supports interleave and why this is not just contact"}],
"unchanged":[],"unresolved":[],"needs_evidence":[]}. Cite only supplied frame IDs showing both.
Otherwise return {"groups":[],"unchanged":[ID1,ID2],"unresolved":[],"needs_evidence":[]}
or put both integers in unresolved instead of unchanged.
""" + json.dumps({'members': rows, 'frame_order': chosen}, ensure_ascii=False)


def validate_interleaved(group, task, chosen, support, semantics, components, node_counts):
    if group['relation'] != 'interleaved_assembly' or sorted(group['members']) != task['members']:
        raise ValueError('Expected an indivisible interleaved pair')
    if not any(all(support['review_counts'][fid].get(i, 0) >= 32 for i in task['members'])
               for fid in group['support_views'] if isinstance(fid, str) and fid in chosen):
        raise ValueError('Interleaving requires a cited joint view')
    result = validate_group(group, task, chosen, support, semantics, components, node_counts,
                            interleaved=True)
    result['sources'] = ['distributed_3d_interleaving']
    result['review_batch'] = 'interleaved_assembly'
    return result


def review_interleaved(source, support, semantics, components, counts, points, original,
                       out, settings, binding, history, results, audits, mapping):
    from .coarse_completion import plan_interleaved_pairs
    plan = plan_interleaved_pairs(points, mapping[original], components, support, history, semantics)
    frozen = {**plan, 'binding': binding, 'components': {str(i): g for i, g in components.items()}}
    path = out / 'interleaved_plan.json'
    if path.exists():
        if json_sha(json.loads(path.read_text())) != json_sha(frozen):
            raise ValueError('Frozen interleaving plan changed')
    else:
        atomic_json(path, frozen)
    tasks = plan['tasks']
    print(json.dumps({'stage_detail': 'coarse_interleaving', 'pairs': len(tasks)}), flush=True)

    def vote(pairs, phase):
        if not pairs:
            return []
        return review_fixed_tasks(pairs, source, support, semantics, components, counts, points,
                                  original, out, settings, phase, json_sha(frozen),
                                  prompt_builder=interleaved_prompt, group_validator=validate_interleaved,
                                  maximum_attempts=1, retry_transport=False)

    first = vote(tasks, 'interleaved')
    confirm = [{**t, 'chosen': t['confirmation']} for t, v in zip(tasks, first) if v['groups']]
    second = iter(vote(confirm, 'interleaved_confirm'))
    records = []
    for task, initial in zip(tasks, first):
        other = next(second) if initial['groups'] else None
        votes = [initial, other] if other else [initial]
        accepted = bool(other and other['groups'])
        records.append({'members': task['members'], 'accepted': accepted,
                        'events': [e for v in votes for e in v['events']]})
        if not accepted:
            continue
        merged = initial['groups'][0]
        check = other['groups'][0]
        if merged['members'] != check['members']:
            raise ValueError('Interleaving confirmation changed the original members')
        merged['observations'] = [o for v in votes for o in v['observations']]
        merged['decision']['confirmation'] = check['decision']
        merged['decision']['support_views'] = merged['decision']['support_views'] + check['decision']['support_views']
        commit(results, [merged])
    audits.append({'phase': 'interleaved', 'regions': len(tasks), 'confirmations': len(confirm),
                   'selected_views': sum(len(t['chosen']) for t in tasks + confirm), 'results': records})


def review_regions(plan,source,support,semantics,settings,out,geometry):
    from dataclasses import is_dataclass,replace
    from .coarse_assemblies import _current_components
    if is_dataclass(settings):settings=replace(settings,max_output_tokens=max(settings.max_output_tokens,POLICY['maximum_output_tokens']))
    out=Path(out);out.mkdir(parents=True,exist_ok=True);PROFILE.configure(out)
    points=np.asarray(geometry['points']);original=np.asarray(geometry['owner']);features=geometry['features']
    if points.ndim!=2 or points.shape!=(len(original),3) or original.ndim!=1 or original.dtype.kind not in 'iu' or np.any(original<0):
        raise ValueError('Invalid frozen review geometry/owner')
    if json_sha(original.astype(np.int64).tolist())!=support['owner_partition_sha256']:
        raise ValueError('Component geometry/support partition differs')
    # Boundary fitting snapshots and builder hashes are historical provenance.
    # Validate only live geometry, measured mappings and declared source inputs.
    source_dependency_assets(source)
    visibility=VisibilityIndex(support);results=[];reviewed=set();unresolved=set();all_audits=[];review_history=[]
    original_counts={int(i):int(n) for i,n in zip(*np.unique(original,return_counts=True)) if i>0}
    from .coarse_completion import structural_members, SURFACE_POLICY
    def ordinary(edges, sem):
        # Local furniture reviews must not irreversibly join structural patches.
        return [e for e in edges if len(structural_members(e['members'], sem)) < 2]
    pairs=ordinary([e for e in plan if len(e['members'])==2], semantics)
    binding_inputs={'source':source,'owner':support['owner_partition_sha256'],'semantics':semantics,'features':features,'settings':settings.public(),
        'policy':POLICY,'structural_policy':SURFACE_POLICY,'implementation':[asset(Path(__file__).parent/n) for n in ['local_partition_review.py','coarse_completion.py','coarse_batch.py','coarse_assemblies.py','review_images.py','review_evidence.py','review_index.py','stages/target_recognition.py','stages/final_object_refinement.py']]}
    binding=retain_transport_binding(out,'local_partition',binding_inputs)
    for phase_index in range(1+POLICY['maximum_boundary_passes']):
        components,remap,sem,feat=_current_components(original,semantics,features,results)
        counts=visibility.remapped(components);fs={**support,'frames':RemappedFrames(support['frames'],remap),
            'review_counts':counts,'owner_partition_sha256':json_sha(remap[original].tolist())}
        current_centers={i:points[np.isin(original,group)].mean(0) for i,group in components.items()}
        candidate=pairs if phase_index==0 else boundary_edges(pairs,components,reviewed,unresolved)
        if not candidate:break
        tasks,cross=plan_regions(ordinary(candidate,sem),current_centers,counts,sem);tasks,deferred=refine_tasks(tasks,fs)
        phase='local_partition' if phase_index==0 else 'boundary_'+str(phase_index)
        # Frozen plan persisted before launching any request; task inputs/regions are immutable.
        phase_path=out/(phase+'_plan.json');frozen={'phase':phase,'tasks':tasks,'cross_edges':cross+deferred,'components':{str(i):g for i,g in components.items()},'binding':binding}
        frozen=load_frozen_phase_plan(phase_path,frozen,binding,components,counts)
        tasks=frozen['tasks']
        node_counts={i:sum(original_counts[m] for m in group) for i,group in components.items()}
        outputs=review_fixed_tasks(tasks,source,fs,sem,components,node_counts,points,original,out,settings,phase,binding)
        for task,result in zip(tasks,outputs):
            for n,a in enumerate(task['members']):
                for b in task['members'][n+1:]:
                    version=tuple(sorted((tuple(components[a]),tuple(components[b]))));reviewed.add(version)
                    if a in result['unresolved'] or b in result['unresolved']:unresolved.add(version)
            evidence_members=sorted(m for i in task['members'] for m in components[i])
            results.append({'members':evidence_members,'decision':{'decision':'reject','reason':'frozen local evidence container'},
                'observations':result['observations'],'active_for_partition':False})
            commit(results,result['groups'])
        after,_,_,_=_current_components(original,semantics,features,results)
        for task,result in zip(tasks,outputs):
            original_domain={m for i in task['members'] for m in components[i]}
            finals=[(cid,g) for cid,g in after.items() if set(g)<=original_domain]
            unresolved_original={m for i in result['unresolved'] for m in components[i]}
            for n,(a,ga) in enumerate(finals):
                for b,gb in finals[n+1:]:
                    version=tuple(sorted((tuple(ga),tuple(gb))));reviewed.add(version)
                    if (set(ga)|set(gb)) & unresolved_original:unresolved.add(version)
        from .coarse_completion import record_review
        for result in outputs:record_review(review_history,components,result,after)
        all_audits.append({'phase':phase,'regions':len(tasks),'selected_views':sum(len(t['chosen']) for t in tasks),
            'cross_edges':len(cross)+len(deferred),'results':[{'members':r['task_members'],'unresolved':r['unresolved'],'events':r['events']} for r in outputs]})
    components,_,_,_=_current_components(original,semantics,features,results)
    from .coarse_completion import plan_completion_batches,record_review,POLICY as COMPLETION_POLICY
    # New complete subjects may acquire corrected names or extend across old blocks.
    # Re-propose current whole components; preserve original edges and explicit veto history.
    from .coarse_assemblies import plan_coarse_assemblies
    current_components,current_map,current_sem,current_features=_current_components(original,semantics,features,results)
    current_edges=plan_coarse_assemblies(points,current_map[original],current_sem,[],features=current_features,pairs_only=True)
    # Rebuild all surviving original edges, including co-batched-but-undecided
    # pairs. Explicit versioned separations are filtered by the completion planner.
    edges=boundary_edges(pairs,components,set(),set(),include_unresolved=True)
    existing={tuple(e['members']) for e in edges}
    for edge in current_edges:
        if tuple(edge['members']) not in existing:
            edges.append({**edge,'sources':sorted(set(edge.get('sources',[]))|{'current_component_reproposal'})})
    counts=visibility.remapped(components)
    mapping=np.arange(int(original.max())+1,dtype=np.int64)
    for cid,group in components.items():mapping[group]=cid
    fs={**support,'frames':RemappedFrames(support['frames'],mapping),'review_counts':counts,
        'owner_partition_sha256':json_sha(mapping[original].tolist()),
        'component_centers':{i:points[np.isin(original,g)].mean(0).tolist() for i,g in components.items()}}
    timing=completion_timing(out,all_audits)
    closure=plan_completion_batches(ordinary(edges,current_sem),components,current_sem,fs,review_history,timing)
    phase_path=out/'completion_plan.json'
    frozen={**closure,'binding':binding}
    if phase_path.exists():
        if json_sha(json.loads(phase_path.read_text()))!=json_sha(frozen):raise ValueError('Frozen completion plan changed')
    else:atomic_json(phase_path,frozen)
    print(json.dumps({'stage_detail':'coarse_completion_plan',**closure['estimate'],
                      'deferred_edges':len(closure['deferred'])}),flush=True)
    def completion_validator(group,*args,**kwargs):
        from .coarse_completion import classify_remaining_edges
        checks=classify_remaining_edges([{'members':[a,b]} for n,a in enumerate(group['members']) for b in group['members'][n+1:]],components,review_history)
        if any(e['review_state']=='explicit_separate' for e in checks):raise ValueError('Explicit separate evidence prevents union')
        return validate_group(group,*args,**kwargs)
    if closure['tasks']:
        node_counts={i:sum(original_counts[m] for m in group) for i,group in components.items()}
        current_sem=_current_components(original,semantics,features,results)[2]
        outputs=review_fixed_tasks(closure['tasks'],source,fs,current_sem,components,node_counts,points,original,out,settings,
                                   'completion',binding,group_validator=completion_validator,dispatch_budget_s=COMPLETION_POLICY['budget_s'])
        for result in outputs:
            evidence_members=sorted(m for i in result['task_members'] for m in components[i])
            results.append({'members':evidence_members,'decision':{'decision':'reject','reason':'frozen local evidence container'},
                            'observations':result['observations'],'active_for_partition':False})
            commit(results,result['groups'])
        after,_,_,_=_current_components(original,semantics,features,results)
        for result in outputs:record_review(review_history,components,result,after)
        all_audits.append({'phase':'completion','regions':len(outputs),'selected_views':sum(len(t['chosen']) for t in closure['tasks']),
                          'results':[{'members':r['task_members'],'unresolved':r['unresolved'],'events':r['events']} for r in outputs]})
    # Compare all surviving architectural components in one scene frame.
    from .coarse_completion import surface_completion_edges
    components,mapping,current_sem,_=_current_components(original,semantics,features,results)
    subject_edges=surface_completion_edges(points,mapping[original],current_sem)
    fs={**support,'frames':RemappedFrames(support['frames'],mapping),
        'review_counts':visibility.remapped(components),
        'owner_partition_sha256':json_sha(mapping[original].tolist()),
        'component_centers':{i:points[np.isin(original,g)].mean(0).tolist() for i,g in components.items()}}
    subject=plan_completion_batches(subject_edges,components,current_sem,fs,review_history,timing,subject_only=True)
    for task in subject['tasks']:
        if task.get('global_structure'):
            task['centers_m'] = {str(i):np.round(fs['component_centers'][i],3).tolist() for i in task['members']}
    print(json.dumps({'stage_detail':'coarse_surface_completion_plan',**subject['estimate'],
                      'deferred_edges':len(subject['deferred'])}),flush=True)
    subject_path=out/'surface_completion_plan.json';subject_frozen={**subject,'binding':binding}
    if subject_path.exists():
        if json_sha(json.loads(subject_path.read_text()))!=json_sha(subject_frozen):raise ValueError('Frozen surface completion plan changed')
    else:atomic_json(subject_path,subject_frozen)
    # Preserve endpoint lineage before components change for the final edge audit.
    audit_pairs=list(pairs)
    for edge in edges+subject_edges:
        # Current representatives are stable original minimum-member IDs.
        audit_pairs.append(copy.deepcopy(edge))
    if subject['tasks']:
        node_counts={i:sum(original_counts[m] for m in group) for i,group in components.items()}
        outputs=review_fixed_tasks(subject['tasks'],source,fs,current_sem,components,node_counts,points,original,out,settings,
            'surface_completion',binding,group_validator=completion_validator,
            dispatch_budget_s=SURFACE_POLICY['budget_s'])
        for result in outputs:
            evidence_members=sorted(m for i in result['task_members'] for m in components[i])
            results.append({'members':evidence_members,'decision':{'decision':'reject','reason':'frozen surface evidence container'},
                            'observations':result['observations'],'active_for_partition':False})
            commit(results,result['groups'])
        after,_,_,_=_current_components(original,semantics,features,results)
        for result in outputs:record_review(review_history,components,result,after)
        all_audits.append({'phase':'surface_completion','regions':len(outputs),
            'selected_views':sum(len(t['chosen']) for t in subject['tasks']),
            'results':[{'members':r['task_members'],'unresolved':r['unresolved'],'events':r['events']} for r in outputs]})
    from .coarse_completion import structural_bridge_tasks
    if any(e['defer_reason']=='cross_batch_or_missing_view' and e['completion_subject_family']!='rug'
           for e in subject['deferred']) and len(subject['tasks']) < SURFACE_POLICY['maximum_batches']:
        components,mapping,current_sem,_=_current_components(original,semantics,features,results)
        fs={**support,'frames':RemappedFrames(support['frames'],mapping),
            'review_counts':visibility.remapped(components),
            'owner_partition_sha256':json_sha(mapping[original].tolist())}
        bridges=structural_bridge_tasks(subject,components,current_sem,fs,review_history,timing)
        for task in bridges:
            task['centers_m']={str(i):np.round(points[np.isin(original,components[i])].mean(0),3).tolist()
                               for i in task['members']}
        node_counts={i:sum(original_counts[m] for m in group) for i,group in components.items()}
        if bridges:
            outputs=review_fixed_tasks(bridges,source,fs,current_sem,components,node_counts,points,original,out,
                settings,'surface_bridge',binding,group_validator=completion_validator,
                dispatch_budget_s=SURFACE_POLICY['budget_s'])
            for result in outputs:
                evidence_members=sorted(m for i in result['task_members'] for m in components[i])
                results.append({'members':evidence_members,'decision':{'decision':'reject','reason':'frozen surface bridge evidence'},
                                'observations':result['observations'],'active_for_partition':False})
                commit(results,result['groups'])
            after,_,_,_=_current_components(original,semantics,features,results)
            for result in outputs:record_review(review_history,components,result,after)
            all_audits.append({'phase':'surface_bridge','regions':len(outputs),'tasks':bridges,
                'results':[{'members':r['task_members'],'unresolved':r['unresolved'],'events':r['events']} for r in outputs]})
    # A single bounded closure after all ordinary/surface commits. Current whole
    # components form disjoint tasks, so accepted groups cannot overlap or split.
    from .coarse_completion import plan_strong_closure,STRONG_CLOSURE_POLICY
    components,mapping,current_sem,_=_current_components(original,semantics,features,results)
    fs={**support,'frames':RemappedFrames(support['frames'],mapping),
        'review_counts':visibility.remapped(components),
        'owner_partition_sha256':json_sha(mapping[original].tolist())}
    node_counts={i:sum(original_counts[m] for m in g) for i,g in components.items()}
    strong=plan_strong_closure(closure,components,current_sem,node_counts,fs,review_history,timing)
    strong_path=out/'strong_completion_plan.json';strong_frozen={**strong,'binding':binding}
    if strong_path.exists():
        if json_sha(json.loads(strong_path.read_text()))!=json_sha(strong_frozen):raise ValueError('Frozen strong completion plan changed')
    else:atomic_json(strong_path,strong_frozen)
    print(json.dumps({'stage_detail':'coarse_strong_completion_plan',**strong['estimate'],
        'deferred_edges':len(strong['deferred'])}),flush=True)
    if strong['tasks']:
        outputs=review_fixed_tasks(strong['tasks'],source,fs,current_sem,components,node_counts,points,original,out,settings,
            'strong_completion',binding,group_validator=completion_validator,
            dispatch_budget_s=STRONG_CLOSURE_POLICY['budget_s'],maximum_attempts=1)
        for result in outputs:
            evidence_members=sorted(m for i in result['task_members'] for m in components[i])
            results.append({'members':evidence_members,'decision':{'decision':'reject','reason':'bounded cross-batch evidence container'},
                'observations':result['observations'],'active_for_partition':False})
            commit(results,result['groups'])
        after,_,_,_=_current_components(original,semantics,features,results)
        for result in outputs:record_review(review_history,components,result,after)
        all_audits.append({'phase':'strong_completion','regions':len(outputs),
            'selected_views':sum(len(t['chosen']) for t in strong['tasks']),
            'results':[{'members':r['task_members'],'unresolved':r['unresolved'],'events':r['events']} for r in outputs]})
    # Use the existing review and commit path before freezing the coarse partition.
    components,mapping,current_sem,_=_current_components(original,semantics,features,results)
    fs={**support,'frames':RemappedFrames(support['frames'],mapping),
        'review_counts':visibility.remapped(components),
        'owner_partition_sha256':json_sha(mapping[original].tolist())}
    node_counts={i:sum(original_counts[m] for m in g) for i,g in components.items()}
    review_interleaved(source,fs,current_sem,components,node_counts,points,original,
                       out,settings,binding,review_history,results,all_audits,mapping)
    components,_,_,_=_current_components(original,semantics,features,results)
    pending=boundary_edges(audit_pairs,components,set(),set(),include_unresolved=True)
    atomic_json(out/'batch_audit.json',{'policy':POLICY,'completion_plan':closure,'surface_completion_plan':subject,'strong_completion_plan':strong,'review_history':review_history,'phases':all_audits,'remaining_boundary_edges':pending,'unique_batches':sum(a['regions'] for a in all_audits)})
    atomic_json(out/'review_audit.json',{'policy':POLICY,'planned':len(plan),'batch_count':sum(a['regions'] for a in all_audits),
        'accepted_active':sum(bool(r.get('active_for_partition')) for r in results),'remaining_boundary_edges':len(pending)})
    atomic_json(out/'decisions.json',results);PROFILE.flush();return results
