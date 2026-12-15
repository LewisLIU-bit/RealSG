"""Pure planning for one frozen, bounded coarse completeness pass."""
from __future__ import annotations
import copy,itertools,math

POLICY={'schema':'coarse_completion_v3_surface_extent','budget_s':600.,'maximum_batches':20,
        'maximum_members':12,'initial_views':4,'maximum_views':8,'maximum_attempts':2,
        'default_call_s':25.,'default_prepare_s':3.,'supplement_fraction':.45}

SURFACE_POLICY={'schema':'coarse_surface_completion_v2_envelope','budget_s':300.,'maximum_batches':6,
                'local_gap_m':.20,'structure_gap_m':2.,'plane_rms_m':.08,
                'plane_angle_degrees':15.,'plane_offset_m':.10,'minimum_plane_points':32}
STRUCTURE_SUBJECTS=frozenset({'floor','wall','ceiling'})
SURFACE_SUBJECTS=STRUCTURE_SUBJECTS|{'rug'}


def surface_completion_edges(points,owner,semantics):
    """Measured same-subject proposals only; even coplanarity never accepts a union.

    Occlusion can leave structure patches farther apart than the generic
    contact gate. Aligned planes provide an additional review route for walls,
    floors and ceilings, but never accept a union. Every structural candidate,
    including near-touching patches, must pass the same-plane gate. This keeps
    nearby steps, ceiling levels and differently directed wall planes apart.
    Rugs retain local contact proposals, since different rugs may share a floor plane.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    from .coarse_assemblies import category_family
    ids=[int(i) for i in np.unique(owner) if i>0 and
         category_family(semantics[str(int(i))].get('name')) in SURFACE_SUBJECTS and
         ' and ' not in str(semantics[str(int(i))].get('name','')).lower()]
    sets={i:np.asarray(points[owner==i],dtype=float) for i in ids}
    bounds={i:(q.min(0),q.max(0)) for i,q in sets.items()}
    trees={};planes={};edges=[]
    for i,q in sets.items():
        if len(q)<SURFACE_POLICY['minimum_plane_points']:continue
        center=q.mean(0);cov=(q-center).T@(q-center)/len(q)
        vals,vecs=np.linalg.eigh(cov)
        if vals[1]<=1e-6:continue  # A line/point cannot establish a surface plane.
        rms=float(np.sqrt(max(0.,vals[0])))
        if rms<=SURFACE_POLICY['plane_rms_m']:planes[i]=(center,vecs[:,0],rms)
    for a,b in itertools.combinations(ids,2):
        family=category_family(semantics[str(a)].get('name'))
        if category_family(semantics[str(b)].get('name'))!=family:continue
        cap=SURFACE_POLICY['structure_gap_m'] if family in STRUCTURE_SUBJECTS else SURFACE_POLICY['local_gap_m']
        lower=np.maximum(bounds[a][0]-bounds[b][1],bounds[b][0]-bounds[a][1])
        if np.linalg.norm(np.maximum(lower,0))>cap:continue
        left,right=(a,b) if len(sets[a])<=len(sets[b]) else (b,a)
        if right not in trees:trees[right]=cKDTree(sets[right])
        gap=float(trees[right].query(sets[left],workers=1)[0].min())
        if gap>cap:continue
        cue={'surface_gap_m':gap,'candidate_only':True}
        if family in STRUCTURE_SUBJECTS:
            if a not in planes or b not in planes:continue
            ca,na,ra=planes[a];cb,nb,rb=planes[b]
            # Wall corners are different physical surfaces. Orthogonal wall
            # planes fail this geometric gate before any visual completion vote.
            angle=float(np.degrees(np.arccos(np.clip(abs(na@nb),0,1))))
            offset=float(max(abs((cb-ca)@na),abs((ca-cb)@nb)))
            if angle>SURFACE_POLICY['plane_angle_degrees'] or offset>SURFACE_POLICY['plane_offset_m']:continue
            cue.update(plane_angle_degrees=angle,plane_offset_m=offset,plane_rms_m=[ra,rb],
                       plane_gate='required_for_every_structural_surface_candidate')
        edges.append({'members':[a,b],'sources':['surface_completeness_candidate'],
                      'distance_m':gap,'completion_subject_family':family,'surface_evidence':cue})
    return edges


def signature(a,b):
    return tuple(sorted((tuple(sorted(map(int,a))),tuple(sorted(map(int,b))))))


def record_review(history,components,result,after):
    """Only explicit pair judgments are vetoes; co-batching is not rejection."""
    supplied=set(result['task_members']);domain={m for i in supplied for m in components[i]}
    finals={i:g for i,g in after.items() if set(g)<=domain}
    unresolved={m for i in result.get('unresolved',[]) for m in components[i]}
    separated=[(set(components[row['members'][0]]),set(components[row['members'][1]])) for row in result.get('separations',[])]
    frames=sorted({f for e in result.get('events',[]) for f in e.get('frame_ids',[])})
    for a,b in itertools.combinations(sorted(finals),2):
        ga,gb=finals[a],finals[b];union=set(ga)|set(gb)
        veto=any((left<=set(ga) and right<=set(gb)) or (right<=set(ga) and left<=set(gb)) for left,right in separated)
        state='explicit_separate' if veto else 'insufficient_evidence' if union&unresolved else 'no_explicit_decision'
        history.append({'version':signature(ga,gb),'state':state,'frames':frames,
                        'phase':result['phase'],'separations':result.get('separations',[])})


def classify_remaining_edges(edges,components,history):
    latest={signature(*row['version']):row for row in history}
    result=[]
    for edge in edges:
        a,b=map(int,edge['members'])
        if a==b:continue
        row=latest.get(signature(components[a],components[b]))
        for prior in history:
            if prior['state']!='explicit_separate':continue
            left,right=map(set,prior['version']);aa,bb=set(components[a]),set(components[b])
            if (left<=aa and right<=bb) or (left<=bb and right<=aa):row=prior;break
        result.append({**copy.deepcopy(edge),'review_state':row['state'] if row else 'never_compared_complete',
                       'previous_frames':row['frames'] if row else []})
    return result


def select_connection_views(members,edges,support):
    """Cover components and relation views jointly; co-visibility is only a cue."""
    from .local_partition_review import readable_members
    counts=support['review_counts'];groups=support['view_groups']['frame_to_group']
    best={i:max((v.get(i,0) for v in counts.values()),default=0) for i in members}
    visible={f:readable_members(f,members,counts,best) for f in counts}
    want=set(members);missing=set(want);unseen_edges={tuple(e['members']) for e in edges};selected=[];used=set()
    while len(selected)<POLICY['maximum_views']:
        options=[]
        for f,v in visible.items():
            if f in selected or not v:continue
            member_gain=len(v&missing);edge_gain=sum(set(e)<=v for e in unseen_edges)
            quality=sum(min(counts[f].get(i,0)/max(1,best[i]),1.) for i in members)
            if not member_gain and not edge_gain and len(selected)>=POLICY['initial_views']:continue
            options.append((member_gain,edge_gain,int(groups[f] not in used),quality,str(f)))
        if not options:break
        f=max(options)[-1];selected.append(f);used.add(groups[f]);missing-=visible[f]
        unseen_edges={e for e in unseen_edges if not set(e)<=visible[f]}
    return selected,{'unobservable_members':sorted(missing),'relation_edges_without_joint_view':[list(e) for e in sorted(unseen_edges)],
                     'connection_views_are_cues_not_merge_proofs':True}


def estimate_cost(tasks,timing=None):
    timing=timing or {};n=len(tasks);requests=n*(1+float(timing.get('supplement_fraction',POLICY['supplement_fraction'])))
    mean=float(timing.get('mean_call_s',POLICY['default_call_s']));tail=float(timing.get('p90_call_s',mean*2))
    prepare=float(timing.get('mean_prepare_s',POLICY['default_prepare_s']));concurrency=max(1,int(timing.get('concurrency',3)))
    # Include serial preparation and a slow last response; preparation is often
    # overlapped, so this deliberately exceeds the ideal API/concurrency sum.
    seconds=0. if not n else requests*(mean/concurrency+prepare)+tail
    return {'batches':n,'estimated_requests':round(requests,2),'maximum_semantic_requests':2*n,'maximum_images_per_request':17,'initial_images':sum(2*len(t['chosen'])+1 for t in tasks),
            'estimated_s':round(seconds,2),'timing_basis':timing or 'conservative_defaults',
            'scope':'additional review only; downstream feature/export time excluded'}


def plan_completion_batches(edges,components,semantics,support,history=(),timing=None,*,subject_only=False):
    from .coarse_assemblies import forbidden_names,category_family
    limits={**POLICY,**SURFACE_POLICY} if subject_only else POLICY
    states=classify_remaining_edges(edges,components,history);eligible=[];deferred=[]
    for edge in states:
        a,b=edge['members']
        if edge['review_state']=='explicit_separate':deferred.append({**edge,'defer_reason':'explicit_separate'});continue
        if forbidden_names(semantics[str(a)].get('name'),semantics[str(b)].get('name')):
            deferred.append({**edge,'defer_reason':'forbidden_combination'});continue
        views,audit=select_connection_views([a,b],[edge],support)
        if audit['unobservable_members']:deferred.append({**edge,'defer_reason':'missing_member_view'});continue
        if edge['review_state']=='insufficient_evidence' and not set(views)-set(edge['previous_frames']):
            deferred.append({**edge,'defer_reason':'no_new_evidence'});continue
        edge={**edge,'new_evidence_frames':sorted(set(views)-set(edge['previous_frames']))}
        fa,fb=[category_family(semantics[str(i)].get('name')) for i in [a,b]]
        routes=set(edge.get('sources',[]));priority=4*bool(routes&{'shelf_host_candidate','storage_host_candidate','door_assembly_candidate'})
        priority+=2*bool(fa==fb and fa in {'shelf','storage','seating','door','bed'})
        # Reunite surface subjects before unrelated host candidates consume their slots.
        subject=fa if fa==fb and fa in SURFACE_SUBJECTS else None
        if subject_only and subject is None:
            deferred.append({**edge,'defer_reason':'outside_surface_subject'});continue
        priority+=8*bool(subject)
        priority+=int(edge['review_state']=='never_compared_complete')
        edge['completion_subject_family']=subject
        eligible.append({**edge,'completion_priority':priority})
    eligible.sort(key=lambda e:(-e['completion_priority'],tuple(e['members'])))
    # Freeze disjoint batches. A component participates once, preventing any
    # cross-request overlapping unions or recursive expansion of approved groups.
    unused={i for e in eligible for i in e['members']};tasks=[]
    while unused:
        available=[e for e in eligible if set(e['members'])<=unused]
        if not available:break
        seed=available[0];members=set(seed['members'])
        while len(members)<POLICY['maximum_members']:
            neighbours=[e for e in available if len(set(e['members'])&members)==1]
            family=seed.get('completion_subject_family')
            if family:
                neighbours=[e for e in neighbours if e.get('completion_subject_family')==family]
            centres=support.get('component_centers',{})
            neighbours=[e for e in neighbours if family or all(i not in centres or j not in centres or
                sum((float(x)-float(y))**2 for x,y in zip(centres[i],centres[j]))<=4.
                for i in set(e['members'])-members for j in members)]
            neighbours.sort(key=lambda e:(-sum(category_family(semantics[str(i)].get('name'))==category_family(semantics[str(j)].get('name'))
                for i in set(e['members'])-members for j in members),-e['completion_priority'],tuple(e['members'])))
            if not neighbours:break
            nxt=neighbours[0];trial=members|set(nxt['members']);local=[e for e in available if set(e['members'])<=trial]
            views,audit=select_connection_views(sorted(trial),local,support)
            if audit['unobservable_members']:break
            conflicts=classify_remaining_edges([{'members':[a,b]} for a,b in itertools.combinations(sorted(trial),2)],components,history)
            if any(e['review_state']=='explicit_separate' or forbidden_names(semantics[str(e['members'][0])].get('name'),semantics[str(e['members'][1])].get('name')) for e in conflicts):break
            members=trial
        local=[e for e in available if set(e['members'])<=members];views,audit=select_connection_views(sorted(members),local,support)
        task={'members':sorted(members),'edges':local,'chosen':views,'evidence_audit':audit,
              'completion_priority':max(e['completion_priority'] for e in local)}
        if len(tasks)>=limits['maximum_batches'] or estimate_cost(tasks+[task],timing)['estimated_s']>limits['budget_s']:
            deferred += [{**e,'defer_reason':'estimated_budget'} for e in local]
        else:tasks.append(task)
        unused-=members
    included={tuple(e['members']) for t in tasks for e in t['edges']};accounted=included|{tuple(e['members']) for e in deferred}
    deferred += [{**e,'defer_reason':'cross_batch_frozen'} for e in eligible if tuple(e['members']) not in accounted]
    return {'policy':limits,'tasks':tasks,'edge_states':states,'deferred':deferred,'estimate':estimate_cost(tasks,timing),
            'all_edges_accounted':len(included|{tuple(e['members']) for e in deferred})==len({tuple(e['members']) for e in states}),
            'frozen_components':{str(i):list(g) for i,g in components.items()}}


STRONG_CLOSURE_POLICY={'schema':'bounded_strong_cross_batch_closure',
    'maximum_batches':5,'maximum_members':12,'budget_s':180.,
    'minimum_similarity':.95,'maximum_gap_m':.20,'maximum_fragment_ratio':.05,
    'maximum_completion_participations':2}


def plan_strong_closure(previous,components,semantics,node_counts,support,history=(),timing=None):
    """One nonrecursive second participation, using whole current components.

    Only original cross-batch witnesses qualify. Numerical gates schedule review;
    they never authorize a merge. Structural recipients still require visual review.
    """
    from .coarse_assemblies import forbidden_names
    limits=STRONG_CLOSURE_POLICY
    timing={**(timing or {}),'supplement_fraction':0.}
    mapping={m:i for i,g in components.items() for m in g}
    participation={m:0 for g in components.values() for m in g}
    frozen=previous.get('frozen_components',{})
    for task in previous['tasks']:
        for cid in task['members']:
            for m in frozen[str(cid)]:
                if m in participation:participation[m]+=1
    candidates={};excluded=[]
    for edge in previous['deferred']:
        if edge.get('defer_reason')!='cross_batch_frozen':continue
        witnesses=edge.get('pair_evidence',[])
        for witness in witnesses:
            pair=witness.get('members',[]);sim=witness.get('visual_similarity');gap=witness.get('distance_m')
            if len(pair)!=2 or sim is None or gap is None:continue
            if not math.isfinite(sim) or not math.isfinite(gap) or sim<limits['minimum_similarity'] or not 0<=gap<=limits['maximum_gap_m']:continue
            if any(m not in mapping for m in pair):continue
            a,b=sorted(mapping[m] for m in pair)
            if a==b:continue
            if any(str(i) not in semantics or node_counts.get(i,0)<=0 for i in [a,b]):continue
            host,fragment=sorted([a,b],key=lambda i:(-node_counts[i],i))
            ratio=node_counts[fragment]/node_counts[host]
            if ratio>limits['maximum_fragment_ratio']:continue
            if any(participation[m]>=limits['maximum_completion_participations'] for i in [a,b] for m in components[i]):continue
            row={'members':[a,b],'host_id':host,'fragment_id':fragment,
                 'sources':['strong_cross_batch_candidate'],'distance_m':float(gap),
                 'visual_similarity':float(sim),'fragment_ratio':float(ratio),
                 'original_witness':copy.deepcopy(witness)}
            state=classify_remaining_edges([row],components,history)[0]
            # No repeat semantic judgment. A prior explicit veto survives growth.
            if state['review_state']!='never_compared_complete':
                excluded.append({**state,'defer_reason':'already_reviewed'});continue
            if forbidden_names(semantics[str(a)].get('name'),semantics[str(b)].get('name')):continue
            key=(a,b)
            if key not in candidates or sim>candidates[key]['visual_similarity']:candidates[key]=state
    ranked=sorted(candidates.values(),key=lambda e:(-e['visual_similarity'],e['distance_m'],e['fragment_ratio'],e['members']))
    hosts=sorted({e['host_id'] for e in ranked},key=lambda h:(-max(e['visual_similarity'] for e in ranked if e['host_id']==h),h))
    used=set();tasks=[]
    for host in hosts:
        if host in used:continue
        members={host};local=[]
        for edge in ranked:
            if edge['host_id']!=host or edge['fragment_id'] in used:continue
            trial=members|{edge['fragment_id']}
            if len(trial)>limits['maximum_members']:continue
            checks=classify_remaining_edges([{'members':list(p)} for p in itertools.combinations(sorted(trial),2)],components,history)
            if any(e['review_state']=='explicit_separate' or forbidden_names(*(semantics[str(i)].get('name') for i in e['members'])) for e in checks):continue
            views,audit=select_connection_views(sorted(trial),local+[edge],support)
            if audit['unobservable_members']:continue
            members=trial;local.append(edge)
        if not local:continue
        views,audit=select_connection_views(sorted(members),local,support)
        task={'members':sorted(members),'edges':local,'chosen':views,'evidence_audit':audit,
              'strong_closure_review':True,'full_frame_context':True,'host_id':host}
        if len(tasks)>=limits['maximum_batches'] or estimate_cost(tasks+[task],timing)['estimated_s']>limits['budget_s']:continue
        tasks.append(task);used|=members
    included={tuple(e['members']) for t in tasks for e in t['edges']}
    estimate=estimate_cost(tasks,timing);estimate['maximum_semantic_requests']=len(tasks)
    return {'policy':dict(limits),'tasks':tasks,'estimate':estimate,
            'deferred':excluded+[{**e,'defer_reason':'bounded_or_conflicting'} for e in ranked if tuple(e['members']) not in included],
            'frozen_components':{str(i):list(g) for i,g in components.items()}}


# Geometric evidence schedules a review only. The two IDs stay indivisible.
INTERLEAVE_POLICY = {'version': 'whole_pair_v1', 'cell_m': .04, 'min_samples': 3,
                     'min_shared_cells': 48, 'min_fraction': .15,
                     'min_second_axis_m': .075, 'max_pairs': 8, 'views_per_vote': 2}


def interleaved_edges(points, owner):
    """Count cells with repeated support on both sides, excluding line contacts."""
    import numpy as np
    policy = INTERLEAVE_POLICY
    positive = owner > 0
    if not np.any(positive):
        return []
    # Pack cell and compact component ID into a single sortable key. Work on
    # measured source points, never overlapping boxes or projected silhouettes.
    labels = owner[positive].astype(np.int64)
    stride = int(labels.max()) + 1
    cells = np.floor(points[positive] / policy['cell_m']).astype(np.int64)
    origin = cells.min(axis=0)
    cells -= origin
    shape = cells.max(axis=0) + 1
    keys = np.ravel_multi_index(cells.T, shape) * stride + labels
    del cells, labels
    values, counts = np.unique(keys, return_counts=True)
    del keys
    cells, labels = divmod(values[counts >= policy['min_samples']], stride)
    sizes = np.bincount(labels, minlength=stride)
    shared = {}
    for offset in range(1, stride):
        same = np.flatnonzero(cells[:-offset] == cells[offset:])
        if not len(same):
            break
        codes = labels[same] * stride + labels[same + offset]
        order = codes.argsort()
        pairs, starts = np.unique(codes[order], return_index=True)
        for code, rows in zip(pairs, np.split(same[order], starts[1:])):
            shared.setdefault(int(code), []).append(cells[rows])
    edges = []
    for code, pieces in shared.items():
        left, right = divmod(code, stride)
        count = sum(map(len, pieces))
        fraction = count / int(min(sizes[left], sizes[right]))
        if count < policy['min_shared_cells'] or fraction < policy['min_fraction']:
            continue
        xyz = np.array(np.unravel_index(np.concatenate(pieces), shape)) * policy['cell_m']
        spread = float(np.sqrt(max(0., np.linalg.eigvalsh(np.cov(xyz))[1])))
        if spread < policy['min_second_axis_m']:
            continue
        edges.append({'members': [left, right], 'sources': ['distributed_3d_interleaving'],
                      'shared_cells': count, 'fraction_of_smaller': round(fraction, 5),
                      'second_axis_spread_m': round(spread, 5),
                      'center_m': (xyz.mean(axis=1) + (origin + .5) * policy['cell_m']).round(4).tolist()})
    return sorted(edges, key=lambda e: (-e['shared_cells'], -e['fraction_of_smaller'], e['members']))


def plan_interleaved_pairs(points, owner, components, support, history):
    """Two disjoint sets of camera groups, each showing both components."""
    import numpy as np
    counts = support['review_counts']
    groups = support['view_groups']['frame_to_group']
    anchors = {g['group_id']: (np.asarray(g['anchor_center']), np.asarray(g['anchor_optical_axis']))
               for g in support['view_groups']['groups']}
    tasks, deferred, used = [], [], set()
    edges = interleaved_edges(points, owner)
    for edge in classify_remaining_edges(edges, components, history):
        a, b = edge['members']
        reason = None
        if edge['review_state'] == 'explicit_separate':
            reason = 'prior_visual_separation'
        elif used.intersection((a, b)):
            reason = 'overlapping_pair'
        elif len(tasks) >= INTERLEAVE_POLICY['max_pairs']:
            reason = 'budget'
        if reason:
            deferred.append({**edge, 'reason': reason})
            continue
        best = {}
        for fid, row in counts.items():
            x, y = row.get(a, 0), row.get(b, 0)
            if min(x, y) < 32:
                continue
            group = groups[fid]
            # Close-ups contain many pixels but little physical context. Estimate
            # jointly visible area and favor cameras facing the shared region.
            center, axis = anchors[group]
            delta = edge['center_m'] - center
            depth = float(delta @ axis)
            if depth <= 0:
                continue
            lateral = float(np.linalg.norm(delta - axis * depth))
            score = min(x, y) * min(depth, 2.)**2 / (1 + 2 * lateral)
            candidate = (score, min(x, y), fid)
            if group not in best or candidate > best[group]:
                best[group] = candidate
        ranked = [v[2] for v in sorted(best.values(), reverse=True)]
        if len(ranked) < 2:
            deferred.append({**edge, 'reason': 'insufficient_joint_views'})
            continue
        chosen = ranked[:2 * INTERLEAVE_POLICY['views_per_vote']]
        tasks.append({'members': [a, b], 'edges': [edge], 'chosen': chosen[::2],
                      'confirmation': chosen[1::2], 'full_frame_context': True})
        used.update((a, b))
    return {'tasks': tasks, 'deferred': deferred, 'policy': INTERLEAVE_POLICY}
