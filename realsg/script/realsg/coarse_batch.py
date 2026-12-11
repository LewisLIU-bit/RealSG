"""Shared multi-view coarse partition review over immutable whole components."""
from __future__ import annotations
import copy,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from .frontend_contract import json_sha
from .stage_evidence import asset,nested_assets,json_transport_text
from .review_images import RGBPool,PAIR_LAYOUT,prepare_images,preparation_binding,atomic_json,MEMBER_PALETTE
from .review_index import GeometryIndex,VisibilityIndex,RemappedFrames
from .observation_index import ObservationIndex
from .review_coverage import select_coverage_views
from .review_evidence import historical_identity_evidence,render_component_context
from .runtime_profile import PROFILE
from .review_queue import contexts as batch_contexts,dependencies,changed_dependencies,remaining_edges,task_signature,validate_independent_groups

POLICY={'schema':'shared_multiview_coarse_partition_v2','maximum_batch_members':12,
        'maximum_semantic_attempts':2,'maximum_response_tokens':8192,'maximum_image_bytes':8*1024**2,'coverage_component':.8,'coverage_member':.6}
PALETTE=MEMBER_PALETTE


def plan_batches(pairs,attempted=(),*,all_edges=None):
    """One bounded neighbourhood per seed; every eligible edge remains queued."""
    adj=defaultdict(set)
    for p in pairs:
        a,b=p['members'];adj[a].add(b);adj[b].add(a)
    pending={tuple(sorted(p['members'])) for p in pairs}
    batches=[]
    while pending:
        seed=max(set(i for e in pending for i in e),key=lambda i:(sum(i in e for e in pending),-i))
        neighbours=sorted({j for e in pending if seed in e for j in e if j!=seed},key=lambda i:(-len(adj[i]&adj[seed]),i))
        group=sorted([seed]+neighbours[:POLICY['maximum_batch_members']-1])
        edges=[p for p in (pairs if all_edges is None else all_edges) if set(p['members'])<=set(group)]
        covered={tuple(sorted(p['members'])) for p in edges}
        if not covered&pending:raise AssertionError('Batch planner failed to cover a pending edge')
        pending-=covered
        batches.append({'members':group,'edges':edges})
    return batches


def split_transport_batch(batch,cached_members=()):
    """Reuse paid subsets, then disjoint halves and uncovered cross edges. Never pad every edge."""
    members=batch['members'];edges=batch['edges'];pending={tuple(sorted(e['members'])) for e in edges};result=[]
    subsets=[]
    for group in cached_members:
        group=sorted(set(group))
        if 2<=len(group)<len(members) and set(group)<=set(members) and group not in subsets:subsets.append(group)
    cut=len(members)//2
    subsets += [members[:cut],members[cut:]] if len(members)>3 else []
    for group in subsets:
        selected=[e for e in edges if set(e['members'])<=set(group)]
        covered={tuple(sorted(e['members'])) for e in selected}
        if not covered&pending:continue
        incident=sorted({i for edge in selected for i in edge['members']})
        result.append({'members':incident,'edges':selected});pending-=covered
    for edge in edges:
        pair=tuple(sorted(edge['members']))
        if pair in pending:result.append({'members':list(pair),'edges':[edge]});pending.remove(pair)
    assert not pending
    return result


def select_batch_views(batch,index,support,history):
    """Coverage first; jointly cover relation edges instead of unioning per-edge plans."""
    proposal={'members':batch['members'],'component_members':batch.get('component_members') or {str(i):[i] for i in batch['members']},
        'identity_member_ids':[h['original_member_id'] for h in history]}
    chosen,cov=select_coverage_views(proposal,index,list(dict.fromkeys(h['identity_frame'] for h in history)))
    groups=support['view_groups']['frame_to_group'];counts=support['review_counts']
    remaining={tuple(e['members']):set() for e in batch['edges']}
    def add(fid):
        if fid not in chosen:chosen.append(fid)
        for edge in remaining:
            if all(counts[fid].get(i,0)>=32 for i in edge):remaining[edge].add(groups[fid])
    for fid in list(chosen):add(fid)
    while True:
        options=[]
        for fid in counts:
            if fid in chosen:continue
            gain=sum(len(gs)<2 and groups[fid] not in gs and all(counts[fid].get(i,0)>=32 for i in edge) for edge,gs in remaining.items())
            if gain:options.append((gain,sum(counts[fid].get(i,0) for i in batch['members']),fid))
        if not options:break
        add(max(options)[2])
    for edge in batch['edges']:
        ctx=set(edge.get('context_ids',[])) & (set(batch_contexts(batch)[:3])|set(batch['members']))
        if not ctx:continue
        present={groups[f] for f in chosen if all(counts[f].get(i,0)>=32 for i in edge['members']) and any(counts[f].get(i,0)>=32 for i in ctx)}
        for fid in sorted(counts,key=lambda f:(-sum(counts[f].get(i,0) for i in edge['members']),str(f))):
            if len(present)>=2:break
            if groups[fid] not in present and all(counts[fid].get(i,0)>=32 for i in edge['members']) and any(counts[fid].get(i,0)>=32 for i in ctx):
                add(fid);present.add(groups[fid])
    # Added relation frames may improve coverage; no frame selected to satisfy coverage is omitted.
    chosen,cov=select_coverage_views(proposal,index,chosen)
    return chosen,cov


def parse_partition(raw,members,views,identity_ids,allowed_identity_ids=None):
    value=json.loads(json_transport_text(raw))
    if not isinstance(value,dict) or set(value)!={'groups','unchanged','unresolved','identity_checks'}:raise ValueError('Invalid batch partition schema')
    if not all(isinstance(value[k],list) for k in value):raise ValueError('Partition fields must be lists')
    checks=value['identity_checks']
    if any(not isinstance(c,dict) or set(c)!={'original_member_id','status','evidence_frames','reason'} for c in checks):raise ValueError('Invalid batch identity check')
    checked=[c['original_member_id'] for c in checks]
    allowed=set(members if allowed_identity_ids is None else allowed_identity_ids)
    if (any(type(i) is not int for i in checked) or len(checked)!=len(set(checked))
            or not set(identity_ids)<=set(checked) or not set(checked)<=allowed):
        raise ValueError('Historical identity checks missing, duplicated, or outside supplied original members')
    for c in checks:
        if c['status'] not in {'compatible','corrected','unresolved'} or not isinstance(c['reason'],str) or not c['reason'].strip():raise ValueError('Invalid identity status')
        if not c['evidence_frames'] or any(f not in views for f in c['evidence_frames']):raise ValueError('Unseen identity frame')
    claimed=[]
    for g in value['groups']:
        if not isinstance(g,dict) or set(g)!={'members','relation','name','description','support_views','conflict_views','reason'}:raise ValueError('Invalid group schema')
        if not isinstance(g['members'],list) or len(g['members'])<2:raise ValueError('Group needs multiple complete members')
        claimed+=g['members']
    claimed+=value['unchanged']+value['unresolved']
    if any(type(i) is not int for i in claimed) or sorted(claimed)!=sorted(members):raise ValueError('Each supplied member must occur exactly once; no overlaps/omissions/context absorption')
    return value


def group_proposal(batch,group,counts,components,semantics=None):
    from .coarse_assemblies import HOST_RELATIONS,host_kind
    members=sorted(group);edges={tuple(sorted(e['members'])):e for e in batch['edges']}
    complete=all((a,b) in edges for n,a in enumerate(members) for b in members[n+1:])
    hosts=[]
    for h in members:
        route=[edges.get(tuple(sorted((h,i)))) for i in members if i!=h]
        if all(e is not None and h in e.get('host_ids',[]) for e in route):hosts.append(h)
    value={'members':members,'sources':['shared_partition_review'],'batch_shared_views':True,'component_members':{str(i):components[i] for i in members},
        'member_point_counts':{str(i):counts[i] for i in members},'generic_complete_link':complete,
        'pair_evidence':[q for e in batch['edges'] if set(e['members'])<=set(members) for q in e['pair_evidence']],
        'distance_m':max((e['distance_m'] for e in batch['edges'] if set(e['members'])<=set(members)),default=0.)}
    if hosts:
        h=min(hosts);edge=next(e for e in batch['edges'] if h in e.get('host_ids',[]))
        kind=host_kind(semantics[str(h)]) if semantics is not None else edge['host_kind'];value.update(host_id=h,host_kind=kind,proposal_kind='shelf_host' if kind=='shelf' else 'assembly_host',
            host_edges=[[h,i] for i in members if i!=h],allowed_relations=list(HOST_RELATIONS[kind]))
        if complete:value['allowed_relations'].append('same_object_fragments')
    if not complete and not hosts:raise ValueError('Returned group has neither measured complete links nor one direct host')
    small=[i for i in members if counts[i]<2000]
    value.update(small_member_ids=small,large_member_ids=[i for i in members if i not in small],
        review_batch='large_object_similarity' if len(members)-len(small)>=2 else 'small_object_merge')
    contexts=set.intersection(*(set(e.get('context_ids',[])) for e in batch['edges'] if set(e['members'])<=set(members))) if value['pair_evidence'] else set()
    value['context_ids']=sorted(contexts.intersection(set(batch['members'])|set(batch_contexts(batch)[:3]))-set(members))[:3]
    return value


def validate_group_views(proposal,decision,support):
    """All members repeatedly seen and the relationship graph supported; no single-frame whole gate."""
    members=proposal['members'];framegroups=support['view_groups']['frame_to_group'];counts=support['review_counts']
    visible={i:set() for i in members};edges=defaultdict(set)
    for fid in decision['support_views']:
        seen=[i for i in members if counts[fid].get(i,0)>=32]
        for i in seen:visible[i].add(framegroups[fid])
        for n,a in enumerate(seen):
            for b in seen[n+1:]:edges[(a,b)].add(framegroups[fid])
    if any(len(g)<2 for g in visible.values()):raise ValueError('Every included complete member needs two cited independent relation groups')
    adjacency={i:set() for i in members}
    for (a,b),gs in edges.items():
        if len(gs)>=2:adjacency[a].add(b);adjacency[b].add(a)
    seen=set();stack=[members[0]]
    while stack:
        i=stack.pop()
        if i in seen:continue
        seen.add(i);stack.extend(adjacency[i]-seen)
    if seen!=set(members):raise ValueError('Cited multi-view relationships do not connect the returned complete group')


def batch_prompt(batch,sem,components,history,chosen,coverage,validation_errors=()):
    from .coarse_assemblies import coarse_partition_rules
    rules=coarse_partition_rules()
    rules=rules.replace('Natural RGB, cyan UNION support and separately colored MEMBER support are supplied for each view.',
        'Each view is unchanged natural RGB followed by a colored member-support image. Colors together define candidate support; there is no separate union image.')
    rules=rules.replace('Decide about the ENTIRE displayed group, not a subset.','Partition the supplied complete nodes into explicit disjoint coarse groups. Judge every returned WHOLE group, not only touching patches.')
    rules += '\nSTRUCTURE NAMES: a wall/floor/ceiling subject is named only as the exact structure word, that word plus " with <flat decoration without depth relief>", or that word plus " made of <material>"; raised attachments remain separate objects. Do not call a structural subject "wood floor"; say "floor made of wood". Keep "wall clock", "floor lamp", and "ceiling fan" as object names.\n'
    members=[{'id':i,'name':sem[str(i)].get('name'),'description':sem[str(i)].get('description'),
        'point_count':next(e['member_point_counts'][str(i)] for e in batch['edges'] if i in e['members']),'original_members':components[i],'color_rgb':PALETTE[j%len(PALETTE)]} for j,i in enumerate(batch['members'])]
    context_rows=[{'id':i,'name':sem[str(i)].get('name'),'original_members':components[i],'context_color_rgb':[[255,64,64],[64,255,64],[255,200,0]][j]} for j,i in enumerate(batch_contexts(batch)[:3])]
    return rules+"""
BATCH PARTITION TASK: Return ONE final partition, not one answer per candidate subset.
All IDs are indivisible existing complete 3D nodes. Different frames may show different subsets;
use cumulative evidence, never demand every member in a single frame. Unseen/occluded is not separation.
Use at least TWO independent camera groups overall. Every member needs one clear supporting view,
but different members and relation cues may be supported by complementary views. Do not require each
claimed relation or member combination to co-occur in two groups. A same-object group needs coherent
whole-object evidence, not just a touching patch.
Candidate edges and old names are fallible cues, not answers. Do not merge the entire batch merely
because nodes are close. Explicitly inspect each historical identity; do not erase doors into sofas.
For groups with TWO OR MORE >=2000-point members, apply CONSERVATIVE LARGE-OBJECT review:
accept only clearly supported permitted relations. Groups with at most one such member use the
SMALL-FRAGMENT policy: favor supported absorption/assembly. These roles are code assigned below.
Each proposed group must have all measured pair edges OR one shared direct host with all host edges.
Keep others unchanged or unresolved. Nodes outside supplied members are context ONLY.
The measured edges list permitted host relations. Host-star groups MUST use an allowed relation;
same_object_fragments additionally needs measured complete-link edges. For tabletop_clutter,
use a common listed table context and cite ONLY frames where it and the claimed relation are visible.
For every historical identity cite its supplied identity_frame. If corrected, also cite at least one
frame in this group's support_views. Use exact supplied frame IDs, never a view-group ID.
Each complete member needs >=32 measured support points in at least one cited view. The full review
must cite at least TWO independent camera groups overall.
A legal independent group is retained if another disjoint group fails validation. On correction,
never revise locked groups. A correction's explicit response-domain override excludes locked IDs.
Return exactly {"groups":[{"members":[IDs],"relation":"allowed relation","name":"English name",
"description":"brief","support_views":[frame IDs],"conflict_views":[],"reason":"brief evidence"}],
"unchanged":[IDs],"unresolved":[IDs],"identity_checks":[{"original_member_id":ID,
"status":"compatible|corrected|unresolved","evidence_frames":[frame IDs],"reason":"brief"}]}.
Every supplied member must appear EXACTLY ONCE in groups/unchanged/unresolved. Never output AB and BC
as separate overlapping groups. If ABC is justified, explicitly return ABC; otherwise choose a defensible
disjoint partition or mark unresolved. Do not infer ABC from separately accepted pairs.
LAST image is shared-scale XYZ context, not an independent RGB camera vote.
"""+'\nCONTEXT ONLY, NEVER MERGE: '+json.dumps(context_rows)+'\nMembers: '+json.dumps(members)+'\nMeasured edges and code-assigned size roles: '+json.dumps(batch['edges'])+\
        '\nCumulative coverage: '+json.dumps(coverage)+'\nHistorical identities: '+json.dumps(history)+\
        '\nView order: '+json.dumps(chosen)+'\nPrevious validation errors (correct only these; do not invent evidence): '+json.dumps(list(validation_errors))


def prepare_batch_transport(images,prompt,settings,out,key):
    """High-resolution JPEG natural crops; palette-preserving PNG marked evidence."""
    import io,hashlib
    from PIL import Image
    from .coarse_assemblies import prepare_review_transport
    from .review_images import atomic_json
    result=[]
    for i,ref in enumerate(images):
        if i==len(images)-1 or i%2==1:
            result.append(ref);continue
        sig=json_sha({'sha':ref['sha256'],'format':'jpeg','quality':90,'subsampling':0})
        path=Path(out)/'jpeg_store'/(sig+'.jpg');path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            with Image.open(ref['path']) as im:im.convert('RGB').save(path,format='JPEG',quality=90,subsampling=0)
        result.append(asset(path))
    size=len(prompt.encode())+16384+sum(4*((r['bytes']+2)//3)+256 for r in result)
    if size<=POLICY['maximum_image_bytes']:
        return result,{'sufficient':True,'image_count':len(result),'body_bytes_upper_bound':size,
            'format':'natural JPEG quality90 4:4:4; marked/context PNG lossless pixels',
            'original_images':images,'request_images':result,'maximum_body_bytes':POLICY['maximum_image_bytes']}
    result,audit=prepare_review_transport(images,prompt,out,key)
    return result,audit


def compact_observation_rows(observations,out):
    """One typed source-row array per content, never a Python-int list per result copy."""
    import hashlib
    folder=Path(out)/'observation_source_rows';folder.mkdir(exist_ok=True)
    for observation in observations:
        rows=observation.get('source_rows')
        if rows is None or isinstance(rows,dict):continue
        array=np.asarray(rows,dtype=np.int64)
        key=hashlib.sha256(array.tobytes()).hexdigest();path=folder/(key+'.npy')
        if not path.exists():np.save(path,array)
        observation['source_rows']=asset(path)
    return observations


def review_batches(plan,source,support,semantics,settings,out,geometry):
    from .coarse_assemblies import (_current_components,plan_coarse_assemblies,select_review_views,
        validate_relation_support,parse_review,prepare_review_transport)
    from .stages.final_object_refinement import crop_observation
    from .stages.target_recognition import call,extract
    from dataclasses import is_dataclass,replace
    if is_dataclass(settings):settings=replace(settings,max_output_tokens=max(settings.max_output_tokens,POLICY['maximum_response_tokens']))
    out=Path(out);out.mkdir(parents=True,exist_ok=True);PROFILE.configure(out)
    points=np.asarray(geometry['points']);original=np.asarray(geometry['owner']);features=geometry['features']
    visibility=VisibilityIndex(support);idx=ObservationIndex(original,support,out/'coverage_index');geo=GeometryIndex(points,original)
    rgb=RGBPool();results=[];attempted=set();audit=[];round_index=0;pending=[];touched=set();queue_audit=[];edge_registry={}
    source_binding=json_sha({'source':source,'semantics':semantics,'settings':settings.public(),'policy':POLICY,'owner':support['owner_partition_sha256'],'features':features,
        'implementation':[asset(Path(__file__).parent/n) for n in ['coarse_batch.py','review_queue.py','coarse_assemblies.py','review_coverage.py','review_evidence.py','review_images.py','review_index.py','observation_index.py','stage_evidence.py','stages/target_recognition.py','stages/final_object_refinement.py']]})
    nested_assets(source)
    while True:
        components,remap,sem,feat=_current_components(original,semantics,features,results)
        current=remap[original];counts={i:sum(len(idx.rows[m]) for m in group) for i,group in components.items()}
        fs={**support,'frames':RemappedFrames(support['frames'],remap),'review_counts':visibility.remapped(components),
            'owner_partition_sha256':json_sha(current.astype(np.int64).tolist())}
        required={pair for batch in pending for pair in remaining_edges(batch,touched)}
        required.update(pair for pair,e in edge_registry.items() if set(e.get('context_ids',[])) & touched and not set(e['members']) & touched)
        stale_edges={tuple(e['members']):e for batch in pending for e in batch['edges']
            if not (set(e['members'])|set(e.get('context_ids',[]))) & touched}
        pairs=plan_coarse_assemblies(points,current,sem,[],features=feat,geometry_index=geo,components=components,
            pairs_only=True,changed_ids=None if round_index==0 else touched,required_pairs=required)
        # Keep all unaffected queued batches with their original edge/identity bindings.
        survivors=[b for b in pending if not changed_dependencies(b,touched)]
        covered={tuple(e['members']) for b in survivors for e in b['edges']}
        pairs=[e for e in pairs if tuple(e['members']) not in covered]
        queue_audit.append({'wave':round_index,'changed_components':sorted(touched),'preserved_batches':len(survivors),
            'invalidated_batches':len(pending)-len(survivors),'replanned_edges':len(pairs)})
        # Original semantic pair cues survive alongside current measured proposals.
        if round_index==0:
            known={tuple(p['members']) for p in pairs}
            pairs += [p for p in plan if len(p['members'])==2 and tuple(p['members']) not in known]
        known={tuple(e['members']) for e in pairs}|covered
        pairs += [e for pair,e in stale_edges.items() if pair not in known]
        # Keep unchanged measured edges as validation support even when they need no
        # new standalone task. A new host with B,C still needs the old B-C edge.
        edge_registry={pair:e for pair,e in edge_registry.items()
            if not (set(e['members'])|set(e.get('context_ids',[]))) & touched}
        edge_registry.update({tuple(e['members']):e for e in pairs})
        queue=survivors+plan_batches(pairs,all_edges=list(edge_registry.values()));changed=False;touched=set();pending=[]
        from .progress import report
        wave_done=0;wave_total=len(queue)
        while queue:
            report(wave_done,wave_done+len(queue),'batches','coarse_review_wave_'+str(round_index+1))
            wave_done+=1
            batch=queue.pop(0);members=batch['members']
            if changed_dependencies(batch,touched):
                pending.append(batch);continue
            signature=task_signature(batch,components)
            if signature in attempted:continue
            attempted.add(signature);key=signature[:24]
            queue_audit.append({'wave':round_index,'task':key,'event':'task_started','members':members,
                'dependencies':dependencies(batch,components),'origin':'initial' if round_index==0 else 'changed_component_or_requeued_edge'})
            fast_binding=json_sha({'source':source_binding,'task':signature,'dependencies':dependencies(batch,components),
                'current_semantics':{str(i):sem[str(i)] for i in sorted(set(members)|set(batch_contexts(batch)))}})
            resolved_path=out/'validated_batches'/(key+'.json')
            cached_result=None
            if resolved_path.exists():
                cached_result=json.loads(resolved_path.read_text())
                if cached_result['binding']!=fast_binding:raise ValueError('Validated task binding changed')
                with PROFILE.span('batch.validated_cache_check',request=key):
                    nested_assets(cached_result)
                queue_audit.append({'wave':round_index,'task':key,'event':'validated_cache_hit'})
                if cached_result.get('terminal'):
                    queue.extend(cached_result['requeue']);audit.extend(cached_result['audit'])
                    results.extend(cached_result['results']);continue
            allproposal={'members':members,'component_members':{str(i):components[i] for i in members},
                'context_ids':batch_contexts(batch)[:3]}
            # Paid and fully validated tasks bypass coverage, crop, transport and response replay.
            if cached_result is not None:
                value=cached_result['value'];groups=[tuple(g) for g in cached_result['groups']]
                transport=cached_result['transport'];observations=cached_result['observations'];chosen=cached_result['chosen']
                cp=out/('gpt_'+key+'.json');record=json.loads(cp.read_text());validated=(value,groups,transport)
            else:
                validated=None
                with PROFILE.span('batch.identity_history',request=key):
                    history=historical_identity_evidence(allproposal,idx,semantics)
                allproposal['identity_member_ids']=[h['original_member_id'] for h in history]
                with PROFILE.span('batch.coverage_selection',request=key):
                    chosen,cov=select_batch_views({**batch,'component_members':allproposal['component_members']},idx,fs,history)
                if not cov['sufficient']:
                    # An unobservable member must not block every other merge in its batch.
                    attainable=cov.get('attainable_coverage',{})
                    usable={i for i in members if attainable.get(str(i),0)>=.8}
                    edges=[e for e in batch['edges'] if set(e['members'])<=usable]
                    queue.extend(plan_batches(edges))
                    entry={'members':members,'status':'insufficient_coverage','coverage':cov,'eligible_edges_requeued':len(edges)}
                    audit.append(entry)
                    atomic_json(resolved_path,{'binding':fast_binding,'terminal':True,'requeue':plan_batches(edges),'audit':[entry],'results':[]})
                    continue
                cp=out/('gpt_'+key+'.json');record=json.loads(cp.read_text()) if cp.exists() else {'schema':POLICY['schema'],'attempts':[]}
                binding=json_sha({'batch':batch,'components':{str(i):components[i] for i in members},'views':chosen,'coverage':cov,'history':history,'settings':settings.public(),'policy':POLICY,'implementation':source_binding})
                if record.get('binding',binding)!=binding:raise ValueError('Batch input binding changed')
                record['binding']=binding
                record['task_inputs']={'batch':batch,'components':{str(i):components[i] for i in sorted(set(members)|set(batch_contexts(batch)))},
                    'semantics':{str(i):sem[str(i)] for i in sorted(set(members)|set(batch_contexts(batch)))},'views':chosen,'coverage':cov,
                    'historical_identities':history,'input_binding':fast_binding}
                errors=[];validated=None;observations=[];locked={};locked_value={};split_batches=[];transport_audit=[]
                atomic_json(cp,record)
                for n in range(POLICY['maximum_semantic_attempts']):
                    locked_ids={i for group in locked for i in group}
                    review_members=[i for i in members if i not in locked_ids]
                    review_history=[h for h in history if h['component_id'] in review_members]
                    prompt=batch_prompt(batch,sem,components,history,chosen,cov,errors)
                    if locked:
                        prompt+='\nCORRECTION RESPONSE DOMAIN OVERRIDE: Judge ONLY IDs '+json.dumps(review_members)+'. Previously locked IDs '+json.dumps(sorted(locked_ids))+' are CONTEXT ONLY. Return groups/unchanged/unresolved covering ONLY these active IDs exactly once. Do not return locked groups. identity_checks must cover these original IDs: '+json.dumps([h['original_member_id'] for h in review_history])+'. All supplied images keep their ORIGINAL colors and IDs.'
                    if n==0:
                        prep={**allproposal,'sources':['shared_multiview_batch'],'shared_batch':True}
                        image_fs={**fs,'coverage_geometry':{'points':points,'owner':original}}
                        frame_map={str(f['frame_id']):f for f in source['frames']}
                        evidence_prompt='shared_batch_pixels_v2'
                        with PROFILE.span('batch.preparation_binding',request=key):
                            prep_binding=preparation_binding(prep,chosen,source,image_fs,frame_map,rgb,evidence_prompt,settings,PAIR_LAYOUT)
                        prep_key=key+'_pixels'
                        legacy_prep=out/'prepared_requests'/(prep_key+'.json')
                        if legacy_prep.exists() and json.loads(legacy_prep.read_text())['binding']!=prep_binding:
                            prep_key=key+'_'+prep_binding[:24]
                        with PROFILE.span('batch.evidence_prepare',request=key,views=len(chosen)):
                            images,observations=prepare_images(prep,chosen,source,image_fs,frame_map,settings,out,prep_key,evidence_prompt,PAIR_LAYOUT,rgb,crop_observation,render_component_context)
                            compact_observation_rows(observations,out)
                            # Persist compact typed references, not the original giant Python-int lists.
                            atomic_json(out/'prepared_requests'/(prep_key+'.json'),
                                {'binding':prep_binding,'images':images,'observations':observations})
                    if n==0:evidence_images=images
                    with PROFILE.span('batch.transport_prepare',request=key):images,transport=prepare_batch_transport(evidence_images,prompt,settings,out,key)
                    if not transport['sufficient']:
                        if len(members)>2:
                            # Preserve every edge as a smaller queued request, never drop evidence frames.
                            # Split around measured edges, preserve cross-half edges in explicit queues.
                            # Frozen deterministic split must not depend on files added by earlier resumes.
                            split_batches=split_transport_batch(batch);queue.extend(split_batches)
                        entry={'members':members,'status':'transport_split' if len(members)>2 else 'transport_unresolved','transport':transport}
                        audit.append(entry);transport_audit.append(entry);atomic_json(out/'batch_progress.json',{'round':round_index,'batches':audit});break
                    request=json_sha({'prompt':prompt,'images':images,'settings':settings.public()})
                    # Binding fixes members, source, views, history, model and policy. Revalidate
                    # saved answers before spending again; corrective prompt wording is not a new budget.
                    paid=[a for a in record['attempts'] if 'response' in a]
                    existing=paid[n] if n<len(paid) else None
                    if existing:raw=existing['response']
                    else:
                        if len(record['attempts'])>=POLICY['maximum_semantic_attempts']:
                            errors=['Cumulative batch attempt budget exhausted'];break
                        t=time.perf_counter()
                        try:
                            with PROFILE.span('batch.client_call',request=key):raw=call(settings,images,prompt)
                        except Exception as exc:
                            record['attempts'].append({'request':request,'error':settings.redact(str(exc)),'elapsed_s':time.perf_counter()-t})
                            atomic_json(cp,record);raise
                        record['attempts'].append({'request':request,'response':raw,'elapsed_s':time.perf_counter()-t,'prompt':prompt,'image_sha256':[ref['sha256'] for ref in images]})
                        record.update(members=members,views=chosen);atomic_json(cp,record)
                        queue_audit.append({'task':key,'event':'api_response','attempt':n,'locked_members':sorted(locked_ids),'response_id':raw.get('id') if isinstance(raw,dict) else None})
                    try:
                        value=parse_partition(extract(raw,settings.protocol),review_members,chosen,[h['original_member_id'] for h in review_history],[m for i in review_members for m in components[i]])
                        def validate_one(g):
                            proposal=group_proposal(batch,g['members'],counts,components,sem)
                            proposal['historical_identities']=[h for h in history if h['component_id'] in g['members']]
                            _,gcov=select_coverage_views(proposal,idx,chosen);proposal['coverage_receipt']=gcov
                            decision={k:v for k,v in g.items() if k!='members'};decision['decision']='accept'
                            decision.update(identity_checks=[c for c in value['identity_checks'] if c['original_member_id'] in {h['original_member_id'] for h in proposal['historical_identities']}],accepted_member_ids=g['members'])
                            decision=parse_review(json.dumps(decision),{f:fs['view_groups']['frame_to_group'][f] for f in chosen},[c['original_member_id'] for c in decision['identity_checks']])
                            validate_group_views(proposal,decision,fs)
                            decision=validate_relation_support(decision,proposal,chosen,fs)
                            if decision['decision']!='accept':raise ValueError(decision['reason'])
                            return proposal,decision
                        with PROFILE.span('batch.group_validation',request=key):
                            groups,invalid=validate_independent_groups(value,validate_one)
                        for g in value['groups']:
                            if not any(x['members']==g['members'] for x in invalid):locked_value[tuple(g['members'])]=g
                        for proposal,decision in groups:locked[tuple(proposal['members'])]=(proposal,decision)
                        if invalid and n+1<POLICY['maximum_semantic_attempts']:
                            errors=[json.dumps({'invalid_groups':invalid,'locked_groups':list(locked_value.values())})]
                            record.setdefault('validation_errors',[]).append({'attempt':n,'error':errors[0]});atomic_json(cp,record)
                            continue
                        # Exhausted corrections never discard separately valid groups.
                        value={**value,'groups':list(locked_value.values()),
                            'unresolved':sorted(set(value['unresolved'])|{i for x in invalid for i in x['members']})}
                        validated=(value,list(locked.values()),transport);break
                    except (ValueError,KeyError,TypeError) as e:
                        errors=[str(e)];record.setdefault('validation_errors',[]).append({'attempt':n,'error':str(e)});atomic_json(cp,record)
                if validated is None and locked:
                    used={i for g in locked_value.values() for i in g['members']}
                    value={'groups':list(locked_value.values()),'unchanged':[],
                        'unresolved':sorted(set(members)-used),'identity_checks':[]}
                    validated=(value,list(locked.values()),transport)
            if validated is None:
                unresolved_results=[]
                if cp.exists() and observations:
                    for o in observations:o.update(call=asset(cp),transport_receipt=transport)
                    unresolved_results.append({'members':sorted(m for i in members for m in components[i]),
                        'decision':{'decision':'unclear','reason':'batch validation/transport unresolved'},
                        'observations':copy.deepcopy(observations),'active_for_partition':False})
                entry={'members':members,'status':'unresolved','validation_errors':errors};audit.append(entry)
                results.extend(unresolved_results)
                atomic_json(resolved_path,{'binding':fast_binding,'terminal':True,'requeue':split_batches,
                    'audit':transport_audit+[entry],'results':unresolved_results,'call':asset(cp) if cp.exists() else None})
                continue
            value,groups,transport=validated
            if cached_result is None:
                record['partition']=value;atomic_json(cp,record)
            atomic_json(out/'batch_progress.json',{'round':round_index,'completed_batches':len(audit)+1,'last_members':members,'last_partition':value})
            for o in observations:o.update(call=asset(cp),transport_receipt=transport)
            if cached_result is None:
                atomic_json(resolved_path,{'binding':fast_binding,'value':value,'groups':groups,
                    'transport':transport,'observations':observations,'chosen':chosen,'call':asset(cp)})
            flattened_all=sorted(m for i in members for m in components[i])
            audit.append({'members':flattened_all,'status':'completed','groups':value['groups'],'unchanged':value['unchanged'],'unresolved':value['unresolved'],'views':chosen})
            # Preserve actual paid evidence even for an all-reject/unchanged batch.
            results.append({'members':flattened_all,'decision':{'decision':'reject','reason':'batch evidence container'},'observations':copy.deepcopy(observations),'active_for_partition':False})
            for proposal,decision in groups:
                flattened=sorted(m for i in proposal['members'] for m in components[i])
                for old in results:
                    if old.get('active_for_partition') and set(old['members'])&set(flattened):
                        if not set(old['members'])<=set(flattened):raise ValueError('Batch splits existing accepted component')
                        old['active_for_partition']=False;old['superseded_by']=flattened
                results.append({**proposal,'members':flattened,'decision':decision,'observations':copy.deepcopy(observations),'active_for_partition':True})
                changed=True;touched.update(proposal['members'])
            atomic_json(out/'queue_audit.json',{'policy':'local_component_dependencies_v1','events':queue_audit})
            PROFILE.flush()
            # Continue independent tasks from this immutable wave; only touched dependencies wait.
        if not changed:break
        round_index+=1
        if round_index>=len(idx.rows):raise AssertionError('Component count failed to decrease')
    active=[r for r in results if r.get('active_for_partition')];flat=[m for r in active for m in r['members']]
    if len(flat)!=len(set(flat)):raise AssertionError('Overlapping final batch components')
    atomic_json(out/'queue_audit.json',{'policy':'local_component_dependencies_v1','events':queue_audit})
    atomic_json(out/'batch_audit.json',{'policy':POLICY,'rounds':round_index+1,'batches':audit,'unique_batches':len(attempted)})
    with PROFILE.span('batch.final_serialization'):
        atomic_json(out/'decisions.json',results)
    atomic_json(out/'review_audit.json',{'policy':POLICY,'planned':len(plan),'batch_count':len(attempted),'accepted_active':len(active)})
    return results
