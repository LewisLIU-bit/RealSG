"""One fixed-region multi-view semantic response, with frame-local fine evidence."""
from pathlib import Path
from collections import defaultdict
import json,time,datetime,copy,re
from concurrent.futures import ThreadPoolExecutor,as_completed
from .frontend_contract import json_sha
from .stage_evidence import asset,nested_assets,save,json_transport_text,complete
from .amg_backtracking import validate_internal
from .progress import report
from . import coarse_names

SCHEMA='realsg_multiview_region_v1'


def bundle_views(requests):
    grouped=defaultdict(list)
    for row in requests:grouped[str(row['region_id'])].append(row)
    result=[]
    for rid,rows in sorted(grouped.items(),key=lambda x:int(x[0])):
        if not 1<=len(rows)<=3 or len({v['frame_id'] for v in rows})!=len(rows):raise ValueError('Each fixed region needs one to three distinct selected views')
        views=[];images=[]
        for n,row in enumerate(sorted(rows,key=lambda r:r['round']),1):
            view={**row,'view_id':f'v{n}'};view['image_indices']=list(range(len(images)+1,len(images)+len(row['images'])+1))
            images.extend(row['images']);views.append(view)
        result.append({'target_uid':'region_'+json_sha({'region':rid,'views':views}), 'region_id':rid,
            'region_uid':rows[0]['region_uid'],'views':views,'images':images})
    return result


def make_prompt(template,request):
    if "labels" in request:return coarse_names.prompt(template,request)
    views=[{'view_id':v['view_id'],'frame_id':v['frame_id'],'camera_group':v['group_id'],
        'image_indices':v['image_indices'],'image_order':'natural, cyan target, then numbered AMG contour pages',
        'candidates':v.get('internal_candidates',[])} for v in request['views']]
    return template+'\nFixed region: '+request['region_id']+'\nVIEW TABLE: '+json.dumps(views)


def decode_protocol_syntax(text):
    """Parse complete JSON with bounded, unambiguous punctuation recovery.

    Only trailing commas, missing separators between complete compound array
    records / explicit object keys, and extra object closers inside arrays are
    accepted. Strings, scalars, keys, records and judgments are never invented.
    Full input consumption and the normal schema validation remain mandatory.
    """
    decoder=json.JSONDecoder();i=0;edits=0;depth=0
    def ws():
        nonlocal i
        while i<len(text) and text[i].isspace():i+=1
    def repair():
        nonlocal edits
        edits+=1
        if edits>32:raise ValueError('Too many protocol punctuation errors')
    def value():
        nonlocal i,depth
        ws()
        if i>=len(text):raise ValueError('Truncated JSON value')
        if text[i] not in '{[':
            result,i=decoder.raw_decode(text,i)
            return result
        opening=text[i];closing='}' if opening=='{' else ']'
        result={} if opening=='{' else [];i+=1;depth+=1
        if depth>64:raise ValueError('Protocol nesting too deep')
        ws()
        if i<len(text) and text[i]==closing:i+=1;depth-=1;return result
        while True:
            ws()
            if opening=='{':
                if i>=len(text) or text[i]!='"':raise ValueError('Expected explicit JSON object key')
                key,i=decoder.raw_decode(text,i);ws()
                if key in result:raise ValueError('Duplicate JSON object key')
                if i>=len(text) or text[i]!=':':raise ValueError('Missing JSON field colon')
                i+=1;item=value();result[key]=item
            else:
                item=value();result.append(item)
            ws()
            # At this grammar position an object-array element is already
            # complete. A further } cannot close an ancestor across its array.
            while (opening=='[' and isinstance(item,dict) and i<len(text) and text[i]=='}'):
                j=i+1
                while j<len(text) and text[j].isspace():j+=1
                if j>=len(text) or text[j] not in '},]':raise ValueError('Ambiguous redundant object closer')
                repair();i+=1;ws()
            if i>=len(text):raise ValueError('Truncated JSON container')
            if text[i]==closing:i+=1;depth-=1;return result
            if text[i]==',':
                i+=1;ws()
                if i<len(text) and text[i]==closing:
                    repair();i+=1;depth-=1;return result
                continue
            # Missing comma is unambiguous before an explicit object key or
            # between complete compound records; never split a scalar/string.
            if ((opening=='{' and text[i]=='"') or
                    (opening=='[' and isinstance(item,(dict,list)) and text[i] in '{[')):
                repair();continue
            raise ValueError('Invalid JSON container separator')
    result=value();ws()
    if i!=len(text) or not edits:raise ValueError('Unexpected protocol suffix or no syntax repair')
    return result


def decode_envelope(text):
    """Recover intact schema objects from misplaced envelope punctuation only.

    JSON values (including every description, ID, match, and relation) are
    decoded verbatim. Unconsumed content may contain only envelope keys and
    punctuation. Truncated values or any additional payload still fail closed.
    """
    # Allow non-JSON introductory prose only when followed by one complete
    # response object. Never extract an arbitrary object from mixed JSON data.
    if not text.lstrip().startswith(('{','[')):
        start=text.find('{');prefix=text[:start]
        if start>0 and len(prefix)<=4096 and not any(c in prefix for c in '{}[]"'):
            decoder=json.JSONDecoder()
            value,end=decoder.raw_decode(text,start)
            if isinstance(value,dict) and text[end:].strip() in {'',']',']}'}:
                return value
        raise ValueError('Invalid response preamble or incomplete JSON object')
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return decode_protocol_syntax(text)
        except ValueError:
            pass
        decoder=json.JSONDecoder()
        try:
            value,end=decoder.raw_decode(text)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(value,dict) and text[end:].strip() in {']',']}'}:
                return value
            if not re.search(r'\{\s*"view_id"\s*:',text[end:]):
                raise ValueError('Unexpected suffix after complete response')
    decoder=json.JSONDecoder();i=0;coarse=[];views=[];relations=[]
    # Scan lexically, so braces or key-like text inside JSON strings cannot
    # become fake records. Leaf schema objects must themselves be valid JSON.
    while i<len(text):
        if text[i]=='{':
            match=re.match(r'\{\s*"(view_id|observations)"\s*:',text[i:])
            if match:
                value,i=decoder.raw_decode(text,i)
                (views if match.group(1)=='view_id' else relations).append(value)
                continue
        if text[i].isspace() or text[i] in '{}[],:':
            i+=1;continue
        if text[i]=='"':
            key,end=decoder.raw_decode(text,i)
            if key not in {'coarse','views','identity_relations'}:
                raise ValueError('Unexpected content outside complete response records')
            i=end
            while i<len(text) and text[i].isspace():i+=1
            if i>=len(text) or text[i]!=':':raise ValueError('Missing envelope field colon')
            i+=1
            if key=='coarse':
                while i<len(text) and text[i].isspace():i+=1
                value,i=decoder.raw_decode(text,i);coarse.append(value)
            continue
        raise ValueError('Invalid response envelope content')
    if len(coarse)!=1 or not views:raise ValueError('Incomplete response envelope')
    return {'coarse':coarse[0],'views':views,'identity_relations':relations}


def normalize_response(d):
    """Lossless protocol forms only: optional textual hints and multi-view relations."""
    if not isinstance(d,dict):return d
    d=copy.deepcopy(d)
    # Preserve relations accidentally nested under views. Unqualified local IDs
    # remain invalid: no guessed scope or new identity judgment is introduced.
    view_rows=d.get('views')
    if isinstance(view_rows,list):
        nested=[v for v in view_rows if isinstance(v,dict) and 'identity_relations' in v]
        if nested:
            if 'identity_relations' not in d:d['identity_relations']=[]
            if not isinstance(d['identity_relations'],list):raise ValueError('Invalid identity relation list')
            for view in nested:
                relations=view.pop('identity_relations')
                if not isinstance(relations,list):raise ValueError('Invalid per-view identity relation list')
                d['identity_relations'].extend(relations)
            # Some relays put explicit relation summaries into extra view rows.
            # Retain the judgments, but never invent observations for these rows.
            summaries=[v for v in nested if set(v) in ({'view_id'},set())]
            observed={v.get('view_id') for v in view_rows if isinstance(v,dict) and 'internal_objects' in v
                      and isinstance(v.get('view_id'),str)}
            if any('view_id' in v and (not isinstance(v['view_id'],str) or v['view_id'] not in observed) for v in summaries):
                raise ValueError('Relation summary needs an existing observed view')
            d['views']=[v for v in view_rows if not any(v is row for row in summaries)]
    for view in d.get('views',[]) if isinstance(d.get('views'),list) else []:
        if not isinstance(view,dict):continue
        for obj in view.get('internal_objects',[]) if isinstance(view.get('internal_objects'),list) else []:
            if not isinstance(obj,dict):continue
            hints=[]
            for key in ('location_search_hints','search_hints'):
                if key not in obj:continue
                hint=obj.pop(key)
                if not isinstance(hint,str) or not hint.strip():raise ValueError('Invalid location search hints')
                hints.append(hint.strip())
            if hints:
                if not isinstance(obj.get('description'),str):raise ValueError('Missing description for location hints')
                obj['description']+=' Location search hints: '+'; '.join(dict.fromkeys(hints))
    if isinstance(d.get('views'),list):
        # Some replies append empty per-view summaries after real observations.
        # Preserve their inspection text, never infer a missing observation or
        # choose between two different nonempty object lists.
        grouped={}
        for view in d['views']:
            if not isinstance(view,dict) or set(view)!={'view_id','internal_objects','inspection_note'}:
                raise ValueError('Invalid per-view response')
            key=view['view_id']
            if not isinstance(key,str) or not isinstance(view['internal_objects'],list):
                raise ValueError('Invalid per-view identity')
            if not isinstance(view['inspection_note'],str) or not view['inspection_note'].strip():
                raise ValueError('Every view needs inspection note')
            if key not in grouped:
                grouped[key]=view;continue
            old=grouped[key]
            if old['internal_objects'] and view['internal_objects'] and old['internal_objects']!=view['internal_objects']:
                raise ValueError('Conflicting nonempty duplicate view')
            if not old['internal_objects']:old['internal_objects']=view['internal_objects']
            if view['inspection_note']!=old['inspection_note']:
                old['inspection_note']+=' '+view['inspection_note']
        d['views']=list(grouped.values())
    if isinstance(d.get('identity_relations'),list):
        pairs=[];seen={}
        for relation in d['identity_relations']:
            if not isinstance(relation,dict) or set(relation)!={'observations','status','reason'}:
                raise ValueError('Invalid identity relation')
            if relation['status'] not in {'same','separate','uncertain'} or not isinstance(relation['reason'],str) or not relation['reason'].strip():
                raise ValueError('Invalid relation judgment')
            refs=relation['observations']
            if not isinstance(refs,list) or len(refs)<1 or any(not isinstance(k,str) for k in refs) or len(set(refs))!=len(refs):
                raise ValueError('Invalid identity observation group')
            # A singleton uncertainty is an object-level note, not a relation.
            if len(refs)==1 and relation['status']=='uncertain':
                pairs.append({**relation,'observations':list(refs)})
                continue
            if len(refs)<2:raise ValueError('Identity relation needs at least two observations')
            for n,a in enumerate(refs):
                for b in refs[n+1:]:
                    key=tuple(sorted((a,b)))
                    if key in seen:
                        if seen[key]!=relation['status']:
                            # Direct contradiction is unresolved identity, not a
                            # request-level failure. Preserve an explicit separate
                            # veto; otherwise uncertainty overrides same.
                            previous=next(q for q in pairs if tuple(sorted(q['observations']))==key)
                            previous['status']='separate' if 'separate' in {seen[key],relation['status']} else 'uncertain'
                            previous['reason']='Conflicting first-round identity judgments; deferred to fine review. '+previous['reason']+' | '+relation['reason']
                            seen[key]=previous['status']
                        continue
                    seen[key]=relation['status'];pairs.append({**relation,'observations':[a,b]})
        d['identity_relations']=pairs
    return d


def parse_response(raw,request):
    if "labels" in request:return coarse_names.parse(raw,request)
    text=json_transport_text(raw)
    d=decode_envelope(text)
    d=normalize_response(d)
    if not isinstance(d,dict) or set(d)!={'coarse','views','identity_relations'}:raise ValueError('Exact coarse/views/identity_relations schema required')
    c=d['coarse']
    if not isinstance(c,dict) or set(c)!={'name','description','scope','reason','evidence_views'}:raise ValueError('Invalid coarse fields')
    if not isinstance(c['scope'],str) or c['scope'] not in {'object','assembly','collection','surface','uncertain'}:raise ValueError('Invalid coarse scope')
    if c['name'] is not None:
        if not isinstance(c['name'],str) or not c['name'].strip() or len(c['name'])>180:raise ValueError('Invalid coarse name')
        c['name']=' '.join(c['name'].lower().split())
        if c['name'] in {'unknown','unresolved','null','none','object','thing'}:c['name']=None
    if any(not isinstance(c[k],str) or not c[k].strip() for k in ['description','reason']):raise ValueError('Missing coarse description')
    table={v['view_id']:v for v in request['views']}
    if not 1<=len(table)<=3 or len(table)!=len(request['views']):raise ValueError('Expected one to three distinct frozen views')
    if not isinstance(c['evidence_views'],list) or not c['evidence_views'] or any(v not in table for v in c['evidence_views']):raise ValueError('Invalid coarse evidence views')
    if not isinstance(d['views'],list) or any(not isinstance(v,dict) or set(v)!={'view_id','internal_objects','inspection_note'} for v in d['views']):raise ValueError('Invalid per-view response')
    if any(not isinstance(v['view_id'],str) for v in d['views']):raise ValueError('View ID must be supplied string')
    if sorted(v['view_id'] for v in d['views'])!=sorted(table):raise ValueError('Every supplied view must occur exactly once')
    entities={};refs={};conflicts=[]
    for view in d['views']:
        if not isinstance(view['inspection_note'],str) or not view['inspection_note'].strip():raise ValueError('Every view needs inspection note')
        objects=view['internal_objects']
        if not isinstance(objects,list):raise ValueError('Objects must be list')
        for o in objects:
            if not isinstance(o,dict) or 'entity_id' not in o:raise ValueError('Missing cross-view entity ID')
            if not isinstance(o['entity_id'],str) or not o['entity_id'].strip():raise ValueError('Invalid entity ID')
        local=[{k:v for k,v in o.items() if k!='entity_id'} for o in objects]
        # A fixed geometric region may have multiple visible main-body pieces.
        # They remain body evidence for the unchanged inherited region. This is
        # not an independent-object merge and does not create new point claims.
        try:
            validate_internal([{k:v for k,v in o.items() if k!='relation_to_region'} for o in local],
                              table[view['view_id']].get('internal_candidates',[]))
        except ValueError as error:
            supplied=[c['candidate_id'] for c in table[view['view_id']].get('internal_candidates',[])]
            raise ValueError(str(error)+'; view='+view['view_id']+'; supplied mask IDs='+json.dumps(supplied)) from error
        if any(o.get('relation_to_region') not in {'main_body','independent','fixed_component','uncertain'} for o in local):
            raise ValueError('Invalid region relation')
        if any('relation_to_region' not in o for o in local):raise ValueError('Explicit parent relation required')
        shared=defaultdict(list)
        for o in objects:
            key=view['view_id']+':'+o['local_id'];refs[key]=o['entity_id'];entities.setdefault(o['entity_id'],[]).append(key)
            for m in o['mask_matches']:
                if m['extent'] in {'whole','fragment'}:shared[m['candidate_id']].append(key)
        # Same candidate assigned to separate entities is a recorded fine conflict, not
        # a reason to discard the fixed parent's valid coarse name.
        for cid,ks in shared.items():
            if len({refs[k] for k in ks})>1:conflicts.append({'observations':ks,'reason':'shared_candidate_claim','candidate_id':cid,'view_id':view['view_id']})
        if len({o['entity_id'] for o in objects})!=len(objects):raise ValueError('One entity may have only one observation per view; combine its complementary matches')
    if not isinstance(d['identity_relations'],list):raise ValueError('Identity relations must be list')
    # An explicit uncertain/separate judgment overrides a reused temporary entity
    # label. Preserve every observation; only explicit same edges may reconnect it.
    ambiguous=set()
    for relation in d['identity_relations']:
        rr=relation['observations']
        if len(rr)==1 and relation['status']=='uncertain':
            if rr[0] not in refs:raise ValueError('Unknown identity observation')
            continue
        if len(rr)!=2 or any(k not in refs for k in rr):raise ValueError('Unknown identity observation')
        if relation['status'] in {'uncertain','separate'} and refs[rr[0]]==refs[rr[1]]:ambiguous.add(refs[rr[0]])
        if relation['status']=='same' and refs[rr[0]]!=refs[rr[1]]:
            ambiguous.update(refs[k] for k in rr)
    objects_by_key={v['view_id']+':'+o['local_id']:o for v in d['views'] for o in v['internal_objects']}
    if ambiguous:
        # Explicit physical-instance relations take precedence over temporary labels,
        # including labels accidentally reused for different objects in different views.
        changed=True
        while changed:
            changed=False
            for relation in d['identity_relations']:
                labels={refs[k] for k in relation['observations']}
                if relation['status']=='same' and labels&ambiguous and not labels<=ambiguous:
                    ambiguous.update(labels);changed=True
        keys=sorted(k for k in refs if refs[k] in ambiguous);parent={k:k for k in keys}
        def root(k):
            while parent[k]!=k:k=parent[k]
            return k
        relations=[r for r in d['identity_relations'] if all(k in parent for k in r['observations'])]
        for relation in relations:
            if relation['status']=='same':
                a,b=relation['observations'];parent[root(b)]=root(a)
        components=defaultdict(list)
        for key in keys:components[root(key)].append(key)
        contradiction=(any(r['status'] in {'uncertain','separate'} and root(r['observations'][0])==root(r['observations'][1]) for r in relations)
            or any(len({k.split(':',1)[0] for k in group})!=len(group) for group in components.values()))
        if contradiction:
            # Contradictory transitive identity is deferred, never force-unioned.
            parent={k:k for k in keys}
            for relation in relations:
                if relation['status']=='same':
                    relation['status']='uncertain';relation['reason']='Conflicting identity chain requires fine review. '+relation['reason']
        for key in keys:
            normalized='deferred_'+json_sha({'original_entities':sorted(ambiguous),'explicit_same_component':root(key)})[:24]
            objects_by_key[key]['entity_id']=normalized;refs[key]=normalized
        disputed=sorted({k for r in relations if r['status'] in {'uncertain','separate'} for k in r['observations']})
        if disputed:
            conflicts.append({'observations':disputed,'reason':'temporary_entity_id_reused_despite_explicit_uncertainty',
                'original_entity_ids':sorted(ambiguous),'contradictory_same_chain':contradiction})
    seen={}
    for relation in d['identity_relations']:
        if not isinstance(relation,dict) or set(relation)!={'observations','status','reason'}:raise ValueError('Invalid identity relation')
        rr=relation['observations']
        if len(rr)==1 and relation['status']=='uncertain':
            if rr[0] not in refs:raise ValueError('Unknown identity observation')
            continue
        if not isinstance(rr,list) or len(rr)!=2 or rr[0]==rr[1] or any(k not in refs for k in rr):raise ValueError('Unknown identity observation')
        if relation['status'] not in {'same','separate','uncertain'} or not isinstance(relation['reason'],str) or not relation['reason'].strip():raise ValueError('Invalid relation judgment')
        key=tuple(sorted(rr))
        if key in seen:raise ValueError('Duplicate identity relation')
        seen[key]=relation['status']
        if relation['status']=='same' and refs[rr[0]]!=refs[rr[1]]:raise ValueError('Confirmed same observations must share entity_id')
        if relation['status']!='same' and refs[rr[0]]==refs[rr[1]]:raise ValueError('Separate/uncertain cannot share confirmed entity_id')
    d['identity_relations']=[r for r in d['identity_relations'] if len(r['observations'])>1]
    return d,conflicts


def expand_response(request,value,conflicts,call_ref,request_sha,attempt_refs):
    if "labels" in request:return coarse_names.expand(request,value,call_ref,request_sha,attempt_refs)
    c=value['coarse'];response={'canonical_name':c['name'],'abstain':c['name'] is None,
        'target_reference':'identified' if c['name'] else 'unresolved','extent_hypothesis':'whole_visible',
        'level_hypothesis':'surface' if c['scope']=='surface' else 'object','reason':c['reason'],'description':c['description']}
    by={v['view_id']:v for v in value['views']};rows=[]
    disputed={k for rel in value['identity_relations'] if rel['status']=='uncertain' for k in rel['observations']}
    disputed.update(k for x in conflicts for k in x['observations'])
    for view in request['views']:
        objects=[]
        for obj in by[view['view_id']]['internal_objects']:
            o={k:v for k,v in obj.items() if k!='entity_id'}
            objects.append(o)
        scoped=[{**rel,'request_sha':request_sha} for rel in value['identity_relations']]
        for conflict in conflicts:
            keys=conflict['observations']
            for n,a in enumerate(keys):
                for b in keys[n+1:]:
                    if not any(set(q['observations'])=={a,b} for q in scoped):
                        scoped.append({'observations':[a,b],'status':'uncertain','reason':'Shared AMG claim needs fine identity review','request_sha':request_sha})
        bindings={o['local_id']:{'entity_id':o['entity_id'],'observation_key':view['view_id']+':'+o['local_id'],
            'uncertain':view['view_id']+':'+o['local_id'] in disputed} for o in by[view['view_id']]['internal_objects']}
        rows.append({**view,'query_state':'completed','request_sha':request_sha,'region_request_uid':request['target_uid'],
            'response':response,'raw_target_response':{'name':c['name'],'scope':c['scope'],'reason':c['reason'],'description':c['description'],'internal_objects':objects},
            'internal_objects':objects,'multiview_entities':bindings,'multiview_relations':scoped,'multiview_conflicts':conflicts,
            'coarse_semantic':c,'coarse_semantic_estimator':request_sha,'independent_model_votes':0,
            'call':call_ref,'attempt_refs':attempt_refs,'name_eligible':True,
            'observation_id':'obs_'+json_sha({'request':request_sha,'view':view['view_id']})})
    return rows


class TransportTooLarge(ValueError):
    """The entire image set exceeded the local limit before any API call."""


def _transport_variants():
    """Keep the original quality ladder and filenames for exact request replay."""
    yield '.png', {}, dict(format='PNG', compress_level=9, optimize=False)
    for quality in (90, 85, 80, 75, 70, 65, 60):
        for subsampling, label in ((2, '4:2:0'), (0, '4:4:4')):
            yield (f"_q{quality}_{label.replace(':', '')}.jpg",
                   dict(jpeg_quality=quality, subsampling=label, dimensions_preserved=True),
                   dict(format='JPEG', quality=quality, subsampling=subsampling))
    for quality in (60, 55, 50):
        yield (f'_q{quality}_420_opt.jpg',
               dict(jpeg_quality=quality, subsampling='4:2:0', optimized=True, dimensions_preserved=True),
               dict(format='JPEG', quality=quality, subsampling=2, optimize=True))
    for fraction in (.75, .5, .375, .25):
        yield (f'_scaled_{int(fraction*100)}_q45.jpg',
               dict(jpeg_quality=45, subsampling='4:2:0', optimized=True,
                    dimensions_preserved=False, resize_fraction=fraction),
               dict(format='JPEG', quality=45, subsampling=2, optimize=True))


def _transport_workers(images):
    """Bound the per-request RGB cache, including concurrent encoder scratch space."""
    from PIL import Image
    from .execution_tuning import hardware
    info = hardware()
    limit = min(1536 * 1024**2, info['available_bytes'] // 6)
    # Pillow uses four bytes per RGB pixel. Lossless and trial buffers are
    # retained only when smaller than the original or its lossless version.
    cost = 2 * sum(ref['bytes'] for ref in images)
    largest = 0
    for ref in images:
        with Image.open(ref['path']) as im:
            pixels = 4 * im.width * im.height
        cost += pixels
        largest = max(largest, pixels)
        if cost >= limit:
            return 0
    return min(6, info['cpu_slots'], len(images), (limit - cost) // max(1, 2 * largest))


def _publish_transport(path, data):
    """Make complete encodings visible without replacing existing request images."""
    from tempfile import NamedTemporaryFile
    import os
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                tmp.write(data)
                tmp.close()
                try:
                    os.link(tmp.name, path)
                except FileExistsError:
                    pass
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    return asset(path)


def _transport_rgb(ref):
    from PIL import Image
    with Image.open(ref['path']) as im:
        return im.convert('RGB')


def _encode_transport(rgb, fraction, options):
    from io import BytesIO
    from PIL import Image
    if fraction:
        shape = tuple(max(1, round(v * fraction)) for v in rgb.size)
        rgb = rgb.resize(shape, Image.Resampling.LANCZOS)
    buf = BytesIO()
    rgb.save(buf, **options)
    return buf.getvalue()


def prepare_transport(images, prompt, out, maximum=8*1024**2):
    """Preserve input order and the byte budget across all quality trials."""
    from contextlib import nullcontext

    overhead = len(prompt.encode()) + 16384 + 256 * len(images)
    def size(lengths):
        return overhead + sum(4 * ((n + 2) // 3) for n in lengths)

    bound = size(ref['bytes'] for ref in images)
    if bound <= maximum:
        return images, {'body_bytes_upper_bound':bound, 'lossless_reencoded':False}
    folder = Path(out) / 'transport'
    folder.mkdir(parents=True, exist_ok=True)
    # Repeated evidence is encoded once, but every occurrence counts toward
    # the body limit and retains its own original path if left uncompressed.
    sources = {ref['sha256']:ref for ref in images}
    unique = list(sources.values())
    positions = {key:i for i,key in enumerate(sources)}
    order = [positions[ref['sha256']] for ref in images]
    workers = _transport_workers(unique)
    executor = ThreadPoolExecutor(workers, thread_name_prefix='image-encode') if workers else nullcontext()
    with executor as pool:
        decoded = list(pool.map(_transport_rgb, unique)) if pool else None
        # A candidate holds its size, destination and optional encoded bytes.
        # Always compare a JPEG to the best lossless version, never a prior JPEG.
        lossless = [(ref['bytes'], None, None) for ref in unique]
        for suffix, metadata, options in _transport_variants():
            def encode(i):
                ref = unique[i]
                current = lossless[i]
                path = folder / (ref['sha256'] + suffix)
                if path.exists():
                    length = path.stat().st_size
                    return (length, path, None) if length < current[0] else current
                rgb = decoded[i] if decoded else _transport_rgb(ref)
                data = _encode_transport(rgb, metadata.get('resize_fraction'), options)
                if len(data) >= current[0]:
                    return current
                # Under memory pressure measure one image at a time. Re-encode
                # only the winners once the whole request is known to fit.
                return len(data), path, data if decoded else None

            indices = range(len(unique))
            rows = list(pool.map(encode, indices)) if pool else list(map(encode, indices))
            if not metadata:
                lossless = rows
            bound = size(rows[i][0] for i in order)
            if bound > maximum:
                del rows
                continue
            winners = []
            for i, (length, path, data) in enumerate(rows):
                if path is None:
                    winners.append(None)
                    continue
                if data is None and not path.exists():
                    png = path.suffix == '.png'
                    fmt = dict(format='PNG', compress_level=9, optimize=False) if png else options
                    fraction = None if png else metadata.get('resize_fraction')
                    data = _encode_transport(_transport_rgb(unique[i]), fraction, fmt)
                result = asset(path) if data is None else _publish_transport(path, data)
                if result['bytes'] != length:
                    raise ValueError('Transport asset changed during encoding')
                winners.append(result)
            refs = [winners[i] or ref for i, ref in zip(order, images)]
            receipt = dict(body_bytes_upper_bound=bound, lossless_reencoded=not metadata,
                           all_views_preserved=True, original_sha256=[r['sha256'] for r in images],
                           request_images=refs, maximum_body_bytes=maximum)
            if metadata:
                receipt.update(lossy_transport=True, **metadata, original_images=images)
            return refs, receipt
    raise TransportTooLarge(f'Multi-view request needs {bound} bytes for {len(images)} images '
                            f'after full-size optimized JPEG and scaled JPEG fallbacks; limit {maximum} bytes; no API request sent')


def retain_binding(path,inputs):
    """Retain paid task IDs when the full task data and model are unchanged."""
    from .cache_contract import completed_reuse,verify_data_assets
    binding=json_sha(inputs)
    if not path.exists():save(path,{'binding':binding,'inputs':inputs});return binding
    old=json.loads(path.read_text());prior=old.get('inputs',{})
    if old.get('binding')!=json_sha(prior) or not completed_reuse(prior,inputs):
        raise ValueError('Multi-view inputs changed; prepare an explicit restart')
    verify_data_assets(inputs)
    return old['binding']


def recover_checkpoint(req,out,settings):
    """Revalidate paid raw responses locally before spending on any retry."""
    from .stages.target_recognition import extract
    from .gpt_vision import atomic_json
    cp=Path(out)/'checkpoints'/(req['target_uid']+'.json')
    if not cp.exists():return None
    prior=json.loads(cp.read_text());nested_assets(prior)
    if prior['query_state']=='completed':return prior
    for attempt in prior.get('attempt_refs',[]):
        record=json.loads(Path(attempt['call']['path']).read_text())
        if 'response' not in record:continue
        if remote_failure(record['response']):continue
        try:value,conflicts=parse_response(extract(record['response'],settings.protocol),req)
        except (ValueError,KeyError,TypeError):continue
        request_sha=Path(attempt['call']['path']).stem.rsplit('_',1)[0]
        validators=Path(out)/'validator_versions';validators.mkdir(exist_ok=True)
        validator=validators/(asset(__file__)['sha256']+'.py')
        if not validator.exists():validator.write_bytes(Path(__file__).read_bytes())
        result={'target_uid':req['target_uid'],'region_id':req['region_id'],'query_state':'completed','request_sha':request_sha,
            'coarse':value['coarse'],'value':value,'call':attempt['call'],'attempt_refs':prior['attempt_refs'],
            'protocol_revalidation':{'validator':asset(validator),'previous_checkpoint_sha':asset(cp)['sha256']},
            'observations':expand_response(req,value,conflicts,attempt['call'],request_sha,prior['attempt_refs'])}
        history=Path(out)/'resume_history';history.mkdir(exist_ok=True)
        archived=history/(cp.stem+'_'+asset(cp)['sha256']+'.json')
        if not archived.exists():save(archived,prior)
        atomic_json(cp,result);return result
    return prior


def remote_failure(response):
    """Accept relay string errors as well as API objects without losing evidence."""
    if not isinstance(response,dict):return 'Invalid API response envelope: '+type(response).__name__
    if response.get('status') not in {'failed','incomplete','cancelled'}:return None
    error=response.get('error');detail=response.get('incomplete_details')
    code=(error.get('code') or error.get('type')) if isinstance(error,dict) else None
    reason=detail.get('reason') if isinstance(detail,dict) else detail
    message=error.get('message') if isinstance(error,dict) else error
    return 'API response '+str(response.get('status'))+': '+str(code or reason or 'unknown')+': '+str(message or '')


def transient_remote_failure(response):
    """Only explicit temporary upstream failures qualify for transport retries."""
    if not isinstance(response,dict) or not remote_failure(response):return False
    if (response.get('status')=='incomplete'
            and response.get('error')=='Missing terminal Responses event'):return True
    error=response.get('error')
    return isinstance(error,dict) and any(error.get(k) in {
        'rate_limit_exceeded','upstream_error','upstream_stream_break','upstream_stream_read_error',
        'gateway_concurrency_limit','gateway_queue_full','server_error'} for k in ('code','type'))


def retryable_region(prior):
    from .stages.target_recognition import _is_content_policy_violation
    if prior.get('query_state')!='failed' or len(prior.get('attempt_refs',[]))>=6:return False
    attempts=prior.get('attempt_refs',[])
    for index,attempt in enumerate(attempts):
        if attempt.get('state')=='invalid_response':return True
        path=Path(attempt.get('call',{}).get('path',''))
        if not path.is_file():continue
        record=json.loads(path.read_text())
        if transient_remote_failure(record.get('response')):return True
        text=str(record.get('error',''));kind=record.get('error_type','')
        # A proxy scheme error occurs during client construction, before dispatch.
        # Never let an older proxy failure override a later non-retryable error.
        if (index==len(attempts)-1 and attempt.get('state')=='failed'
                and 'response' not in record and kind=='ValueError'
                and text.startswith('Unknown scheme for proxy URL ')):
            return True
        if (_is_content_policy_violation(text)
                or kind in {'APIConnectionError','APITimeoutError','ConnectError','ConnectTimeout','ReadTimeout','RemoteProtocolError'}
                or text.lower() in {'connection error.','connection error','request timed out.','request timed out'}):return True
    return False


def archive_failure_status(out):
    """Move the transient failure flag before sealing the immutable inventory."""
    path=Path(out)/'failure_status.json'
    if not path.exists():return
    history=Path(out)/'resume_history';history.mkdir(exist_ok=True)
    target=history/('failure_status_'+asset(path)['sha256']+'.json')
    if target.exists():
        if target.read_bytes()!=path.read_bytes():raise ValueError('Failure history collision')
        path.unlink()
    else:path.replace(target)



def protocol_correction_prompt(prompt, request, error, attempt=1):
    """Same frozen evidence, explicit protocol feedback; no guessed identity repair."""
    if 'labels' in request:return prompt+'\nCorrection: '+str(error)[:250]+'. Return the entire JSON mapping again.'
    ids={view['view_id']:[c['candidate_id'] for c in view.get('internal_candidates',[])]
         for view in request['views']}
    feedback={'validation_error':str(error)[:1500],'supplied_mask_ids_by_view':ids,
              'correction_attempt':int(attempt)}
    return (prompt+'\nProtocol correction: the previous answer failed validation. '
            'Return the complete required JSON for every supplied view. Use only the exact supplied '
            'candidate_id values in each view; never invent or renumber a mask ID. '
            'Within a view, give every distinct object or part a distinct entity_id and use each entity_id only once. '
            'Use identity_relations to connect observations of the same object across views. '
            'If no supplied candidate matches an object, its mask_matches must be []. '
            'Keep identity_relations at the top level. Do not omit observations or make new visual assumptions.\n'
            +json.dumps(feedback,ensure_ascii=False))


def run(plan_path,policy_path,output):
    from dataclasses import replace
    from .gpt_vision import Settings,atomic_json
    from .stages.target_recognition import call,extract
    plan=json.loads(Path(plan_path).read_text());policy=json.loads(Path(policy_path).read_text());settings=Settings.load(policy['gpt_config']);settings=replace(settings,max_output_tokens=max(16384,settings.max_output_tokens))
    if plan.get('policy')!=asset(policy_path) or plan.get('prompt')!=asset(policy['target_prompt']):raise ValueError('Plan policy/prompt binding differs')
    batched=plan.get('schema')==coarse_names.SCHEMA
    if batched:
        regions=[rid for q in plan['requests'] for rid in q['labels']]
        if not regions or len(regions)!=len(set(regions)) or set(regions)!=set(plan['all_region_ledger']):
            raise ValueError('Coarse naming requires exact region coverage')
        for q in plan['requests']:
            if len(q['images'])!=2*len(q['pages']) or len(q['labels'])>policy['target_batch_size']:
                raise ValueError('Invalid shared keyframe batch')
            for rid,num in q['labels'].items():
                views=[v for v in q['views'] if v['region_id']==rid]
                if not 1<=len(views)<=3 or len({v['group_id']for v in views})!=len(views) or any(v['display_label']!=num for v in views):
                    raise ValueError('Invalid coarse display label or camera group')
    else:
        if plan.get('schema')!='realsg_multiview_region_plan_v1':raise ValueError('Expected multi-view region plan')
        if len({q['target_uid'] for q in plan['requests']})!=len(plan['requests']) or len({q['region_id'] for q in plan['requests']})!=len(plan['requests']):raise ValueError('One request per fixed region required')
        for q in plan['requests']:
            if not 1<=len(q['views'])<=3 or len({v['view_id'] for v in q['views']})!=len(q['views']):raise ValueError('Invalid frozen view group')
            if q['images']!=[image for v in q['views'] for image in v['images']]:raise ValueError('Image/view order differs')
    from .cache_contract import verify_data_assets
    verify_data_assets(plan)
    template=Path(policy['target_prompt']).read_text();out=Path(output);out.mkdir(parents=True,exist_ok=True)
    inputs={'plan':asset(plan_path),'policy':asset(policy_path),'prompt':asset(policy['target_prompt']),'worker':asset(__file__),'code':[asset(Path(__file__).parent/n) for n in ['amg_backtracking.py','stages/target_recognition.py','gpt_vision.py']],'model':settings.public()};binding=json_sha(inputs)
    if batched:inputs['code'].append(asset(coarse_names.__file__))
    bp=out/'multiview_binding.json'
    binding=retain_binding(bp,inputs)
    if (out/'completion.json').exists():
        receipt=json.loads((out/'completion.json').read_text())
        if receipt.get('status')!='complete':raise ValueError('Invalid multi-view completion')
        verify_data_assets(receipt)
        return
    requests=plan['requests'];start=time.monotonic()
    for n in ['calls','checkpoints']:(out/n).mkdir(exist_ok=True)
    def process(req):
        cp=out/'checkpoints'/(req['target_uid']+'.json')
        prior=None
        if cp.exists():
            prior=recover_checkpoint(req,out,settings)
            if prior['query_state']=='completed':return prior
        prompt=make_prompt(template,req);rh=json_sha({'request':req,'prompt':prompt,'settings':settings.public(),'binding':binding})
        nested_assets(req);attempts=[]
        request_path=out/'calls'/(rh+'_request.json')
        if request_path.exists():
            saved=json.loads(request_path.read_text());nested_assets(saved)
            images,transport=saved['request_images'],saved['transport']
        else:
            images,transport=prepared_transport[req['target_uid']]
            save(request_path,{'schema':SCHEMA,'request':req,'prompt':prompt,'settings':settings.public(),'transport':transport,'request_images':images})
        old_attempts=prior.get('attempt_refs',[]) if prior else []
        start_attempt=len(old_attempts);attempts=list(old_attempts)
        maximum=min(6,start_attempt+int(policy.get('max_api_attempts',2)))
        # Resume spends only on explicitly retryable prior failures; successes are immutable.
        if prior:
            if not retryable_region(prior):return prior
        for n in range(start_attempt,maximum):
            path=out/'calls'/(rh+'_'+str(n)+'.json')
            if path.exists():record=json.loads(path.read_text())
            else:
                active_prompt=prompt
                correction_path=out/'calls'/(rh+'_'+str(n)+'_request.json')
                if attempts and attempts[-1].get('state')=='invalid_response':
                    active_prompt=protocol_correction_prompt(prompt,req,attempts[-1].get('error','Invalid response'),n)
                elif attempts and attempts[-1].get('state')=='failed' and 'request' in attempts[-1]:
                    prior_correction=json.loads(Path(attempts[-1]['request']['path']).read_text())
                    if prior_correction.get('base_request')!=asset(request_path):
                        raise ValueError('Transport retry correction belongs to another request')
                    active_prompt=prior_correction['prompt']
                if active_prompt!=prompt:
                    correction={'base_request':asset(request_path),'attempt':n,'prompt':active_prompt,
                                'request_images':images,'settings':settings.public(),
                                'reason':'bounded correction of explicit response protocol error'}
                    if correction_path.exists() and json.loads(correction_path.read_text())!=correction:
                        raise ValueError('Frozen protocol correction request changed')
                    if not correction_path.exists():save(correction_path,correction)
                t=time.monotonic()
                try:record={'response':call(settings,images,active_prompt),'elapsed_s':time.monotonic()-t,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
                except Exception as exc:record={'error':settings.redact(str(exc)),'error_type':type(exc).__name__,'elapsed_s':time.monotonic()-t}
                save(path,record)
            attempt={'attempt':n,'call':asset(path)}
            correction_path=out/'calls'/(rh+'_'+str(n)+'_request.json')
            if correction_path.exists():attempt['request']=asset(correction_path)
            try:
                if 'response' not in record:raise ValueError(record.get('error','Missing API response'))
                raw=record['response']
                failure=remote_failure(raw)
                if failure:raise ValueError(failure)
                value,conflicts=parse_response(extract(raw,settings.protocol),req)
                attempt['state']='completed';attempts.append(attempt)
                result={'target_uid':req['target_uid'],'region_id':req['region_id'],'query_state':'completed','request_sha':rh,
                    'coarse':value['coarse'],'value':value,'call':asset(path),'attempt_refs':attempts,
                    'observations':expand_response(req,value,conflicts,asset(path),rh,attempts)}
                atomic_json(cp,result);return result
            except (ValueError,KeyError,TypeError) as exc:
                remote_error='response' in record and remote_failure(record['response']) is not None
                attempt.update(state='failed' if remote_error or 'response' not in record else 'invalid_response',error=str(exc));attempts.append(attempt)
                if remote_error and transient_remote_failure(record['response']) and n+1<maximum:
                    time.sleep(min(30,15*2**(n-start_attempt)))
        result={'target_uid':req['target_uid'],'region_id':req['region_id'],'query_state':'failed','attempt_refs':attempts,'observations':[]};atomic_json(cp,result);return result
    # Complete local replay and transport preflight BEFORE launching any paid request.
    results={};prepared_transport={};preflight_errors=[];pending=[]
    for n,req in enumerate(requests):
        prior=recover_checkpoint(req,out,settings)
        if prior and prior['query_state']=='completed':results[req['target_uid']]=prior;continue
        prompt=make_prompt(template,req)
        rh=json_sha({'request':req,'prompt':prompt,'settings':settings.public(),'binding':binding})
        if not (out/'calls'/(rh+'_request.json')).exists():
            try:prepared_transport[req['target_uid']]=prepare_transport(req['images'],prompt,out)
            except ValueError as exc:preflight_errors.append({'region':req['region_id'],'error':str(exc)});continue
        pending.append(req);report(n+1,len(requests),'regions','local_replay_transport')
    if preflight_errors:
        atomic_json(out/'transport_preflight_failures.json',preflight_errors)
        raise ValueError('Target transport preflight failed before any new API calls: '+json.dumps(preflight_errors))
    # Catch invalid local proxy settings once, before consuming region attempts.
    if pending:
        settings.client().close()
    with ThreadPoolExecutor(max_workers=int(policy.get('target_requests_concurrency',3))) as pool:
        futures={pool.submit(process,q):q['target_uid'] for q in pending}
        for future in as_completed(futures):
            results[futures[future]]=future.result();report(sum(r['query_state']=='completed' for r in results.values()),len(requests),'regions','recognition')
    ordered=[results[q['target_uid']] for q in requests]
    atomic_json(out/'responses.json',{'schema':SCHEMA,'plan':asset(plan_path),'region_responses':ordered,
        'coarse_regions':({k:c for r in ordered for k,c in r.get('coarse',{}).items()} if batched else
                          {r['region_id']:r['coarse'] for r in ordered if r['query_state']=='completed'}),
        'observations':[o for r in ordered for o in r['observations']],'GT_used':False,'holdout_opened':False})
    failed=[{'region_id':r['region_id'],'attempts':len(r.get('attempt_refs',[])),
             'errors':[a.get('error') for a in r.get('attempt_refs',[]) if a.get('error')]} for r in ordered if r['query_state']!='completed']
    if failed:
        atomic_json(out/'failure_status.json',{'completed':len(ordered)-len(failed),'total':len(ordered),'failed':failed})
        raise RuntimeError('Required multi-view region request failed; paid successes retained: '+json.dumps(failed))
    archive_failure_status(out)
    complete(out,inputs,requests=len(requests),elapsed_s=time.monotonic()-start,completed=len(ordered))
