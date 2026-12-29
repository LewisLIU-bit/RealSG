#!/usr/bin/env python3
"""Original project relay GPT, complete-scene checkpointed region recognition."""
import argparse,json,sys,base64,time,datetime,hashlib,os,fcntl,re
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageFilter
S=Path(__file__).resolve().parents[2];sys.path.insert(0,str(S))
from realsg.stage_evidence import asset,save,nested_assets,json_transport_text,complete
from realsg.frontend_contract import json_sha
from realsg.region_attribute_reduction import parse_target_response,canonical_name
from realsg.gpt_vision import Settings,read_sse_response,atomic_json,transport_failed

SAFE_TARGET_PROMPT = '''Identify the physical category of the isolated highlighted target in this image.
Use a concise common English singular noun when the target is recognizable. If it is not
recognizable, return null for name and use scope unclear. Return ONLY valid JSON with exactly
these keys: {"name":"category or null","scope":"object|part|surface|mixed|unclear",
"reason":"brief evidence-based reason","description":"brief visible description","internal_objects":[]}.
Do not infer hidden objects or use a neighboring region. The isolated fallback has insufficient context for fine discovery; internal_objects must be empty.'''

def _is_content_policy_violation(exc):
    text = str(exc)
    return 'CONTENT_POLICY_VIOLATION' in text or 'content_policy_violation' in text

def _make_policy_safe_target_image(req):
    """Create a deterministic target-only image for relays that reject the full crop.

    The normal request remains frozen. This fallback removes unrelated scene content,
    especially bright exterior imagery, while retaining the measured target pixels.
    The temporary file is not a product artifact.
    """
    natural_path = Path(req['images'][0]['path'])
    image = Image.open(natural_path).convert('RGB')
    mask_path = Path(req.get('mask', {}).get('path', ''))
    if not mask_path.is_file():
        mask_path = natural_path.with_name(natural_path.name.replace('_natural.png', '_exact_mask.png'))
    if mask_path.is_file():
        mask = Image.open(mask_path).convert('L')
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
    else:
        mask = Image.new('L', image.size, 255)
    # Keep a small blurred context halo, but no unmodified neighboring pixels.
    blurred = image.filter(ImageFilter.GaussianBlur(radius=9))
    safe = Image.new('RGB', image.size, (128, 128, 128))
    bbox = mask.getbbox()
    if bbox:
        pad = 12
        x0 = max(0, bbox[0] - pad); y0 = max(0, bbox[1] - pad)
        x1 = min(image.width, bbox[2] + pad); y1 = min(image.height, bbox[3] + pad)
        safe.paste(blurred.crop((x0, y0, x1, y1)), (x0, y0))
    safe.paste(image, mask=mask)
    handle, path = __import__('tempfile').mkstemp(prefix='realsg_target_fallback_', suffix='.png')
    os.close(handle)
    safe.save(path, format='PNG', optimize=True)
    return path

def call_with_policy_fallback(settings, req, prompt):
    """Retry one relay policy rejection with an isolated target image."""
    try:
        return call(settings, req['images'], prompt), None
    except Exception as first_error:
        if not _is_content_policy_violation(first_error):
            raise
        fallback_path = _make_policy_safe_target_image(req)
        try:
            raw = call(settings, [{'path': fallback_path}], SAFE_TARGET_PROMPT)
            return raw, {'trigger': 'CONTENT_POLICY_VIOLATION',
                         'mode': 'isolated_target_image',
                         'prompt': 'safe_target_v3_empty_internal_objects'}
        finally:
            try:
                Path(fallback_path).unlink()
            except FileNotFoundError:
                pass

def parse_region_target(raw,candidates=()):
 text=json_transport_text(raw)
 try:obj=json.loads(text)
 except json.JSONDecodeError:
  # A single explanatory prefix is transport only. Never repair malformed JSON.
  start=text.find('{')
  if start<0:raise
  obj,end=json.JSONDecoder().raw_decode(text,start)
  if text[end:].strip():raise ValueError('Trailing text after JSON target')
 if isinstance(obj,dict) and isinstance(obj.get('internal_objects'),list):
  for internal in obj['internal_objects']:
   if internal.get('entity_role')=='surface':internal['entity_role']='structure'

 if not isinstance(obj,dict)or set(obj)!={'name','scope','reason','description','internal_objects'}:raise ValueError('Expected exactly name, scope, reason, description and internal_objects')
 if obj['scope']not in {'object','part','surface','mixed','unclear'}:raise ValueError('Invalid scope')
 if any(not isinstance(obj[k],str) or not obj[k].strip() for k in ['reason','description']):raise ValueError('Reason and description must be nonempty strings')
 name=canonical_name(obj['name'])if isinstance(obj['name'],str)else None
 if obj['name']is not None and name is None:raise ValueError('Invalid name')
 if name in {'unknown','unresolved','none','null','room'}:raise ValueError('Noncategory name')
 if obj['scope']in {'mixed','unclear'}and name is not None:raise ValueError('Mixed/unclear cannot supply one class')
 converted={'canonical_name':name,'abstain':name is None,'reason':obj['reason'],'target_reference':'identified'if name else'unresolved','extent_hypothesis':'mixed'if obj['scope']=='mixed'else'partial_visible'if obj['scope']=='part'else'whole_visible'if name else'unresolved','level_hypothesis':{'part':'physical_part','object':'object','surface':'surface','mixed':'unresolved','unclear':'unresolved'}[obj['scope']],'description':obj['description']}
 from realsg.amg_backtracking import validate_internal
 validate_internal(obj['internal_objects'],candidates)
 parsed=parse_target_response(converted)
 if not parsed['protocol_valid']:raise ValueError(str(parsed['errors']))
 return obj,converted,parsed

def extract(raw,protocol):
 if protocol=='chat_completions':
  choices=raw.get('choices',[])
  if len(choices)!=1 or choices[0].get('finish_reason')!='stop':raise ValueError('Incomplete chat response')
  return choices[0]['message']['content']
 if raw.get('status')!='completed':raise ValueError('Incomplete response')
 return ''.join(p.get('text','')for x in raw.get('output',[])if x.get('type')=='message'for p in x.get('content',[])if p.get('type')=='output_text')

def vision_cache_key(settings, images, prompt):
 # Opaque generated IDs have no visual meaning; all other prompt text is exact.
 normalized = re.sub(r"(?m)^(Target ID: |Target: )(?:target_|region_)[0-9a-f]{64}$",
                     r"\1<opaque-target>", prompt)
 return json_sha({"model": settings.public(), "prompt": normalized,
                  "images": [hashlib.sha256(Path(x["path"]).read_bytes()).hexdigest()
                             for x in images]})

def call(settings,images,prompt,*,retry_transport=True):
 # A seed receipt owns its one dispatch. Keep shared cache lookup and locking.
 send=_call_remote_with_wait if retry_transport else _call_remote
 cache_root = os.environ.get('REALSG_VISION_RESPONSE_CACHE')
 if not cache_root:return send(settings,images,prompt)
 root=Path(cache_root);root.mkdir(parents=True,exist_ok=True)
 key=vision_cache_key(settings,images,prompt);path=root/(key+'.json')
 with (root/(key+'.lock')).open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if path.exists():
   saved=json.loads(path.read_text());raw=saved['response']
   if saved.get('key')!=key or saved.get('response_sha256')!=json_sha(raw):
    raise ValueError('Visual-response cache integrity mismatch')
   extract(raw,settings.protocol)
   print(json.dumps({'vision_response_cache':'reused','key':key}),flush=True)
   return raw
  raw=send(settings,images,prompt)
  try:
   extract(raw,settings.protocol)
  except ValueError:
   # Return the actual envelope to the caller's immutable call ledger.
   # Never cache an incomplete response as a successful shared result.
   return raw
  atomic_json(path,{'key':key,'response':raw,'response_sha256':json_sha(raw),
                    'model':settings.public(),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
  print(json.dumps({'vision_response_cache':'new_api_call','key':key}),flush=True)
  return raw

def temporary_transport_failure(error):
 """Retry only explicit network/temporary service failures, never bad evidence."""
 if isinstance(error,dict):
  from realsg.multiview_targets import transient_remote_failure
  return transient_remote_failure(error)
 status=getattr(error,'status_code',None)
 if status in {408,409,429,500,502,503,504}:return True
 if status is not None:return False
 return (type(error).__name__ in {'APIConnectionError','APITimeoutError','ConnectError','ConnectTimeout',
         'ReadTimeout','ReadError','WriteError','WriteTimeout','RemoteProtocolError','PoolTimeout'}
         or bool(getattr(error,'retryable',False)))


def retryable_transport_record(record):
 if record.get('status')=='response':return temporary_transport_failure(record.get('response'))
 if record.get('status')!='failed':return False
 return record.get('error_type') in {'APIConnectionError','APITimeoutError','ConnectError','ConnectTimeout',
        'ReadTimeout','ReadError','WriteError','WriteTimeout','RemoteProtocolError','PoolTimeout'}


def transport_wait_state(settings,images,prompt):
 key=vision_cache_key(settings,images,prompt)
 root=Path(os.environ.get('REALSG_VISION_RESPONSE_CACHE',str(Path.home()/'.cache/realsg/vision_responses')))/'transport_recovery'/key
 path=root/'state.json'
 if not path.exists():return None
 state=json.loads(path.read_text())
 if state.get('request_key')!=key:raise ValueError('Transport recovery request changed')
 return state if state.get('status')=='waiting' else None


def _transport_delay(failures):
 # Three short attempts, then increasing quiet recovery windows (maximum 10min).
 if failures%3:return 15.0 if failures%3==1 else 30.0
 return min(600.0,120.0*2**min(3,failures//3-1))


def _wait_transport(state,path):
 remaining=max(0.,state.get('next_retry_unix',0)-time.time())
 if not remaining:return
 print(json.dumps({'phase_group':'gpt','operation':'transport_recovery','status':'waiting',
       'request_key':state['request_key'],'failures':state['failures'],
       'retry_in_s':round(remaining,1)}),flush=True)
 while remaining>0:
  time.sleep(min(15.,remaining)) # Signal/cancellation remains responsive.
  remaining=max(0.,state['next_retry_unix']-time.time())


def _call_remote_with_wait(settings,images,prompt):
 """Persistent same-request transport recovery; schema corrections stay bounded."""
 key=vision_cache_key(settings,images,prompt)
 root=Path(os.environ.get('REALSG_VISION_RESPONSE_CACHE',str(Path.home()/'.cache/realsg/vision_responses')))/'transport_recovery'/key
 root.mkdir(parents=True,exist_ok=True);path=root/'state.json'
 state=json.loads(path.read_text()) if path.exists() else {'request_key':key,'failures':0,'status':'new'}
 if state.get('request_key')!=key:raise ValueError('Transport recovery request changed')
 if state.get('status') == 'stream_retry_exhausted':
  raise RuntimeError('Responses stream retry already exhausted for this request')
 while True:
  _wait_transport(state,path)
  atomic_json(path,{**state,'status':'dispatching','next_retry_unix':0})
  try:
   raw=_call_remote(settings,images,prompt)
  except Exception as exc:
   if not temporary_transport_failure(exc):raise
   failure={'error_type':type(exc).__name__,'error':settings.redact(str(exc))}
  else:
   if transport_failed({'response':raw}):
    stream_failures = state.get('stream_failures', 0) + 1
    if stream_failures > 1:
     atomic_json(path, {**state, 'status':'stream_retry_exhausted',
         'stream_failures':stream_failures, 'next_retry_unix':0, 'response':raw})
     raise RuntimeError('Responses stream remained invalid after one retry: ' + raw['error'])
    failure = {'response':raw}
    state = {**state, 'stream_failures':stream_failures}
   elif not temporary_transport_failure(raw):
    if state['failures']:
     atomic_json(path,{**state,'status':'recovered','next_retry_unix':0})
     print(json.dumps({'phase_group':'gpt','operation':'transport_recovery','status':'recovered',
          'request_key':key,'failures':state['failures']}),flush=True)
    return raw
   else:
    failure={'response':raw}
  count=state['failures']+1;delay=_transport_delay(count)
  state={**state,'request_key':key,'failures':count,'status':'waiting','next_retry_unix':time.time()+delay}
  atomic_json(root/('failure_%08d.json'%count),{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       **state,**failure})
  atomic_json(path,state)
  # A broken pooled connection must not be reused forever.
  client=getattr(_CLIENT_LOCAL,'client',None)
  if client is not None:
   try:client.close()
   except Exception:pass
   with _CLIENT_LOCK:
    if client in _CLIENTS:_CLIENTS.remove(client)
   _CLIENT_LOCAL.key=None


_CLIENT_LOCAL=__import__('threading').local()
_CLIENTS=[]
_CLIENT_LOCK=__import__('threading').Lock()
def _persistent_client(settings):
 key=json_sha(settings.public())
 if getattr(_CLIENT_LOCAL,'key',None)!=key:
  client=settings.client();_CLIENT_LOCAL.key=key;_CLIENT_LOCAL.client=client
  with _CLIENT_LOCK:_CLIENTS.append(client)
 return _CLIENT_LOCAL.client
def _close_clients():
 for client in _CLIENTS:
  try:client.close()
  except Exception:pass
__import__('atexit').register(_close_clients)

def _review_activity(fd, marker):
 # Only review workers inherit their own stage socket. Scheduling hints
 # must never cause a failed or repeated paid request.
 if fd is not None:
  import socket
  try:
   with socket.fromfd(int(fd),socket.AF_UNIX,socket.SOCK_STREAM) as lease:
    if lease.getpeername()==os.fsencode(os.environ['REALSG_RESOURCE_BROKER']).replace(b'@',b'\0',1):
     lease.sendall(marker)
  except (KeyError,OSError,ValueError,OverflowError):pass


def _call_remote(settings,images,prompt):
 urls=[]
 for x in images:
  raw=Path(x['path']).read_bytes();mime='image/jpeg' if raw[:3]==b'\xff\xd8\xff' else 'image/png'
  urls.append('data:'+mime+';base64,'+base64.b64encode(raw).decode())
 client=_persistent_client(settings);common={'model':settings.model}
 fd=os.environ.get('REALSG_REVIEW_LEASE_FD')
 _review_activity(fd,b'+')
 try:
  if settings.protocol=='responses':
   common.update(input=[{'role':'user','content':[{'type':'input_image','image_url':u,'detail':settings.image_detail}for u in urls]+[{'type':'input_text','text':prompt}]}],max_output_tokens=settings.max_output_tokens,store=False)
   if settings.stream:
    with client.responses.with_streaming_response.create(stream=True,**common)as stream:result=read_sse_response(stream.iter_lines())
   else:result=client.responses.create(**common).model_dump(mode='json')
  else:
   common.update(messages=[{'role':'user','content':[{'type':'image_url','image_url':{'url':u,'detail':settings.image_detail}}for u in urls]+[{'type':'text','text':prompt}]}]);common[settings.chat_token_parameter]=settings.max_output_tokens
   result=client.chat.completions.create(**common).model_dump(mode='json')
  return json.loads(settings.redact(json.dumps(result,ensure_ascii=False)))
 finally:_review_activity(fd,b'-')

def _retryable_checkpoint(prior):
 refs=prior.get('attempt_refs',[])
 if prior.get('query_state')!='failed' or len(refs)>=6:return False
 for ref in refs:
  if ref.get('state')=='invalid_response':return True
  path=Path(ref.get('call',{}).get('path',''))
  if not path.is_file():continue
  record=json.loads(path.read_text());code=(record.get('response',{}).get('error') or {}).get('code')
  text=str(record.get('error',''));kind=record.get('error_type','')
  if (code in {'gateway_concurrency_limit','gateway_queue_full'} or _is_content_policy_violation(text)
      or kind in {'APIConnectionError','APITimeoutError','ConnectError','ConnectTimeout','ReadTimeout'}
      or text.lower() in {'connection error.','connection error','request timed out.','request timed out'}):return True
 return False

def _archive_retry_file(out,name):
 path=out/name
 if not path.exists():return
 history=out/'resume_history';history.mkdir(exist_ok=True)
 payload=path.read_bytes();digest=hashlib.sha256(payload).hexdigest()
 dest=history/(path.stem+'_'+digest+'.json')
 if dest.exists():
  if dest.read_bytes()!=payload:raise ValueError('Target retry archive collision')
  path.unlink()
 else:path.rename(dest)

def _prepare_target_attempt(out,inputs):
 """Recover only incomplete targets; never clear individual paid checkpoints."""
 binding=out/'input_binding.json';completion=out/'completion.json'
 expected={'key':json_sha(inputs),'inputs':inputs}
 previous=json.loads(binding.read_text()) if binding.exists() else None
 changed=previous is not None and previous!=expected
 if changed:
  old=previous.get('inputs',{})
  from realsg.cache_contract import completed_reuse
  if previous.get('key')!=json_sha(old) or not completed_reuse(old,inputs):
   raise ValueError('Resume dependency changed; prepare an explicit restart')
 from realsg.cache_contract import verify_data_assets
 verify_data_assets(inputs)
 if completion.exists():
  receipt=json.loads(completion.read_text())
  if receipt.get('inputs')!=(previous or expected)['inputs']:raise ValueError('Target completion binding differs')
  nested_assets(receipt.get('outputs',[]))
  rows=json.loads((out/'responses.json').read_text()).get('observations',[])
  expected_ids=[r['target_uid'] for r in json.loads(Path(inputs['plan']['path']).read_text())['requests']]
  got_ids=[r.get('target_uid') for r in rows]
  valid=(receipt.get('status')=='complete' and len(got_ids)==len(expected_ids)
         and len(set(got_ids))==len(got_ids) and set(got_ids)==set(expected_ids)
         and all(r.get('query_state')=='completed' for r in rows))
  if valid:
   verify_data_assets(receipt);return True
 if changed:
  history=out/'resume_history';history.mkdir(exist_ok=True)
  note=history/('worker_upgrade_'+previous['key']+'.json')
  if not note.exists():save(note,{'reason':'frozen task data and model unchanged; source fingerprint is historical provenance',
      'previous_binding':previous,'current_binding':expected,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
 for name in ['responses.json','completion.json']+(['input_binding.json'] if changed else []):_archive_retry_file(out,name)
 if not binding.exists():save(binding,expected)
 return False

def main():
 if '--plan' in sys.argv and json.loads(Path(sys.argv[sys.argv.index('--plan')+1]).read_text()).get('schema') in ('realsg_multiview_region_plan_v1','coarse_names_v2'):
  from realsg.multiview_targets import run
  def arg(k):return sys.argv[sys.argv.index('--'+k)+1]
  return run(arg('plan'),arg('policy'),arg('output'))
 p=argparse.ArgumentParser()
 for k in ['plan','policy','output']:p.add_argument('--'+k,required=True)
 p.add_argument('--limit',type=int);a=p.parse_args();plan=json.loads(Path(a.plan).read_text());pol=json.loads(Path(a.policy).read_text());settings=Settings.load(pol['gpt_config']);settings=replace(settings,max_output_tokens=max(8192,settings.max_output_tokens));template=Path(pol['target_prompt']).read_text();out=Path(a.output).resolve()
 assert plan['policy']==asset(a.policy)and plan['prompt']==asset(pol['target_prompt'])
 assert '{target_uid}'in template and'{cache_categories}'in template
 inputs={'plan':asset(a.plan),'policy':asset(a.policy),'prompt':asset(pol['target_prompt']),'worker':asset(__file__),'code':[asset(S/'realsg/gpt_vision.py'),asset(S/'realsg/region_attribute_reduction.py'),asset(S/'realsg/amg_backtracking.py')],'model_public_settings':settings.public(),'paid_api_user_authorized':True}
 out.mkdir(parents=True,exist_ok=True)
 if _prepare_target_attempt(out,inputs):return
 (out/'calls').mkdir(exist_ok=True);(out/'checkpoints').mkdir(exist_ok=True)
 requests=plan['requests'][:a.limit]if a.limit else plan['requests'];t=time.monotonic()
 def process(req):
  checkpoint=out/'checkpoints'/(req['target_uid']+'.json')
  prior=None
  if checkpoint.exists():
   prior=json.loads(checkpoint.read_text());nested_assets(prior)
   if prior.get('query_state')=='completed':return prior
   if prior.get('request_sha')!=json_sha({'schema':'realsg_v9_target_request','model':settings.public(),'prompt':template.replace('{target_uid}',req['target_uid']).replace('{cache_categories}',json.dumps(req.get('candidate_categories',[]),ensure_ascii=False)).replace('{internal_candidates}',json.dumps(req.get('internal_candidates',[]))),'images':req['images'],'target':req['target_support'],'partition':plan['partition'],'source':plan['source'],'candidate_categories':req.get('candidate_categories',[])}):
    raise ValueError('Failed checkpoint no longer matches frozen GPT request: '+req['target_uid'])
   refs=list(prior.get('attempt_refs',[]))
   if not _retryable_checkpoint(prior):return prior
  else:
   refs=[]
  nested_assets(req)
  prompt=template.replace('{target_uid}',req['target_uid']).replace('{cache_categories}',json.dumps(req.get('candidate_categories',[]),ensure_ascii=False)).replace('{internal_candidates}',json.dumps(req.get('internal_candidates',[])))
  request={'schema':'realsg_v9_target_request','model':settings.public(),'prompt':prompt,'images':req['images'],'target':req['target_support'],'partition':plan['partition'],'source':plan['source'],'candidate_categories':req.get('candidate_categories',[])}
  rh=json_sha(request);save_req=out/'calls'/(rh+'_request.json')
  if not save_req.exists():save(save_req,request)
  attempts=refs;active=None
  max_attempts=int(pol.get('max_api_attempts',2))
  if prior is not None:max_attempts=min(6,len(attempts)+2)
  for n in range(len(attempts),max_attempts):
   cp=out/'calls'/(rh+'_'+str(n)+'.json')
   if cp.exists():rec=json.loads(cp.read_text())
   else:
    if n>=2:time.sleep(min(5 * (2 ** (n-2)),20))
    ct=time.monotonic()
    try:
     if n>0:
      # Invalid format must not replay the same cached invalid response.
      raw=_call_remote(settings,req['images'],prompt);fallback=None
     else:raw,fallback=call_with_policy_fallback(settings,req,prompt)
     rec={'request_sha':rh,'attempt':n,'response':raw,
          'policy_fallback':fallback,
          'elapsed_s':time.monotonic()-ct,
          'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    except Exception as e:rec={'request_sha':rh,'attempt':n,'error_type':type(e).__name__,'error':settings.redact(str(e)),'elapsed_s':time.monotonic()-ct}
    save(cp,rec)
   attempt={'call':asset(cp),'attempt':n,'request_sha':rh}
   try:
    if 'response' not in rec:
     raise RuntimeError(rec.get('error', 'Vision request failed before returning a response'))
    rawtext=extract(rec['response'],settings.protocol);original,converted,parsed=parse_region_target(rawtext,req.get("internal_candidates",[]))
    if any('relation_to_region' not in o for o in original['internal_objects']):raise ValueError('New target requires explicit region relation')
    active=(original,converted,parsed,asset(cp));attempt['state']='complete';attempts.append(attempt);break
   except Exception as e:attempt['state']='invalid_response'if'response'in rec else'failed';attempt['error']=settings.redact(str(e));attempts.append(attempt)
  row={**req,'request_sha':rh,'request_version':9,'attempt_refs':attempts,'response_conversion':'v9_AMG_identity_binding_v5_coarse_conversion','target_model':settings.model}
  if active:
   original,converted,parsed,ca=active;row.update(query_state='completed',response=converted,raw_target_response=original,internal_objects=original['internal_objects'],parsed_response=parsed,call=ca,observation_id='obs_'+json_sha({'request_sha':rh,'response_sha':ca['sha256']}))
  else:row.update(query_state='failed',name_eligible=False,observation_id='failed_'+rh,error=attempts[-1])
  atomic_json(checkpoint,row)
  print(json.dumps({'region':req['region_id'],'round':req['round'],'state':row['query_state'],'name':active[2]['canonical_name']if active else None,'scope':active[0]['scope']if active else None}),flush=True)
  return row
 # Map preserves frozen round-robin order in final receipt; each request writes its own checkpoint.
 retrying=any(_retryable_checkpoint(json.loads(path.read_text()))
              for path in (out/'checkpoints').glob('*.json'))
 workers=1 if retrying else int(pol.get('target_requests_concurrency',3))
 with ThreadPoolExecutor(max_workers=workers)as pool:observations=list(pool.map(process,requests))
 if a.limit:
  atomic_json(out/'partial_status.json',{'completed_requests':len(observations),'all_requests':len(plan['requests']),'not_complete':True});return
 atomic_json(out/'responses.json',{'schema':'realsg_v5_target_responses_v1','response_protocol':'v9_AMG_identity_binding_v5_coarse_conversion','plan':asset(a.plan),'policy':asset(a.policy),'observations':observations,'attempts':[x for o in observations for x in o['attempt_refs']],'model':settings.public(),'GT_used':False,'holdout_opened':False})
 failed=[o for o in observations if o['query_state']!='completed']
 if failed:
  atomic_json(out/'failure_status.json',{'status':'incomplete','completed':len(observations)-len(failed),
      'failed':len(failed),'failed_target_uids':[o['target_uid'] for o in failed],
      'bounded_retry_available':sum(_retryable_checkpoint(o) for o in failed)})
  print(json.dumps({'stage':'targets','status':'incomplete','completed':len(observations)-len(failed),
                   'failed':len(failed),'detail':str(out/'failure_status.json')}),flush=True)
  raise SystemExit(1)
 _archive_retry_file(out,'failure_status.json')
 complete(out,inputs,requests=len(observations),elapsed_s=time.monotonic()-t,completed=len(observations))
if __name__=='__main__':main()
