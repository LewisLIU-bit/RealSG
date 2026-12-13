#!/usr/bin/env python3
"""Jointly interpret existing same-target views without adding camera votes."""
from pathlib import Path
import argparse,copy,datetime,json,sys,time,threading
from concurrent.futures import ThreadPoolExecutor
S=Path(__file__).resolve().parents[2];sys.path.insert(0,str(S))
from realsg.stage_evidence import asset,save,nested_assets,json_transport_text
from realsg.frontend_contract import json_sha
from realsg.gpt_vision import Settings,atomic_json
from realsg.stages.target_recognition import call,extract
MAX_TRANSPORT_RETRIES=6

def validate_plan(plan):
 from realsg.cache_contract import verify_data_assets,project_source
 if not project_source(plan.get('worker')) or plan['worker']['path']!=asset(__file__)['path']:
  raise ValueError('Joint worker path changed')
 verify_data_assets(plan)

def transient_failure(record):
 response=record.get('response');error=response.get('error',{}) if isinstance(response,dict) else {}
 if not isinstance(error,dict):error={}
 text=str(record.get('error','')).lower()
 return (record.get('error_type') in {'RateLimitError','APIConnectionError','APITimeoutError','ConnectError','ConnectTimeout','ReadTimeout','InternalServerError'}
   or error.get('code')=='rate_limit_exceeded' or error.get('type')=='upstream_error'
   or 'rate_limit_exceeded' in text or 'connection error' in text or 'timed out' in text)

def archive_record(path):
 if path.exists():
  archived=path.parent/'history'/(path.stem+'_'+asset(path)['sha256'][:16]+path.suffix)
  archived.parent.mkdir(exist_ok=True)
  if not archived.exists():archived.write_bytes(path.read_bytes())

class RetryGate:
 def __init__(self):self.condition=threading.Condition();self.active=0;self.serial=False;self.until=0.
 def enter(self):
  with self.condition:
   while True:
    delay=self.until-time.monotonic()
    if delay>0:self.condition.wait(delay)
    elif self.serial and self.active:self.condition.wait()
    else:self.active+=1;return
 def cooldown(self,seconds):
  with self.condition:
   self.serial=True;self.until=max(self.until,time.monotonic()+seconds);self.condition.notify_all()
 def leave(self):
  with self.condition:self.active-=1;self.condition.notify_all()

def retry_delay(index):return min(30.,15.*(index+1))
PROMPT='''You are naming ONE FIXED 3D region in an RGB-D scan of a real indoor scene. We need accurate readable names, including furniture, tools, equipment, parts, and surfaces. You will see 1-3 views. For each view, the first image is a natural RGB crop, the second is the SAME crop with sparse CYAN target samples. All pairs refer to the SAME fixed 3D region. Cyan samples show measured support, NOT necessarily a filled silhouette. Name what those samples actually belong to, not a prominent nearby object. Use unmarked images to see material, shape, handles, latches, working surfaces and local context. Assess ALL view pairs together. Different visible sides of one coherent object are not unrelated targets. An uncertain whole/part boundary does not make its category unknown.

Do not infer that an object is present merely because the room would normally contain it. Be careful about storage cases vs bins, cabinets vs hanging garments, workshop machines vs household appliances. These are generic cautions, not hints about this specific target. If samples consistently mark a recognizable part or surface, give a plain category name for that part/surface. If only a broad category is justified, use it rather than guessing a subtype. Only return null when you cannot identify a defensible category, cannot locate the target, or the samples clearly cover multiple unrelated objects without a shared category. Do not create a hierarchy, merge regions, infer hidden geometry, or invent instances.

Return one JSON object and exactly these keys:
{"name": string or null, "category_state": "named" or "unresolved", "target_alignment": "aligned" or "mixed" or "unclear", "scope": "object" or "part" or "surface" or "mixed" or "unresolved", "reason": string, "description": string}
Use a short conventional singular English category for name, without confidence words or alternatives. Scope unresolved is allowed with a known category. If category_state is unresolved, name must be null. If target_alignment is mixed/unclear or scope is mixed, name must be null. Mixed means genuinely unrelated targets, not an object with attached components or a partly observed object. In reason, explain visible distinguishing cues and any conflict between views; if you abstain, state the specific missing or contradictory evidence. This is a single joint interpretation of existing images, not independent corroboration.

Target: {region_uid}
View/image order: {views}
'''
def parse(raw):
 d=json.loads(json_transport_text(raw));keys={'name','category_state','target_alignment','scope','reason','description'}
 if not isinstance(d,dict)or set(d)!=keys:raise ValueError('Exact six-key protocol required')
 if d['category_state']not in {'named','unresolved'}or d['target_alignment']not in {'aligned','mixed','unclear'}or d['scope']not in {'object','part','surface','mixed','unresolved'}:raise ValueError('Invalid enum')
 if not all(isinstance(d[k],str)and d[k].strip()for k in ['reason','description']):raise ValueError('Missing explanation')
 if d['name']is not None:
  if not isinstance(d['name'],str)or not d['name'].strip()or len(d['name'])>100:raise ValueError('Invalid category')
  d['name']=' '.join(d['name'].strip().lower().split())
  if d['name']in {'unknown','unresolved','none','null','room','object','thing'}:raise ValueError('Noncategory name')
 if (d['category_state']=='named')!=(d['name']is not None):raise ValueError('Category/name mismatch')
 if (d['target_alignment']!='aligned'or d['scope']=='mixed')and d['name']is not None:raise ValueError('Unaligned/mixed cannot name')
 return d

def prepare(out,args):
 out.mkdir(parents=True,exist_ok=True)
 paths={'source':Path(args.source_manifest),'partition':Path(args.owner),'original_responses':Path(args.responses),'base_semantics':Path(args.base_semantics),'execution_plan':Path(args.execution_plan)}
 if (out/'plan.json').exists():
  frozen=json.loads((out/'plan.json').read_text());validate_plan(frozen)
  if any(frozen[k]!=asset(v) for k,v in paths.items()):raise ValueError('Prepared joint inputs changed')
  return
 replies=json.loads(paths['original_responses'].read_text());semantics=json.loads(paths['base_semantics'].read_text());source=json.loads(paths['source'].read_text());order={str(f['frame_id']):i for i,f in enumerate(source['frames'])}
 import numpy as np
 owner=np.load(paths['partition']);regions={str(int(x)) for x in np.unique(owner) if int(x)>0}
 if set(semantics)!=regions:raise ValueError('Base semantics must cover all positive owner regions')
 if replies.get('GT_used') is not False or replies.get('holdout_opened') is not False:raise ValueError('GT/holdout contract')
 promptpath=out/'prompt.txt';promptpath.write_text(PROMPT,encoding='utf-8')
 settings=Settings.load(args.config)
 policy={'schema':'realsg_v8_joint_policy_v1','gpt_config_path':str(Path(args.config).resolve()),'model':settings.public(),'concurrency':3,'max_attempts_per_region':2,'max_semantic_requests_per_region':1,'max_regions':len(regions),'selection_rule':'All current base regions with no published name and 1-3 existing completed views; preserve current automatic base names; no previous-scene reviews.','previous_names_sent':False,'independent_camera_votes_added':0,'paid_api_authorized':True,'GT_used':False,'holdout_opened':False}
 save(out/'policy.json',policy)
 requests=[];skipped=[]
 for rid,sem in sorted(semantics.items(),key=lambda x:int(x[0])):
  if sem['name']!='unknown':continue
  obs=sorted([o for o in replies['observations']if str(o['region_id'])==rid and o['query_state']=='completed'],key=lambda o:order[str(o['frame_id'])])
  if not obs:
   skipped.append({'region_id':rid,'state':'no_completed_target_view','new_requests':0});continue
  if len(obs)>3 or len({o['frame_id'] for o in obs})!=len(obs):raise ValueError('Expected at most three distinct existing view frames per region')
  images=[];views=[]
  for i,o in enumerate(obs):
   if str(o['frame_id']) not in order or len(o['images'])<2:raise ValueError('Invalid source view/image pair')
   images.extend(o['images'][:2]);views.append({'view':i+1,'frame_id':o['frame_id'],'group_id':o['group_id'],'natural_image':2*i+1,'cyan_marked_image':2*i+2,'target_uid':o['target_uid'],'mask':o['mask'],'rgb':o['rgb']})
  req={'region_id':rid,'region_uid':obs[0]['region_uid'],'images':images,'views':views,'source_observation_ids':[o['observation_id']for o in obs],'independent_groups':sorted({o['group_id']for o in obs}),'new_view_groups':0}
  req['prompt']=PROMPT.replace('{region_uid}',req['region_uid']).replace('{views}',json.dumps([{k:v for k,v in x.items()if k in {'view','frame_id','natural_image','cyan_marked_image'}}for x in views]))
  req['request_uid']=json_sha(req);requests.append(req)
 plan={'schema':'realsg_v8_joint_plan_v1','requests':requests,'selected_region_ids':[x['region_id']for x in requests],'skipped_regions':skipped,'count':len(requests),**{k:asset(v) for k,v in paths.items()},'prompt':asset(promptpath),'policy':asset(out/'policy.json'),'worker':asset(__file__),'code':[asset(S/'realsg/gpt_vision.py'),asset(S/'realsg/stages/target_recognition.py')],'freeze_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 nested_assets(plan);save(out/'plan.json',plan)
 print(json.dumps({'prepared_regions':len(requests),'skipped_no_completed_views':len(skipped),'images':sum(len(x['images'])for x in requests),'new_camera_votes':0}),flush=True)

def run(out):
 plan=json.loads((out/'plan.json').read_text());validate_plan(plan);policy=json.loads((out/'policy.json').read_text());settings=Settings.load(policy['gpt_config_path']);assert settings.public()==policy['model']
 binding={'plan':asset(out/'plan.json'),'worker':asset(__file__),'public_settings':settings.public()};key=json_sha(binding)
 bp=out/'binding.json'
 if bp.exists():
  old=json.loads(bp.read_text())
  if old!={'key':key,'inputs':binding}:
   from realsg.cache_contract import completed_reuse,verify_data_assets
   prior=old.get('inputs',{})
   if old.get('key')!=json_sha(prior) or not completed_reuse(prior,binding):
    raise ValueError('Resume dependency changed; prepare an explicit restart')
   verify_data_assets(binding)
 else:save(bp,{'key':key,'inputs':binding})
 if (out/'completion.json').exists():
  terminal=json.loads((out/'completion.json').read_text())
  if 'inputs' in terminal:validate_plan(terminal['inputs'])
  nested_assets({k:v for k,v in terminal.items() if k!='inputs'})
  rows=json.loads((out/'responses.json').read_text()).get('regions',[])
  requests={r['region_id']:r for r in plan['requests']}
  if len(rows)==len(requests) and len({r['region_id'] for r in rows})==len(rows) and all(
    r['state']=='completed' and r['region_id'] in requests and
    r['request_uid']==requests[r['region_id']]['request_uid'] and r['request_sha']==json_sha(requests[r['region_id']]) for r in rows):return
  if all(r['state']=='completed' for r in rows):raise ValueError('Completed joint result does not match frozen requests')
  archive_record(out/'completion.json');(out/'completion.json').unlink()
 for d in ['calls','checkpoints']:(out/d).mkdir(exist_ok=True)
 started=time.monotonic();gate=RetryGate()
 def work(req):
  cp=out/'checkpoints'/(req['region_id']+'.json')
  old=None
  if cp.exists():
   old=json.loads(cp.read_text());nested_assets(old)
   if old['request_uid']!=req['request_uid'] or old['request_sha']!=json_sha(req):raise ValueError('Joint checkpoint request changed')
   if old['state']=='completed':return old
  nested_assets(req);attempts=[];active=None
  def get_record(ap):
   if ap.exists():
    record=json.loads(ap.read_text())
    if record.get('request_sha',json_sha(req))!=json_sha(req):raise ValueError('Cached joint call belongs to a different request')
    return record
   gate.enter()
   try:
    t=time.monotonic()
    try:r={'response':call(settings,req['images'],req['prompt']),'elapsed_s':time.monotonic()-t,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    except Exception as e:r={'error_type':type(e).__name__,'error':settings.redact(str(e)),'elapsed_s':time.monotonic()-t}
    r['request_sha']=json_sha(req);atomic_json(ap,r)
    if transient_failure(r):gate.cooldown(15.)
    return r
   finally:gate.leave()
  paths=[out/'calls'/(req['request_uid']+'_'+str(n)+'.json') for n in range(policy['max_attempts_per_region'])]
  paths += sorted((out/'calls').glob(req['request_uid']+'_transport_retry_*.json'))
  added=0;transport_count=len(paths)-policy['max_attempts_per_region'];last=None
  for n,ap in enumerate(paths):
   r=get_record(ap);last=r
   attempt={'attempt':n,'call':asset(ap)}
   try:active=parse(extract(r['response'],settings.protocol));attempt['state']='completed';attempts.append(attempt);break
   except Exception as e:attempt['state']='failed_or_invalid';attempt['error']=settings.redact(str(e));attempts.append(attempt)
  while active is None and last is not None and transient_failure(last) and added<2 and transport_count<MAX_TRANSPORT_RETRIES:
   gate.cooldown(retry_delay(added));ap=out/'calls'/(req['request_uid']+'_transport_retry_'+str(transport_count)+'.json')
   last=get_record(ap);transport_count+=1;added+=1
   attempt={'attempt':len(attempts),'call':asset(ap)}
   try:active=parse(extract(last['response'],settings.protocol));attempt['state']='completed';attempts.append(attempt)
   except Exception as e:attempt['state']='failed_or_invalid';attempt['error']=settings.redact(str(e));attempts.append(attempt)
  result={'region_id':req['region_id'],'region_uid':req['region_uid'],'request_uid':req['request_uid'],'request_sha':json_sha(req),'response':active,'state':'completed'if active else'failed','attempts':attempts,'observation_id':'joint_'+json_sha({'request':req['request_uid'],'attempts':attempts}),'source_observation_ids':req['source_observation_ids'],'view_frames':[x['frame_id']for x in req['views']],'view_groups':req['independent_groups'],'new_independent_groups':0,'source':'joint_review_candidate'}
  if old is not None:archive_record(cp)
  atomic_json(cp,result);print(json.dumps({'region':req['region_id'],'state':result['state'],'response':active},ensure_ascii=False),flush=True);return result
 from concurrent.futures import as_completed
 from realsg.progress import report
 indexed={}
 with ThreadPoolExecutor(max_workers=policy['concurrency'])as pool:
  pending={pool.submit(work,req):i for i,req in enumerate(plan['requests'])}
  for future in as_completed(pending):
   indexed[pending[future]]=future.result();report(sum(r['state']=='completed' for r in indexed.values()),len(pending),'regions','fine_identity_rescue')
 rows=[indexed[i] for i in range(len(indexed))]
 result={'schema':'realsg_v8_joint_responses_v1','binding':asset(bp),'plan':asset(out/'plan.json'),'regions':rows,'summary':{'requested':len(rows),'completed':sum(x['state']=='completed'for x in rows),'named':sum(x['response']is not None and x['response']['name']is not None for x in rows),'new_camera_groups':0,'elapsed_s':time.monotonic()-started},'GT_used':False,'holdout_opened':False}
 archive_record(out/'responses.json');atomic_json(out/'responses.json',result)
 if result['summary']['completed']!=len(rows):
  failures=[{'region_id':r['region_id'],'errors':[a.get('error') for a in r['attempts']]} for r in rows if r['state']!='completed']
  atomic_json(out/'failure_status.json',{'failed':failures,'summary':result['summary']})
  raise RuntimeError('Joint naming incomplete; successful responses retained. Failed regions: '+', '.join(r['region_id'] for r in failures))
 atomic_json(out/'completion.json',{'inputs':binding,'responses':asset(out/'responses.json'),'summary':result['summary']})
 if (out/'failure_status.json').exists():
  archive_record(out/'failure_status.json');(out/'failure_status.json').unlink()
 print(json.dumps(result['summary']),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','run'],required=True);p.add_argument('--output',required=True)
 for key in ['source-manifest','owner','responses','base-semantics','config','execution-plan']:p.add_argument('--'+key)
 a=p.parse_args();out=Path(a.output)
 if a.stage=='prepare':
  missing=[key for key in ['source_manifest','owner','responses','base_semantics','config','execution_plan'] if not getattr(a,key)]
  if missing:p.error('prepare requires: '+', '.join('--'+key.replace('_','-') for key in missing))
  prepare(out,a)
 else:run(out)
if __name__=='__main__':main()
