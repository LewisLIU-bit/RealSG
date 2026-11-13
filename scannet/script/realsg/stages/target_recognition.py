#!/usr/bin/env python3
"""Original project relay GPT, complete-scene checkpointed region recognition."""
import argparse,json,sys,base64,time,datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
S=Path(__file__).resolve().parents[2];sys.path.insert(0,str(S))
from realsg.stage_evidence import asset,save,nested_assets,json_transport_text,complete
from realsg.frontend_contract import json_sha
from realsg.region_attribute_reduction import parse_target_response,canonical_name
from realsg.gpt_vision import Settings,read_sse_response,atomic_json

def parse_v7(raw):
 obj=json.loads(json_transport_text(raw))
 if not isinstance(obj,dict)or set(obj)!={'name','scope','reason','description'}:raise ValueError('Exact v7 four keys required')
 if obj['scope']not in {'object','part','surface','mixed','unclear'}:raise ValueError('Invalid scope')
 if any(not isinstance(obj[k],str) or not obj[k].strip() for k in ['reason','description']):raise ValueError('Reason and description must be nonempty strings')
 name=canonical_name(obj['name'])if isinstance(obj['name'],str)else None
 if obj['name']is not None and name is None:raise ValueError('Invalid name')
 if name in {'unknown','unresolved','none','null','room'}:raise ValueError('Noncategory name')
 if obj['scope']in {'mixed','unclear'}and name is not None:raise ValueError('Mixed/unclear cannot supply one class')
 converted={'canonical_name':name,'abstain':name is None,'reason':obj['reason'],'target_reference':'identified'if name else'unresolved','extent_hypothesis':'mixed'if obj['scope']=='mixed'else'partial_visible'if obj['scope']=='part'else'whole_visible'if name else'unresolved','level_hypothesis':{'part':'physical_part','object':'object','surface':'surface','mixed':'unresolved','unclear':'unresolved'}[obj['scope']],'description':obj['description']}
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

def call(settings,images,prompt):
 urls=['data:image/png;base64,'+base64.b64encode(Path(x['path']).read_bytes()).decode()for x in images]
 client=settings.client();common={'model':settings.model}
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
 finally:client.close()

def main():
 p=argparse.ArgumentParser()
 for k in ['plan','policy','output']:p.add_argument('--'+k,required=True)
 p.add_argument('--limit',type=int);a=p.parse_args();plan=json.loads(Path(a.plan).read_text());pol=json.loads(Path(a.policy).read_text());settings=Settings.load(pol['gpt_config']);template=Path(pol['target_prompt']).read_text();out=Path(a.output).resolve()
 assert plan['policy']==asset(a.policy)and plan['prompt']==asset(pol['target_prompt'])
 assert '{target_uid}'in template and'{cache_categories}'in template
 inputs={'plan':asset(a.plan),'policy':asset(a.policy),'prompt':asset(pol['target_prompt']),'worker':asset(__file__),'code':[asset(S/'realsg/gpt_vision.py'),asset(S/'realsg/region_attribute_reduction.py')],'model_public_settings':settings.public(),'paid_api_user_authorized':True}
 key=json_sha(inputs);out.mkdir(parents=True,exist_ok=True);binding=out/'input_binding.json'
 if binding.exists():assert json.loads(binding.read_text())=={'key':key,'inputs':inputs},'Resume dependency changed'
 else:save(binding,{'key':key,'inputs':inputs})
 if(out/'completion.json').exists():nested_assets(json.loads((out/'completion.json').read_text()));return
 (out/'calls').mkdir(exist_ok=True);(out/'checkpoints').mkdir(exist_ok=True)
 requests=plan['requests'][:a.limit]if a.limit else plan['requests'];t=time.monotonic()
 def process(req):
  checkpoint=out/'checkpoints'/(req['target_uid']+'.json')
  prior=None
  if checkpoint.exists():
   prior=json.loads(checkpoint.read_text());nested_assets(prior)
   if prior.get('query_state')=='completed':return prior
   if prior.get('request_sha')!=json_sha({'schema':'realsg_v7_target_request','model':settings.public(),'prompt':template.replace('{target_uid}',req['target_uid']).replace('{cache_categories}',json.dumps(req.get('candidate_categories',[]),ensure_ascii=False)),'images':req['images'],'target':req['target_support'],'partition':plan['partition'],'source':plan['source'],'candidate_categories':req.get('candidate_categories',[])}):
    raise ValueError('Failed checkpoint no longer matches frozen GPT request: '+req['target_uid'])
   refs=list(prior.get('attempt_refs',[]))
   last_code=None
   if refs:
    last_path=Path(refs[-1].get('call',{}).get('path',''))
    if last_path.is_file():
     last_record=json.loads(last_path.read_text())
     last_code=last_record.get('response',{}).get('error',{}).get('code')
   if last_code not in {'gateway_concurrency_limit','gateway_queue_full'} or len(refs)>=4:return prior
  else:
   refs=[]
  nested_assets(req)
  prompt=template.replace('{target_uid}',req['target_uid']).replace('{cache_categories}',json.dumps(req.get('candidate_categories',[]),ensure_ascii=False))
  request={'schema':'realsg_v7_target_request','model':settings.public(),'prompt':prompt,'images':req['images'],'target':req['target_support'],'partition':plan['partition'],'source':plan['source'],'candidate_categories':req.get('candidate_categories',[])}
  rh=json_sha(request);save_req=out/'calls'/(rh+'_request.json')
  if not save_req.exists():save(save_req,request)
  attempts=refs;active=None
  max_attempts=int(pol.get('max_api_attempts',2))
  if prior is not None:max_attempts=min(4,len(attempts)+2)
  for n in range(len(attempts),max_attempts):
   cp=out/'calls'/(rh+'_'+str(n)+'.json')
   if cp.exists():rec=json.loads(cp.read_text())
   else:
    if n>=2:time.sleep(min(5 * (2 ** (n-2)),20))
    ct=time.monotonic()
    try:
     raw=call(settings,req['images'],prompt);rec={'request_sha':rh,'attempt':n,'response':raw,'elapsed_s':time.monotonic()-ct,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    except Exception as e:rec={'request_sha':rh,'attempt':n,'error_type':type(e).__name__,'error':settings.redact(str(e)),'elapsed_s':time.monotonic()-ct}
    save(cp,rec)
   attempt={'call':asset(cp),'attempt':n,'request_sha':rh}
   try:
    rawtext=extract(rec['response'],settings.protocol);original,converted,parsed=parse_v7(rawtext);active=(original,converted,parsed,asset(cp));attempt['state']='complete';attempts.append(attempt);break
   except Exception as e:attempt['state']='invalid_response'if'response'in rec else'failed';attempt['error']=settings.redact(str(e));attempts.append(attempt)
  row={**req,'request_sha':rh,'request_version':7,'attempt_refs':attempts,'response_conversion':'strict_v7_fourkey_to_v5_sevenkey_v1','target_model':settings.model}
  if active:
   original,converted,parsed,ca=active;row.update(query_state='completed',response=converted,raw_v7_response=original,parsed_response=parsed,call=ca,observation_id='obs_'+json_sha({'request_sha':rh,'response_sha':ca['sha256']}))
  else:row.update(query_state='failed',name_eligible=False,observation_id='failed_'+rh,error=attempts[-1])
  atomic_json(checkpoint,row)
  print(json.dumps({'region':req['region_id'],'round':req['round'],'state':row['query_state'],'name':active[2]['canonical_name']if active else None,'scope':active[0]['scope']if active else None}),flush=True)
  return row
 # Map preserves frozen round-robin order in final receipt; each request writes its own checkpoint.
 retrying=any(
  json.loads(path.read_text()).get('query_state')=='failed'
  and json.loads(path.read_text()).get('attempt_refs')
  and (lambda ref: Path(ref.get('call',{}).get('path','')).is_file()
       and json.loads(Path(ref['call']['path']).read_text()).get('response',{}).get('error',{}).get('code')=='gateway_concurrency_limit')(
       json.loads(path.read_text())['attempt_refs'][-1])
  for path in (out/'checkpoints').glob('*.json'))
 workers=1 if retrying else int(pol.get('target_requests_concurrency',3))
 with ThreadPoolExecutor(max_workers=workers)as pool:observations=list(pool.map(process,requests))
 if a.limit:
  atomic_json(out/'partial_status.json',{'completed_requests':len(observations),'all_requests':len(plan['requests']),'not_complete':True});return
 save(out/'responses.json',{'schema':'realsg_v5_target_responses_v1','response_protocol':'v7_gpt_fourkey_explicit_v5_conversion','plan':asset(a.plan),'policy':asset(a.policy),'observations':observations,'attempts':[x for o in observations for x in o['attempt_refs']],'model':settings.public(),'GT_used':False,'holdout_opened':False})
 complete(out,inputs,requests=len(observations),elapsed_s=time.monotonic()-t,completed=sum(o['query_state']=='completed'for o in observations))
if __name__=='__main__':main()
