"""Actual API response-ID deduplicated usage; cached-input tokens are a subset."""
from pathlib import Path
import json,hashlib


def token_counts(usage):
    return {'input_tokens':usage.get('input_tokens',usage.get('prompt_tokens',0)),
            'output_tokens':usage.get('output_tokens',usage.get('completion_tokens',0)),
            'total_tokens':usage.get('total_tokens',0),
            'cached_input_tokens':(usage.get('input_tokens_details',usage.get('prompt_tokens_details')) or {}).get('cached_tokens',0),
            'reasoning_output_tokens':(usage.get('output_tokens_details',usage.get('completion_tokens_details')) or {}).get('reasoning_tokens',0)}


def summarize_usage(root):
    responses={};missing=[];errors=[];variants={};attempts={}
    def visit(value,path):
        if isinstance(value,dict):
            usage=value.get('usage');rid=value.get('id')
            if isinstance(usage,dict) and isinstance(rid,str):
                digest=hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
                variants.setdefault(rid,{}).setdefault(digest,{'usage':usage,'path':str(path),'response_id':rid,'response_sha256':digest})
                return
            if isinstance(rid,str) and rid.startswith('resp_') and value.get('status')=='completed' and not usage:missing.append({'response_id':rid,'path':str(path)})
            if 'error' in value and ('elapsed_s' in value or 'client_elapsed_s' in value):errors.append({'path':str(path),'error':value['error']})
            for key,child in value.items():
                if key not in {'_relay_stream_events'}:visit(child,path)
        elif isinstance(value,list):
            for child in value:visit(child,path)
    for path in Path(root).rglob('*.json'):
        if path.name not in {'usage_summary.json','result.json'} and (path.name.startswith('gpt_') or path.parent.name in {'calls','checkpoints'} or (path.name=='call.json' and 'relations' in str(path.parent))):
            try:
                value=json.loads(path.read_text());visit(value,path)
                if isinstance(value,dict) and value.get('status') in {'response','failed','dispatched'} and value.get('request_sha'):
                    attempts[str(path)]=value
            except (UnicodeDecodeError,json.JSONDecodeError):continue
    def stage(path):
        s='/'+str(path).replace('\\','/').strip('/')
        if '/relations/' in s:return 'scene_relations'
        if '/targets/' in s:return 'targets'
        if '/semantic_growth/' in s:return 'coarse_review'
        if '/hierarchy/seeds/' in s:return 'fine_seeds'
        if '/hierarchy/point_review/' in s:return 'fine_point_review'
        if '/hierarchy/review/' in s:return 'fine_mask_review'
        if '/hierarchy/joint/' in s:return 'fine_joint'
        if '/hierarchy/final_joint/' in s:return 'fine_assembly'
        if '/semantic_refinement/joint/' in s:return 'coarse_joint'
        return 'other'
    collisions=[]
    for rid,items in variants.items():
        rows=list(items.values())
        different_counts=len({json.dumps(token_counts(r['usage']),sort_keys=True) for r in rows})>1
        # Some relays return resp_0 for unrelated requests. Exact response copies
        # still deduplicate by content; never rewrite the original API receipt.
        if len(rows)>1 and (rid=='resp_0' or different_counts):
            collisions.append({'response_id':rid,'distinct_responses':len(rows),
                'records':[{'path':r['path'],'response_sha256':r['response_sha256'],'tokens':token_counts(r['usage'])} for r in rows]})
            for row in rows:responses[rid+'#'+row['response_sha256']]=row
        else:responses[rid]=rows[0]
    totals={};by_stage={}
    for rid,row in responses.items():
        u=row['usage'];v=token_counts(u)
        label=stage(row['path']);bucket=by_stage.setdefault(label,{'phase_group':'gpt','responses':0});bucket['responses']+=1
        for k,n in v.items():totals[k]=totals.get(k,0)+int(n or 0);bucket[k]=bucket.get(k,0)+int(n or 0)
    timing={}
    for path,record in attempts.items():
        label=stage(path);bucket=timing.setdefault(label,{'phase_group':'gpt','attempts':0,'elapsed_s':0.,'timed_attempts':0,'pending_dispatches':0})
        bucket['attempts']+=1;bucket['pending_dispatches']+=int(record['status']=='dispatched')
        if isinstance(record.get('elapsed_s'),(int,float)):
            bucket['timed_attempts']+=1;bucket['elapsed_s']+=record['elapsed_s']
    return {'schema':'actual_response_usage_v1','phase_group':'gpt','request_timing_by_stage':timing,'unique_responses':len(responses),'totals':totals,'by_stage':by_stage,
        'missing_usage':list({m['response_id']:m for m in missing if m['response_id'] not in variants}.values()),'failed_attempt_records':len(errors),
        'response_id_collisions':collisions,
        'counting':'response IDs deduplicated; conflicting IDs split by exact response SHA with collisions disclosed; cached input/reasoning are included subsets, not added again',
        'responses':responses}
