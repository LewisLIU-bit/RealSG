#!/usr/bin/env python3
"""Publish names and real features over the frozen region partition."""
from pathlib import Path
import argparse,copy,json,sys,time
import numpy as np
S=Path(__file__).resolve().parents[2];sys.path.insert(0,str(S))
from realsg.stage_evidence import asset,save,nested_assets
from realsg.frontend_contract import json_sha
from realsg.graph_state import write_state
from realsg.text_features import TEXT_DIR,_text_manifest

def export_direct(run,base,source_path,owner_path):
 from realsg.progress import report
 run=Path(run);run.mkdir(parents=True,exist_ok=True);base=Path(base)
 before=np.load(owner_path);sem=json.loads((base/'semantics.json').read_text());features=json.loads((base/'features.json').read_text())
 obs=json.loads((base/'observations.json').read_text());manifest=json.loads((base/'semantic_manifest.json').read_text())
 manifest['assets']=list({a['path']:a for a in manifest.get('assets',[])+[asset(__file__)]+([asset(base/'state.json')] if (base/'state.json').exists() else []) if a}.values())
 ids={str(int(i)) for i in np.unique(before) if i>0}
 if any(set(x)!=ids for x in [sem,features,obs]):raise ValueError('Direct multi-view state incomplete')
 if any(s.get('semantic_estimator')!='one_multiview_response' for s in sem.values()):raise ValueError('Direct export requires combined coarse semantics')
 from realsg.gpt_vision import atomic_json
 for n,(key,value) in enumerate([('semantics',sem),('features',features),('observations',obs),('semantic_manifest',manifest)],1):
  atomic_json(run/(key+'.json'),value);report(n,4,'sidecars','publish')
 if (run/'state.json').exists():
  from realsg.graph_state import load_state
  load_state(run)
 else:write_state(run,source_path,owner_path)
 if not np.array_equal(before,np.load(owner_path)):raise ValueError('Naming changed geometric owner')
 profile={'named_regions':sum(s['name']!='unknown' for s in sem.values()),'visual_valid':sum(f['visual']['valid'] for f in features.values()),
  'text_valid':sum(f['text']['valid'] for f in features.values()),'both_features':sum(f['visual']['valid'] and f['text']['valid'] for f in features.values()),
  'geometry_invariance':{'status':'passed','method':'unchanged source/owner; coarse naming cannot split'}}
 atomic_json(run/'summary.json',profile);atomic_json(run/'result_summary.json',{'regions':len(ids),'source_points':len(before),'owner_unchanged':True,
  'coarse_naming_joint_calls':0,'profiles':{'predicted':profile},'GT_used':False,'holdout_opened':False})


def main():
 p=argparse.ArgumentParser()
 for key in ['run','source-manifest','owner','proposal-manifest','base']:p.add_argument('--'+key,required=True)
 p.add_argument('--review')
 a=p.parse_args();run=Path(a.run);base=Path(a.base);owner_path=Path(a.owner);t=time.monotonic()
 if all(s.get('semantic_estimator')=='one_multiview_response' for s in json.loads((base/'semantics.json').read_text()).values()):
  export_direct(run,base,a.source_manifest,owner_path);return
 owner=np.load(owner_path);source=json.loads(Path(a.source_manifest).read_text());source_points=len(owner)
 if owner.ndim!=1 or owner.dtype.kind not in 'iu' or np.any(owner<0):raise ValueError('Invalid owner partition')
 geometry=np.load(source['source_geometry']['path'])
 if len(geometry['points'])!=source_points:raise ValueError('Source/owner count mismatch')
 export_inputs={'source':asset(a.source_manifest),'owner':asset(owner_path),'proposal':asset(a.proposal_manifest),'base_semantics':asset(base/'semantics.json')}
 consensus=json.loads((run/'consensus/consensus.json').read_text());cr={str(x['region_id']):x for x in consensus['regions']}
 joint=json.loads((run/'joint/responses.json').read_text());jr={str(x['region_id']):x for x in joint['regions']};plan=json.loads((run/'joint/plan.json').read_text());pr={str(x['region_id']):x for x in plan['requests']}
 nested_assets(joint);nested_assets(plan);nested_assets(consensus)
 assert consensus['inputs']['responses']['sha256']==plan['original_responses']['sha256']
 assert consensus['inputs']['source']['sha256']==plan['source']['sha256']
 assert consensus['inputs']['owner']['sha256']==plan['partition']['sha256']
 assert set(cr)=={str(int(x)) for x in np.unique(owner) if int(x)>0}
 assert consensus['inputs']['owner']['sha256']==export_inputs['owner']['sha256']
 assert consensus['inputs']['source']['sha256']==export_inputs['source']['sha256']
 assert plan.get('base_semantics',plan.get('reviewed_semantics'))['sha256']==export_inputs['base_semantics']['sha256']
 oldsem=json.loads((base/'semantics.json').read_text());oldobs=json.loads((base/'observations.json').read_text());oldfeat=json.loads((base/'features.json').read_text());manifest=json.loads((base/'semantic_manifest.json').read_text())
 if any(set(rows)!=set(cr) for rows in [oldsem,oldobs,oldfeat]):raise ValueError('Base sidecars must cover every owner region')
 decisions=[];observations=copy.deepcopy(oldobs)
 for rid in sorted(oldsem,key=int):
  c=cr[rid];j=jr.get(rid);before=oldsem[rid];refs=[x['observation_id']for x in oldobs[rid]if x.get('query_state')=='completed']
  row={'region_id':rid,'predicted_name':None,'reliable_name':None,'name_source':None,'evidence_status':c.get('name_evidence_status'),'extent_status':c.get('extent_status'),'reason':'','source_observation_ids':refs,'cosine_predicted_name':c.get('predicted_name'),'cosine_reliable_name':c.get('reliable_name'),'independent_view_groups':len({x.get('group_id')for x in oldobs[rid]if x.get('query_state')=='completed'}),'new_independent_views':0}
  if before['name']!='unknown':
   row.update(predicted_name=before['name'],reliable_name=before['name'] if c.get('reliable_name')==before['name'] else None,name_source='base_automatic_retained',reason=before.get('reason','Existing automatic base name'))
  elif j and j['state']=='completed':
   d=j['response'];row.update(predicted_name=d['name'],name_source='joint_review_candidate',reason=d['reason'],extent_status=d['scope'],target_alignment=d['target_alignment'],description=d['description'],joint_observation_id=j['observation_id'],evidence_status='joint_single_view_prediction'if len(j['view_groups'])==1 else'joint_multiview_prediction')
   if d['name']is None:row['evidence_status']='unresolved_joint_'+d['target_alignment']
   # Joint interpretation is a new estimator, not independent confirmation.
   # Retain reliable name only if exactly the earlier consensus name, which itself met support.
   if d['name']and d['name']==c.get('reliable_name'):row['reliable_name']=d['name']
   req=pr[rid];f=req['views'][0];source_uid=oldobs[rid][0]['source_uid']
   observation={'observation_id':j['observation_id'],'proposal_id':rid,'source_uid':source_uid,'frame_id':f['frame_id'],'rgb':f['rgb']['path'],'rgb_sha256':f['rgb']['sha256'],'kind':'joint_existing_views_interpretation','view_frames':j['view_frames'],'view_groups':j['view_groups'],'new_independent_groups':0,'source_observation_ids':j['source_observation_ids'],'request_uid':j['request_uid'],'response':d,'call_assets':j['attempts']}
   observations[rid].append(observation);row['source_observation_ids']=refs+[j['observation_id']]
  else:
   row.update(predicted_name=c.get('predicted_name'),reliable_name=c.get('reliable_name'),name_source='consensus_fallback_after_joint_failure' if j else 'consensus_without_joint_request',reason='Joint request failed; earlier text consensus retained explicitly' if j else 'No completed target view for joint request; retain earlier consensus explicitly')
  decisions.append(row)
 reviewpath=Path(a.review) if a.review else None
 if reviewpath is not None:
  reviews=json.loads(reviewpath.read_text());nested_assets(reviews)
  if set(reviews.get('regions',{}))-set(cr):raise ValueError('Review references absent region')
  for row in decisions:
   rv=reviews['regions'].get(row['region_id'])
   if rv:
    row['before_visual_review']={k:row[k]for k in ['predicted_name','reliable_name','name_source','reason']}
    if rv['action']=='withdraw':row.update(predicted_name=None,reliable_name=None,name_source='visual_review_withdrawal',reason=rv['reason'],evidence_status='review_withdrawn')
    elif rv['action']=='retain_consensus':
     name=cr[row['region_id']]['reliable_name'];assert name
     row.update(predicted_name=name,reliable_name=name,name_source='visually_reviewed_consensus',reason=rv['reason'])
    else:raise ValueError('Unknown review action')
 decisiondoc={'schema':'realsg_v8_name_decisions_v1','regions':decisions,'consensus':asset(run/'consensus/consensus.json'),'joint':asset(run/'joint/responses.json'),'worker':asset(__file__),'export_inputs':export_inputs,'geometry_changed':False,'new_independent_views':0,'semantic_quality_verified':False,'GT_used':False,'holdout_opened':False}
 dp=run/'decisions.json'
 if dp.exists():assert json.loads(dp.read_text())==decisiondoc,'Cannot overwrite frozen decisions'
 else:save(dp,decisiondoc)
 # Build actual native SBERT for exact names, rather than recycling old labels' vectors.
 spec,textassets=_text_manifest();spec={**spec,'normalization':'encode_normalize_false','pooling':'exact final category name or GPT visual description; no averaging','preprocessing':'exact final name/description; normalize_embeddings=False','dimension':384,'modality':'text'};tid='sbert_name_or_description384_v1:'+json_sha(spec);spec['feature_space_id']=tid
 text_input={}
 for row in decisions:
  rid=row['region_id'];description=(oldsem[rid].get('description')or oldsem[rid].get('reason')or'').strip()
  for profile_name,field in [('predicted','predicted_name')]:
   text_input[(profile_name,rid)]=row[field]or description
 if any(not value for value in text_input.values()):raise ValueError('Every graph node requires a GPT description when its category name is unknown')
 names=sorted(set(text_input.values()));text={}
 if names:
  from sentence_transformers import SentenceTransformer
  model=SentenceTransformer(str(TEXT_DIR),device='cpu');vectors=model.encode(names,convert_to_numpy=True,normalize_embeddings=False)
  text={value:vec.astype(np.float32).tolist()for value,vec in zip(names,vectors)}
 extra=([asset(reviewpath)]+nested_assets(json.loads(reviewpath.read_text()))if reviewpath is not None else[])+[asset(dp),asset(__file__),asset(run/'joint/plan.json'),asset(run/'joint/policy.json'),asset(run/'joint/responses.json'),asset(run/'consensus/consensus.json'),asset(run/'consensus/calibration.json')]+nested_assets(joint)+nested_assets(plan)+list(textassets)+list(export_inputs.values())
 # Capture all new stage files (frozen inputs and call records); exclude log files while processes could append.
 for directory in ['consensus','reprojection_verified_v2']:
  for path in sorted((run/directory).rglob('*')):
   if path.is_file()and path.suffix in {'.json','.npz','.npy','.py','.txt'}:extra.append(asset(path))
 assets=manifest['assets']+extra;by={}
 for x in assets:
  if x['path']in by:assert by[x['path']]['sha256']==x['sha256'],'Conflicting asset dependency'
  by[x['path']]=x
 summary={'regions':len(decisions),'source_points':source_points,'owner_unchanged':True,'new_independent_views':0,'profiles':{},'quality_adopted':False,'GT_used':False,'holdout_opened':False}
 for profile,field in [('predicted','predicted_name')]:
  out=run
  semantics={};features=copy.deepcopy(oldfeat)
  for row in decisions:
   rid=row['region_id'];name=row[field];refs=row['source_observation_ids']
   semantics[rid]={'name':name or'unknown','name_status':'predicted'if name else'unknown','provider':'RealSG_v8_fixed_region_name_evidence','evidence_refs':refs,'reason':row['reason'],'description':oldsem[rid].get('description')or oldsem[rid].get('reason'),'review_required':True,'publication_status':'development_'+profile,'evidence_status':row['evidence_status'],'extent_status':row['extent_status'],'name_source':row['name_source'],'reliable_name':row['reliable_name'],'predicted_name':row['predicted_name'],'semantic_quality_verified':False}
   text_value=text_input[(profile,rid)]
   features[rid]['text']={'valid':True,'values':text[text_value],'feature_space_id':tid,'source_observations':refs,'provenance':{k:spec[k]for k in ['model','weights_sha256','preprocessing','pooling']},'reason':'Encoded final node name or GPT visual description'}
  man=copy.deepcopy(manifest);man['schema']='realsg_v8_semantic_manifest_v1';man['assets']=list(by.values());man['feature_spaces'][tid]=spec;man['profile']['feature_registry'][tid]=spec;man['profile']['text_space_id']=tid;man['profile']['profile_id']='native_dinov3_vits16_name_or_description384_v1_'+profile;man.update(semantic_quality_verified=False,holdout_opened=False,GT_used=False)
  sidecars={'semantics':semantics,'features':features,'observations':observations,'semantic_manifest':man}
  for k,v in sidecars.items():save(out/(k+'.json'),v)
  write_state(out, a.source_manifest, a.owner)
  invariant={'status':'passed','method':'unchanged source and owner references; no duplicate native export'}
  native_summary={'named_regions':sum(bool(x[field])for x in decisions),'visual_valid':sum(x['visual']['valid']for x in features.values()),'text_valid':sum(x['text']['valid']for x in features.values()),'both_features':sum(x['visual']['valid']and x['text']['valid']for x in features.values()),'geometry_invariance':invariant}
  save(out/'summary.json',native_summary);summary['profiles'][profile]=native_summary
 summary['elapsed_s']=time.monotonic()-t;save(run/'result_summary.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
