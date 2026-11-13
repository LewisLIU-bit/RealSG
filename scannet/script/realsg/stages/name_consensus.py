#!/usr/bin/env python3
"""Reduce and calibrate same-region name evidence without changing geometry."""
from __future__ import annotations
import argparse, json, os, sys, time, hashlib, platform
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scannet/script'))
from realsg.name_consensus import canonical_name, complete_link, normalize_name, pair_key, reduce_region
from realsg.region_attribute_reduction import parse_target_response
from realsg.graph_contract import sha256_file
from realsg.frontend_contract import json_sha

def save(path,value):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def asset(path):
    path=Path(path).resolve(strict=True)
    return {"path":str(path),"sha256":sha256_file(path),"bytes":path.stat().st_size}

def frozen_pairs():
    # Labels are lexical judgments fixed before this invocation encodes any pair.
    positives=[('sofa','couch'),('trash bin','rubbish bin'),('desk lamp','task lamp'),('computer mouse','mouse'),
        ('shelving unit','shelving'),('toolbox','tool box'),('band saw','bandsaw'),('floor lamp','standing lamp'),
        ('cupboard','cabinet'),('power cord','electrical cable'),('potted plant','plant in a pot'),('suitcase','travel case'),
        ('vacuum cleaner','vacuum'),('refrigerator','fridge'),('television','tv'),('bookcase','bookshelf'),
        ('whiteboard','white board'),('doorway','door opening'),('cardboard box','carton box'),('staircase','stairs'),
        ('footwear','shoes'),('light fixture','lighting fixture'),('plastic storage bin','plastic storage container'),('cabinet drawer','drawer of a cabinet')]
    negatives=[('chair','stool'),('cabinet','cabinet door'),('power strip','power adapter'),('table','table leg'),
        ('plant','plant pot'),('window','window frame'),('door','door frame'),('shelving unit','cabinet'),
        ('keyboard','computer mouse'),('desk','workbench'),('storage case','trash bin'),('tool case','suitcase'),
        ('wall','ceiling'),('drawer cabinet','drawer'),('metal beam','metal rod'),('cardboard box','wooden board'),
        ('floor mat','floor'),('bottle','wine glass'),('toolbox','tool cabinet'),('black equipment case','speaker'),
        ('desk lamp','microscope'),('plastic bag','shirt'),('handrail','support column'),('cable tray','metal duct')]
    validation_positive=[('recycle bin','recycling bin'),('notebook computer','laptop'),('armchair','arm chair'),('garbage bin','trash can'),('ceiling light','overhead light'),('couch','settee')]
    validation_negative=[('dining chair','office chair'),('bookcase','wardrobe'),('filing cabinet','locker'),('metal grate','vent cover'),('panel','window'),('drawer organizer','parts organizer')]
    return {"schema":"realsg_v8_frozen_lexical_pairs_v1","training":False,"source":"manual lexical development labels; not scene GT; fixed before encoding",
        "calibration":[{"a":a,"b":b,"equivalent":True} for a,b in positives]+[{"a":a,"b":b,"equivalent":False} for a,b in negatives],
        "development_check":[{"a":a,"b":b,"equivalent":True} for a,b in validation_positive]+[{"a":a,"b":b,"equivalent":False} for a,b in validation_negative]}

def initial_policy():
    return {"schema":"realsg_v8_name_policy_v1","orthographic_aliases":{"bandsaw":"band saw","tool box":"toolbox","white board":"whiteboard","arm chair":"armchair"},
        "equivalent_by_policy":[['computer mouse','mouse'],['desk lamp','task lamp'],['sofa','couch'],['trash bin','rubbish bin'],['shelving unit','shelving'],['cupboard','cabinet'],['refrigerator','fridge'],['television','tv'],['vacuum cleaner','vacuum'],['bookcase','bookshelf'],['cardboard box','carton box'],['staircase','stairs']],
        "parent_child":[['cabinet','tool cabinet'],['cabinet','drawer cabinet'],['saw','band saw'],['band saw','power saw'],['box','cardboard box'],['plant','potted plant'],['shelf','storage shelf'],['shelving unit','storage shelf'],['floor','plywood flooring']],
        "incompatible":[['chair','stool'],['cabinet','cabinet door'],['power strip','power adapter'],['table','table leg'],['plant','plant pot'],['window','window frame'],['door','door frame']],
        "calibration_rule":"maximize raw-cosine positive recall subject to zero raw-cosine negative merges; ties choose lowest threshold; no guard used in threshold selection",
        "reliability":{"min_support_groups":2,"min_share":2/3,"min_runner_margin":1/3,"min_abstain_margin":1/3,"min_exact_source_coverage":.1},
        "representative":"earliest source frame order then target_uid","cosine_enabled":True,"tau_auto":None,
        "geometry_modified":False,"ownership_modified":False,"GT_used":False,"holdout_opened":False}

def self_checks():
    policy={"cosine_enabled":True,"tau_auto":.8,"orthographic_aliases":{},"incompatible":[['chair','stool']]}
    # a-b and b-c pass, a-c fails: complete-link must not chain all three.
    angles=np.deg2rad([0,30,60]);v={k:np.array([np.cos(a),np.sin(a)]) for k,a in zip(['a','b','c'],angles)}
    c,_=complete_link(v,v,policy);assert sorted(map(lambda x:len(x['canonical_names']),c))==[1,2]
    c,_=complete_link(['chair','stool'],{'chair':np.array([1.,0]),'stool':np.array([1.,0])},policy);assert len(c)==2
    p={"cosine_enabled":False,"tau_auto":None,"orthographic_aliases":{"bandsaw":"band saw"}}
    def o(oid,f,g,name,source,scope='object'):
        return {"observation_id":oid,"request_sha":oid,"frame_id":f,"group_id":g,"target_uid":oid,"query_state":"completed","name_eligible":True,"source_rows":source,"parsed_response":{"protocol_valid":True,"abstain":name is None,"canonical_name":name,"level_hypothesis":scope,"extent_hypothesis":"partial_visible"}}
    obs=[o('late','f2','g2','bandsaw',[1,2]),o('first','f1','g1','band saw',[0,1]),o('abstain','f3','g3',None,[])]
    r=reduce_region(obs,set(range(4)),{'f1':0,'f2':1,'f3':2},p,{'band saw':np.array([1.,0])})
    assert r['predicted_name']=='band saw' and r['reliable_name']=='band saw' and r['exact_source_coverage']==.75
    assert r['representative_observation_id']=='first' and abs(r['abstain_share']-1/3)<1e-12
    assert reduce_region(list(reversed(obs)),set(range(4)),{'f1':0,'f2':1,'f3':2},p,{'band saw':np.array([1.,0])})==r
    duplicate=obs+[o('same_frame_requery','f1','g1',None,[])]
    rd=reduce_region(duplicate,set(range(4)),{'f1':0,'f2':1,'f3':2},p,{'band saw':np.array([1.,0])})
    assert rd['effective_group_count']==3 and rd['effective_frame_count']==3 and abs(rd['clusters'][0]['share']-.5)<1e-12
    r0=reduce_region([],set(range(4)),{},p,{})
    assert r0['abstain_share'] is None and r0['predicted_name'] is None
    return {"complete_link_no_chaining":True,"incompatible_guard":True,"earliest_source_not_input_order":True,"frame_group_budget":True,"abstention_mass":True,"coverage_union":True,"empty_missing_not_abstention":True}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base-root',required=True);ap.add_argument('--source-manifest',required=True);ap.add_argument('--output',required=True)
    for key in ['owner','responses','support-manifest','query-plan','name-policy','calibration','withdrawal-review']:ap.add_argument('--'+key)
    ap.add_argument('--execution-plan',default=str(ROOT/'docs/SCENE_GRAPH_IMPROVEMENT_PROPOSAL.md'));args=ap.parse_args()
    if bool(args.name_policy)!=bool(args.calibration):ap.error('--name-policy and --calibration must be supplied together')
    base=Path(args.base_root).resolve();out=Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    started=datetime.now(timezone.utc).isoformat();t0=time.time()
    owner_path=Path(args.owner or base/'segmentation/min200/instance_labels.npy');responses_path=Path(args.responses or base/'targets/responses.json')
    support_path=Path(args.support_manifest or base/'prepared/support/support_manifest.json');query_path=Path(args.query_plan or base/'prepared/query_plan.json')
    source=json.loads(Path(args.source_manifest).read_text());replies=json.loads(responses_path.read_text());owner=np.load(owner_path)
    support=json.loads(support_path.read_text());query_plan=json.loads(query_path.read_text())
    if owner.ndim!=1 or owner.dtype.kind not in 'iu' or np.any(owner<0):raise ValueError('Invalid owner partition')
    regions={str(int(x)) for x in np.unique(owner) if int(x)>0};ledger=query_plan['all_region_ledger']
    if set(ledger)!=regions:raise ValueError('Query ledger must cover every positive owner region')
    if len(owner)!=support['source_row_count'] or support['owner_partition_sha256']!=json_sha(owner.tolist()):raise ValueError('Support/owner mismatch')
    if support['source_manifest_sha256']!=sha256_file(args.source_manifest):raise ValueError('Support/source mismatch')
    if query_plan['source']['sha256']!=sha256_file(args.source_manifest) or query_plan['partition']['sha256']!=sha256_file(owner_path):raise ValueError('Query plan source/owner mismatch')
    if replies.get('plan',{}).get('sha256')!=sha256_file(query_path):raise ValueError('Responses/query plan mismatch')
    planned=[x['target_uid'] for x in query_plan['requests']];observed=[x['target_uid'] for x in replies['observations']]
    if len(planned)!=len(set(planned)) or len(observed)!=len(set(observed)) or set(planned)!=set(observed):raise ValueError('Responses do not cover the frozen query plan')
    if any(str(o['region_id']) not in regions for o in replies['observations']):raise ValueError('Response outside region ledger')
    for rid in regions:
        if ledger[rid]['source_count']!=int(np.sum(owner==int(rid))):raise ValueError('Region ledger point-count mismatch')
    withdrawals=json.loads(Path(args.withdrawal_review).read_text()) if args.withdrawal_review else {'regions':{}}
    if set(withdrawals.get('regions',{}))-regions:raise ValueError('Review references absent region')
    from realsg.text_features import _text_manifest, TEXT_DIR
    spec,model_assets=_text_manifest()
    inputs={"responses":asset(responses_path),"source":asset(args.source_manifest),"owner":asset(owner_path),"support":asset(support_path),"query_plan":asset(query_path),
        "source_geometry":asset(source['source_geometry']['path']),"module":asset(ROOT/'scannet/script/realsg/name_consensus.py'),"worker":asset(__file__),"plan":asset(args.execution_plan),"model_assets":model_assets}
    prepolicy=json.loads(Path(args.name_policy).read_text()) if args.name_policy else initial_policy();pairs=frozen_pairs()
    inherited_calibration=json.loads(Path(args.calibration).read_text()) if args.calibration else None
    if inherited_calibration is not None:
        if inherited_calibration['policy']['sha256']!=sha256_file(args.name_policy):raise ValueError('Frozen calibration/policy mismatch')
        if prepolicy.get('cosine_enabled') and not isinstance(prepolicy.get('tau_auto'),(int,float)):raise ValueError('Frozen policy has no threshold')
        inputs.update(name_policy=asset(args.name_policy),calibration=asset(args.calibration))
    if args.withdrawal_review:inputs['withdrawal_review']=asset(args.withdrawal_review)
    save(out/'calibration_pairs.json',pairs);save(out/'policy_before_encoding.json',prepolicy)
    save(out/'preflight.json',{"started_utc":started,"argv":sys.argv,"cwd":os.getcwd(),"inputs":inputs,"calibration_pairs":asset(out/'calibration_pairs.json'),"policy":asset(out/'policy_before_encoding.json'),"environment":{"python":platform.python_version(),"numpy":np.__version__,"seed":"not stochastic sampling; model eval CPU"},"self_checks":self_checks()})
    if replies.get('GT_used') is not False or replies.get('holdout_opened') is not False:raise ValueError('GT/holdout contract')
    observations=[]
    for o in replies['observations']:
        o=dict(o);o['parsed_response']=parse_target_response(o.get('response'));observations.append(o)
    candidate_names=sorted({canonical_name(o['parsed_response']['canonical_name'],prepolicy) for o in observations if o['parsed_response']['protocol_valid'] and o['parsed_response'].get('canonical_name')})
    lexical_names=sorted({normalize_name(x[k]) for part in ['calibration','development_check'] for x in pairs[part] for k in ['a','b']})
    names=sorted(set(candidate_names+lexical_names))
    import torch
    torch.set_num_threads(2)
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(str(TEXT_DIR),device='cpu');raw=model.encode(names,convert_to_numpy=True,normalize_embeddings=False,show_progress_bar=False).astype(np.float32)
    norms=np.linalg.norm(raw,axis=1)
    if raw.shape!=(len(names),384) or not np.isfinite(raw).all() or np.any(norms<1e-8):raise ValueError('Invalid real SBERT embeddings')
    unit=raw/norms[:,None];vectors={s:v for s,v in zip(names,unit)}
    np.savez_compressed(out/'embedding_bundle.npz',names=np.asarray(names),raw_native_normalize_false=raw,l2_cosine=unit)
    similarity_spec={**spec,"dimension":384,"normalization":"explicit_L2_after_encode_normalize_false_for_cosine_only","preprocessing":"NFKC casefold whitespace edge punctuation and frozen orthographic aliases for scene candidates; calibration raw normalized lexical strings","space_id":"sbert_minilm384_v8_lexical_cosine:"+json_sha({"spec":spec,"aliases":prepolicy['orthographic_aliases'],"normalization":"L2"})}
    save(out/'embedding_provenance.json',{"feature_space":similarity_spec,"native_feature_space_unchanged":True,"assets":model_assets,"embeddings":asset(out/'embedding_bundle.npz'),"encoded_utc":datetime.now(timezone.utc).isoformat(),"raw_dimension":384,"model_training":False})
    for part in ['calibration','development_check']:
        for row in pairs[part]:
            row['cosine']=float(np.dot(vectors[row['a']],vectors[row['b']]))
    negatives=[x['cosine'] for x in pairs['calibration'] if not x['equivalent']]
    tau=float(prepolicy['tau_auto']) if inherited_calibration is not None and prepolicy.get('cosine_enabled') else float(np.nextafter(max(negatives),np.inf))
    enabled=bool(prepolicy.get('cosine_enabled')) if inherited_calibration is not None else tau<=1.
    policy=dict(prepolicy) if inherited_calibration is not None else {**prepolicy,'cosine_enabled':enabled,'tau_auto':tau if enabled else None,'calibration_pairs_sha256':sha256_file(out/'calibration_pairs.json')}
    summary={}
    from realsg.name_consensus import relation
    for part in ['calibration','development_check']:
        ps=pairs[part];pos=[x for x in ps if x['equivalent']];neg=[x for x in ps if not x['equivalent']]
        for x in ps:
            x['raw_accepted']=bool(enabled and x['cosine']>=tau)
            rel=relation(normalize_name(x['a']),normalize_name(x['b']),policy)
            x['guard_relation']=rel;x['guarded_accepted']=x['raw_accepted'] and rel not in ['parent_child','incompatible']
        summary[part]={"positive_pairs":len(pos),"negative_pairs":len(neg),"raw_true_positives":sum(x['raw_accepted'] for x in pos),"raw_false_positive_pairs":sum(x['raw_accepted'] for x in neg),"guarded_false_positive_pairs":sum(x['guarded_accepted'] for x in neg),"unguarded_negative_pairs":sum(x['guard_relation'] not in ['parent_child','incompatible'] for x in neg)}
    save(out/'policy.json',policy);save(out/'calibration.json',{"policy":asset(out/'policy.json'),"tau_auto":policy['tau_auto'],"cosine_enabled":enabled,"summary":summary,"scored_pairs":pairs,"inherited_calibration":inputs.get("calibration"),"threshold_refitted":inherited_calibration is None,"limitation":"Finite development lexical pairs, no general zero-error guarantee; inherited threshold is never retuned on the new scene"})
    byregion=defaultdict(list)
    for o in observations:byregion[str(o['region_id'])].append(o)
    order={str(f['frame_id']):i for i,f in enumerate(source['frames'])}
    results=[];alias_results=[]
    for rid in sorted(regions,key=int):
        members=set(np.flatnonzero(owner==int(rid)).tolist())
        for alias_only,target in [(False,results),(True,alias_results)]:
            r=reduce_region(byregion[rid],members,order,policy,vectors,alias_only=alias_only)
            r.update({"region_id":rid,"region_uid":ledger[rid]['region_uid'],"owner_sha256":inputs['owner']['sha256'],"source_count":len(members)})
            if withdrawals.get('regions',{}).get(rid,{}).get('action')=='withdraw':
                r['previous_review_withdrawal']=True;r['reliable_name']=None;r['review_status']='explicit_review_withdrawal_requires_new_review'
            target.append(r)
    if len(results)!=len(regions) or len(observations)!=len(planned):raise ValueError('Incomplete dynamic region/observation coverage')
    for x in [inputs['responses'],inputs['owner'],inputs['source_geometry']]:
        if sha256_file(x['path'])!=x['sha256']:raise ValueError('Frozen baseline changed')
    totalpairs=[p for r in results for p in r['pair_scores']]
    merged=[r for r in results if any(len(c['canonical_names'])>1 for c in r['clusters'])]
    summaryout={"regions":len(results),"responses":len(observations),"predicted":sum(r['predicted_name'] is not None for r in results),"reliable":sum(r['reliable_name'] is not None for r in results),"evidence_statuses":dict(Counter(r['name_evidence_status'] for r in results)),"cosine_merged_regions":len(merged),"cosine_accepted_edges":sum(p['accepted_edge'] for p in totalpairs),"alias_only_predicted":sum(r['predicted_name'] is not None for r in alias_results),"alias_only_reliable":sum(r['reliable_name'] is not None for r in alias_results),"raw_unchanged":True,"owner_unchanged":True,"geometry_unchanged":True}
    common={"schema":"realsg_v8_name_consensus_v1","inputs":inputs,"policy":asset(out/'policy.json'),"embeddings":asset(out/'embedding_bundle.npz'),"calibration":asset(out/'calibration.json'),"GT_used":False,"holdout_opened":False,"geometry_modified":False,"ownership_modified":False}
    save(out/'alias_only.json',{**common,"mode":"orthographic_alias_only","regions":alias_results})
    save(out/'consensus.json',{**common,"mode":"calibrated_complete_link","summary":summaryout,"regions":results})
    save(out/'completion.json',{"started_utc":started,"finished_utc":datetime.now(timezone.utc).isoformat(),"elapsed_s":time.time()-t0,"exit_code":0,"inputs":inputs,"outputs":[asset(p) for p in sorted(out.iterdir()) if p.is_file()],"summary":summaryout})
    print(json.dumps({"output":str(out),"summary":summaryout,"calibration":summary,"tau_auto":policy['tau_auto']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
