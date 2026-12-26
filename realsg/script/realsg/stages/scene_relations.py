#!/usr/bin/env python3
"""Final-node relation stage, also usable on an existing build without rebuilding nodes."""
import argparse
import json
from pathlib import Path
import sys
import time
from dataclasses import replace

SCRIPT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SCRIPT))
from realsg.scene_relations import (POLICY,read,load_scene,summarize_nodes,estimate_up,
    measure_relations,plan_batches,merge_support_edges,export_relations)
from realsg.relation_review import Budget,render_batch,review_batch
from realsg.gpt_vision import Settings,atomic_json
from realsg.frontend_contract import json_sha
from realsg.stage_evidence import asset,nested_assets


def runtime_budget(build,policy):
    elapsed=0.
    for p in (Path(build)/'execution').glob('*.json'):
        # Failure markers can be left empty when a worker is interrupted while
        # publishing the receipt. They do not contribute runtime budget, so a
        # malformed unrelated marker must not block this stage's resume.
        try:
            d=read(p)
        except (OSError,json.JSONDecodeError):
            continue
        if (isinstance(d,dict) and p.stem!='scene_relations'
                and d.get('exit_code')==0 and isinstance(d.get('binding'),dict)):
            elapsed+=float(d.get('elapsed_s',0))
    return min(policy['max_seconds'],elapsed*policy['runtime_fraction'])


def run(build,out,gpt_config,*,plan_only=False,max_calls=None):
    build=Path(build).resolve(strict=True);out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    policy={**POLICY}
    if max_calls is not None:
        if not 0<=max_calls<=policy['max_dispatches']:raise ValueError('Invalid maximum calls')
        policy['max_dispatches']=max_calls
    budget=Budget(out,runtime_budget(build,policy),policy['max_dispatches'])
    try:
        scene=load_scene(build)
        settings=replace(Settings.load(gpt_config),max_output_tokens=8192)
        binding={'inputs':scene['inputs'],'policy':policy,'model':settings.public(),
                 'implementation':[asset(SCRIPT/'realsg'/f) for f in
                    ('scene_relations.py','relation_review.py','stages/scene_relations.py')]}
        expected={'key':json_sha(binding),'inputs':binding}
        path=out/'binding.json'
        if path.exists() and (out/'completion.json').exists():
            from realsg.cache_contract import completed_reuse,verify_data_assets,verify_completed_outputs
            previous=read(path);completion=read(out/'completion.json')
            if (previous.get('key')!=json_sha(previous.get('inputs'))
                    or completion.get('binding_key')!=previous['key'] or completion.get('status')!='complete'):
                raise ValueError('Invalid completed relation cache')
            if completed_reuse(previous['inputs'],binding):
                verify_data_assets(binding);verify_completed_outputs(completion)
                print(json.dumps({'stage':'scene_relations','status':'reused_verified','source_is_provenance':True}),flush=True)
                return read(out/'summary.json')
        if path.exists() and read(path)!=expected:raise ValueError('Relation inputs changed; use fresh output')
        atomic_json(path,expected)
        if (out/'completion.json').exists():
            nested_assets(read(out/'completion.json')['outputs'])
            print(json.dumps({'stage':'scene_relations','status':'reused_verified'}),flush=True);return read(out/'summary.json')
        started=time.monotonic();nodes=summarize_nodes(scene,policy)
        up,gravity=estimate_up(scene,nodes)
        edges,candidates=measure_relations(nodes,up,policy)
        batches,planning=plan_batches(scene,nodes,candidates,policy)
        atomic_json(out/'plan.json',{'policy':policy,'gravity':gravity,'batches':batches,**planning})
        print(json.dumps({'stage':'scene_relations','status':'planned','coarse_nodes':len(scene['graphs']['coarse']['object_nodes']['nodes']),
                          'fine_nodes':len(scene['graphs']['fine']['object_nodes']['nodes']),**{k:v for k,v in planning.items() if not isinstance(v,(list,dict))},
                          'budget_seconds':budget.limit_seconds,'non_api_preparation_s':time.monotonic()-started}),flush=True)
        if plan_only:return planning
        decisions=[]
        for n,batch in enumerate(batches):
            folder=out/'review'/str(n)
            cached=(folder/'call.json').exists() or (folder/'response.json').exists()
            if not cached and (budget.remaining()<20 or len(budget.state['dispatches'])>=policy['max_dispatches']):break
            images,views=render_batch(scene,batch,folder/'images',policy)
            decisions+=review_batch(settings,batch,images,views,folder,budget)
            budget.save()
            print(json.dumps({'stage':'scene_relations','status':'review','completed_batches':n+1,'total_batches':len(batches),
                              'percent':round(100*(n+1)/max(1,len(batches)),1),'actual_calls':len(budget.state['dispatches'])}),flush=True)
        edges,conflicts=merge_support_edges(edges,candidates,decisions,nodes,up)
        bundle=export_relations(scene,out,nodes,up,gravity,edges,
            {'planning':planning,'decisions':decisions,'conflicts':conflicts,'budget':budget.state})
        budget.save()
        from collections import Counter
        summary={'schema':POLICY['schema'],'edges':len(edges),'predicates':dict(Counter(p for e in edges.values() for p in e['relations'])),
                 'coarse_edges':sum(e['source_id'].startswith('coarse:') and e['target_id'].startswith('coarse:') for e in edges.values()),
                 'fine_edges':sum(e['source_id'].startswith('fine:') and e['target_id'].startswith('fine:') for e in edges.values()),
                 'cross_level_edges':sum(e['source_id'].split(':')[0]!=e['target_id'].split(':')[0] for e in edges.values()),
                 'actual_calls':len(budget.state['dispatches']),'budget':budget.state,
                 'reviewed_pairs':len(decisions),'accepted_placement_pairs':sum('rests_on' in e['relations'] for e in edges.values()),
                 'conflicts':len(conflicts),'quality_independently_accepted':False}
        atomic_json(out/'summary.json',summary)
        outputs=[asset(out/f) for f in ('scene_relations.json','topology_map_coarse.json','topology_map_fine.json',
                                      'topology_map_coarse_objects.json','audit.json','summary.json','plan.json')]
        atomic_json(out/'completion.json',{'status':'complete','binding_key':expected['key'],'outputs':outputs})
        print(json.dumps(summary),flush=True)
        return summary
    finally:
        budget.save();lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',required=True);p.add_argument('--output')
    p.add_argument('--gpt-config',required=True);p.add_argument('--plan-only',action='store_true')
    p.add_argument('--max-calls',type=int)
    p.add_argument('--product-output',help='Publish a complete NEW product after relations finish')
    a=p.parse_args();run(a.build,a.output or Path(a.build)/'relations',a.gpt_config,
                         plan_only=a.plan_only,max_calls=a.max_calls)
    if a.product_output:
        if a.plan_only:p.error('--product-output cannot be used with --plan-only')
        from realsg.product_bundle import build_product_bundle
        build=Path(a.build).resolve(strict=True)
        result=build_product_bundle(build,build/'final_object_refinement/native',
            build.parent/'input/capture_manifest.json',a.product_output,
            relations_dir=a.output or build/'relations')
        print(json.dumps({'product':str(Path(a.product_output).resolve()),'status':result['status']}),flush=True)


if __name__=='__main__':main()
