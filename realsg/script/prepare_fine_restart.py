#!/usr/bin/env python3
"""Plan or prepare a fine-stage restart; never launch a scene or call GPT."""
from __future__ import annotations
import argparse,json,shutil,sys,tempfile
sys.dont_write_bytecode = True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'realsg/script'))
from realsg.run_lock import acquire_build_lock
from realsg.stage_evidence import asset
from realsg.frontend_contract import json_sha
from realsg.gpt_vision import atomic_json

PHASES=('seeds','match','review','point_grow','point_review','export')
FILES={
 'seeds':{'seeds','seed_tables.json'},
 'match':{'match_restart.json','parent_assignments','joint_evidence','assignment_drafts.json','matching_audit.json'},
 'review':{'review','assignments.json'},
 'point_grow':{'point_growth','point_growth_draft.npz','point_growth_audit.json','mask_assignment_receipt.json'},
 'point_review':{'point_review','reviewed','completed_point_owner.npz'},
 'export':{'reconciled','structure_reconciliation.json','retained','retained_coarse','retained_coarse_objects','outdoor_exclusion.json',
   'final_support','visual_features','fine_owner.npy','completion.json','hierarchy.json','hierarchy.npz',
   'instance_cloud_fine.ply','topology_map_fine.json','features.json','semantics.json','observations.json','semantic_manifest.json'},
}


def plan_restart(build,phase):
    build=Path(build).resolve(strict=True);hier=build/'hierarchy'
    if phase not in PHASES:raise ValueError('Unknown restart stage')
    from realsg.cache_contract import verify_completed_outputs
    required='seeds' if phase in {'seeds','match'} else PHASES[PHASES.index(phase)-1]
    proof=hier/(required+'_completion.json')
    if phase!='seeds':
        if not proof.is_file():raise ValueError('Completed preceding stage required: '+required)
        record=json.loads(proof.read_text())
        if record.get('status')!='complete':raise ValueError('Incomplete preceding stage: '+required)
        verify_completed_outputs(record)
    paths=[]
    for current in PHASES[PHASES.index(phase):]:
        names=FILES[current]|{current+'_binding.json',current+'_completion.json','runtime_'+current}
        paths.extend(hier/name for name in names if (hier/name).exists())
        for suffix in ('.json','_failure.json','_preflight.json','.stdout.log','.stderr.log'):
            p=build/'execution'/('fine_'+current+suffix)
            if p.exists():paths.append(p)
    for name in ('relations','completion.json'):
        if (build/name).exists():paths.append(build/name)
    paths.extend(p for p in (build/'execution').glob('scene_relations*') if p.is_file())
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(build):
            raise ValueError('Unsafe restart target: '+str(path))
    return build,sorted(set(paths))


def retain_scalar_match(build, apply=False):
    """Explicit upgrade of an interrupted original joint match. No re-signing of outputs."""
    from realsg.frontend_contract import json_sha
    from realsg.cache_contract import verify_completed_outputs
    build = Path(build).resolve(strict=True)
    root = build/'hierarchy'
    source, target = root/'match_binding.json', root/'match_restart.json'
    with acquire_build_lock(build):
        if (not source.is_file() or source.is_symlink() or target.exists() or target.is_symlink()
                or (root/'match_completion.json').exists() or (root/'review_binding.json').exists()
                or (build/'execution/fine_match.json').exists() or root.is_symlink()):
            raise ValueError('Expected an interrupted, unconverted match before review')
        previous = json.loads(source.read_text())
        inputs = previous['inputs']
        from realsg.segmast3r_adapter import scalar_restart_options
        if json_sha(inputs) != previous['key']:
            raise ValueError('Invalid interrupted match binding')
        options = scalar_restart_options(inputs)
        if options and (any((root/'parent_assignments').glob('*.json'))
                        or any((root/'joint_evidence').glob('*/appearance.json'))):
            raise ValueError('Calibrated scalar import requires an interrupted pair pass')
        seeds = json.loads((root/'seeds_completion.json').read_text())
        if seeds.get('status') != 'complete':
            raise ValueError('Incomplete seeds')
        verify_completed_outputs(seeds)
        if inputs['upstream'] != [asset(root/f) for f in ('inventory.json','seed_tables.json')]:
            raise ValueError('Seed inputs changed')
        result = dict(action='retained' if apply else 'plan', prior_key=previous['key'], plan=options,
                      pair_receipts=sum(1 for _ in (root/'pair_features').glob('*.json')),
                      parent_receipts=sum(1 for _ in (root/'parent_assignments').glob('*.json')))
        if apply:
            source.rename(target)
        return result


def prepare(build,phase,apply=False,archive_parent=None):
    build=Path(build).resolve(strict=True)
    lock=acquire_build_lock(build)
    try:
        build,paths=plan_restart(build,phase)
        result={'stage':phase,'build':str(build),'action':'prepared' if apply else 'plan',
            'preserved':['source/AMG/coarse data','pair_features','paid replies in restart archive']+
                (['fine seeds'] if phase!='seeds' else []),
            'invalidate':[str(p.relative_to(build)) for p in paths],'scene_started':False}
        if not apply:return result
        base=(Path(archive_parent).expanduser().resolve() if archive_parent else
              Path('/home/lewisliu/datasets/research_records/fine_restarts'))
        base.mkdir(exist_ok=True,parents=True)
        archive=Path(tempfile.mkdtemp(prefix=build.parents[1].name+'_'+phase+'_',dir=base))
        atomic_json(archive/'plan.json',result)
        moved=[];replay_destination=None;replay_staging=None
        try:
            for source in paths:
                target=archive/source.relative_to(build);target.parent.mkdir(exist_ok=True,parents=True)
                shutil.move(str(source),str(target));moved.append((source,target))
            if phase=='seeds':
                archived_hierarchy=archive/'hierarchy'
                archived_attempts=archived_hierarchy/'seeds'/'attempts'
                archived_binding=archived_hierarchy/'seeds'/'prior_binding.json'
                if not archived_binding.is_file():
                    archived_binding=archived_hierarchy/'seeds_binding.json'
                if archived_binding.is_file() and archived_attempts.is_dir():
                    binding=json.loads(archived_binding.read_text())
                    if (binding.get('key')!=json_sha(binding.get('inputs'))
                            or not isinstance(binding.get('inputs'),dict)):
                        raise ValueError('Archived seed replay binding is invalid')
                    for item in archived_attempts.rglob('*'):
                        if item.is_symlink():
                            raise ValueError('Symbolic seed replay asset; preserving archive without replay')
                    hierarchy=build/'hierarchy'
                    replay_destination=hierarchy/'seeds'
                    if replay_destination.exists() or replay_destination.is_symlink():
                        raise FileExistsError('Seed replay destination already exists')
                    replay_staging=Path(tempfile.mkdtemp(prefix='.seeds-replay-',dir=hierarchy))
                    shutil.copytree(archived_attempts,replay_staging/'attempts')
                    atomic_json(replay_staging/'prior_binding.json',binding)
                    replay_staging.rename(replay_destination)
                    replay_staging=None
                    request_count=sum(1 for _ in (replay_destination/'attempts').rglob('request.json'))
                    response_count=sum(1 for _ in (replay_destination/'attempts').rglob('response.json'))
                    call_count=sum(1 for _ in (replay_destination/'attempts').rglob('calls/*.json'))
                    result['seed_replay']={'binding_key':binding['key'],
                        'request_directories':request_count,'completed_responses':response_count,
                        'call_receipts':call_count,'path':str(replay_destination)}
        except BaseException:
            if replay_staging is not None and replay_staging.exists():
                shutil.rmtree(replay_staging)
            if replay_destination is not None and replay_destination.exists():
                shutil.rmtree(replay_destination)
            for source,target in reversed(moved):
                source.parent.mkdir(exist_ok=True,parents=True);shutil.move(str(target),str(source))
            raise
        result['archive']=str(archive)
        atomic_json(archive/'plan.json',result)
        atomic_json(archive/'prepared.json',result)
        return result
    finally:lock.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',required=True);parser.add_argument('--from-stage',choices=PHASES,required=True)
    parser.add_argument('--apply',action='store_true',help='Archive affected derivatives; default only prints the plan')
    parser.add_argument('--retain-scalar-match', action='store_true',
        help='Retain scalar joint match receipts for validation. Calibrated runs require an unfinished pair pass.')
    args=parser.parse_args()
    if args.retain_scalar_match and args.from_stage != 'match':
        parser.error('--retain-scalar-match requires --from-stage match')
    result = retain_scalar_match(args.build, args.apply) if args.retain_scalar_match else prepare(args.build,args.from_stage,args.apply)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
