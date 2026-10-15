"""Bounded recovery of failed native MaskClustering float-depth projections."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import traceback

WORK = Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin/v20_work')
spec = importlib.util.spec_from_file_location('frozen_mc_v1', WORK / 'run_maskclustering_six.py')
v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
OUT = WORK / 'six_scene_runtime/maskclustering_depth_recovery_v2'


def main():
    lock = (OUT / 'service.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (OUT / 'frozen_spec.json').exists(), 'Declared recovery already exists; inspect its status'
    assert (v1.SERVICE / 'service.exit').read_text().strip() == '1'
    old = json.loads((v1.SERVICE / 'service_status.json').read_text())
    prior_spec = json.loads((v1.SERVICE / 'service_spec.json').read_text())
    audit_path = OUT / 'depth_audit.json'
    audit = json.loads(audit_path.read_text())
    assert audit['complete'] and audit['native_DEPTH_TRUNC'] == 20
    assert audit['frozen_worker_sha256'] == v1.sha(WORK / 'run_maskclustering_six.py') == prior_spec['worker_sha256']
    sources = {str(p.relative_to(v1.SOURCE)): v1.sha(p) for p in sorted(v1.SOURCE.rglob('*.py'))}
    assert sources == prior_spec['sources']
    replacement_from = "            return (cv2.imread(str(jobs[frame_id]['depth']), cv2.IMREAD_UNCHANGED) / scale).astype(np.float32)"
    replacement_to = "\n".join([
        "            from utils.mask_backprojection import DEPTH_TRUNC",
        "            depth = (cv2.imread(str(jobs[frame_id]['depth']), cv2.IMREAD_UNCHANGED) / scale).astype(np.float32)",
        "            return np.where((depth > 0) & (depth < DEPTH_TRUNC), depth, 0).astype(np.float32)"])
    original = (WORK / 'run_maskclustering_six.py').read_text()
    assert original.count(replacement_from) == 1
    assert original.count("SERVICE = WORK / 'six_scene_runtime/maskclustering_native_graph_v1'") == 1
    fixed = original.replace(replacement_from, replacement_to).replace(
        "SERVICE = WORK / 'six_scene_runtime/maskclustering_native_graph_v1'",
        "SERVICE = WORK / 'six_scene_runtime/maskclustering_depth_recovery_v2'")
    worker = OUT / 'fixed_worker.py'
    worker.write_text(fixed)
    compile(fixed, str(worker), 'exec')
    reuse, pending = [], []
    old_rows = {r['scene']: r for r in old['scenes']}
    for row in audit['rows']:
        scene = row['scene']
        assert row['cache_index_sha256'] == v1.sha(v1.cache_index(scene)) == prior_spec['indexes'][scene]
        if row['all_depth_arrays_unchanged_by_gate']:
            saved = v1.SERVICE / scene
            assert old_rows[scene]['state'] == 'complete'
            assert (saved / 'construction.exit').read_text().strip() == (saved / 'evaluation.exit').read_text().strip() == '0'
            ev = json.loads((saved / 'evaluation.json').read_text())
            completion = json.loads((saved / 'construction_completion.json').read_text())
            assert v1.sha(saved / 'evaluation.json') == old_rows[scene]['evaluation_sha256']
            assert v1.sha(completion['output']) == completion['output_sha256'] == ev['prediction_sha256']
            reuse.append(dict(scene=scene, state='complete_reused_identical_depth_arrays', metrics=ev['metrics'], predictions=ev['predictions'],
                evaluation_path=str(saved / 'evaluation.json'), evaluation_sha256=v1.sha(saved / 'evaluation.json'),
                construction_completion_sha256=v1.sha(saved / 'construction_completion.json')))
        else:
            assert old_rows[scene]['state'] == 'failed_preserved_no_retry'
            pending.append(scene)
    v1.save(OUT / 'frozen_spec.json', dict(schema='eviscene.maskclustering_depth_recovery.v2', created_at_utc=v1.now(),
        worker_sha256=v1.sha(worker), supervisor_sha256=v1.sha(__file__), original_worker_sha256=v1.sha(WORK/'run_maskclustering_six.py'),
        audit_sha256=v1.sha(audit_path), original_spec_sha256=v1.sha(v1.SERVICE/'service_spec.json'), original_source_files=sources,
        reused=reuse, recover=pending, uniform_adapter_change={'before': replacement_from, 'after': replacement_to},
        native_geometric_thresholds_unchanged=True, input_bytes_modified=False, GT_in_construction=False,
        API_calls=0, frontend_model_calls=0, training=False, full_official_paper_reproduction=False))
    state = dict(state='running', pid=os.getpid(), scenes=reuse, started_at_utc=v1.now())
    (OUT / 'service.pid').write_text(str(os.getpid())+'\n')
    def status():
        state['updated_at_utc'] = v1.now(); v1.save(OUT / 'service_status.json', state)
    status()
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    try:
        for scene in pending:
            out = OUT / scene; out.mkdir()
            row = dict(scene=scene, state='waiting_for_GPU'); state['scenes'].append(row); status()
            with Path('/home/lewisliu/.cache/partaware-sg/gpu.lock').open('a+') as gpu:
                fcntl.flock(gpu, fcntl.LOCK_EX)
                row['state'] = 'native_graph_inference_with_uniform_depth_gate'; status()
                with (out / 'construction.log').open('x') as log:
                    result = subprocess.run([v1.PY, str(worker), '--build', scene], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
            (out / 'construction.exit').write_text(str(result.returncode)+'\n')
            if result.returncode:
                row.update(state='failed_preserved_stop', exit_code=result.returncode); status(); continue
            row['state'] = 'independent_evaluation'; status()
            with (out / 'evaluation.log').open('x') as log:
                result = subprocess.run([v1.EVAL_PY, str(worker), '--evaluate', scene], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
            (out / 'evaluation.exit').write_text(str(result.returncode)+'\n')
            if result.returncode:
                row.update(state='evaluation_failed_preserved', exit_code=result.returncode)
            else:
                ev = json.loads((out / 'evaluation.json').read_text())
                row.update(state='complete', metrics=ev['metrics'], predictions=ev['predictions'], evaluation_path=str(out/'evaluation.json'), evaluation_sha256=v1.sha(out/'evaluation.json'))
            status()
        assert sources == {str(p.relative_to(v1.SOURCE)): v1.sha(p) for p in sorted(v1.SOURCE.rglob('*.py'))}
        assert v1.sha(worker) == json.loads((OUT/'frozen_spec.json').read_text())['worker_sha256']
        complete = len(state['scenes']) == 6 and all(r['state'].startswith('complete') for r in state['scenes'])
        state['state'] = 'complete' if complete else 'completed_with_failures'
        if complete:
            for name, selected in [('scannet',v1.SCANS), ('hypersim',v1.HYPERSIM), ('six_scene_composite',v1.SCENES)]:
                state[name+'_mean'] = {m: sum(r['metrics'][m] for r in state['scenes'] if r['scene'] in selected)/len(selected) for m in ['AP25','AP50','AP']}
        state.update(official_source_unchanged=True, full_official_paper_reproduction=False, API_calls=0, frontend_model_calls=0, training=False)
    except Exception as exc:
        state.update(state='failed_preserved', failure=dict(type=type(exc).__name__, message=str(exc)))
        (OUT/'traceback.log').write_text(traceback.format_exc())
    finally:
        status(); (OUT/'service.exit').write_text('0\n' if state['state']=='complete' else '1\n')
    return 0 if state['state']=='complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
