"""Audit all Thrust algorithm usages and add explicit public headers, preserving math."""
import datetime,hashlib,json,os,re,subprocess
from pathlib import Path
WORK=Path(__file__).resolve().parent;BASE=Path('/home/lewisliu/baselines/openyolo3d_runtime_v1');SERVICE=WORK/'six_scene_runtime/openyolo_explicit_thrust_recovery'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 SERVICE.mkdir();prior=WORK/'six_scene_runtime/openyolo_thrust_policy_recovery';assert (prior/'service.exit').read_text().strip()=='1'
 text=(prior/'build.log').read_text();assert 'has no member "remove_if"' in text and 'has no member "unique"' in text
 groups={
  'remove.h':['remove','remove_if','remove_copy','remove_copy_if'], 'unique.h':['unique','unique_by_key','unique_copy','unique_count'],
  'sort.h':['sort','stable_sort','sort_by_key','stable_sort_by_key'], 'copy.h':['copy','copy_if','copy_n'],
  'count.h':['count','count_if'], 'reduce.h':['reduce','reduce_by_key','transform_reduce'], 'scan.h':['exclusive_scan','inclusive_scan','exclusive_scan_by_key'],
  'sequence.h':['sequence'], 'gather.h':['gather','gather_if'], 'transform.h':['transform','transform_if'],
  'binary_search.h':['lower_bound','upper_bound','binary_search'], 'set_operations.h':['set_difference','set_intersection','set_union'],
  'execution_policy.h':['device','host','seq'], 'fill.h':['fill','fill_n']}
 changes=[]
 for path in sorted((BASE/'MinkowskiEngine/src').rglob('*')):
  if not path.is_file() or path.suffix not in ['.cu','.cuh','.h','.hpp','.cpp']:continue
  value=path.read_text();headers=[]
  for header,symbols in groups.items():
   if any(re.search(r'\bthrust::'+s+r'\b',value) for s in symbols) and '<thrust/'+header+'>' not in value:headers.append(header)
  if headers:
   before=sha(path);path.write_text(''.join('#include <thrust/'+h+'>\n' for h in headers)+value)
   changes.append(dict(path=str(path),headers=headers,before_sha256=before,after_sha256=sha(path)))
 assert changes
 (SERVICE/'declaration.json').write_text(json.dumps(dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  prior_log_sha256=sha(prior/'build.log'),changes=changes,reason='CUDA13 Thrust no longer supplies algorithm declarations by unrelated transitive includes',
  sparse_math_or_weights_changed=False,production_unchanged=True,training=False),indent=2)+'\n')
 envroot=BASE/'env';env=dict(os.environ,PATH=str(envroot/'bin')+':/home/lewisliu/baselines/esam-env/bin:/usr/local/cuda/bin:'+os.environ['PATH'],
 CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='12.0',MAX_JOBS='2',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
 state=dict(state='building_with_all_explicit_Thrust_headers',pid=os.getpid(),training=False)
 (SERVICE/'service.pid').write_text(str(os.getpid())+'\n');(SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n')
 with (SERVICE/'build.log').open('x') as log:p=subprocess.run([str(envroot/'bin/python'),'setup.py','install','--force_cuda','--blas=openblas'],cwd=BASE/'MinkowskiEngine',env=env,stdout=log,stderr=subprocess.STDOUT)
 state.update(state='CUDA_dependency_built' if p.returncode==0 else 'failed_preserved',exit_code=p.returncode,updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n');(SERVICE/'service.exit').write_text(str(p.returncode)+'\n');print(json.dumps(state))
if __name__=='__main__':main()
