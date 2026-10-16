"""Add missing explicit Thrust execution-policy header exposed by CUDA13, no math change."""
import datetime,hashlib,json,os,subprocess
from pathlib import Path
WORK=Path(__file__).resolve().parent;BASE=Path('/home/lewisliu/baselines/openyolo3d_runtime_v1')
SERVICE=WORK/'six_scene_runtime/openyolo_thrust_policy_recovery'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 SERVICE.mkdir();prior=WORK/'six_scene_runtime/openyolo_cuda13_header_recovery'
 assert (prior/'service.exit').read_text().strip()=='1' and 'thrust' in (prior/'build.log').read_text()
 p=BASE/'MinkowskiEngine/src/3rdparty/concurrent_unordered_map.cuh';before=sha(p);t=p.read_text();assert 'thrust::device' in t and '#include <thrust/execution_policy.h>' not in t
 p.write_text('#include <thrust/execution_policy.h>\n'+t)
 (SERVICE/'declaration.json').write_text(json.dumps(dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  cause='CUDA13 no longer transitively exposes thrust::device; add its official declaration header',path=str(p),before_sha256=before,after_sha256=sha(p),
  prior_log_sha256=sha(prior/'build.log'),sparse_math_unchanged=True,production_unchanged=True,training=False),indent=2)+'\n')
 envroot=BASE/'env';py=str(envroot/'bin/python');env=dict(os.environ,PATH=str(envroot/'bin')+':/home/lewisliu/baselines/esam-env/bin:/usr/local/cuda/bin:'+os.environ['PATH'],
 CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='12.0',MAX_JOBS='2',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
 state=dict(state='building_with_explicit_Thrust_policy_header',pid=os.getpid(),training=False);(SERVICE/'service.pid').write_text(str(os.getpid())+'\n');(SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n')
 with (SERVICE/'build.log').open('x') as log:p=subprocess.run([py,'setup.py','install','--force_cuda','--blas=openblas'],cwd=BASE/'MinkowskiEngine',env=env,stdout=log,stderr=subprocess.STDOUT)
 state.update(state='CUDA_dependency_built' if p.returncode==0 else 'failed_preserved',exit_code=p.returncode,updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n');(SERVICE/'service.exit').write_text(str(p.returncode)+'\n');print(json.dumps(state))
if __name__=='__main__':main()
