"""Migrate device prefetch API signature to CUDA13 without changing target device or stream."""
import datetime,hashlib,json,os,subprocess
from pathlib import Path
WORK=Path(__file__).resolve().parent;BASE=Path('/home/lewisliu/baselines/openyolo3d_runtime_v1');SERVICE=WORK/'six_scene_runtime/openyolo_cuda13_prefetch_recovery'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 SERVICE.mkdir();prior=WORK/'six_scene_runtime/openyolo_explicit_thrust_recovery';assert (prior/'service.exit').read_text().strip()=='1'
 assert 'cudaMemLocation' in (prior/'build.log').read_text()
 p=BASE/'MinkowskiEngine/src/3rdparty/concurrent_unordered_map.cuh';t=p.read_text();before=sha(p)
 old='        CUDA_TRY(\n          cudaMemPrefetchAsync(m_hashtbl_values, m_capacity * sizeof(value_type), dev_id, stream));'
 new='''#if CUDART_VERSION >= 13000
        cudaMemLocation location{cudaMemLocationTypeDevice, dev_id};
        CUDA_TRY(cudaMemPrefetchAsync(m_hashtbl_values, m_capacity * sizeof(value_type), location, 0, stream));
#else
        CUDA_TRY(cudaMemPrefetchAsync(m_hashtbl_values, m_capacity * sizeof(value_type), dev_id, stream));
#endif'''
 assert t.count(old)==1;p.write_text(t.replace(old,new))
 (SERVICE/'declaration.json').write_text(json.dumps(dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  prior_log_sha256=sha(prior/'build.log'),path=str(p),before_sha256=before,after_sha256=sha(p),before=old,after=new,
  official_signature_source='/usr/local/cuda/include/cuda_runtime_api.h:7152',same_memory_device_and_stream=True,sparse_math_unchanged=True,production_unchanged=True,training=False),indent=2)+'\n')
 envroot=BASE/'env';env=dict(os.environ,PATH=str(envroot/'bin')+':/home/lewisliu/baselines/esam-env/bin:/usr/local/cuda/bin:'+os.environ['PATH'],CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='12.0',MAX_JOBS='2',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
 state=dict(state='building_CUDA13_prefetch_signature',pid=os.getpid(),training=False);(SERVICE/'service.pid').write_text(str(os.getpid())+'\n');(SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n')
 with (SERVICE/'build.log').open('x') as log:p=subprocess.run([str(envroot/'bin/python'),'setup.py','install','--force_cuda','--blas=openblas'],cwd=BASE/'MinkowskiEngine',env=env,stdout=log,stderr=subprocess.STDOUT)
 state.update(state='CUDA_dependency_built' if p.returncode==0 else 'failed_preserved',exit_code=p.returncode,updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());(SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n');(SERVICE/'service.exit').write_text(str(p.returncode)+'\n');print(json.dumps(state))
if __name__=='__main__':main()
