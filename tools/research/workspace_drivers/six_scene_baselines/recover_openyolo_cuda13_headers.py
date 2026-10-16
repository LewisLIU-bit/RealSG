"""Compatibility-only recovery for removed Thrust traits and vendored NVTX namespace collision."""
import datetime,hashlib,json,os,subprocess
from pathlib import Path
WORK=Path(__file__).resolve().parent
SERVICE=WORK/'six_scene_runtime/openyolo_cuda13_header_recovery'
BASE=Path('/home/lewisliu/baselines/openyolo3d_runtime_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 SERVICE.mkdir();prior=WORK/'six_scene_runtime/openyolo_isolated_runtime_v1'
 assert (prior/'service.exit').read_text().strip()=='1'
 log=(prior/'official_Minkowski_CUDA.log').read_text();assert 'thrust' in log and 'unary_function' in log and 'nvtx3::domain' in log
 source=BASE/'MinkowskiEngine';changes=[]
 p=source/'src/coordinate_map_functors.cuh';text=p.read_text()
 before='struct find_coordinate\n    : public thrust::unary_function<uint32_t,\n                                    thrust::pair<uint32_t, uint32_t>> {'
 after='struct find_coordinate {\n  using argument_type = uint32_t;\n  using result_type = thrust::pair<uint32_t, uint32_t>;'
 assert text.count(before)==1
 changes.append(dict(path=str(p),before_sha256=sha(p),before=before,after=after));p.write_text(text.replace(before,after));changes[-1]['after_sha256']=sha(p)
 for name in ['nvtx3.hpp','ranges.hpp']:
  p=source/'src/3rdparty/cudf/detail/nvtx'/name;text=p.read_text()
  new=text.replace('namespace nvtx3','namespace eviscene_me_nvtx3').replace('nvtx3::','eviscene_me_nvtx3::').replace('NVTX3_','EVISCENE_ME_NVTX3_')
  assert new!=text
  changes.append(dict(path=str(p),before_sha256=sha(p),change='Isolate only vendored NVTX profiling namespace and macro names from CUDA13/PyTorch system NVTX'));p.write_text(new);changes[-1]['after_sha256']=sha(p)
 declaration=dict(schema='eviscene.CUDA13_header_compatibility.v1',created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  prior_build_log_sha256=sha(prior/'official_Minkowski_CUDA.log'),changes=changes,source_architecture_or_sparse_math_changed=False,
  production_or_ESAM_environment_changed=False,training=False,AP_claimed=False)
 (SERVICE/'declaration.json').write_text(json.dumps(declaration,indent=2)+'\n')
 envroot=BASE/'env';py=str(envroot/'bin/python');env=dict(os.environ,PATH=str(envroot/'bin')+':/home/lewisliu/baselines/esam-env/bin:/usr/local/cuda/bin:'+os.environ['PATH'],
  CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='12.0',MAX_JOBS='2',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
 state=dict(state='compiling_header_compatibility_recovery',pid=os.getpid(),training=False)
 (SERVICE/'service.pid').write_text(str(os.getpid())+'\n');(SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n')
 with (SERVICE/'build.log').open('x') as log:p=subprocess.run([py,'setup.py','install','--force_cuda','--blas=openblas'],cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
 (SERVICE/'service.exit').write_text(str(p.returncode)+'\n');state.update(state='CUDA_dependency_built' if p.returncode==0 else 'failed_preserved',exit_code=p.returncode,
  updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());(SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))
if __name__=='__main__':main()
