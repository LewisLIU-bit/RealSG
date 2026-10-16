"""Expose CUDA13 public CCCL headers to the host compiler; finish both native extensions."""
import datetime,json,os,subprocess
from pathlib import Path
WORK=Path(__file__).resolve().parent;BASE=Path('/home/lewisliu/baselines/openyolo3d_runtime_v1');SERVICE=WORK/'six_scene_runtime/openyolo_cccl_include_recovery'
def main():
 SERVICE.mkdir();prior=WORK/'six_scene_runtime/openyolo_cuda13_prefetch_recovery';assert (prior/'service.exit').read_text().strip()=='1'
 assert 'thrust/host_vector.h: No such file' in (prior/'build.log').read_text()
 assert Path('/usr/local/cuda/include/cccl/thrust/host_vector.h').is_file()
 (SERVICE/'declaration.json').write_text(json.dumps(dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  cause='CUDA13 public Thrust headers moved under include/cccl; host compiler lacks explicit search path',
  added_include_paths=['/usr/local/cuda/include/cccl','/usr/local/cuda/include'],sparse_math_unchanged=True,production_unchanged=True,training=False),indent=2)+'\n')
 envroot=BASE/'env';py=str(envroot/'bin/python');env=dict(os.environ,PATH=str(envroot/'bin')+':/home/lewisliu/baselines/esam-env/bin:/usr/local/cuda/bin:'+os.environ['PATH'],
 CUDA_HOME='/usr/local/cuda',TORCH_CUDA_ARCH_LIST='12.0',MAX_JOBS='2',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1',
 CPLUS_INCLUDE_PATH='/usr/local/cuda/include/cccl:/usr/local/cuda/include',CPATH='/usr/local/cuda/include/cccl:/usr/local/cuda/include')
 state=dict(state='building_native_dependencies',pid=os.getpid(),stages=[],training=False)
 (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
 def save():state['updated_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();(SERVICE/'service_status.json').write_text(json.dumps(state,indent=2)+'\n')
 save()
 for name,cmd,cwd in [('Minkowski_CUDA',[py,'setup.py','install','--force_cuda','--blas=openblas'],BASE/'MinkowskiEngine'),('PointNet2_CUDA',[py,'setup.py','install'],BASE/'pointnet2')]:
  row=dict(name=name,state='running');state['stages'].append(row);save()
  with (SERVICE/(name+'.log')).open('x') as log:p=subprocess.run(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
  row.update(state='complete' if p.returncode==0 else 'failed_preserved',exit_code=p.returncode);(SERVICE/(name+'.exit')).write_text(str(p.returncode)+'\n');save()
  if p.returncode:state['state']='failed_preserved';break
 else:state['state']='native_dependencies_built_strict_model_load_pending'
 save();(SERVICE/'service.exit').write_text('0\n' if state['state']=='native_dependencies_built_strict_model_load_pending' else '1\n');print(json.dumps(state))
if __name__=='__main__':main()
