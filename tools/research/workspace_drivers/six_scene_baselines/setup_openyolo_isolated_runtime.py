"""Build official sparse/FPS dependencies in a new baseline-only environment, never production."""
import datetime,fcntl,hashlib,json,os,shutil,subprocess,sys,traceback
from pathlib import Path
WORK=Path(__file__).resolve().parent
SERVICE=WORK/'six_scene_runtime/openyolo_isolated_runtime_v1'
BASE=Path('/home/lewisliu/baselines/openyolo3d_runtime_v1')
ROOT=WORK/'baseline_sources/OpenYOLO3D-24f344d001d28d1cdd4087d3769c0d53c34d64cd'
ME=Path('/home/lewisliu/baselines/MinkowskiEngine')
PROD=Path('/home/lewisliu/miniconda3/envs/scannet-sg/bin/python')
ESAM=Path('/home/lewisliu/baselines/esam-env')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 SERVICE.mkdir();lock=(SERVICE/'service.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not BASE.exists()
 BASE.mkdir();envroot=BASE/'env'
 subprocess.run([str(PROD),'-m','venv','--system-site-packages',str(envroot)],check=True)
 py=str(envroot/'bin/python');site=envroot/'lib/python3.10/site-packages'
 (site/'reused_esam_dependencies.pth').write_text(str(ESAM/'lib/python3.10/site-packages')+'\n')
 # Site packages are read-only fallback dependencies; local wheel installs take precedence.
 me=BASE/'MinkowskiEngine';shutil.copytree(ME,me,ignore=shutil.ignore_patterns('.git','build','dist','*.egg-info','__pycache__'))
 fps=BASE/'pointnet2';shutil.copytree(ROOT/'models/Mask3D/third_party/pointnet2',fps,ignore=shutil.ignore_patterns('build','dist','*.egg-info','__pycache__'))
 sources={str(p.relative_to(BASE)):sha(p) for folder in [me,fps] for p in sorted(folder.rglob('*')) if p.is_file() and p.suffix in ['.py','.cpp','.cu','.cuh','.h']}
 weights=json.loads((WORK/'six_scene_runtime/openyolo_checkpoint_extraction_recovery/receipt.json').read_text())
 assert weights['complete']
 save(SERVICE/'frozen_spec.json',dict(schema='eviscene.openyolo_isolated_runtime.v1',created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  environment=str(envroot),source_sha256=sources,checkpoint_receipt_sha256=sha(WORK/'six_scene_runtime/openyolo_checkpoint_extraction_recovery/receipt.json'),
  changes_to_production_environment=False,shared_old_baseline_environment_mutated=False,training=False,random_or_AP_claimed=False,
  build='Original local MinkowskiEngine source with CUDA13/sm120; original PointNet2 source; compatibility failures preserved without blind repeat'))
 state=dict(state='dependency_setup',pid=os.getpid(),stages=[],training=False)
 (SERVICE/'service.pid').write_text(str(os.getpid())+'\n')
 def status():state['updated_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(SERVICE/'service_status.json',state)
 status()
 env=dict(os.environ,PATH=str(envroot/'bin')+':'+str(ESAM/'bin')+':/usr/local/cuda/bin:'+os.environ['PATH'],CUDA_HOME='/usr/local/cuda',
  TORCH_CUDA_ARCH_LIST='12.0',MAX_JOBS='2',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 steps=[('small_dependencies',[py,'-m','pip','install','--no-deps','albumentations==1.3.1','qudida==0.0.4'],BASE),
        ('official_Minkowski_CUDA',[py,'setup.py','install','--force_cuda','--blas=openblas'],me),
        ('official_PointNet2_CUDA',[py,'setup.py','install'],fps)]
 try:
  for name,command,cwd in steps:
   row=dict(name=name,state='running');state['stages'].append(row);status()
   with (SERVICE/(name+'.log')).open('x') as log:p=subprocess.run(command,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
   (SERVICE/(name+'.exit')).write_text(str(p.returncode)+'\n');row.update(state='complete' if p.returncode==0 else 'failed_preserved',exit_code=p.returncode);status()
   if p.returncode:state['state']='build_failed_preserved';break
  else:state['state']='dependencies_built_model_loading_pending'
  state['source_bytes_unchanged']=sources=={str(p.relative_to(BASE)):sha(p) for folder in [me,fps] for p in sorted(folder.rglob('*')) if p.is_file() and p.suffix in ['.py','.cpp','.cu','.cuh','.h'] and not any(s in p.relative_to(BASE).parts for s in ['build','dist'])}
 except Exception as e:state.update(state='failed_preserved',failure=dict(type=type(e).__name__,message=str(e)));(SERVICE/'traceback.log').write_text(traceback.format_exc())
 finally:status();(SERVICE/'service.exit').write_text('0\n' if state['state']=='dependencies_built_model_loading_pending' else '1\n')
 print(json.dumps(state))
if __name__=='__main__':main()
