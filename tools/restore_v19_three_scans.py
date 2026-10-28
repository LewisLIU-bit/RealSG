from pathlib import Path
import json,os,subprocess,time
r=Path(__file__).resolve().parents[1];rows=json.loads((r/'docs/restoration/3rscan_preflight.json').read_text());receipts=[]
for row in rows:
 s=row['scene'];out=Path(row['output']);log=out/'v19_restore_execution.log'
 if (out/'topology_map.json').exists():
  receipt_path=out/'v19_restoration_receipt.json'
  if receipt_path.exists() and json.loads(receipt_path.read_text()).get('exit')==0:
   print('SKIP_COMPLETED '+s,flush=True);continue
  raise FileExistsError('Existing graph without successful receipt: '+str(out))
 env=os.environ.copy();env.update(PYTHONPATH=str(r/'scannet/script'),PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 cmd=['/home/lewisliu/miniconda3/envs/scannet-sg/bin/python',str(r/'scannet/script/run_pipeline.py'),'--manifest',row['input_manifest'],'--processed-scene',str(out),'--start-stage','segmentation']
 t=time.time();print('START '+s,flush=True)
 with log.open('a') as f: result=subprocess.run(cmd,cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT)
 if result.returncode != 0: raise RuntimeError('v19 failed; inspect '+str(log))
 receipt={'scene':s,'command':cmd,'exit':result.returncode,'seconds':time.time()-t,'log':str(log),'source_commit':subprocess.check_output(['git','-C',str(r),'rev-parse','HEAD'],text=True).strip(),'source_basis':'PartAware-v19:dd8c09fae97539ea9f19efe4e522b8baaaa907d2','new_paid_API_calls':0,'imported_RealSG_geometry':False};receipts.append(receipt)
 (out/'v19_restoration_receipt.json').write_text(json.dumps(receipt,indent=2));(r/'docs/restoration/3rscan_execution.json').write_text(json.dumps(receipts,indent=2));print(json.dumps(receipt),flush=True)
