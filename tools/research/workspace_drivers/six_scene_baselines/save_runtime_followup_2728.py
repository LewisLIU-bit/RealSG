"""Save compact evidence of the ongoing008/010 work and latest native build, then sync only new files."""
import datetime,hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'v20_work';REPO=Path('/home/lewisliu/PartAware-SG')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 entries=[]
 for name in ['v19_verified_budget_recovery/service_status.json','v19_verified_budget_recovery/ai_008_005/construction_status.json','openyolo_cccl_include_recovery/service_status.json']:
  p=WORK/'six_scene_runtime'/name;data=json.loads(p.read_text());entries.append(dict(source=str(p),source_sha256=sha(p),snapshot=data))
 receipt=dict(created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),formal_default='v19',new_algorithm_attempts=0,
  training=False,report_snapshot='27.28',entries=entries)
 out=WORK/'runtime_followup_2728.json';assert not out.exists();out.write_text(json.dumps(receipt,indent=2)+'\n')
 pairs=[(out,REPO/'tools/research/results/six_scene_baselines/runtime_followup_2728.json'),
  (WORK/'recover_openyolo_cccl_include.py',REPO/'tools/research/workspace_drivers/six_scene_baselines/recover_openyolo_cccl_include.py'),
  (WORK/'six_scene_runtime/openyolo_cccl_include_recovery/declaration.json',REPO/'tools/research/results/six_scene_baselines/openyolo_cccl_include_recovery/declaration.json'),
  (Path(__file__),REPO/'tools/research/workspace_drivers/six_scene_baselines/save_runtime_followup_2728.py')]
 files=[]
 for src,dst in pairs:
  assert dst.resolve().is_relative_to(REPO.resolve()) and not dst.exists();dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);assert sha(src)==sha(dst);files.append(str(dst.relative_to(REPO)))
 assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=REPO,text=True).strip()
 subprocess.run(['git','add','-f','--',*files],cwd=REPO,check=True);subprocess.run(['git','diff','--cached','--check'],cwd=REPO,check=True)
 subprocess.run(['git','commit','-m','Record active v19 continuation and native header search recovery'],cwd=REPO,check=True)
 print(json.dumps(dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),pushed=False)))
if __name__=='__main__':main()
