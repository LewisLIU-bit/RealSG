"""Selectively commit only the reviewed 27.27 sync set; never push."""
import hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin');REPO=Path('/home/lewisliu/PartAware-SG')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,text=True).strip()
def main():
 sync=ROOT/'outputs/six_scene_wsl_sync_2727.json';r=json.loads(sync.read_text());assert r['complete'] and r['report']=='27.27'
 files=[]
 for row in r['records']:
  p=Path(row['destination']);assert p.resolve().is_relative_to(REPO.resolve()) and sha(p)==row['sha256'];files.append(str(p.relative_to(REPO)))
 files.append('tools/research/results/six_scene_wsl_sync_2727.json')
 assert all(not any(x in p for x in ['OP3DSG_NOTICE','Grounded-Segment-Anything','independent_entity_frontend/README']) for p in files)
 staged=set(git('diff','--cached','--name-only').splitlines());assert staged.issubset(set(files))
 for f in files:
  p=REPO/f;assert p.suffix in ['.md','.html','.tex','.json','.py','.cjs']
  t=p.read_text(encoding='utf-8');assert not re.search(r'\bsk-[A-Za-z0-9_-]{24,}',t);assert not re.search(r'(?i)authorization\s*[=:]\s*[\"\x27]?bearer\s+[A-Za-z0-9._-]{12,}',t)
 subprocess.run(['git','add','-f','--',*files],cwd=REPO,check=True)
 assert set(git('diff','--cached','--name-only').splitlines()).issubset(set(files))
 subprocess.run(['git','diff','--cached','--check'],cwd=REPO,check=True)
 subprocess.run(['git','diff','--cached','--stat'],cwd=REPO,check=True)
 subprocess.run(['git','commit','-m','Record completed MV3DIS Hypersim frontend audit'],cwd=REPO,check=True)
 head=git('rev-parse','HEAD');out=dict(complete=True,local_commit=head,pushed=False,report='27.27',sync_receipt_sha256=sha(sync),files=files,unrelated_changes_preserved=True)
 (ROOT/'outputs/six_scene_local_commit_2727.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(dict(local_commit=head,pushed=False,files=len(files))));subprocess.run(['git','status','--short'],cwd=REPO,check=True)
if __name__=='__main__':main()
