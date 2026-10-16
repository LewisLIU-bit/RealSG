"""Commit only reviewed 27.28 task docs, drivers and compact receipts, no push."""
import hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=Path('/home/lewisliu/PartAware-SG')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*a):return subprocess.check_output(['git',*a],cwd=REPO,text=True).strip()
def main():
 sync=ROOT/'outputs/six_scene_wsl_sync_2728.json';r=json.loads(sync.read_text());assert r['complete'] and r['report']=='27.28'
 files=[]
 for row in r['records']:
  p=Path(row['destination']);assert p.resolve().is_relative_to(REPO.resolve()) and sha(p)==row['sha256'];files.append(str(p.relative_to(REPO)))
 files.append('tools/research/results/six_scene_wsl_sync_2728.json')
 assert all(not any(s in p for s in ['OP3DSG_NOTICE','Grounded-Segment-Anything','independent_entity_frontend/README']) for p in files)
 assert set(git('diff','--cached','--name-only').splitlines()).issubset(set(files))
 for f in files:
  p=REPO/f;assert p.suffix in ['.md','.html','.tex','.json','.py','.cjs'];assert p.stat().st_size<60*1024**2
  t=p.read_text(encoding='utf-8');assert not re.search(r'\bsk-[A-Za-z0-9_-]{24,}',t);assert not re.search(r'(?i)authorization\s*[=:]\s*[\"\x27]?bearer\s+[A-Za-z0-9._-]{12,}',t)
 subprocess.run(['git','add','-f','--',*files],cwd=REPO,check=True);assert set(git('diff','--cached','--name-only').splitlines()).issubset(set(files))
 subprocess.run(['git','diff','--cached','--check'],cwd=REPO,check=True)
 subprocess.run(['git','commit','-m','Resolve six-scene runtime blockers and record native comparisons'],cwd=REPO,check=True)
 result=dict(complete=True,local_commit=git('rev-parse','HEAD'),pushed=False,report='27.28',unrelated_changes_preserved=True,sync_receipt_sha256=sha(sync),files=files)
 (ROOT/'outputs/six_scene_local_commit_2728.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='files'}));subprocess.run(['git','status','--short'],cwd=REPO,check=True)
if __name__=='__main__':main()
