"""Extract checkpoint-only entries from the completed verified official archive; no redownload."""
import datetime,hashlib,json,zipfile
from pathlib import Path,PurePosixPath
WORK=Path(__file__).resolve().parent
BASE=Path('/home/lewisliu/baselines/openyolo3d_official_release')
OUT=WORK/'six_scene_runtime/openyolo_checkpoint_extraction_recovery'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 OUT.mkdir();prior=WORK/'six_scene_runtime/openyolo_checkpoint_acquisition/service_status.json';r=json.loads(prior.read_text())
 archive=BASE/'OpenYOLO3D.zip';assert sha(archive)==r['archive_sha256'] and archive.stat().st_size==r['declared_bytes']
 target=BASE/'checkpoints';target.mkdir();rows=[]
 with zipfile.ZipFile(archive) as z:
  for info in z.infolist():
   name=PurePosixPath(info.filename);assert not name.is_absolute() and '..' not in name.parts
   if name.suffix.lower() not in ['.pth','.pt','.ckpt','.bin'] or 'checkpoints' not in name.parts:continue
   path=target/name.name;assert not path.exists() and info.file_size<3*1024**3
   with z.open(info) as source,path.open('xb') as output:
    for b in iter(lambda:source.read(8*1024**2),b''):output.write(b)
   rows.append(dict(archive_entry=info.filename,path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
 assert rows
 receipt=dict(complete=True,created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive_sha256=sha(archive),
  prior_failure_receipt_sha256=sha(prior),repair='Create missing checkpoint destination directory; reuse completed official ZIP',
  weights=rows,download_repeated=False,code_executed=False,training=False)
 (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');(OUT/'service.exit').write_text('0\n');print(json.dumps(receipt))
if __name__=='__main__':main()
