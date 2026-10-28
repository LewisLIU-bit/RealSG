from pathlib import Path
import requests,hashlib,json,time,concurrent.futures,zipfile
root=Path('/home/lewisliu/datasets/arkitscenes/raw/Training/47333462');root.mkdir(parents=True,exist_ok=True)
base='https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/Training/47333462/'
files=['lowres_wide.zip','lowres_depth.zip','confidence.zip','lowres_wide_intrinsics.zip','lowres_wide.traj']
def get(name):
 dest=root/name;t=time.time()
 if not dest.exists():
  with requests.get(base+name,stream=True,timeout=(20,90)) as x:
   x.raise_for_status();size=int(x.headers.get('content-length',0));seen=0;last=time.time()
   with (root/(name+'.partial')).open('wb') as f:
    for chunk in x.iter_content(1024*1024):
     f.write(chunk);seen+=len(chunk)
     if time.time()-last>20:print(json.dumps({'downloading':name,'MB':round(seen/1e6,1),'total_MB':round(size/1e6,1)}),flush=True);last=time.time()
   if size and seen!=size:raise IOError('Incomplete '+name)
  (root/(name+'.partial')).rename(dest)
 h=hashlib.sha256(dest.read_bytes()).hexdigest()
 if name.endswith('.zip'):
  with zipfile.ZipFile(dest) as z:
   for member in z.infolist():
    target=(root/member.filename).resolve()
    if not target.is_relative_to(root):raise ValueError('Unsafe archive path')
   z.extractall(root)
 record={'asset':name,'source_url':base+name,'bytes':dest.stat().st_size,'sha256':h,'seconds':round(time.time()-t,3)}
 print(json.dumps(record),flush=True);return record
rows=list(concurrent.futures.ThreadPoolExecutor(3).map(get,files))
(root/'download_receipt.json').write_text(json.dumps({'video_id':'47333462','visit_id':'467138','fold':'Training','chosen_rule':'official documented download example; selected before viewing generated graphs, no outcome selection','assets':rows,'excluded':'FARO geometry, highres rendered depth, object annotations, improved poses not downloaded or used'},indent=2))
print('DOWNLOAD_COMPLETE',flush=True)
