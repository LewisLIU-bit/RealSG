"""Download author-linked checkpoint archive with explicit size bound; extract checkpoint files only."""
import datetime,hashlib,json,os,urllib.request,urllib.parse,zipfile
from html.parser import HTMLParser
from pathlib import Path,PurePosixPath
WORK=Path(__file__).resolve().parent;OUT=WORK/'six_scene_runtime/openyolo_checkpoint_acquisition'
BASE=Path('/home/lewisliu/baselines/openyolo3d_official_release')
class Form(HTMLParser):
    def __init__(self):super().__init__();self.action=None;self.inputs={};self.text=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='form':self.action=a.get('action')
        if tag=='input' and a.get('name'):self.inputs[a['name']]=a.get('value','')
    def handle_data(self,text):self.text.append(text)
def save(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(temp,path)
def main():
    OUT.mkdir(exist_ok=True);assert not (OUT/'declaration.json').exists() and not BASE.exists()
    BASE.mkdir();url='https://drive.google.com/uc?export=download&id=1FneLaYaClWDO51L9lIvlTQbheh5SfOFD'
    limit=12*1024**3
    save(OUT/'declaration.json',dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        official_script='OpenYOLO3D/scripts/get_checkpoints.sh',official_file_id='1FneLaYaClWDO51L9lIvlTQbheh5SfOFD',max_download_bytes=limit,
        destination=str(BASE),extract_only_checkpoint_extensions=True,training=False,execute_downloaded_code=False,image_uploads=0))
    state=dict(state='official_large_file_confirmation',bytes=0)
    def status():state['updated_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(OUT/'service_status.json',state)
    status()
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'EviScene-reproducibility-audit'})
        with urllib.request.urlopen(req,timeout=45) as response:
            page=response.read(262144).decode('utf-8');form=Form();form.feed(page)
        assert form.action and urllib.parse.urlsplit(form.action).hostname in ['drive.usercontent.google.com','drive.google.com']
        assert form.inputs.get('id')=='1FneLaYaClWDO51L9lIvlTQbheh5SfOFD'
        target=form.action+'?'+urllib.parse.urlencode(form.inputs)
        state.update(state='checkpoint_archive_download',confirmation_page_text=' '.join(form.text)[:1000]);status()
        archive=BASE/'OpenYOLO3D.zip.partial';h=hashlib.sha256()
        with urllib.request.urlopen(urllib.request.Request(target,headers={'User-Agent':'EviScene-reproducibility-audit'}),timeout=90) as response:
            size=response.headers.get('Content-Length');state['declared_bytes']=int(size) if size else None
            assert size is None or int(size)<=limit
            first=response.read(1048576);assert first.startswith(b'PK\x03\x04'),'Expected official ZIP, preserve nonfile failure without executing content'
            with archive.open('xb') as stream:
                stream.write(first);h.update(first);state['bytes']=len(first)
                while True:
                    block=response.read(8*1024**2)
                    if not block:break
                    assert state['bytes']+len(block)<=limit
                    stream.write(block);h.update(block);state['bytes']+=len(block)
                    if state['bytes']%(64*1024**2)<8*1024**2:status()
        final=archive.with_suffix('');archive.rename(final);state.update(state='inspect_and_extract_official_checkpoints',archive_sha256=h.hexdigest());status()
        weights=[]
        with zipfile.ZipFile(final) as z:
            for info in z.infolist():
                p=PurePosixPath(info.filename)
                assert not p.is_absolute() and '..' not in p.parts
                if p.suffix.lower() not in ['.pth','.pt','.ckpt','.bin'] or 'checkpoints' not in p.parts:continue
                assert info.file_size<=3*1024**3
                dst=BASE/'checkpoints'/p.name;assert not dst.exists()
                digest=hashlib.sha256()
                with z.open(info) as src,dst.open('xb') as output:
                    for b in iter(lambda:src.read(8*1024**2),b''):output.write(b);digest.update(b)
                weights.append(dict(archive_entry=info.filename,path=str(dst),bytes=info.file_size,sha256=digest.hexdigest()))
            state['archive_entries']=len(z.infolist())
        state.update(state='complete',weights=weights,downloaded_code_executed=False,training=False);status();(OUT/'service.exit').write_text('0\n')
    except Exception as e:
        state.update(state='failed_preserved',failure=dict(type=type(e).__name__,message=str(e)[:1200]));status();(OUT/'service.exit').write_text('1\n')
    print(json.dumps(state))
if __name__=='__main__':main()
