"""One bounded read of the author-linked release; do not run download scripts or change accounts."""
import datetime,hashlib,json,urllib.request,urllib.error
from pathlib import Path
WORK=Path(__file__).resolve().parent
OUT=WORK/'six_scene_runtime/openyolo_official_release_inspection'
def main():
    OUT.mkdir(exist_ok=True);target=OUT/'receipt.json';assert not target.exists()
    url='https://drive.google.com/uc?export=download&id=1FneLaYaClWDO51L9lIvlTQbheh5SfOFD'
    row=dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source='Pinned official OpenYOLO3D scripts/get_checkpoints.sh links this Google Drive release',url=url,
        read_limit_bytes=262144,model_or_dataset_execution=False,new_training=False)
    try:
        request=urllib.request.Request(url,headers={'User-Agent':'EviScene-local-reproducibility-audit','Range':'bytes=0-262143'})
        with urllib.request.urlopen(request,timeout=45) as response:
            data=response.read(262144)
            row.update(status=response.status,content_type=response.headers.get('Content-Type'),content_length=response.headers.get('Content-Length'),
                content_disposition=response.headers.get('Content-Disposition'),accept_ranges=response.headers.get('Accept-Ranges'),
                bytes_read=len(data),sample_sha256=hashlib.sha256(data).hexdigest(),zip_header=data[:4]==b'PK\x03\x04')
            if row['content_type'] and 'html' in row['content_type'].lower():
                text=data.decode('utf-8',errors='replace')
                row['html_observations']={k:k in text.lower() for k in ['virus','confirm','sign in','quota','too many','download']}
    except urllib.error.HTTPError as e:row.update(status=e.code,error_type=type(e).__name__,reason=str(e.reason))
    except Exception as e:row.update(error_type=type(e).__name__,reason=str(e)[:1000])
    target.write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row))
if __name__=='__main__':main()
