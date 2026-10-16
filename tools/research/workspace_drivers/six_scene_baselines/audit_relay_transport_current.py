"""Bounded same-relay read-only transport audit; no images and no secrets in receipts."""
import datetime,hashlib,json,socket,sys,time
from pathlib import Path
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parent
REPO=Path('/home/lewisliu/PartAware-SG')
sys.path.insert(0,str(REPO/'scannet/script'))
from vision_api import Settings,request_fingerprint
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def chain(e,settings):
    rows=[];seen=set()
    while e is not None and id(e) not in seen:
        seen.add(id(e));rows.append(dict(type=type(e).__name__,message=settings.redact(str(e))[:1600]))
        e=e.__cause__ or e.__context__
    return rows
def main():
    out=ROOT/'six_scene_runtime/v19_transport_causal_recovery'
    out.mkdir(exist_ok=True)
    target=out/'transport_audit.json'
    assert not target.exists(),'Audit already exists: inspect its result'
    s=Settings.load(REPO/'.gpt-vision.local.json');u=urlsplit(s.base_url)
    old=json.loads((ROOT/'six_scene_runtime/v19/frozen_spec.json').read_text())
    assert request_fingerprint(s)==old['request_fingerprint']
    result=dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        request_fingerprint=request_fingerprint(s),same_original_endpoint_model_account_settings=True,
        configuration_sha256=sha(REPO/'.gpt-vision.local.json'),source_sha256=sha(__file__),
        image_requests=0,paid_generation_requests=0,SDK_max_retries=0,checks=[])
    start=time.monotonic()
    try:
        addresses=socket.getaddrinfo(u.hostname,u.port or (443 if u.scheme=='https' else 80),type=socket.SOCK_STREAM)
        result['checks'].append(dict(kind='DNS',success=True,address_count=len(addresses)))
    except Exception as e:result['checks'].append(dict(kind='DNS',success=False,causes=chain(e,s)))
    try:
        client=s.client();response=client.models.list()
        result['checks'].append(dict(kind='same_existing_relay_models',success=True,configured_model_present=any(x.id==s.model for x in response.data)))
        client.close()
    except Exception as e:result['checks'].append(dict(kind='same_existing_relay_models',success=False,causes=chain(e,s)))
    result['elapsed_seconds']=time.monotonic()-start
    result['transport_currently_available']=any(x['kind']=='same_existing_relay_models' and x.get('success') and x.get('configured_model_present') for x in result['checks'])
    result['caveat']='Model-list success is a transport observation, not proof image generation succeeds. Latest direct user instruction authorizes solving the pending work; any generation recovery must be separately declared, missing frames only, stop globally at first failure.'
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
