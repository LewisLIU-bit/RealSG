"""Small immutable stage/asset helpers for the selected v5 development contract."""
from __future__ import annotations
import hashlib,json,os,datetime
from pathlib import Path
from .graph_contract import ContractError,sha256_file
from .frontend_contract import json_sha,verify_assets,canonical_bytes

def asset(path,role='v5_dependency'):
 p=Path(path).resolve(strict=True)
 return {'path':str(p),'sha256':sha256_file(p),'bytes':p.stat().st_size,'role':role}

def save(path,value):
 p=Path(path)
 with p.open('xb') as f:f.write(canonical_bytes(value))

def nested_assets(value):
 found={}
 def visit(v):
  if isinstance(v,dict):
   if isinstance(v.get('path'),str) and isinstance(v.get('sha256'),str):
    row=asset(v['path'],v.get('role','nested_dependency'))
    if row['sha256']!=v['sha256']:raise ContractError('ASSET_HASH_MISMATCH: '+v['path'])
    if row['path'] in found and found[row['path']]['sha256']!=row['sha256']:raise ContractError('Asset collision')
    found[row['path']]=row
   for child in v.values():visit(child)
  elif isinstance(v,list):
   for child in v:visit(child)
 visit(value)
 return list(found.values())

def json_transport_text(raw):
 # Only a whole-response Markdown fence is transport, never arbitrary text.
 if not isinstance(raw,str):return raw
 value=raw.strip();lines=value.splitlines()
 if len(lines)>=3 and lines[0].strip().lower() in ('```','```json') and lines[-1].strip()=='```':
  return '\n'.join(lines[1:-1]).strip()
 return value

def parse_tag_transport(raw):
 value=json.loads(json_transport_text(raw))
 if isinstance(value,list):return value,'json_array_wrapped_as_objects'
 if isinstance(value,dict) and isinstance(value.get('objects'),list):return value['objects'],'objects_container'
 raise ValueError('objects list or JSON list required')

def source_dependency_assets(source):
 # The builder hash describes historical creation, not current execution.
 # Never require a mutable current builder to equal its historical bytes.
 return nested_assets({k:source[k] for k in ('source_geometry','raw_measurements','source_assets') if k in source})

def begin(output,inputs):
 out=Path(output).resolve();key=json_sha(inputs)
 if out.exists():
  binding=out/'input_binding.json'
  if not binding.exists() or json.loads(binding.read_text())!={'key':key,'inputs':inputs}:raise ContractError('RESUME_DEPENDENCY_CHANGED')
 else:
  out.mkdir(parents=True);save(out/'input_binding.json',{'key':key,'inputs':inputs})
 nested_assets(inputs)
 if any(p.name not in {'input_binding.json'} for p in out.iterdir()) and not (out/'completion.json').exists():raise ContractError('Incomplete stage requires a fresh attempt directory')
 completion=out/'completion.json'
 if completion.exists():
  rec=json.loads(completion.read_text());nested_assets(rec)
  if rec.get('status')!='complete':raise ContractError('Stage not complete')
  return out,key,True
 return out,key,False

def complete(out,inputs,**metadata):
 nested_assets(inputs)
 rows=[asset(p,'stage_output') for p in sorted(Path(out).rglob('*')) if p.is_file() and 'offload' not in p.parts and p.name!='completion.json']
 save(Path(out)/'completion.json',{'schema':'realsg_v5_stage_completion_v1','status':'complete','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'inputs':inputs,'outputs':rows,**metadata})
 return Path(out)/'completion.json'

def selected_frames(source,policy):
 import numpy as np
 if not source.get('frames') or len({f['frame_id'] for f in source['frames']})!=len(source['frames']) or int(policy['named_frames'])<=0:raise ContractError('Invalid frame selection')
 if policy['orientation_clockwise_degrees'] not in (0,90,180,270):raise ContractError('Invalid orientation')
 ids=np.unique(np.rint(np.linspace(0,len(source['frames'])-1,min(len(source['frames']),int(policy['named_frames'])))).astype(int))
 return [source['frames'][i] for i in ids]

def inverse_box(box,shape,rotation):
 import numpy as np
 h,w=shape[:2];x0,y0,x1,y1=map(float,box)
 corners=np.array([[x0,y0],[x1,y0],[x0,y1],[x1,y1]])
 if rotation==90:points=np.stack([corners[:,1],h-corners[:,0]],axis=1)
 elif rotation==180:points=np.stack([w-corners[:,0],h-corners[:,1]],axis=1)
 elif rotation==270:points=np.stack([w-corners[:,1],corners[:,0]],axis=1)
 elif rotation==0:points=corners
 else:raise ContractError('rotation must be right angle')
 return [float(points[:,0].min()),float(points[:,1].min()),float(points[:,0].max()),float(points[:,1].max())]
