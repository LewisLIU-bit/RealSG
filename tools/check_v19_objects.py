from pathlib import Path
import json,numpy as np, cv2,sys,hashlib,shutil
from PIL import Image,ImageDraw,ImageFont
r=Path('/home/lewisliu/PartAware-SG');out=r/'docs/figures/3rscan_v19';out.mkdir(exist_ok=True)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
checks=[]
for scene in sorted(Path('/home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan').iterdir()):
 g=json.loads((scene/'topology_map.json').read_text());nodes=g['object_nodes']['nodes'];ids=sorted(nodes,key=int);sample=[ids[int(i)] for i in np.unique(np.linspace(0,len(ids)-1,6,dtype=int))]
 manifest=json.loads((Path('/home/lewisliu/datasets/scannet-sg-input/3rscan')/scene.name/'manifest.json').read_text());frames={f['frame_id']:f for f in manifest['frames']}
 tracks=json.loads((scene/'validated_object_tracks.json').read_text()) if (scene/'validated_object_tracks.json').exists() else json.loads((scene/'object_tracks.json').read_text())
 tiles=[];rows=[]
 for gid in sample:
  obs=sorted(tracks.get(gid,{}).get('observations',[]),key=lambda o:(o['frame_id'],o['local_id']))
  if not obs:continue
  o=obs[0];fid=o['frame_id'];frame=frames[fid];im=Image.open(frame['rgb']).convert('RGB');fidfile=scene/'refined_instance'/(fid+'_updated_instance.json')
  records=json.loads(fidfile.read_text());record=next((x for x in records if x.get('frame_instance_id')==o['local_id']),{})
  box=record.get('segmentation_box');draw=ImageDraw.Draw(im)
  if box:draw.rectangle(box,outline=(255,0,0),width=4)
  im.thumbnail((600,360));tile=Image.new('RGB',(620,410),'white');tile.paste(im,(10,35));d=ImageDraw.Draw(tile);d.text((10,7),f'ID {gid} | {nodes[gid]["name"]} | frame {fid}',fill='black',font=font)
  tiles.append(tile);rows.append({'id':gid,'name':nodes[gid]['name'],'frame':fid,'raw_rgb':frame['rgb'],'box':box,'observation_local_id':o['local_id'],'selection_rule':'six equally spaced IDs, earliest observed frame'})
 canvas=Image.new('RGB',(1240,410*3),'#eeeeee')
 for i,t in enumerate(tiles):canvas.paste(t,((i%2)*620,(i//2)*410))
 canvas.save(out/(scene.name+'_object_evidence.jpg'),quality=91)
 # Fixed sequence quartile RGB contact sheet, independent of object choice.
 contact=Image.new('RGB',(1440,310),'white')
 for k,i in enumerate(np.linspace(0,len(manifest['frames'])-1,4,dtype=int)):
  f=manifest['frames'][int(i)];im=Image.open(f['rgb']).convert('RGB');im.thumbnail((360,270));contact.paste(im,(k*360,30));ImageDraw.Draw(contact).text((k*360+5,5),f['frame_id'],fill='black',font=font)
 contact.save(out/(scene.name+'_raw_rgb.jpg'),quality=92)
 edges=g['edge_hypotheses']['default_hypothesis']['edges'];dangling=[k for k,e in edges.items() if e['source_id'] not in nodes or e['target_id'] not in nodes]
 residual=[abs(float(np.linalg.norm(np.array(nodes[e['target_id']]['position'])-nodes[e['source_id']]['position']))-e['distance']) for e in edges.values()]
 checks.append({'scene':scene.name,'sample':rows,'nodes':len(nodes),'edges':len(edges),'dangling':dangling,'edge_distance_max_error':max(residual,default=0),'visual_dims':sorted(set(len(n['visual_embedding']) for n in nodes.values())),'text_dims':sorted(set(len(n['text_embedding']) for n in nodes.values()))})
(r/'docs/restoration/object_checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2)[:12000])
