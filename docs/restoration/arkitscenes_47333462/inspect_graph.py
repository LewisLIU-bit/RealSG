import json,itertools
from pathlib import Path
import cv2,numpy as np,open3d as o3d
from scipy.spatial import cKDTree
scene=Path('/home/lewisliu/datasets/scannet-sg-processed/realsg_mobile/arkitscenes/47333462')
base=Path('/home/lewisliu/datasets/scannet-sg-input/arkitscenes/47333462')
g=json.loads((scene/'topology_map.json').read_text());nodes=g['object_nodes']['nodes'];m=json.loads((base/'manifest.json').read_text())
tracks=json.loads((scene/'object_tracks.json').read_text())
selected=sorted(nodes,key=int)[:8]
print('SAMPLED NODES')
for key in selected:
 n=nodes[key];print(key,n['name'],n['position'],{k:n['shape'][k] for k in ['length','width','height']},tracks.get(key,{}).get('observed_frames'))
print('ALL NODES',[(k,n['name']) for k,n in nodes.items()])
tiles=[]
for fid in ['0','4','8','12','16','20']:
 f=next(f for f in m['frames'] if f['frame_id']==fid)
 rgb=cv2.imread(str(base/f['rgb']));label=cv2.imread(str(scene/'refined_instance'/f'{fid}.png'),-1)
 records=json.loads((scene/'refined_instance'/f'{fid}_updated_instance.json').read_text())
 tile=cv2.resize(rgb,(768,576),interpolation=cv2.INTER_NEAREST)
 for record in records:
  gid=str(record.get('instance_id'));local=record['frame_instance_id']
  if gid not in nodes:continue
  region=(label==int(local)).astype(np.uint8);contours,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  contours=[c*3 for c in contours];color=((int(gid)*47)%255,(int(gid)*89)%255,255)
  cv2.drawContours(tile,contours,-1,color,2)
  y,x=np.where(region)
  if len(x):
   text=f"{gid}:{nodes[gid]['name']}";origin=(int(x.mean()*3),max(20,int(y.mean()*3)))
   cv2.putText(tile,text,origin,cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3)
   cv2.putText(tile,text,origin,cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
 cv2.putText(tile,f'fixed sample frame {fid}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
 tiles.append(tile)
cv2.imwrite(str(scene/'fixed_frame_observations.jpg'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,6,2)]))
cloud=o3d.io.read_point_cloud(str(scene/g['geometry_provenance']['source']));points=np.asarray(cloud.points);c=np.rint(np.asarray(cloud.colors)*255).astype(int);ids=c[:,0]+255*c[:,1]+255**2*c[:,2]
object_points={key:points[ids==int(key)] for key in nodes};pairs=[]
for a,b in itertools.combinations(sorted(nodes,key=int),2):
 pa,pb=object_points[a],object_points[b]
 if min(len(pa),len(pb))<20 or np.linalg.norm(np.mean(pa,0)-np.mean(pb,0))>1.5:continue
 da=cKDTree(pb).query(pa[::max(1,len(pa)//2000)])[0];db=cKDTree(pa).query(pb[::max(1,len(pb)//2000)])[0]
 ca,cb=float(np.mean(da<.03)),float(np.mean(db<.03))
 pairs.append({'a':a,'name_a':nodes[a]['name'],'b':b,'name_b':nodes[b]['name'],'directional_surface_coverage_3cm':[ca,cb],'mutual_minimum':min(ca,cb)})
pairs.sort(key=lambda p:-p['mutual_minimum'])
edges=[e for h in (g.get('edge_hypotheses') or {}).values() for e in (h.get('edges') or {}).values()]
sampled_edges=sorted([e for e in edges if str(e['source_id']) in selected and str(e['target_id']) in selected],key=lambda e:(int(e['source_id']),int(e['target_id'])))[:5]
if not sampled_edges:sampled_edges=sorted(edges,key=lambda e:(int(e['source_id']),int(e['target_id'])))[:5]
audit={'object_ids':selected,'objects':{key:{'name':nodes[key]['name'],'position':nodes[key]['position'],'shape':nodes[key]['shape'],'track':tracks.get(key)} for key in selected},'largest_overlap_pairs':pairs[:3],'sampled_edges':sampled_edges,
 'claim_boundary':'Surface overlap flags are not duplicate labels; touching parts may legitimately overlap. Manual inspection required.',
 'object_count':len(nodes),'confirmed_parts':sum(p['status']=='confirmed' for p in g['part_nodes'].values()),'part_of_edges':len(g['part_relations']),'spatial_edges':len(edges),'canonical_point_count':len(points)}
(scene/'fixed_inspection_data.json').write_text(json.dumps(audit,indent=2)+'\n')
print('PAIRS',pairs[:3]);print('EDGES',sampled_edges)
