from pathlib import Path
import json,os,subprocess,time
r=Path('/home/lewisliu/PartAware-SG');out=r/'docs/figures/3rscan_v19';out.mkdir(parents=True,exist_ok=True)
rows=[]
for s in ['20c993bb-698f-29c5-8569-0db38352364f','634d11cd-6833-255d-8c5c-2b0cf661494a','751a5598-fe61-2c3b-8cf2-1c23632af9b4']:
 p=Path('/home/lewisliu/datasets/scannet-sg-processed/partaware_v19/3rscan')/s;gpath=p/'topology_map.json'
 if not gpath.is_file():print('NOT_READY '+s,flush=True);continue
 g=json.loads(gpath.read_text());cloud=p/g['geometry_provenance']['source']
 for view,front in [('front',[.15,-.85,.5]),('reverse',[-.15,.85,.5])]:
  image=out/(s+'_'+view+'.png');log=out/(s+'_'+view+'.log')
  cmd=['/home/lewisliu/miniconda3/envs/scannet-sg/bin/python',str(r/'script/visualize_map.py'),'--map_ply_path',str(cloud),'--topology_map_path',str(gpath),'--show_bboxes','--show_edges','--node_radius','.02','--screenshot',str(image),'--view-front',*map(str,front)]
  env=os.environ.copy();env.pop('WAYLAND_DISPLAY',None);env.pop('WAYLAND_SOCKET',None);env.update(XDG_SESSION_TYPE='x11',LIBGL_ALWAYS_SOFTWARE='true',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
  t=time.time()
  with log.open('w') as f:result=subprocess.run(cmd,cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=120)
  row={'scene':s,'view':view,'command':cmd,'exit':result.returncode,'seconds':time.time()-t,'path':str(image),'nodes':len(g['object_nodes']['nodes']),'edges':len(g['edge_hypotheses']['default_hypothesis']['edges'])};rows.append(row);print(json.dumps(row),flush=True)
  (r/'docs/restoration/3rscan_visualization.json').write_text(json.dumps(rows,indent=2))
