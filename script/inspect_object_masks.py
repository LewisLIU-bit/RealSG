"""Read-only RGB/final-mask contact sheets for compact RealSG products."""
import argparse,hashlib,json,sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils.scene_inspection import inspection_selection


def select_observations(records,limit):
    selected=[];seen=set()
    for score,ordinal,frame,box in sorted(records,reverse=True):
        pose=np.loadtxt(frame['pose_resolved'])
        # Camera translation and optical direction bins discourage nearly identical views.
        t=tuple(np.floor(pose[:3,3]/.15).astype(int));d=tuple(np.round(pose[:3,2]*4).astype(int))
        group=(t,d)
        if group in seen:continue
        seen.add(group);selected.append((ordinal,frame,box))
        if len(selected)>=limit:break
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--product',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--level',choices=['coarse','fine'],default='fine')
    parser.add_argument('--node_ids',nargs='+',type=int);parser.add_argument('--parent_id',type=int)
    parser.add_argument('--views',type=int,default=4)
    args=parser.parse_args()
    if args.views<1 or args.views>12:parser.error('--views must be between 1 and 12')
    if not args.node_ids and args.parent_id is None:parser.error('Select --node_ids or --parent_id')
    if args.parent_id is not None and args.level!='fine':parser.error('--parent_id requires fine')
    root=Path(args.product).resolve();out=Path(args.output).resolve()
    if out==root or out.is_relative_to(root):parser.error('Inspection output must be outside the frozen product')
    if out.exists():parser.error('Inspection output directory must be new')
    graph_path=root/('topology_map_'+args.level+'.json')
    selected,roles=inspection_selection(graph_path,args.node_ids,args.parent_id)
    graph=json.loads(graph_path.read_text())['object_nodes']['nodes']
    source=json.loads((root/'construction/final/source_manifest.json').read_text())
    prefix='construction/masks'+('/fine' if args.level=='fine' else '')
    index=json.loads((root/prefix/'mask_index.json').read_text())
    if len(index['frames'])!=len(source['frames']):raise ValueError('Mask/frame correspondence differs')
    candidates={i:[] for i in selected}
    for ordinal,(ref,frame) in enumerate(zip(index['frames'],source['frames'])):
        frame={**frame,'pose_resolved':str(root/frame['pose'])}
        with np.load(root/ref['path'],allow_pickle=False) as z:
            own=z['owner'];pixels=z['pixel_index'];w=int(frame['rgb_shape'][1])
            for i in selected:
                pix=np.unique(pixels[own==i])
                if len(pix)<32:continue
                yy,xx=np.divmod(pix,w);x,y,X,Y=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
                compact=len(pix)/max((X-x)*(Y-y),1)
                candidates[i].append((float(len(pix)*np.sqrt(compact)),ordinal,frame,[x,y,X,Y]))
    out.mkdir(parents=True);audit={}
    for i in sorted(selected):
        chosen=select_observations(candidates[i],args.views);panels=[];evidence=[]
        for ordinal,frame,box in chosen:
            rgb=np.asarray(Image.open(root/frame['rgb']).convert('RGB'))
            with np.load(root/index['frames'][ordinal]['path'],allow_pickle=False) as z:
                pix=np.unique(z['pixel_index'][z['owner']==i])
            h,w=rgb.shape[:2];yy,xx=np.divmod(pix,w)
            x,y,X,Y=box;pad=max(16,int(.10*max(X-x,Y-y)))
            x,y,X,Y=max(0,x-pad),max(0,y-pad),min(w,X+pad),min(h,Y+pad)
            natural=rgb[y:Y,x:X].copy();overlay=natural.copy();mask=np.zeros(natural.shape[:2],bool)
            mask[yy-y,xx-x]=True;overlay[mask]=(.45*overlay[mask]+.55*np.array([255,70,30])).astype(np.uint8)
            binary=np.where(mask[:,:,None],np.array([255,255,255]),np.array([0,0,0])).astype(np.uint8)
            tiles=[]
            for mode,array in enumerate([natural,overlay,binary]):
                tile=Image.fromarray(array);tile.thumbnail((520,420),Image.Resampling.NEAREST if mode==2 else Image.Resampling.LANCZOS);canvas=Image.new('RGB',(520,450),'white');canvas.paste(tile,((520-tile.width)//2,25));tiles.append(canvas)
            row=Image.new('RGB',(1560,450),'white');row.paste(tiles[0],(0,0));row.paste(tiles[1],(520,0));row.paste(tiles[2],(1040,0))
            ImageDraw.Draw(row).text((8,5),'frame '+str(frame['frame_id'])+' | RGB / final owner overlay / binary measured support',fill='black');panels.append(row)
            evidence.append({'frame_id':frame['frame_id'],'mask_ordinal':ordinal,'mask':index['frames'][ordinal],
                             'rgb':frame['rgb'],'crop_xyxy':[x,y,X,Y],'owner_pixels':len(pix)})
        if panels:
            sheet=Image.new('RGB',(1560,50+450*len(panels)),'white')
            ImageDraw.Draw(sheet).text((8,8),f"node {i}: {graph[str(i)]['name']} | {roles.get(i,'unspecified')}",fill='black')
            for j,row in enumerate(panels):sheet.paste(row,(0,50+j*450))
            sheet.save(out/f'node_{i:04d}.jpg',quality=92)
        audit[str(i)]={'name':graph[str(i)]['name'],'node_role':roles.get(i),'views':evidence}
    (out/'inspection.json').write_text(json.dumps({'product':str(root),'level':args.level,'nodes':audit,
       'mask_meaning':'final measured owner projection; sparse support, not invented dense silhouette',
       'quality_independently_accepted':False},indent=2)+'\n')
    print(json.dumps({'output':str(out),'nodes':len(selected),'sheets':len(list(out.glob('*.jpg')))}))


if __name__=='__main__':main()
