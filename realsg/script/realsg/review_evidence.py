"""Metric 3-D context and immutable historical component identity evidence."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .stage_evidence import asset


def render_component_context(points,owner,proposal,out,key):
    """Same coordinate scale for both members in three orthographic projections."""
    points=np.asarray(points);owner=np.asarray(owner);members=proposal['members']
    groups=proposal.get('component_members') or {str(m):[m] for m in members}
    target=np.isin(owner,[i for g in groups.values() for i in g])
    xyz=points if proposal.get('global_structure') else points[target]
    if not len(xyz):raise ValueError('Empty 3D review component')
    # For structure, use one shared scene frame across all batches, not an
    # independently zoomed box around each pair of fragments.
    lo,hi=xyz.min(0),xyz.max(0);center=(lo+hi)/2;span=max(float((hi-lo).max())*1.15,.1)
    image=Image.new('RGB',(1800,650),'white');draw=ImageDraw.Draw(image)
    from .review_images import MEMBER_PALETTE
    palette=[tuple(c) for c in MEMBER_PALETTE]
    # Deterministic render-only sampling; never changes measured coverage denominators.
    context=np.flatnonzero(np.all((points>=lo-span*.15)&(points<=hi+span*.15),axis=1))
    context=context[::max(1,(len(context)+29999)//30000)]
    for panel,(a,b,title) in enumerate([(0,1,'XY'),(0,2,'XZ'),(1,2,'YZ')]):
        draw.text((panel*600+12,10),title+' | shared metric scale',fill='black')
        def pixels(rows):
            uv=(points[rows][:,[a,b]]-center[[a,b]])/span*540
            return np.rint(np.column_stack([panel*600+300+uv[:,0],320-uv[:,1]])).astype(int)
        for u,v in pixels(context):
            if panel*600<=u<(panel+1)*600 and 30<=v<610:draw.point((int(u),int(v)),fill=(205,205,205))
        for j,m in enumerate(members):
            rows=np.flatnonzero(np.isin(owner,groups[str(m)]));rows=rows[::max(1,(len(rows)+19999)//20000)]
            for u,v in pixels(rows):
                if panel*600<=u<(panel+1)*600 and 30<=v<610:draw.point((int(u),int(v)),fill=palette[j%len(palette)])
        bar=min(1.,span/3);length=bar/span*540
        draw.line((panel*600+30,620,panel*600+30+length,620),fill='black',width=3)
        draw.text((panel*600+30,628),f'{bar:.2f} m',fill='black')
    draw.text((10,34),'3D CONTEXT ONLY; sampled display, not RGB visibility evidence',fill='black')
    from .review_images import png_asset
    if proposal.get('shared_batch'):return png_asset(image,out)
    path=Path(out)/(key+'_metric_context.png');image.save(path)
    return asset(path)


def historical_identity_evidence(proposal,index,semantics):
    groups=proposal.get('component_members') or {str(m):[m] for m in proposal['members']}
    rows=[]
    for cid,members in groups.items():
        for m in members:
            semantic=semantics.get(str(m),{});name=semantic.get('name') or 'unknown'
            if name.lower() in {'unknown','unresolved'}:continue
            seen=index.member(m)
            if not seen:continue
            fid=max(seen,key=lambda f:(len(seen[f]),str(f)))
            rows.append({'component_id':int(cid),'original_member_id':int(m),'name':name,
                         'description':semantic.get('description',''),'identity_frame':fid,
                         'visible_source_points':len(seen[fid]),'total_source_points':len(index.rows[int(m)])})
    return rows
