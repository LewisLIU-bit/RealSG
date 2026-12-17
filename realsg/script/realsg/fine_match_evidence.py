"""Auditable same-parent mask evidence, independent of paid review and point growth.

Pair features are pair-conditioned. All geometry edges are real first-surface
RGB-D correspondences; missing visibility never votes against an identity.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json,math,time
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix
from .fine_mask_inventory import mask_key,write_npz
from .frontend_contract import json_sha
from .stage_evidence import asset,nested_assets
from .gpt_vision import atomic_json
from .deployment import installed_path

POLICY={'schema':'fine_measured_identity_evidence_v2','depth_tolerance_m':.01,
        'minimum_pixels':12,'minimum_fraction':.15,'dominance':.90,
        'frame_overlap_neighbors':12,'frame_pose_neighbors':4,
        'reference_rounds':2,'appearance_floor':.20,'appearance_gap':.03,
        'appearance_groups':2,'quality_calibrated':False}

def reciprocal_matcher_binding():
    """Bind the optional head separately from reusable dense pair features."""
    from .segmast3r_adapter import CHECKPOINT
    spec = next(row for row in json.loads((Path(__file__).parent / 'config/install_assets.json').read_text())['assets']
                if row['path'] == 'segmast3r/muviseg_lgv2.pth')
    path = installed_path('lgv2_checkpoint', CHECKPOINT.with_name('muviseg_lgv2.pth'))
    if not path.is_file():
        raise FileNotFoundError('Missing LGv2 weights; run bash install_realsg.sh --models-only: ' + str(path))
    checkpoint = asset(path)
    if checkpoint['sha256'] != spec['sha256']:
        raise ValueError('MuViSeg LGv2 checkpoint SHA mismatch')
    return {'name': 'lgv2_reciprocal_bonus_v1', 'checkpoint': checkpoint,
            'implementation': asset(Path(__file__).parents[1] / 'thirdparty/muviseg_lgv2.py'),
            'max_bonus': .05}


class ReciprocalMatcher:
    """Soft reciprocal evidence. Do not assign an ID or veto a split observation."""
    def __init__(self, device='cuda'):
        import torch
        from thirdparty.muviseg_lgv2 import LGv2
        self.binding = reciprocal_matcher_binding()
        state = torch.load(self.binding['checkpoint']['path'], map_location='cpu', weights_only=True)
        self.net = LGv2()
        self.net.load_state_dict(state['model_state'], strict=True)
        self.net.eval().to(device)
        self.device = device
        self.pairs = self.reciprocal = 0

    def refine(self, q, da, db):
        import torch
        ia = np.flatnonzero(np.isfinite(q).any(axis=1))
        ib = np.flatnonzero(np.isfinite(q).any(axis=0))
        if len(ia) < 2 or len(ib) == 0:
            return q
        with torch.inference_mode():
            a = torch.as_tensor(da[ia], device=self.device, dtype=torch.float32)[None]
            b = torch.as_tensor(db[ib], device=self.device, dtype=torch.float32)[None]
            logp, src, dst = self.net(a, b)
            scores = logp[0]
            i = scores.argmax(dim=0)
            mutual = scores.argmax(dim=1)[i] == torch.arange(len(ib), device=self.device)
            # Keep cosine and soften the learned gate. Our backbone uses the
            # existing SegMASt3R preprocessing, not MuViSeg's training domain.
            strength = scores.amax(dim=0).exp() * torch.sigmoid((src[0, i] + dst[0]) / 2)
            best, bonus = torch.stack((i.float(), strength * mutual)).cpu().numpy()
        if not np.isfinite(bonus).all():
            raise ValueError('Nonfinite LGv2 matching evidence')
        self.pairs += 1
        self.reciprocal += int(np.count_nonzero(bonus))
        q[ia[best.astype(int)], ib] += self.binding['max_bonus'] * bonus
        return q


def score_identity_views(pair,parent_id,labels,entities,matcher=None):
    """Slice parents BEFORE normalization or competition. NaN stays missing."""
    ia=[i for i,m in enumerate(pair['masks_a']) if int(m['parent_id'])==int(parent_id)]
    ib=[i for i,m in enumerate(pair['masks_b']) if int(m['parent_id'])==int(parent_id)]
    da=np.asarray(pair['desc_a'][ia],float);db=np.asarray(pair['desc_b'][ib],float)
    def unit(d):
        norms=np.linalg.norm(d,axis=1,keepdims=True)
        return np.divide(d,norms,out=np.full_like(d,np.nan),where=np.isfinite(norms)&(norms>1e-12))
    q=unit(da)@unit(db).T
    if matcher is not None:
        q=matcher.refine(q,da,db)
    # Reduce every target column at once; empty or vanished observations stay missing.
    by_entity = {}
    for row, i in enumerate(ia):
        by_entity.setdefault(labels.get(mask_key(pair['masks_a'][i])), []).append(row)
    scores = np.full((len(ib), len(entities)), np.nan)
    for k, eid in enumerate(entities):
        rows = by_entity.get(eid)
        if rows:
            values = q[rows]
            scores[:, k] = np.fmax.reduce(np.where(np.isfinite(values), values, np.nan), axis=0)
    return {mask_key(pair['masks_b'][b]): [float(x) if np.isfinite(x) else None for x in scores[j]]
            for j, b in enumerate(ib)}


def aggregate_appearance(view_scores,entities,groups,policy=None):
    p={**POLICY,**(policy or {})};per_group={}
    for fid,values in view_scores:
        a=np.array([np.nan if x is None else x for x in values],float)
        group=str(groups.get(fid,fid))
        if group not in per_group:per_group[group]=a
        else:per_group[group]=np.fmax(per_group[group],a)
    score=[]
    for e in range(len(entities)):
        v=sorted((a[e] for a in per_group.values() if np.isfinite(a[e])),reverse=True)[:2]
        score.append(float(np.average(v,weights=[1.,.5][:len(v)])) if v else None)
    finite=np.array([-np.inf if a is None else a for a in score]);order=np.argsort(finite)
    best=int(order[-1]);gap=None
    if len(entities)>1 and np.isfinite(finite).all():gap=float(finite[best]-finite[order[-2]])
    votes=[];rival_groups={str(e):[] for e in range(len(entities)) if e!=best}
    for g,a in per_group.items():
        rivals=[e for e in range(len(entities)) if e!=best and np.isfinite(a[e])]
        if not np.isfinite(a[best]) or not rivals:continue
        if all(a[best]-a[e]>=p['appearance_gap'] for e in rivals):
            votes.append(g)
            for e in rivals:rival_groups[str(e)].append(g)
    rivals_covered=all(v for v in rival_groups.values())
    return {'entity_id':entities[best] if np.isfinite(finite[best]) else None,
            'scores':score,'gap':gap,'support_groups':sorted(votes),'rival_groups':rival_groups,
            'qualified':bool(gap is not None and finite[best]>=p['appearance_floor'] and gap>=p['appearance_gap'] and len(votes)>=p['appearance_groups'] and rivals_covered)}

@dataclass
class RawLinkGraph:
    records:list
    counts:csr_matrix
    sizes:np.ndarray
    frames:list
    policy:dict
    metadata:dict

    def __post_init__(self):
        self.keys=[mask_key(m) for m in self.records];self.index={k:i for i,k in enumerate(self.keys)}
        self.frame_ids=[str(m['frame_id']) for m in self.records]
        self.parent_ids=[str(m['parent_id']) for m in self.records]
        if len(self.index)!=len(self.keys) or self.counts.shape!=(len(self.keys),len(self.keys)):raise ValueError('Invalid raw link graph')
        if np.any(self.counts.data<0) or not np.isfinite(self.counts.data).all():raise ValueError('Invalid link counts')

    def qualified(self,i,j):
        if self.parent_ids[i]!=self.parent_ids[j] or self.frame_ids[i]==self.frame_ids[j]:return False
        p=self.policy;a=float(self.counts[i,j]);b=float(self.counts[j,i])
        n=max(1,int(self.sizes[i]))
        required=max(3,min(p['minimum_pixels'],n),math.ceil((.9 if n<12 else p['minimum_fraction'])*n))
        return bool(a>=required)

    def candidate_references(self,i):
        row=self.counts.getrow(i)
        return [int(j) for j in row.indices if self.qualified(i,int(j))]

    def witness(self,i,j):
        return {'target_key':self.keys[i],'reference_key':self.keys[j],
                'forward_count':int(self.counts[i,j]),'reverse_count':int(self.counts[j,i]),
                'target_samples':int(self.sizes[i]),'reference_samples':int(self.sizes[j]),
                'reciprocal':self.qualified(i,j)}

def measure_mask_links(inventory,parent_id,table,output,policy=None):
    """Identity-free sparse geometry cache. No model/GPT calls; SHA-bound."""
    from .fine_mask_assignment import RawReprojection
    import cv2
    p={**POLICY,**(policy or {})};out=Path(output);out.mkdir(parents=True,exist_ok=True)
    records=[m for m in inventory['masks'] if int(m['parent_id'])==int(parent_id)]
    frames=sorted({m['frame_id'] for m in records});keys=[mask_key(m) for m in records]
    binding={'schema':'fine_raw_links_v1','inventory_sha':inventory['inventory_sha'],'parent_id':str(parent_id),
             'source':inventory['source'],'geometry_policy':{k:p[k] for k in ('depth_tolerance_m','frame_overlap_neighbors','frame_pose_neighbors')},
             'implementation':asset(__file__),'inputs':{f:{k:inventory['frames'][f][k] for k in ('depth','raw_index')} for f in frames},
             'supports':[m['support'] for m in records],'anchor_frames':sorted(table['seed_frames'])}
    key=json_sha(binding);receipt=out/(key+'.json');data=out/(key+'.npz')
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['binding']!=binding:raise ValueError('Raw links binding mismatch')
        nested_assets(saved['data'])
        with np.load(data,allow_pickle=False) as z:
            if list(z['keys'])!=keys:raise ValueError('Raw links mask order changed')
            counts=csr_matrix((z['data'],z['indices'],z['indptr']),shape=tuple(z['shape']));sizes=z['sizes'].copy()
        return RawLinkGraph(records,counts,sizes,frames,p,saved['metadata'])
    start=time.perf_counter();proj=RawReprojection(inventory,records,{**table,'seed_frames':[],'labels':{}})
    byframe={f:[] for f in frames};worlds={};pixs={};source_sets={f:set() for f in frames}
    for i,m in enumerate(records):
        fid=m['frame_id'];byframe[fid].append(i);worlds[i]=proj.world_samples(m)
        with np.load(m['support']['path'],allow_pickle=False) as z:
            pixs[i]=np.unique(z['pixel_index']);source_sets[fid].update(map(int,z['source_rows']))
    sizes=np.array([len(worlds[i]) for i in range(len(records))],np.int64);pairs=set()
    for f in frames:
        candidates=[]
        for g in frames:
            if f==g:continue
            overlap=len(source_sets[f]&source_sets[g])/max(1,min(len(source_sets[f]),len(source_sets[g])))
            pose_f,pose_g=proj.poses[f],proj.poses[g]
            distance=float(np.linalg.norm(pose_f[:3,3]-pose_g[:3,3]));angle=float(np.dot(pose_f[:3,2],pose_g[:3,2]))
            candidates.append((g,overlap,distance,angle))
        chosen=sorted(candidates,key=lambda x:(-x[1],x[2],x[0]))[:p['frame_overlap_neighbors']]
        chosen+=sorted(candidates,key=lambda x:(x[2]+.5*(1-x[3]),x[0]))[:p['frame_pose_neighbors']]
        for g,*_ in chosen:pairs.update(((f,g),(g,f)))
    for f in frames:
        for g in table['seed_frames']:
            if f!=g:pairs.update(((f,g),(g,f)))
    rr=[];cc=[];vv=[]
    for g in frames:
        h,w=inventory['frames'][g]['rgb_shape'];depth=cv2.imread(inventory['frames'][g]['depth']['path'],-1)
        if depth is None or depth.ndim!=2:raise ValueError('Missing raw depth')
        depth=depth.astype(float)/proj.scale;dh,dw=depth.shape
        pr=np.concatenate([pixs[j] for j in byframe[g]])
        pc=np.concatenate([np.full(len(pixs[j]),j,np.int64) for j in byframe[g]])
        incidence=coo_matrix((np.ones(len(pr)),(pr,pc)),shape=(h*w,len(records))).tocsr()
        pose=proj.poses[g]
        for f in sorted(f for f,t in pairs if t==g):
            for i in byframe[f]:
                world=worlds[i];cam=(world-pose[:3,3])@pose[:3,:3];z=cam[:,2];n=len(z)
                good=np.isfinite(cam).all(1)&(z>0);cu=np.full((n,2),-1,np.int64);du=cu.copy()
                cp=cam@proj.kc.T;dp=cam@proj.kd.T
                cu[good]=np.floor(cp[good,:2]/cp[good,2:]+1e-7).astype(np.int64)
                du[good]=np.rint(dp[good,:2]/dp[good,2:]).astype(np.int64)
                good&=(cu[:,0]>=0)&(cu[:,0]<w)&(cu[:,1]>=0)&(cu[:,1]<h)&(du[:,0]>=0)&(du[:,0]<dw)&(du[:,1]>=0)&(du[:,1]<dh)
                ix=np.flatnonzero(good);measured=depth[du[ix,1],du[ix,0]]
                ix=ix[np.isfinite(measured)&(measured>0)&(np.abs(z[ix]-measured)<=p['depth_tolerance_m'])]
                pixels=np.unique(cu[ix,1]*w+cu[ix,0]);counts=np.asarray(incidence[pixels].sum(0)).ravel();js=np.flatnonzero(counts)
                rr.extend([i]*len(js));cc.extend(js.tolist());vv.extend(counts[js].astype(int).tolist())
    counts=coo_matrix((vv,(rr,cc)),shape=(len(records),len(records))).tocsr()
    metadata={'parent_id':str(parent_id),'directed_frame_pairs':len(pairs),'links':counts.nnz,
              'seconds':time.perf_counter()-start,'data_path':str(data),'graph_key':key}
    write_npz(data,data=counts.data,indices=counts.indices,indptr=counts.indptr,shape=counts.shape,sizes=sizes,keys=np.array(keys))
    atomic_json(receipt,{'binding':binding,'data':asset(data),'metadata':metadata})
    return RawLinkGraph(records,counts,sizes,frames,p,metadata)

def spatial_state(graph,i,known,entities,groups):
    """One vote per reference camera group; all informative rivals preserved."""
    per_group={};refs=[];p=graph.policy
    row=graph.counts.getrow(i)
    for j,n in zip(row.indices,row.data):
        j=int(j);k=graph.keys[j]
        if k not in known or graph.parent_ids[j]!=graph.parent_ids[i] or graph.frame_ids[j]==graph.frame_ids[i]:continue
        eid=known[k]['entity_id'];e=entities.index(eid);group=str(groups.get(graph.frame_ids[j],graph.frame_ids[j]))
        local=per_group.setdefault(group,np.zeros(len(entities)))
        local[e]=max(local[e],float(n))
        if graph.qualified(i,j):refs.append(j)
    if not per_group:return {'state':'unobserved','entity_id':None,'references':[],'groups':[]}
    wins=[];conflicts=[]
    for g,v in per_group.items():
        total=v.sum();best=int(v.argmax())
        if total<p['minimum_pixels']:continue
        if v[best]/total<p['dominance']:conflicts.append(g)
        else:wins.append((g,entities[best]))
    winners={e for _,e in wins}
    if conflicts or len(winners)>1:return {'state':'conflict','entity_id':None,'references':refs,'groups':wins,'conflict_groups':conflicts}
    if not winners:return {'state':'unobserved','entity_id':None,'references':refs,'groups':wins}
    eid=next(iter(winners));good=[j for j in refs if known[graph.keys[j]]['entity_id']==eid]
    if not good:return {'state':'unobserved','entity_id':None,'references':refs,'groups':wins}
    # Any sufficiently informative opposing *mask*, even in a weak aggregate,
    # blocks propagation. Missing support in other views remains abstention.
    for j,n in zip(row.indices,row.data):
        k=graph.keys[int(j)]
        if k in known and known[k]['entity_id']!=eid and n>=p['minimum_pixels']:
            return {'state':'conflict','entity_id':None,'references':refs,'groups':wins}
    return {'state':'support','entity_id':eid,'references':good,'groups':wins}

def decode_fixed_k(graph,table,appearance=None,groups=None,policy=None):
    """Fixed roots -> two synchronous, provenance-bearing rounds. No fake labels."""
    p={**POLICY,**(policy or {})};groups=groups or {};appearance=appearance or {}
    entities=[e['entity_id'] for e in table['entities']]
    known={k:{'entity_id':e,'root_anchor_keys':[k],'reference_keys':[],'round':0,'mode':'gpt_seed'} for k,e in table['labels'].items()}
    if not set(known)<=set(graph.keys):raise ValueError('Seed outside mask universe')
    if len(entities)==1:
        return {'labels':{k:entities[0] for k in graph.keys},'review_keys':[],
                'seed_keys':sorted(known),'candidates':{},'audit':{'single_identity_fast_path':True},'provenance':known}
    audits={};round_counts=[]
    for step in range(p['reference_rounds']):
        additions={}
        for i,k in enumerate(graph.keys):
            if k in known:continue
            spatial=spatial_state(graph,i,known,entities,groups);a=appearance.get(k)
            accepted=spatial['state']=='support';reasons=[]
            if accepted and a and a.get('entity_id') is not None and a['entity_id']!=spatial['entity_id']:
                # An actual strong appearance/geometry disagreement is reviewed.
                accepted=False;reasons.append('appearance_measured_identity_conflict')
            if accepted:
                refs=spatial['references'];roots=sorted({r for j in refs for r in known[graph.keys[j]]['root_anchor_keys']})
                additions[k]={'entity_id':spatial['entity_id'],'root_anchor_keys':roots,
                    'reference_keys':[graph.keys[j] for j in refs],'round':step+1,'mode':'directional_measured_support'}
            else:reasons.append('spatial_'+spatial['state'])
            audits[k]={'spatial':spatial,'appearance':a,'review_reasons':reasons}
        round_counts.append(len(additions));known.update(additions)
        if not additions:break
    labels={k:v['entity_id'] for k,v in known.items()};pending=sorted(set(graph.keys)-set(labels))
    # Missing labels stay in an internal work queue; no arbitrary argmax may be
    # frozen into the point-growth input. Final validation requires the universe.
    return {'labels':labels,'review_keys':pending,'seed_keys':sorted(table['labels']),
            'candidates':{k:list(entities) for k in pending},'audit':audits,'provenance':known,
            'round_counts':round_counts,'complete_mask_universe':graph.keys,'quality_accepted':False}

def validate_review_propagation(graph,answers,targets,known,entities,groups):
    """Only direct reviewed witnesses; validate rival identities after answers."""
    for k,e in answers.items():
        if k not in graph.index or e not in entities:raise ValueError('Invalid reviewed anchor')
        if k in known and known[k]['entity_id']!=e:raise ValueError('Reviewed answer changes protected identity')
    refs={**known,**{k:{'entity_id':e,'root_anchor_keys':[k],'reference_keys':[],'round':0,'mode':'gpt_review'} for k,e in answers.items()}}
    added={};rejected={}
    for k,witness_keys in targets.items():
        if k in answers:continue
        i=graph.index[k];chosen=[w for w in witness_keys if w in answers and graph.qualified(i,graph.index[w])]
        if not chosen:rejected[k]='no_reviewed_direct_reciprocal_witness';continue
        evidence=spatial_state(graph,i,refs,entities,groups)
        if evidence['state']!='support' or any(answers[w]!=evidence['entity_id'] for w in chosen):
            rejected[k]='competing_or_unobserved_identity';continue
        added[k]={'entity_id':evidence['entity_id'],'root_anchor_keys':sorted(chosen),
                  'reference_keys':sorted(chosen),'round':1,'mode':'validated_review_correspondence'}
    return {'assignments':added,'remaining':rejected}
