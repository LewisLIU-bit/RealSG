"""Fixed-K candidate inference from pair-conditioned features and metric position.

This module always returns a complete *proposal*. Confidence flags are not a
certificate that all proposed masks have been reviewed. No input geometry moves.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax
from scipy.sparse import diags
from .fine_mask_inventory import mask_key,rows_of,raw_rows_of,write_npz
from .fine_match_evidence import score_identity_views,measure_mask_links
from .frontend_contract import json_sha
from .stage_evidence import asset,nested_assets
from .gpt_vision import atomic_json
from .runtime_profile import timed,PROFILE

POLICY={'schema':'joint_fixed_k_candidate_v1','appearance_temperature':.05,
        'spatial_scale_m':.05,'spatial_weight':.5,'samples_per_mask':128,
        'alternative_graph_alpha':.8,'graph_iterations':100,
        'graph_overlap_fraction':.15,'review_gap':.15,'review_maximum_frames':20,
        'quality_calibrated':False}

def pool_camera_views(tensor,frame_ids,groups):
    """Missing identities stay missing; repeated nearby cameras do not add votes."""
    bygroup={}
    for j,f in enumerate(frame_ids):
        g=str(groups.get(f,f));v=tensor[:,j,:]
        bygroup[g]=v.copy() if g not in bygroup else np.fmax(bygroup[g],v)
    values=np.stack(list(bygroup.values()),axis=1)
    values=np.sort(np.where(np.isfinite(values),values,-np.inf),axis=1)[:,::-1,:][:,:2,:]
    valid=np.isfinite(values);weights=np.array([1.,.5])[:values.shape[1]][None,:,None]
    scores=np.sum(np.where(valid,values,0)*weights,axis=1)/np.maximum(np.sum(valid*weights,axis=1),1e-12)
    return np.where(valid.any(axis=1),scores,np.nan)

def joint_distribution(appearance,distances,policy=None):
    p={**POLICY,**(policy or {})};a=np.asarray(appearance,float);d=np.asarray(distances,float)
    if a.shape!=d.shape or a.ndim!=2 or np.any(d<0):raise ValueError('Invalid joint evidence')
    finite=np.isfinite(a)
    # No appearance in a view is NOT negative identity evidence. In the absence
    # of descriptors, position still proposes a same-parent identity explicitly.
    baseline=np.min(np.where(finite,a,np.inf),axis=1,keepdims=True)
    baseline=np.where(np.isfinite(baseline),baseline,0.)
    a=np.where(finite,a,baseline)
    geo=-np.log1p(d/p['spatial_scale_m']);geo=np.where(np.isfinite(geo),geo,-20.)
    geo-=geo.max(axis=1,keepdims=True)
    return softmax(a/p['appearance_temperature']+p['spatial_weight']*geo,axis=1)

class ParentEvidence:
    def __init__(self,inventory,parent_id,table,pair_cache,out,points,policy=None):
        self.inventory=inventory;self.pid=int(parent_id);self.table=table;self.policy={**POLICY,**(policy or {})}
        self.records=[m for m in inventory['masks'] if int(m['parent_id'])==self.pid]
        self.keys=[mask_key(m) for m in self.records];self.index={k:i for i,k in enumerate(self.keys)}
        self.entities=[e['entity_id'] for e in table['entities']];self.points=points
        self.supports=[rows_of(m) for m in self.records];self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.samples=[r[np.unique(np.linspace(0,len(r)-1,min(self.policy['samples_per_mask'],len(r))).astype(int))] for r in self.supports]
        self.groups=inventory.get('view_groups',{}).get('frame_to_group',{})
        if len(self.entities)==1:self.appearance=np.ones((len(self.records),1));self.graph=None;return
        binding={'inventory':inventory['inventory_sha'],'table':json_sha(table),'module':asset(__file__),
                 'cache_code':asset(Path(__file__).with_name('pair_feature_cache.py')),'model':pair_cache.backend.binding}
        receipt=self.out/'appearance.json';path=self.out/'appearance.npz'
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            from .cache_contract import completed_reuse
            if not completed_reuse(saved['binding'],binding):raise ValueError('Joint appearance data/model dependencies changed')
            nested_assets(saved['arrays'])
            with np.load(path,allow_pickle=False) as z:
                if list(z['keys'])!=self.keys:raise ValueError('Joint mask order changed')
                self.appearance=z['appearance'].copy()
        else:
            seeds=table['seed_frames'];tensor=np.full((len(self.records),len(seeds),len(self.entities)),np.nan)
            frames=sorted({m['frame_id'] for m in self.records});total=len(seeds)*(len(frames)-1);done=0
            from .progress import report
            for fid in frames:
                for j,sf in enumerate(seeds):
                    if fid==sf:continue
                    pair=pair_cache.get_or_compute(sf,fid)
                    for k,v in score_identity_views(pair,self.pid,table['labels'],self.entities).items():
                        tensor[self.index[k],j]=[np.nan if x is None else x for x in v]
                    done+=1;report(done,total,'pairs','joint_parent_'+str(self.pid))
            self.appearance=pool_camera_views(tensor,seeds,self.groups)
            write_npz(path,keys=np.array(self.keys),appearance=self.appearance)
            atomic_json(receipt,{'binding':binding,'arrays':asset(path)})
        self.graph=measure_mask_links(inventory,self.pid,table,self.out/'raw_links')

    def infer_reviewed(self,extra_labels,groups):
        """Reuse pair descriptors after a semantic alias; never recompute pairs."""
        import copy
        from .fine_mask_review import apply_identity_merges
        groups=[g for g in groups if int(g['parent_id'])==self.pid]
        if not groups:return self.infer(extra_labels)
        p=str(self.pid);dummy={p:{'labels':dict(self.table['labels'])}}
        tables,_,aliases=apply_identity_merges({p:self.table},dummy,groups)
        model=copy.copy(self);model.table=tables[p]
        model.entities=[e['entity_id'] for e in model.table['entities']]
        columns=[]
        for eid in model.entities:
            values=self.appearance[:,[i for i,e in enumerate(self.entities) if aliases.get(e,e)==eid]]
            columns.append(np.fmax.reduce(values,axis=1))
        model.appearance=np.column_stack(columns)
        return model.infer({k:aliases.get(e,e) for k,e in extra_labels.items()})

    @timed("local.fine_identity_inference")
    def infer(self,extra_labels=None):
        labels={**self.table['labels']};extra_labels=extra_labels or {}
        for k,e in extra_labels.items():
            if k not in self.index or e not in self.entities or (k in labels and labels[k]!=e):raise ValueError('Invalid supplemental anchor')
        labels.update(extra_labels);K=len(self.entities);n=len(self.records)
        if K==1:
            return {'labels':{k:self.entities[0] for k in self.keys},'confidence':{},'weak_keys':[],
                    'seed_keys':sorted(self.table['labels']),'review_keys':[],'candidates':{},'audit':{'single_identity':True},'proposal_only':True}
        low=np.full(len(self.points),K,np.int32);high=np.full(len(self.points),-1,np.int32)
        for k,e in labels.items():
            r=self.supports[self.index[k]];value=self.entities.index(e)
            np.minimum.at(low,r,value);np.maximum.at(high,r,value)
        known=(low==high)&(high>=0)
        trees={e:cKDTree(self.points[np.flatnonzero(known&(high==e))]) for e in range(K) if np.any(known&(high==e))}
        distance=np.full((n,K),np.inf)
        for i,r in enumerate(self.samples):
            for e,tr in trees.items():distance[i,e]=np.median(tr.query(self.points[r],workers=1)[0])
        q=joint_distribution(self.appearance,distance,self.policy)
        graph=self.graph;w=diags(1/np.maximum(graph.sizes,1))@graph.counts;w=w.maximum(w.T).tocsr()
        w.data=np.minimum(w.data,1);w.data[w.data<self.policy['graph_overlap_fraction']]=0;w.eliminate_zeros()
        degree=np.asarray(w.sum(1)).ravel();P=diags(1/np.maximum(degree,1e-12))@w
        alpha=self.policy['alternative_graph_alpha'];alternative=q.copy()
        for _ in range(self.policy['graph_iterations']):
            new=(1-alpha)*q+alpha*(P@alternative);new[degree==0]=q[degree==0]
            for k,e in labels.items():new[self.index[k]]=0;new[self.index[k],self.entities.index(e)]=1
            delta=np.max(np.abs(new-alternative));alternative=new
            if delta<1e-6:break
        # Only propagate an anchor over measured common-surface links. Nearby
        # objects without shared measurements never gain graph confidence.
        reach=np.zeros((n,K))
        for k,e in labels.items():reach[self.index[k],self.entities.index(e)]=1
        anchor=reach.copy()
        for _ in range(self.policy['graph_iterations']):
            nxt=np.maximum(anchor,alpha*(P@reach))
            if np.max(np.abs(nxt-reach))<1e-6:reach=nxt;break
            reach=nxt
        strength=reach.max(axis=1);trust=np.minimum(.5,strength)[:,None]
        proposal=(1-trust)*q+trust*alternative
        predictions={};confidence={};weak=[]
        for i,k in enumerate(self.keys):
            best=int(proposal[i].argmax());order=np.sort(proposal[i]);gap=float(order[-1]-order[-2]);unstable=int(alternative[i].argmax())!=best
            predictions[k]=labels.get(k,self.entities[best])
            if k in labels:continue
            score=float(proposal[i,best]);missing=not np.isfinite(self.appearance[i]).any()
            flags=[]
            if gap<self.policy['review_gap']:flags.append('small_joint_margin')
            if unstable:flags.append('raw_graph_alternative_disagrees')
            if missing:flags.append('no_neural_descriptor')
            confidence[k]={'entity_id':predictions[k],'joint_score':score,'gap':gap,'flags':flags,
                'identity_scores':proposal[i].tolist(),'measured_anchor_strength':float(strength[i]),
                'score_is_calibrated_probability':False,'distances_m':[float(x) if np.isfinite(x) else None for x in distance[i]]}
            if flags:weak.append(k)
        groups=enforce_raw_equivalence(self.records,predictions,labels,confidence,self.entities)
        return {'labels':predictions,'confidence':confidence,'weak_keys':sorted(set(weak)|{k for k,c in confidence.items() if c['flags']}),'review_keys':[],
                'seed_keys':sorted(self.table['labels']),'supplemental_anchor_keys':sorted(extra_labels),
                'raw_equivalence_groups':groups,
                'candidates':{},'audit':{'policy':self.policy,'fixed_K':K,'unreviewed_weak_masks':len(weak)},'proposal_only':True}

def enforce_raw_equivalence(records,predictions,protected,confidence,entities):
    """Same-frame near-identical measurements are one variable, not two votes."""
    byframe={};result=[]
    for m in records:byframe.setdefault(m['frame_id'],[]).append(m)
    for ms in byframe.values():
        root=list(range(len(ms)));supports=[np.unique(raw_rows_of(m)) for m in ms]
        def find(i):
            while root[i]!=i:root[i]=root[root[i]];i=root[i]
            return i
        for i in range(len(ms)):
            for j in range(i):
                if len(np.intersect1d(supports[i],supports[j],assume_unique=True))/max(1,len(supports[i]),len(supports[j]))>=.97:
                    root[find(i)]=find(j)
        groups={}
        for i,m in enumerate(ms):groups.setdefault(find(i),[]).append(mask_key(m))
        for keys in groups.values():
            if len(keys)<2:continue
            fixed={protected[k] for k in keys if k in protected}
            if len(fixed)>1:raise ValueError('Conflicting GPT anchors on equivalent raw masks')
            if fixed:eid=next(iter(fixed))
            else:
                cost=np.zeros(len(entities))
                for k in keys:cost+=np.log(np.maximum(confidence[k]['identity_scores'],1e-12))
                eid=entities[int(cost.argmax())]
            changed=any(predictions[k]!=eid for k in keys)
            for k in keys:
                predictions[k]=eid
                if k in confidence:
                    confidence[k]['entity_id']=eid
                    if changed:confidence[k]['flags'].append('raw_equivalent_variable')
            result.append(keys)
    return result

@timed('local.fine_mask_review_selection')
def plan_supplemental_frames(inventory,tables,drafts,maximum_frames=12,excluded_keys=(),excluded_frames=()):
    """Select meaningful conflicting regions by marginal measured-surface gain."""
    bykey={mask_key(m):m for m in inventory['masks']};byframe={};regions={};scores={};excluded=set(excluded_keys)
    for pid,d in drafts.items():
        parent_size=sum(int(m.get('source_count',0)) for m in inventory['masks'] if str(m['parent_id'])==str(pid))
        frames=max(1,len({m['frame_id'] for m in inventory['masks'] if str(m['parent_id'])==str(pid)}))
        threshold=max(8,int(.002*parent_size/frames))
        for k in d.get('weak_keys',[]):
            if k in excluded:continue
            m=bykey[k];f=m['frame_id'];c=d['confidence'][k];flags=set(c.get('flags',[]));area=int(m.get('source_count',0))
            if f in excluded_frames or area<threshold:continue
            conflict=bool(flags&{'raw_graph_alternative_disagrees','raw_equivalent_variable'})
            # Descriptor absence alone or a comfortably separated proposal is no task.
            if not conflict and float(c['gap'])>=.10:continue
            byframe.setdefault(f,[]).append(k)
            regions[k]=rows_of(m) if m.get('support') else np.array([],np.int64)
            scores[k]=(1-float(c['gap']))*np.sqrt(min(area,2000))*(1.5 if conflict else 1.)
    selected=[];tasks={};seen={};initial=None
    for k in excluded:
        if k not in bykey or not bykey[k].get('support'):continue
        p=str(bykey[k]['parent_id']);seen[p]=np.union1d(seen.get(p,np.array([],np.int64)),rows_of(bykey[k]))
    def gain(k):
        m=bykey[k];p=str(m['parent_id']);r=regions[k]
        if not len(r):return scores[k]
        novel=1-len(np.intersect1d(r,seen.get(p,np.array([],np.int64)),assume_unique=True))/len(r)
        return scores[k]*novel
    available=set(byframe)
    while available and len(selected)<maximum_frames:
        ranked={f:sorted(byframe[f],key=lambda k:(-gain(k),k))[:8] for f in available}
        values={f:sum(gain(k) for k in ks) for f,ks in ranked.items()}
        f=max(available,key=lambda f:(values[f],f));value=values[f]
        if initial is None:initial=value
        # A small residue is left to local inference; do not fill an allowance.
        if value<=0 or value<.15*initial:break
        ks=[k for k in ranked[f] if gain(k)>=.2*scores[k]]
        available.remove(f)
        if not ks:continue
        selected.append(f);tasks[f]=ks
        for k in ks:
            p=str(bykey[k]['parent_id']);seen[p]=np.union1d(seen.get(p,np.array([],np.int64)),regions[k])
    pending={p for p,d in drafts.items() if d.get('weak_keys')}
    covered={str(bykey[k]['parent_id']) for ks in tasks.values() for k in ks}
    return {'schema':'conditional_supplemental_anchor_plan','frames':selected,'tasks_by_frame':tasks,
        'total_weak_masks':sum(len(d.get('weak_keys',[])) for d in drafts.values()),
        'requested_masks':sum(map(len,tasks.values())),'complete_review_coverage':False,
        'quality_accepted':False,'parents_without_supplement':sorted(pending-covered,key=int)}

@timed("local.fine_point_growth")
def complete_parent_points(points,normals,colors,rows,locked,fixed_ids,policy=None,return_diagnostics=False):
    """Existing fixed-ID growth; disconnected support gets explicit spatial inference."""
    from .fine_point_growth import build_parent_point_graph,grow_points_fixed_ids
    rows=np.asarray(rows,np.int64);locked=np.asarray(locked,np.int32)
    if len(fixed_ids)==1:
        owner=np.full(len(rows),fixed_ids[0],np.int32);audit={'inferred_points':int(np.count_nonzero(locked==0)),
            'disconnected_fallback_points':0,'low_confidence_points':0,'quality_accepted':False}
        diagnostics={'review_reason':np.zeros(len(rows),np.uint8),'runner_id':np.zeros(len(rows),np.int32)}
        return (owner,audit,diagnostics) if return_diagnostics else (owner,audit)
    graph=build_parent_point_graph(points,normals,colors,rows,policy)
    draft=grow_points_fixed_ids(graph,locked,fixed_ids);owner=draft['owner'];missing=np.flatnonzero(owner==0)
    if len(missing):
        # Work only inside this parent. RGB and normal penalties are already used
        # by graph growth; remaining components have no finite path to any root.
        anchors=np.flatnonzero(locked>0)
        if not len(anchors):raise ValueError('No same-parent measured identity support')
        _,nearest=cKDTree(points[rows[anchors]]).query(points[rows[missing]],workers=1)
        owner[missing]=locked[anchors[nearest]]
    if np.any(owner[locked>0]!=locked[locked>0]) or np.any(owner<=0) or not set(owner)<=set(fixed_ids):raise ValueError('Invalid complete point proposal')
    reason=draft['review_reason'].copy();reason[missing]|=1
    audit={'inferred_points':int(np.count_nonzero(locked==0)),'disconnected_fallback_points':len(missing),
           'low_confidence_points':int(np.count_nonzero(reason)),'quality_accepted':False}
    diagnostics={'review_reason':reason,'runner_id':draft['runner_id']}
    return (owner,audit,diagnostics) if return_diagnostics else (owner,audit)


@timed("local.fine_matching")
def match_joint_parents(out,inventory,tables,binding,backend,cache):
    from .stages.fine_mask_hierarchy import parent_checkpoint
    out=Path(out);drafts={}
    with np.load(inventory['source_geometry']['path']) as z:points=z['points'].copy()
    from .progress import report
    for n,pid in enumerate(inventory['parent_ids']):
        p=str(pid);key={'phase_key':binding['key'],'parent_id':pid,'table_sha':json_sha(tables[p]),'model':backend.binding}
        drafts[p]=parent_checkpoint(out/'parent_assignments'/(p+'.json'),key,inventory,pid,tables[p],
            lambda:ParentEvidence(inventory,pid,tables[p],cache,out/'joint_evidence'/p,points).infer())
        report(n+1,len(inventory['parent_ids']),'parents','fine_joint_matching')
        atomic_json(out/'assignment_drafts.json',drafts)
    atomic_json(out/'matching_audit.json',{'status':'complete','association_mode':'joint_camera_metric',
        'unreviewed_weak_masks':sum(len(d['weak_keys']) for d in drafts.values()),'quality_accepted':False,
        'cache_new_pairs':cache.computes,'cache_hits':cache.hits})


def review_joint_parents(out,inventory,tables,drafts,settings,backend,cache):
    from .fine_review_plan import build_global_batches,check_joint_review_budget
    from .fine_adaptive_review import POLICY as REVIEW_POLICY,allowance,dispatch,second_round_useful
    from .fine_mask_review import (render_frames,request_json,REVIEW_PROMPT,validate_review,apply_outdoor_review,
        validate_identity_merges,resolve_merge_decisions,apply_identity_merges)
    from .fine_mask_assignment import reconcile_source_claims
    from .progress import report
    out=Path(out);folder=out/'review';folder.mkdir(exist_ok=True);bykey={mask_key(m):m for m in inventory['masks']}
    ledger=json.loads((folder/'ledger.json').read_text()) if (folder/'ledger.json').exists() else {'frames':[],'requests':{}}
    original_tables=json.loads((out/'seed_tables.json').read_text())
    with np.load(inventory['source_geometry']['path']) as z:points=z['points'].copy()
    extra={p:{} for p in tables};reviews={};all_batches=[];all_plans=[];previous_useful=True;merge_groups=[]
    for round_id,cap in enumerate(REVIEW_POLICY['round_frame_limits'],1):
        if not previous_useful:break
        path=folder/('round_'+str(round_id)+'_plan.json')
        if path.exists():saved=json.loads(path.read_text());plan=saved['selection'];batches=saved['batches']
        else:
            maximum=min(cap,max(0,(len(inventory['frames'])-1)//5-len(ledger.get('frames',[]))))
            if round_id==1:plan=plan_supplemental_frames(inventory,tables,drafts,maximum)
            else:plan=plan_supplemental_frames(inventory,tables,drafts,maximum,
                excluded_keys={k for p in extra.values() for k in p},excluded_frames=set(ledger.get('task_frames',[])))
            batches=build_global_batches(inventory,tables,{'review_frames':plan['frames'],'tasks_by_frame':plan['tasks_by_frame'],
                'representation':{k:{'frame_id':f,'reference_mask_keys':[k],'direct':True} for f,ks in plan['tasks_by_frame'].items() for k in ks}},maximum_frames=3,maximum_masks=24)
            reserved=ledger;accepted=[]
            for batch in batches:
                batch['adaptive_round']=round_id
                requested={mask_key(m) for m in batch['masks']};constraints={}
                for p,d in drafts.items():
                    for equivalent in d.get('raw_equivalence_groups',[]):
                        relevant=set(equivalent)&requested
                        fixed={original_tables[p]['labels'][k] for k in equivalent if k in original_tables[p]['labels']}
                        fixed.update(extra[p][k] for k in equivalent if k in extra[p])
                        for k in sorted(relevant):constraints.setdefault(p,{})[k]={'must_agree_with_seed_entities':sorted(fixed),'must_agree_with_mask_keys':sorted(relevant-{k})}
                batch['source_constraints']=constraints
                if not allowance(inventory,tables,reserved,batch)['accepted']:continue
                reserved=dispatch(reserved,batch,inventory,tables);accepted.append(batch)
            batches=accepted;atomic_json(path,{'selection':plan,'batches':batches})
        corrections=0;requested_count=0
        for n,batch in enumerate(batches):
            pictured={mask_key(m) for m in batch['masks']}
            for p in batch['parents']:
                for f in batch['reference_frames']:
                    for e in tables[p]['entities']:
                        ms=[bykey[k] for k,v in tables[p]['labels'].items() if v==e['entity_id'] and bykey[k]['frame_id']==f]
                        if ms:pictured.add(mask_key(max(ms,key=lambda m:m['source_count'])))
            target=folder/('round_'+str(round_id))/str(n);display={**inventory,'masks':[bykey[k] for k in sorted(pictured)]}
            with PROFILE.span('local.fine_mask_review_render'):
                images,views=render_frames(display,batch['review_frames']+batch['reference_frames'],list(map(int,batch['parents'])),target/'images')
            ledger=dispatch(ledger,batch,inventory,tables);atomic_json(folder/'ledger.json',ledger)
            req,res,obs=request_json(settings,batch,REVIEW_PROMPT,images,views,target,validate_review)
            labels=validate_review(req,res);apply_outdoor_review(tables,req,res)
            merge_groups+=validate_identity_merges(req,res)
            for k,e in labels.items():
                p=str(bykey[k]['parent_id']);corrections+=int(drafts[p]['labels'][k]!=e);extra[p][k]=e
            requested_count+=len(labels);reviews[str(round_id)+'_'+str(n)]={'parent_ids':list(map(int,batch['parents'])),'observations':obs}
            report(n+1,len(batches),'batches','fine_supplemental_review_round_'+str(round_id))
        for pid in inventory['parent_ids']:
            p=str(pid)
            if extra[p]:
                with PROFILE.span('local.fine_review_anchor_propagation',parent_id=pid):
                    drafts[p]=ParentEvidence(inventory,pid,original_tables[p],cache,out/'joint_evidence'/p,points).infer_reviewed(
                        extra[p],resolve_merge_decisions(merge_groups))
            reconcile_source_claims([bykey[k] for k in drafts[p]['labels']],drafts[p])
            if drafts[p]['review_keys']:raise ValueError('RAW_EQUIVALENCE_CONFLICT parent '+p)
        conflicts=sum('raw_graph_alternative_disagrees' in c.get('flags',[]) for d in drafts.values() for k,c in d.get('confidence',{}).items() if k not in extra[str(bykey[k]['parent_id'])])
        previous_useful=second_round_useful(corrections,requested_count,conflicts)
        all_batches+=batches;all_plans.append({'round':round_id,'selection':plan,'corrections':corrections,'requested_masks':requested_count,'further_round_useful':previous_useful})
    accepted_merges=resolve_merge_decisions(merge_groups)
    if accepted_merges:
        merged_tables,merged_drafts,_=apply_identity_merges(tables,drafts,accepted_merges)
        tables.clear();tables.update(merged_tables);drafts.clear();drafts.update(merged_drafts)
    atomic_json(folder/'ledger.json',ledger);atomic_json(folder/'plan.json',all_batches);atomic_json(folder/'supplemental_plan.json',all_plans)
    atomic_json(folder/'audit.json',{'followup_budget':check_joint_review_budget(inventory['frames'],ledger),
        'adaptive_policy':REVIEW_POLICY,'rounds':all_plans,'remaining_unreviewed_weak_masks':sum(len(d['weak_keys']) for d in drafts.values()),
        'complete_review_coverage':False,'quality_accepted':False,
        'identity_merges':accepted_merges,'merge_proposals':merge_groups})
    return reviews


def grow_joint_points(out,coarse,inventory,tables,drafts,binding):
    from .fine_point_growth import freeze_mask_assignments,build_locked_support,restore_nested_mask_roots,missing_identity_seed_rows,ORIGIN,validate_completed_owner
    from .progress import report
    out=Path(out);coarse_owner=np.load(Path(coarse)/'final_owner.npy')
    receipt=freeze_mask_assignments(inventory,tables,drafts);atomic_json(out/'mask_assignment_receipt.json',receipt)
    state=build_locked_support(receipt,inventory['masks'],coarse_owner,inventory.get('view_groups',{}).get('frame_to_group',{}))
    protected={k:e for table in tables.values() for k,e in table['labels'].items()}
    for batch in json.loads((out/'review/plan.json').read_text()):
        for m in batch['masks']:
            k=mask_key(m);protected[k]=receipt['labels'][k]
    state=restore_nested_mask_roots(state,receipt,inventory['masks'],protected,coarse_owner)
    root_review_rows=state.audit.get('missing_identity_root_review_rows',{})
    with np.load(inventory['source_geometry']['path']) as z:
        points=z['points'].copy();colors=z['colors'].copy();normals=z['normals'].copy() if 'normals' in z.files else None
    result=state.owner.copy();origin=state.origin.copy();audits={}
    root_review={int(k):np.asarray(v,np.int64) for k,v in state.audit.get('missing_identity_root_review_rows',{}).items()}
    reasons=np.zeros(len(result),np.uint8);runners=np.zeros(len(result),np.int32)
    for n,pid in enumerate(inventory['parent_ids']):
        rows=np.flatnonzero(coarse_owner==pid);fixed=[int(k) for k,v in receipt['metadata'].items() if v['parent_id']==pid]
        cp=out/'point_growth'/(str(pid)+'.json');arrays=cp.with_suffix('.npz')
        key={'phase_key':binding['key'],'parent_id':pid,'receipt_sha':receipt['receipt_sha']}
        if cp.exists():
            saved=json.loads(cp.read_text())
            if saved['binding']!=key:raise ValueError('Joint point checkpoint changed')
            nested_assets(saved['arrays'])
            with np.load(arrays) as z:
                if not np.array_equal(z['source_rows'],rows):raise ValueError('Joint point row domain changed')
                owner=z['owner'].copy();diagnostics={k:z[k].copy() for k in ('review_reason','runner_id')}
            detail=saved['audit']
        else:
            owner,detail,diagnostics=complete_parent_points(points,normals,colors,rows,state.owner[rows],fixed,return_diagnostics=True)
            diagnostics['review_reason'][np.isin(rows,state.conflict_rows)]|=32
            detail['low_confidence_points']=int(np.count_nonzero(diagnostics['review_reason']))
            write_npz(arrays,source_rows=rows,owner=owner,**diagnostics);atomic_json(cp,{'binding':key,'arrays':asset(arrays),'audit':detail})
        reasons[rows]=diagnostics['review_reason'];runners[rows]=diagnostics['runner_id']
        mandatory=np.concatenate([np.asarray(v,np.int64) for identity,v in root_review_rows.items()
            if int(receipt['metadata'][identity]['parent_id'])==int(pid)]) if any(
                int(receipt['metadata'][identity]['parent_id'])==int(pid) for identity in root_review_rows) else np.array([],np.int64)
        # A provisional geometric winner is not evidence for an identity that
        # lost every seed lock. Always send its uniquely supported root rows
        # to point review, even when geometry provisionally claimed them.
        reasons[mandatory]|=32
        result[rows]=owner;origin[rows[state.owner[rows]==0]]=ORIGIN['geometry'];audits[str(pid)]=detail
        report(n+1,len(inventory['parent_ids']),'parents','fine_point_grow')
    # Root-candidate identities are explicitly pending point-level GPT review;
    # every other fixed identity and the full source domain must already close.
    pending_root_ids={identity for identity,rows in root_review_rows.items() if len(rows)}
    provisional_metadata={k:v for k,v in receipt['metadata'].items() if k not in pending_root_ids}
    validate_completed_owner(result,state.owner,coarse_owner,provisional_metadata)
    write_npz(out/'point_growth_draft.npz',owner=result,locked_owner=state.owner,assignment_origin=origin,review_rows=np.flatnonzero(reasons),review_reason=reasons,runner_id=runners)
    atomic_json(out/'point_growth_audit.json',{'parents':audits,'seed_audit':state.audit,
        'missing_identity_root_review_rows':root_review_rows,'quality_accepted':False,
        'low_confidence_points':sum(a['low_confidence_points'] for a in audits.values()),
        'disconnected_fallback_points':sum(a['disconnected_fallback_points'] for a in audits.values()),
        'complete_review_coverage':False,'association_mode':'joint_camera_metric'})
