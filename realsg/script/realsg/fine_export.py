"""Final fine mask/features/PLY exporter shared by the derived AMG hierarchy."""
import copy,json,subprocess,sys,os,tempfile
from pathlib import Path
import numpy as np
from realsg.frontend_contract import json_sha
DINO_WORKER=Path(__file__).parent/'stages/dinov3_visual_embeddings.py'


def write_export_json(path,value):
    """Stream large evidence tables; commit only after a complete serialization."""
    path=Path(path)
    fd,pending=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
            stream.write(chr(10));stream.flush();os.fsync(stream.fileno())
        os.replace(pending,path)
    finally:
        if os.path.exists(pending):os.unlink(pending)



def node_observation(observation,identity,transport_cache=None):
    """Copy node addresses; reference immutable evidence without transport arrays."""
    row={**observation,'proposal_id':identity,
         'observation_id':'fine_'+identity+'_'+observation['observation_id']}
    receipt=observation.get('transport_receipt')
    if isinstance(receipt,dict):
        receipt_key=id(receipt)
        if transport_cache is not None and receipt_key in transport_cache:
            row['transport_receipt']=transport_cache[receipt_key]
            return row
        # Exact arrays remain in the immutable paid request referenced by row.
        # They describe request encoding, not additional object measurements.
        compact={k:v for k,v in receipt.items()
                 if k not in {'original_images','request_images','original_sha256','test_transport'}}
        for key in ('original_images','request_images','original_sha256'):
            if key in receipt:
                compact[key+'_count']=len(receipt[key])
                compact[key+'_sha256']=json_sha(receipt[key])
        row['transport_receipt']=compact
        if transport_cache is not None:transport_cache[receipt_key]=compact
    return row


def split_unresolved_owner(owner,metadata):
    """Keep unresolved points in hierarchy coverage without inventing object nodes."""
    owner=np.asarray(owner,dtype=np.int32).copy();unresolved=np.zeros(len(owner),dtype=bool)
    for key,value in metadata.items():
        if value.get('node_role')!='unresolved_collection':continue
        selected=owner==int(key);unresolved[selected]=True;owner[selected]=0
    if np.any(unresolved & (owner>0)):raise ValueError('Unresolved rows also have a fine object owner')
    return owner,unresolved

def export_fine_level(source_path,source,owner,metadata,reviews,support_path,out,coarse_observations):
    from realsg.frontend_export import _fit_node_geometry,_write_ply
    from realsg.entity_incidence import owner_rows
    from realsg.text_features import TEXT_DIR,_text_manifest
    out=Path(out);support_path=Path(support_path);ids=sorted(metadata,key=int)
    # Final guard at the DINO boundary. Earlier outdoor/reconciliation stages
    # may replace the compact source domain or owner partition during a resume.
    # Rebuild only the deterministic projected support if its frozen owner hash
    # differs from the exact owner array about to be exported.
    from realsg.frontend_contract import json_sha
    support=json.loads(support_path.read_text()) if support_path.is_file() else None
    expected_support_hash=json_sha(np.asarray(owner,dtype=np.int64).tolist())
    if support is None or support.get('owner_partition_sha256') != expected_support_hash:
        import shutil
        if support_path.parent.exists():shutil.rmtree(support_path.parent)
        from realsg.entity_incidence import build_measurement_support
        build_measurement_support(source_path,owner,output_dir=support_path.parent)
    points=None
    features={};semantics={};observations={};spaces={};transport_cache={}
    if ids:
        visual=out/'visual_features'
        subprocess.run([sys.executable,str(DINO_WORKER),
            '--source-manifest',str(source_path),
            '--owner',str(out/'fine_owner.npy'),'--support-manifest',str(support_path),'--output',str(visual)],check=True)
        vf=json.loads((visual/'features.json').read_text());vo=json.loads((visual/'observations.json').read_text())
        from sentence_transformers import SentenceTransformer
        spec,_=_text_manifest();space='sbert_name_or_description384_v1:'+json_sha(spec)
        visual_spec=json.loads((visual/'visual_manifest.json').read_text())['policy']
        spaces={space:{**spec,'modality':'text'},visual_spec['feature_space_id']:{**visual_spec,'modality':'visual'}}
        model=SentenceTransformer(str(TEXT_DIR),device='cpu')
        values=model.encode([metadata[i]['description'] if metadata[i]['name']=='unknown' else metadata[i]['name'] for i in ids],convert_to_numpy=True,normalize_embeddings=False,show_progress_bar=False)
        for i,vector in zip(ids,values):
            parent=str(metadata[i]['parent_id'])
            inherited=metadata[i].get('inherited_from_parent',False)
            prior=metadata[i].get('observations',coarse_observations.get(parent,[]) if inherited else reviews.get(parent,{}).get('observations',[]))
            # Only node-local addresses change. Nested evidence is immutable
            # and shared across siblings instead of copied once per identity.
            rows=[node_observation(obs,i,transport_cache) for obs in [*prior,*vo[i]]]
            refs=[r['observation_id'] for r in rows]
            visual_feature=copy.deepcopy(vf[i]);visual_feature['source_observations']=['fine_'+i+'_'+r for r in visual_feature['source_observations']]
            features[i]={'visual':visual_feature,'text':{'valid':True,'values':vector.astype(np.float32).tolist(),
                'feature_space_id':space,'source_observations':refs,'provenance':spec}}
            semantics[i]={'name':metadata[i]['name'],'description':metadata[i]['description'],
                          'name_status':'unknown' if metadata[i]['name']=='unknown' else 'predicted','provider':metadata[i].get('semantic_provider','post_segmentation_candidate_review_GPT'),'evidence_refs':refs,
                           'node_role':metadata[i].get('node_role','reviewed_object'),
                           'parent_point_fraction':metadata[i]['parent_point_fraction'],'prior_member_ids':metadata[i].get('prior_member_ids',[])}
            semantics[i].update({k:metadata[i][k] for k in ('entity_type','entity_reason') if k in metadata[i]})
            observations[i]=rows
    with np.load(source['source_geometry']['path'],allow_pickle=False) as data:points=data['points']
    nodes={}
    for i, rows in zip(ids, owner_rows(owner, ids), strict=True):
        center,shape,method=_fit_node_geometry(points[rows])
        nodes[i]={'id':i,'name':metadata[i]['name'],'position':center,'box_center':(np.asarray(center)+shape['center_offset']).tolist(),'shape':shape,'point_count':len(rows),
            'visual_embedding':features[i]['visual']['values'],'text_embedding':features[i]['text']['values'],
            'name_status':'unknown' if metadata[i]['name']=='unknown' else 'predicted','parent_id':str(metadata[i]['parent_id']),'box_method':method,
            'node_role':metadata[i].get('node_role','reviewed_object'),
            'parent_point_fraction':metadata[i]['parent_point_fraction'],
            'support_group_count':len(metadata[i]['support_groups'])}
        if 'entity_type' in metadata[i]:nodes[i]['entity_type']=metadata[i]['entity_type']
    graph={'object_nodes':{'nodes':nodes},'edge_hypotheses':{},
        'geometry_provenance':{'source':'instance_cloud_fine.ply',
        'length_unit':'m','coordinate_frame':source['coordinate_frame'],'completed_geometry':False,
        'row_mapping':'construction/final/hierarchy.npz:fine_export_to_source_row'},
        'pipeline_provenance':{'frontend':'shared AMG backtracking from first-round GPT; parent-constrained fine assembly','GT_used_for_generation':False}}
    edges={}
    for a_idx,a in enumerate(ids):
        for b in ids[a_idx+1:]:
            delta=np.asarray(nodes[b]['position'])-nodes[a]['position'];distance=float(np.linalg.norm(delta))
            if 0<distance<1.:
                edges[a+'_'+b]={'source_id':a,'target_id':b,'distance':distance,'direction':(delta/distance).tolist(),'description':'next to'}
    graph['edge_hypotheses']={'default_hypothesis':{'id':'default_hypothesis','confidence':1.,'edges':edges}}
    for i in ids:
        refs={row['observation_id'] for row in observations[i]}
        if len(refs)!=len(observations[i]): raise ValueError('Duplicate fine observation ID')
        for modality in ('visual','text'):
            feature=features[i][modality];values=np.asarray(feature.get('values',[]))
            if (not feature.get('valid') or values.shape!=(384,) or not np.isfinite(values).all()
                    or np.linalg.norm(values)==0 or not feature.get('source_observations')
                    or not set(feature['source_observations'])<=refs):
                raise ValueError('Invalid or detached fine '+modality+' feature: '+i)
    rows=np.flatnonzero(owner>0);labels=owner[rows]
    colors=np.column_stack((labels%255,labels//255%255,labels//255**2%255)).astype(np.uint8)
    _write_ply(out/'instance_cloud_fine.ply',points[rows],colors)
    for name,value in [('topology_map_fine.json',graph),('features.json',features),('semantics.json',semantics),('observations.json',observations)]: write_export_json(out/name,value)
    write_export_json(out/'semantic_manifest.json',{'schema':'realsg_fine_semantic_v1','feature_spaces':spaces,
        'owner_partition_sha256':expected_support_hash,'build_frame_ids':[str(f['frame_id']) for f in source['frames']], 'GT_used':False})
    return rows
