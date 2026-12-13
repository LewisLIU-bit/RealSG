"""Read-only node/parent selection and inherited-region display metadata."""
from pathlib import Path
import json
import numpy as np


def inspection_selection(map_path,node_ids=None,parent_id=None):
    path=Path(map_path);graph=json.loads(path.read_text());nodes=graph['object_nodes']['nodes']
    selected=None if node_ids is None else set(map(int,node_ids))
    if parent_id is not None:
        hierarchy=path.with_name('hierarchy.json')
        if not hierarchy.is_file():raise ValueError('Parent focus requires hierarchy.json beside the fine map')
        parents=json.loads(hierarchy.read_text())['child_to_parent']
        children={int(i) for i,p in parents.items() if int(p)==int(parent_id)}
        if not children or not children<=set(map(int,nodes)):raise ValueError('Parent focus requires the matching fine topology map')
        selected=children if selected is None else children & selected
    if selected is not None:
        missing=selected-set(map(int,nodes))
        if missing or not selected:raise ValueError('Requested nodes absent from this map: '+str(sorted(missing)))
    roles={int(i):n.get('node_role') for i,n in nodes.items() if n.get('node_role')}
    # Historical compact products keep this provenance in fine_semantics, not map nodes.
    semantics=path.parent/'construction/final/fine_semantics.json'
    if semantics.is_file() and path.name=='topology_map_fine.json':
        for i,row in json.loads(semantics.read_text()).items():
            if int(i) in roles:continue
            provider=row.get('provider','')
            if provider=='coarse_parent_remaining_region':roles[int(i)]='inherited_remainder'
            elif provider=='coarse_parent_inheritance':roles[int(i)]='inherited_whole'
            else:roles[int(i)]='reviewed_object'
    return selected,roles


def inspection_colors(point_ids,colors,selected,roles):
    colors=np.array(colors,copy=True)
    inherited=[i for i,role in roles.items() if role=='inherited_remainder']
    colors[np.isin(point_ids,inherited)]=[.55,.55,.55]
    if selected is not None:colors[~np.isin(point_ids,list(selected))]=[.85,.85,.85]
    return colors
