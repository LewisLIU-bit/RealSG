"""Conservative geometry guard for coarse assembly membership."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
CONTENT_RELATIONS={"shelf_contents","storage_contents","seating_contents","bed_contents","table_contents","tabletop_clutter","workstation_equipment","piano_contents","adjacent_storage_group","adjacent_seating_group","window_assembly","same_opening_door_leaves","same_door_assembly","continuous_wall","continuous_floor","continuous_ceiling","modular_assembly","adjacent_plant_group"}
POLICY={"schema":"coarse_host_contamination_diagnostic_v2","small_member_fraction":0.08,"detached_distance_m":0.08,"detached_vertical_gap_m":0.15,"min_member_points":32}
def _surface_distance(a,b):
    if len(a)==0 or len(b)==0:return float("inf")
    if len(a)>len(b):a,b=b,a
    return float(cKDTree(b).query(a,k=1,workers=1)[0].min())
def guard_reviews(reviews,points,owner,semantics,policy=None):
    cfg=dict(POLICY);cfg.update(policy or {});points=np.asarray(points);owner=np.asarray(owner)
    counts={int(i):int(n) for i,n in zip(*np.unique(owner[owner>0],return_counts=True))};out=[];audit=[]
    for review in reviews:
        if not review.get("active_for_partition"):out.append(review);continue
        members=[int(i) for i in review.get("members",[])];relation=review.get("decision",{}).get("relation")
        rec={"members":members,"relation":relation,"vetoed":[],"reason":None}
        if len(members)<2 or relation in CONTENT_RELATIONS:
            review=dict(review);review["guard"]=rec;out.append(review);audit.append(rec);continue
        host=max(members,key=lambda i:counts.get(i,0));host_rows=np.flatnonzero(owner==host);kept=[host]
        for member in members:
            if member==host:continue
            rows=np.flatnonzero(owner==member);fraction=len(rows)/max(1,len(host_rows))
            if len(rows)<cfg["min_member_points"] or fraction>cfg["small_member_fraction"]:
                kept.append(member);continue
            d=_surface_distance(points[rows],points[host_rows]);bs=(points[rows].min(0),points[rows].max(0));bh=(points[host_rows].min(0),points[host_rows].max(0));gap=max(0.0,bs[0][2]-bh[1][2],bh[0][2]-bs[1][2])
            if d>=cfg["detached_distance_m"] and gap>=cfg["detached_vertical_gap_m"]:rec["vetoed"].append({"member":member,"host":host,"point_count":len(rows),"fraction":fraction,"surface_distance_m":d,"vertical_gap_m":float(gap)})
            else:kept.append(member)
        review=dict(review);review["guard"]=rec
        if rec["vetoed"]:
            rec["reason"]="detached_small_member_diagnostic_only"
        out.append(review);audit.append(rec)
    return out,{"policy":cfg,"reviews":audit,"vetoed_members":0,"flagged_members":int(sum(len(x["vetoed"]) for x in audit))}
