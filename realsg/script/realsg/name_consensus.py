"""Deterministic within-region naming consensus; no geometry mutation or model IO."""
from __future__ import annotations
from collections import Counter, defaultdict
from itertools import combinations
import unicodedata
import numpy as np

EPS = 1e-12

def normalize_name(value):
    if not isinstance(value, str): return None
    value = " ".join(unicodedata.normalize("NFKC", value).casefold().split()).strip(" .,:;\"'()")
    if not value or len(value)>128 or any(unicodedata.category(c).startswith("C") for c in value): return None
    return value

def pair_key(a,b): return tuple(sorted((a,b)))

def canonical_name(name, policy):
    name=normalize_name(name)
    return policy.get("orthographic_aliases",{}).get(name,name)

def relation(a,b,policy):
    if a==b: return "exact_alias"
    pair=pair_key(a,b)
    for tier in ("parent_child", "incompatible", "equivalent_by_policy"):
        if pair in {pair_key(*x) for x in policy.get(tier,[])}: return tier
    return "related_unresolved"

def complete_link(names, vectors, policy, *, alias_only=False):
    """Highest minimum cosine first, lexical tie break; never connected components."""
    names=sorted(set(names)); clusters=[(x,) for x in names]; pairs={}
    tau=policy.get("tau_auto")
    if not alias_only and policy.get("cosine_enabled") and tau is None: raise ValueError("Enabled cosine requires calibrated tau")
    for a,b in combinations(names,2):
        score=float(np.dot(vectors[a],vectors[b])); rel=relation(a,b,policy)
        accepted=(not alias_only and policy.get("cosine_enabled",False) and score>=tau and rel not in {"parent_child","incompatible"})
        pairs[pair_key(a,b)]={"names":[a,b],"cosine":score,"relation":rel,"accepted_edge":accepted,
            "edge_tier":("equivalent_by_policy" if rel=="equivalent_by_policy" else "embedding_tentative") if accepted else None,
            "reason": "alias_only" if alias_only else rel if rel in {"parent_child","incompatible"} else "above_calibrated_threshold" if accepted else "below_calibrated_threshold"}
    while True:
        candidates=[]
        for i,j in combinations(range(len(clusters)),2):
            cross=[pairs[pair_key(a,b)] for a in clusters[i] for b in clusters[j]]
            if cross and all(x["accepted_edge"] for x in cross):
                candidates.append((-min(x["cosine"] for x in cross),tuple(sorted(clusters[i]+clusters[j])),i,j))
        if not candidates: break
        _,merged,i,j=min(candidates)
        clusters=[x for k,x in enumerate(clusters) if k not in (i,j)]+[merged];clusters.sort()
    result=[]
    for k, words in enumerate(sorted(clusters)):
        cross=[pairs[pair_key(a,b)] for a,b in combinations(words,2)]
        tier="exact_alias" if len(words)==1 else "embedding_tentative" if any(x["edge_tier"]=="embedding_tentative" for x in cross) else "equivalent_by_policy"
        result.append({"cluster_id":"cluster_%03d"%k,"canonical_names":list(words),"relation_tier":tier})
    return result,[pairs[x] for x in sorted(pairs)]

def reduce_region(observations, members, frame_order, policy, vectors, *, alias_only=False):
    """One request once; per-frame then per-group budgets; exact membership only."""
    seen_requests=set();seen_observations=set(); rows=[];invalid=[]
    for original in sorted(observations,key=lambda x:(x["frame_id"],x.get("observation_id",""))):
        oid=original["observation_id"]; req=original.get("request_sha",oid)
        if oid in seen_observations or req in seen_requests: raise ValueError("Duplicate observation/request; choose active version before reduction")
        seen_observations.add(oid);seen_requests.add(req)
        if original.get("query_state")!="completed" or not original.get("parsed_response",{}).get("protocol_valid",False):
            invalid.append(oid);continue
        parsed=original["parsed_response"]
        name=None if parsed.get("abstain") or not original.get("name_eligible",False) else canonical_name(parsed.get("canonical_name"),policy)
        rr=set(int(x) for x in original.get("source_rows",[]))
        if not rr <= members: raise ValueError("Observation source support outside fixed region")
        if original["frame_id"] not in frame_order: raise ValueError("Frame outside frozen build pool")
        rows.append({"observation_id":oid,"request_sha":req,"frame_id":original["frame_id"],"group_id":original["group_id"],
            "target_uid":original.get("target_uid",oid),"original_name":parsed.get("canonical_name"),"canonical_name":name,
            "source_rows":rr,"scope":parsed.get("level_hypothesis","unresolved"),"extent":parsed.get("extent_hypothesis","unresolved")})
    names=sorted({x["canonical_name"] for x in rows if x["canonical_name"]})
    clusters,pairs=complete_link(names,vectors,policy,alias_only=alias_only)
    lookup={name:c["cluster_id"] for c in clusters for name in c["canonical_names"]}
    byframe=defaultdict(list);frame_group={}
    for r in rows:
        fid=r["frame_id"];byframe[fid].append(r)
        if fid in frame_group and frame_group[fid]!=r["group_id"]: raise ValueError("Frame assigned two groups")
        frame_group[fid]=r["group_id"]
    groups=defaultdict(list)
    for f,g in frame_group.items():groups[g].append(f)
    labels=[c["cluster_id"] for c in clusters]+["__abstain__"]
    frame_scores={f:{label:sum((lookup.get(x["canonical_name"]) or "__abstain__")==label for x in obs)/len(obs) for label in labels} for f,obs in sorted(byframe.items())}
    group_scores={g:{label:sum(frame_scores[f][label] for f in fs)/len(fs) for label in labels} for g,fs in sorted(groups.items())}
    scores={label:sum(gs[label] for gs in group_scores.values())/len(group_scores) for label in labels} if groups else {}
    abstain=scores.get("__abstain__")
    for c in clusters:
        cid=c["cluster_id"];cr=[r for r in rows if r["canonical_name"] in c["canonical_names"]]
        representative=min(cr,key=lambda r:(frame_order[r["frame_id"]],r["target_uid"]))
        source=set().union(*(r["source_rows"] for r in cr))
        c.update({"share":scores[cid],"supporting_groups":sum(gs[cid]>.5 for gs in group_scores.values()),
            "exact_source_coverage":len(source)/len(members),"exact_source_count":len(source),
            "observation_ids":[r["observation_id"] for r in cr],"original_names":sorted({r["original_name"] for r in cr}),
            "representative_name":normalize_name(representative["original_name"]),"representative_frame_id":representative["frame_id"],
            "representative_observation_id":representative["observation_id"],"representative_target_uid":representative["target_uid"]})
    clusters.sort(key=lambda c:(-c["share"],c["representative_name"],c["cluster_id"]))
    winner=clusters[0] if clusters else None
    runner=clusters[1]["share"] if len(clusters)>1 else 0.
    tied=bool(winner and len(clusters)>1 and abs(winner["share"]-runner)<=EPS)
    prediction=winner["representative_name"] if winner and not tied else None
    gates={} if not winner else {"support_groups":winner["supporting_groups"]>=2,"share":winner["share"]+EPS>=2/3,
        "runner_margin":winner["share"]-runner+EPS>=1/3,"abstain_margin":winner["share"]-abstain+EPS>=1/3,
        "exact_coverage":winner["exact_source_coverage"]+EPS>=.1,"relation":winner["relation_tier"] in {"exact_alias","equivalent_by_policy"}}
    reliable=prediction if prediction and all(gates.values()) else None
    scopes=sorted({r["scope"] for r in rows});extents=sorted({r["extent"] for r in rows})
    if not rows: status="no_valid_response"
    elif not winner: status="no_named_candidate"
    elif tied: status="conflicting_top_clusters"
    elif len(groups)==1: status="single_view"
    elif winner["relation_tier"]=="embedding_tentative": status="embedding_tentative"
    elif reliable: status="multiview_supported"
    else: status="multiview_weak"
    extent="conflicting" if len(scopes)>1 or "mixed" in extents else scopes[0] if scopes else "unresolved"
    if groups and abs(sum(scores.values())-1)>EPS: raise ValueError("Vote mass not conserved")
    return {"predicted_name":prediction,"reliable_name":reliable,"name_evidence_status":status,"extent_status":extent,
        "extent_flags":extents,"scope_hypotheses":scopes,"selected_cluster_id":winner["cluster_id"] if prediction else None,
        "representative_observation_id":winner["representative_observation_id"] if prediction else None,
        "candidate_names":[c["representative_name"] for c in clusters],"clusters":clusters,"pair_scores":pairs,
        "effective_frame_count":len(byframe),"effective_group_count":len(groups),"abstain_share":abstain,
        "frame_scores":frame_scores,"group_scores":group_scores,"reliability_gates":gates,
        "exact_source_coverage":winner["exact_source_coverage"] if winner else None,
        "approximate_witness_coverage":None,"source_support_kind":"raw_exact_membership",
        "invalid_observation_ids":invalid,"observation_ids":[r["observation_id"] for r in rows],
        "review_status":"automatic_development_prediction_not_ground_truth"}
