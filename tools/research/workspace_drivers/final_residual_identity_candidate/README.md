# Final residual identity bundle — isolated research prototype

Status: pure helper, signed cached-original adapter and synthetic behavior
contracts implemented. No scene replay, AP result, model/API call, training,
new graph node publication, production registration or v19 change is claimed.
The old `native_anchor_candidate` sources and frozen artifacts are not inputs
to this prototype and are not edited. This is one coherent next hypothesis,
not a collection of parameter variants or completed method-count additions.

The hypothesis addresses a causal gap in the prior residual candidate: its
whole-peer evidence and score were computed before native protected points
were removed. A large whole entity can leave a small carved residual that
still becomes a new entity. Raising/lowering that inherited score does not
establish a new identity. The bundle checks the **actual final residual**,
preserves a proven native identity, and binds the resulting ownership to
permitted semantic and part identity publication.

## Implemented decision and publication contracts

`final_residual_identity.admit_final_residuals` accepts:

- `native_masks[I,N]` and `final_residuals[R,N]`: bool, exclusive within and
  across the two sources on one measured XYZ domain. Ownership arbitration
  and mesh smoothing must have already finished before this call.
- `frame_labels[F,N]`: labels recomputed by depth-visible projection into
  original PNGs. `-1` is unknown/occluded, `0` visible unassigned, and positive
  integers are opaque original frame-local mask identities.
- `native_expected[I,F]`: unambiguous original local IDs from the **same-stage
  native tracks**, with `-1` for ambiguous/absent mappings. Whole-peer expected
  IDs, source scores, category names and GT are not accepted arguments.
- `camera_centers[F,3]`: metric centers from original camera-to-world poses.
  At least two originals separated by 0.15 m are required; crops or frame
  aliases at the same camera do not supply independent support.
- `raw_whole_relation[F,I+R,I+R]` and `raw_audited[F,I+R]`: computed on these
  exact final native/residual masks using original pre-exclusion raw SAM.
  A diagonal true means an actual raw mask contains that row. A skipped
  visible row is explicitly unaudited and cannot prove absence of a common
  whole. The adapter's raw minimum is 32 visible vertices, distinct from the
  helper's 16 positive vertices per original view; this gap remains unknown.

If a residual shares one native's original local identity in two separated
cameras, only points supporting that identity in two originals extend that
native. All other residual points stay measured and unowned. The authoritative
track ID remains binding even if arbitration removed the native overlap;
such removal must not turn the carved residual into a new object. Multiple
native mappings abstain, and insufficient same-native evidence cannot fall
back to fresh admission.

A fresh entity needs its own final positive views, at least 16 final points
corroborated in two separated originals, the existing 100-point fresh threshold,
an actual raw whole supporting the residual in separated originals, and
completed raw audits against every visible competitor. Shared original local
identity or a raw mask containing both this residual and another candidate
withholds a fresh identity. A view with two substantial positive identities
(each at least 16 vertices) is ambiguous instead of choosing its dominant ID.
These are admission decisions, not calibrated mask-quality or existence scores.

`publication_identity_plan(result, audit, native_keys, source_peer_indices)`
returns source row references, exact publication-mask hash, native identity
extension proofs, and an entity-by-native semantic/part transfer matrix.
Existing native rows may preserve their own cached name and part parent;
fresh rows have no native transfer permission and default to `unlabeled object`.
This plan does not prove a new part, relation, fresh name or hidden geometry.

Before existing overlap-based name/part publication,
`guard_native_semantic_part_overlap(actual_native_overlap, plan)` zeros every
unproven transfer, including even a perfect whole-peer overlap for a fresh row.
`validate_final_mask_binding` checks the exact input masks, and
`validate_publication_binding` checks the exact output masks. Any later point
assignment/smoothing must recompute the original-view proof and plan. Rejected
residual measurements must be published with the existing explicit unowned
surface guard; an AP adapter must not expand a missing label onto them.

## Explicit signed cache adapter

`cached_original_adapter.py` reads original PNG/depth/pose/raw SAM and original
native track observations. It imports neither old candidate code nor a model,
pipeline, GT loader or evaluator. It verifies source hashes before reading and
again before committing its completion receipt. Dense `F*N` temporary labels
use a temporary disk mmap, then are removed. Output directories must be new.
An incomplete output with no completion receipt is not a successful result.

The capture JSON has the exact keys below (all paths are absolute and signed):

```json
{
  "schema": "eviscene.final_residual_original_capture.v1",
  "coordinate_frame": "world_meters",
  "pose_convention": "camera_to_world",
  "rgb_depth_registered": true,
  "depth_scale": 1000.0,
  "intrinsics_depth": [[525, 0, 320], [0, 525, 240], [0, 0, 1]],
  "intrinsics_color": [[525, 0, 320], [0, 525, 240], [0, 0, 1]],
  "native_keys": ["opaque-native-key"],
  "final_package": {"path": "/absolute/exact_final_masks.npz", "sha256": "..."},
  "native_tracks": {"path": "/absolute/same_stage_native_tracks.json", "sha256": "..."},
  "frames": [{
    "frame_id": "original-frame-id",
    "pose": {"path": "/absolute/pose.txt", "sha256": "..."},
    "depth": {"path": "/absolute/depth.png", "sha256": "..."},
    "original_mask": {"path": "/absolute/original_mask.png", "sha256": "..."},
    "raw_mask_cache": {"path": "/absolute/raw_sam.npz", "sha256": "..."}
  }],
  "construction_contract": {
    "GT_used": false, "new_API_calls": 0,
    "training": false, "original_cached_views": true
  }
}
```

The intrinsic values above are schema examples, not scene defaults. The caller
must export the actual frozen intrinsics and depth scale. Unregistered RGB-D
requires an explicit calibrated extrinsic adapter; this prototype refuses it.
The final NPZ permits only `xyz[N,3]`, `native_masks[I,N]`,
`final_residuals[R,N]`, `native_keys[I]` and `source_peer_indices[R]`.
The raw SAM NPZ must include original `packed_masks` (`uint8`, big-endian
`packbits` on the width axis) and integer `shape[K,H,W]` on the original PNG
pixel grid. It is not a cache of self-rendered final geometry.

```sh
python cached_original_adapter.py --capture /absolute/capture.json \
  --output /absolute/new_isolated_evidence_directory
python -m unittest discover -s v20_work/final_residual_identity_candidate \
  -p 'test_*.py' -v
python v20_work/final_residual_identity_candidate/validate_offline.py
```

The adapter saves `final_residual_identity.npz`,
`publication_identity_plan.json` and a signed completion receipt. The receipt
is evidence preparation, **not** a completed cloud/graph replay or AP result.
The offline validator runs the 25 synthetic contracts and checks 11 old current
source files plus seven frozen 0011 source copies against the recorded local
baseline. Its source scope is local bytes; it does not claim to verify WSL
completion, the entire historical artifact tree or any AP receipt.

## Integration still required and risks

1. Export a signed exact-final package from the real cross-source ownership
   stage, including masks after its last smoothing step. Bind native row keys,
   same-stage graph/part state, complete tracks, observed domain and exact cloud
   to the actual replay before accepting the package. The isolated adapter
   verifies its supplied rows/tracks but cannot establish this upstream stage
   binding by itself.
2. Place admission after all ownership arbitration, apply the returned masks,
   preserve native graph keys, honor the semantic/part matrix, and retain all
   unowned measured points. This prototype does not itself solve upstream
   ownership competition, mutate a graph, validate a new part, or publish PLY.
3. Add causal source provenance and freshly justified ranking. This bundle
   returns **no scores** and does not sanction copying a full-peer score onto
   a truncated geometry. Fresh image naming needs a separately signed binding
   to the final local identities; cached native semantics alone are insufficient.
4. Integrate any independent frozen 2D source with its own signed original-view
   evidence. Exclusive 2D masks cannot by themselves substitute for an audited
   pre-exclusion whole-mask relation. Agreement/disagreement with merged raw
   SAM needs an explicit entity adjudicator; this prototype conservatively
   abstains on a shared raw whole and cannot fix source undersegmentation alone.
5. Only after the coherent bundle is implemented should the original three
   ScanNet scans and 010's two fixed protocols run as full geometry/graph
   replays. No AP test per helper edit was run here. New five-scene results must
   keep their fixed input/GT protocols and development status.

The conservative raw competitor audit can suppress true small/occluded new
objects; known identities with weak point overlap can also abstain. Segmentation
errors shared by all original masks can still bind an incorrect whole identity.
Camera separation is an evidence independence approximation, not statistical
significance. The adapter's disk labels and pairwise view checks may be costly
on 010 and need real scene memory/time validation. Frozen models' learned
priors are not removed by this algorithm. None of these behaviors establishes
improved AP, complete geometry, correct new semantic naming, or generalization.
