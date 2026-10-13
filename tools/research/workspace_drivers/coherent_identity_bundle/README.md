# Coherent final entity identity — isolated callable research bundle

Status: implemented callable mesh/observed-voxel replay callback, actual-stage
capture, original-anchor preparation, final dual-source adjudication/ranking,
semantic/part ownership publication and final guard. Tests use synthetic data.
No scene AP result, accuracy gain, formal v19 upgrade or new completed method
family is claimed by implementation or control preparation.

The policy is one integrated candidate: provisional native/ESAM ownership is
followed by **exact-final** original-pixel entity evidence, same-native measured
extension, optional independent frozen 2D entity adjudication, freshly justified
ranking, and explicit name/part inheritance. Whole-peer score, core or expected
identity cannot sanction a carved fresh residual. Unknown measurements remain
physical unowned surface, represented by reserved sentinel `255**3-1` rather
than expanded by nearest-neighbor labels.

## Public replay APIs and order

`bundle_replay.validate_context_spec(spec_path, require_evidence=True)` returns
the validated JSON dictionary before fusion mutates a target.
`install_context_fields(context, spec)` installs its declared input fields.
The callback consumes `context.research_bundle_spec_path` and checks the actual
live pre-publication graph, tracks and cloud against the signed stage snapshot.

The launcher uses the v19 profile, appends `bundle_replay` to `FINAL_GEOMETRY`,
and deliberately replaces mutable `POST_PUBLICATION` review with
`[bundle_replay.final_publication_guard]`. The existing pipeline invokes its
canonical publisher once automatically after `FINAL_GEOMETRY`; do not call it
again. The module-like guard exposes `.construct(context)` and permits canonical
box/position/provenance updates while rejecting changes to final XYZ, decoded
point IDs, entity keys, names, confidence, part ancestry or measured part sources.
The bundle writes the whole measured domain, so another background-append stage
is unnecessary. `validate_completed_publication(target, spec_path)` returns the
signed final audit including measured/cleaned clouds and observed graph.

Both `unlabeled_mesh` and `observed_rgbd_voxels` are generic domain choices.
Mesh inputs use ordinary unlabeled geometric segments and the old read-only
anchor proposer plus its positive post-smoothing restoration. Voxels have no
mesh smoothing. Final proof runs after the last smoothing; no later smoothing
or ownership reassignment is accepted without recomputing proof and ranking.

Tiny or mesh-unrepresented native rows may retain actual **signed observed
camera samples before proof**, while their score reference is padded false.
Added measurements therefore receive recomputed quality. Samples cannot steal
an already owned peer/other-native point, and coordinate conflicts remain
unowned. A row still below canonical 16 samples is withheld into the original
opaque native identity registry; no density/coordinate is fabricated. Retired
merged native identities retain their keys/metadata in
`unresolved_native_identities`, with no name/part transfer onto fresh children.

## Exact context schema

```json
{
  "schema": "eviscene.coherent_identity_bundle.context.v1",
  "dataset": "dataset-name",
  "scene": "scene-name",
  "domain_kind": "unlabeled_mesh",
  "source": "/absolute/frozen/dataset-name/scene-name",
  "target": "/absolute/new-candidate/dataset-name/scene-name",
  "inputs": {"manifest": {"path": "/absolute/manifest.json", "sha256": "..."}},
  "camera_info": {"path": "/absolute/_info.txt", "sha256": "..."},
  "anchor_receipt": {"path": "/absolute/positive_anchor_receipt.json", "sha256": "..."},
  "anchor_evidence": {"path": "/absolute/positive_anchor_evidence.npz", "sha256": "..."},
  "peer_provenance": {"prediction_sha256": "...", "preparation": {"manifest_sha256": "..."}},
  "runtime_sources": {},
  "runtime_configuration": {"box_fitting_component_sha256": "...", "canonical_edge_threshold_m": 2.0},
  "independent_entity_receipts": null,
  "construction_contract": {"GT_used": false, "new_API_calls": 0, "training": false},
  "post_publication_policy": "frozen_final_entity_publication"
}
```

`inputs` must be the **complete unchanged `files` map of the anchor receipt**,
not the single illustrative entry above. It includes actual same-stage
graph/tracks/cloud/observed-cloud, manifest, measured domain, peer, original
recognition provenance and all relevant source/snapshot signatures. Geometric
segments are included for mesh inputs. Original PNG/depth/pose/raw-SAM/instance
JSON signatures and ordered original frame IDs are verified from the receipt.
The shared original RGB hashes are independently verified too.

Required signed runtime keys are `bundle_replay`, `final_package_export`,
`independent_adjudication`, `final_quality`, `final_residual_identity`,
`cached_original_adapter`, `legacy_adapter_contract`,
`legacy_native_anchor_residual`, `legacy_publication`, `source_agreement`,
`capture_loader`, `canonical_geometry`, and `part_ownership`.
`active_box_fitting` is required if box fitting is active. The callback compares
the actual executed canonical/box functions and component configuration with
these records. Old source files are imported read-only with signature checks;
no old component/default registration is modified.

Optional `independent_entity_receipts` maps original frame IDs to signed frozen
cache receipts. Its runtime closure additionally requires
`independent_source_entity_evidence`, `independent_entity_cache`, and
`independent_frozen_runner`. Missing/incomplete independent originals are
explicitly unavailable and are never negative evidence. A complete packet is
validated down to its actual data NPZ, original RGB, model/config/source closure
and per-point label/pixel hashes before and after consumption. The callback
does not invoke that model or API.

Registration is verified from matching original color/depth extrinsics or an
explicit immutable exporter declaration. It is **not** inferred from dataset
name. Optional `rgbd_registration_proof` is a signed
`eviscene.same_camera_render_registration.v1` receipt: complete actual
same-camera reproduction, original manifest/camera info/exporter/raw sources,
and exact original RGB/depth/pose for every ordered frame. No frozen input is
rewritten to manufacture a registration flag.

## Actual-stage controls and original-anchor preparation

For a scene without a suitable same-stage snapshot, append
`bundle_replay.core_pre_stage_capture` to an isolated unchanged-v19 cached
control replay. Set `context.research_core_capture_source`,
`research_core_capture_fingerprint` and optional
`research_core_registration_proof`. It copies the actual stage after v19 final
geometry and before canonical publication into
`core_pre_stage_snapshot/core_pre_stage_receipt.json` plus signed
`pre_stage_topology_map.json`, `pre_stage_validated_object_tracks.json`,
`pre_stage_native_cloud.ply` and separate `pre_stage_observed_cloud.ply`.
The normal v19 pipeline can finish afterward; these copies remain that exact
stage. A frozen final graph is never substituted for a missing stage.

`final_package_export.prepare_original_anchor_from_snapshot(item,
snapshot_receipt_path, output, runtime_sources, registration_proof_record=None)`
is the sole generic preparation producer. `item` has
`dataset/scene/domain_kind/source/manifest/domain/peer/segments/input_hashes`.
Runtime sources require `final_package_export`, `source_agreement`,
`legacy_adapter_contract`, `legacy_native_anchor_residual`; include
`capture_loader` for the production import path. The thin
`prepare_stage_anchor_evidence.py` CLI signs/validates this declaration and
dispatches the same producer, without a second implementation.

The producer outputs legacy-compatible `positive_anchor_evidence.npz` and
`positive_anchor_receipt.json` from actual original views. Positive shared-point
cores need 16 unique original pixels in **both members of the same independent
pair**; raw whole-mask auditing needs 32. Skipped raw auditing is unknown.
Preparation uses temporary disk arrays and deletes them after completion. It
performs no model/API/GT call, final candidate publication or AP evaluation.

## Published proof and limitations

The final package exporter persists original SAM label/pixel arrays and signed
final masks; independent evidence has separate signed original source arrays.
Duplicated mesh vertices hitting one RGB pixel provide one observation. Final
quality uses positive pixel precision, measured entity footprint and separated
view repeatability. It is an uncalibrated research ordering, not IoU or existence
probability. Only an exactly unchanged native mask with consistent signed
graph/track score provenance may preserve its old confidence; differing
graph/track values fail closed. No whole-peer score is published on a residual.

Confirmed parts require all actual signed part samples to belong to the same
final parent within the existing 5 cm physical guard. Missing, mixed,
unobserved or tied ownership becomes provisional; `part_of` edges must also
match that actual parent. Physical part files remain unchanged. Fresh entities
receive no inherited native parts; independent split children remain unnamed
unless independent final semantic evidence is separately available.

The final audit decodes both real PLY files and compares ordered XYZ and every
point ID with exact final mask rows, including the complementary sentinel
mask. Equal counts alone are insufficient. The observed graph must keep the
same entity/score/part state as the main graph. Canonical geometry fits and
distance hypotheses remain hypotheses, not hidden-surface correctness or
verified logical relationships.

Conservative pixel/raw-view requirements can reduce recall for small,
occluded or singly observed new objects. Correlated model errors and uncertain
object/part granularity remain. Frame-pair matching and disk point arrays can
be costly on 010; actual memory/time needs verification. The reconstructed
mesh can include surfaces beyond selected RGB-D frames, so this is not a pure
online reconstruction claim. Full point clouds/graphs, independent evaluation
and fixed per-scan/010 protocols are still needed to establish any gain.

```sh
python -m unittest discover -s v20_work/coherent_identity_bundle -p 'test_*.py' -v
python v20_work/coherent_identity_bundle/cached_bundle_launcher.py \
  --spec /absolute/frozen_context.json --spec-sha256 FROZEN_SHA --validate-only
```

The suite launcher freezes one substantive policy and source closure before
full scene/AP work. It refuses existing targets and automatic failed resumes.
Control preparation, syntax/interface tests and cache/model preparation do not
count as completed algorithm trials or accuracy results.
