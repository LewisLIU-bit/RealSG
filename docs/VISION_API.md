# RealSG real image semantics and cache interface

The inherited v19 workflow uses actual image-based class/description responses,
SAM3 concept masks, DINO256 object features, SBERT384 text features and separate
RN50 part features. A class name is evidence, not a mask, physical dimension or
hidden surface truth. The current report describes known semantic failures.

## Existing cache and costs

The verified 3RScan runs reuse signed image response and SAM3 caches. This task
made no new paid request. It does not establish zero cold-start cost or verify
a relay service's actual upstream model identity. The previously reported
relay endpoint/model remain historical configuration, not independently
certified model provenance.

Private configuration and credentials are ignored by Git. Do not print or put
keys in commands, reports or response records. The no-secret template is
`docs/vision_api.example.json`; existing private paths/environment variable
names are preserved for compatibility.

## Cache validation

`scannet/script/vision_api.py::attach_cache` checks scene/frame identity, RGB
SHA256, request fingerprint, raw response hashes, complete status and parsed
object consistency. A single image test cannot stand in for a complete scene.
Changed images, prompts, models or protocol cannot silently reuse old results.
Parsed descriptions keep the `objects: [{name, description}]` contract.

The code's prompt prefers complete objects. This supports whole-object graph
construction but is not proof of complete part coverage. Unknown parts and
unobserved geometry must not be filled with fabricated labels or vectors.

## Current construction entry

Use `scannet/script/run_pipeline.py`, whose registry directly carries the
verified v19 components. Historical comparison drivers and AP postprocessing
have been removed. There is one current pipeline, not versioned comparison
profiles. `--help` is read-only; explicit recognition configuration can authorize
network behavior in the program, so do not run it without task authorization.
Existing cache-based construction does not require new image requests.

For the three retained 3RScan products, the report links source images,
recognition provenance, exact output paths and graph screenshots. No source
classes, objects or official correspondences are injected from dataset GT.
