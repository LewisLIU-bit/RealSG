# Construction pipeline

The public build entry point is `run_realsg.sh`, which invokes `realsg/script/run_scene.py`. Queues use `run_realsg_queue.py`. Both accept raw scan directories and manage internal manifests and execution policies.

## Measured geometry and coarse objects

1. Validate calibrated RGB-D frames and camera poses; freeze frame selection and execution settings.
2. Detect mirror candidates and remove only depth supported by the configured multiview mirror checks. Fuse measured depth into source voxels, apply depth reliability, outlier filtering, and the configured scene boundary handling, and retain measurement-to-source mappings.
3. Compute normals, superpoints, SAM2 AMG masks, and MV3DIS geometry segmentation. Preprocessing can be cached independently of GPT processing.
4. Remove undersized region IDs from a separate ownership array, retaining all measured points. Select shared keyframes for batches of up to eight regions, aiming for two or three camera groups per region. Each region has one stable number per batch. GPT supplies only a short category name or null. Missing, repeated or unexpected labels fail validation. DINOv3 runs independently alongside naming.
5. `coarse_review` uses spatial, category, host and visual candidates for local grouping, boundary review, completeness and interleaving checks. The old text-similarity growth algorithm is removed. SBERT is still used for text features. Final visual pooling can reuse exact unchanged projections. The historical `semantic_growth/` checkpoint path is retained.

## Fine identities and point assignment

Fine processing runs independently inside each final nonstructural coarse parent:

| Stage | Purpose |
| --- | --- |
| `fine_seeds` | Select up to twelve complementary views, stopping on coverage, low gain or lack of eligible views, establish identities jointly, and assign every listed seed mask. |
| `fine_match` | Reuse SegMASt3R frame-pair evidence and measured spatial relationships to associate masks across views. Cross-parent matches are invalid. |
| `fine_review` | Review selected conflicting or weak assignments with GPT and update association anchors. Confirmed duplicate identities may merge only within one parent under the review constraints. |
| `fine_point_grow` | Assign remaining measured points to established instances within their parent using surface-graph propagation. Growth does not create or merge identities. |
| `fine_point_review` | Review selected point-assignment evidence under the scene review budget. |
| `fine_export` | Export consistent identities, point ownership, final masks, semantics, and features. |

New fine seed requests and corrections use a local 16 MiB body limit. Saved requests keep their original encoding budget for exact replay. If the request exceeds the limit after normal encoding (minimum JPEG quality 50), the last selected view keeps its RGB image and drops its marked crops. The planner repeats the size check one view at a time in reverse selection order. RGB-only views supply context. Their masks stay in the inventory for matching and receive no seed labels. At least one annotated view is required. If that request still exceeds the limit, the worker stops before dispatch. Corrections inherit the reduced set.

The retained fine point domain matches the nonstructural coarse point domain, with exclusive ownership and one coarse parent per fine identity. Occlusion may produce disconnected visible masks. GPT-confirmed outdoor evidence is removed consistently from the affected source, coarse, fine, RGB, measurement mappings, and final masks. Reviewed empty identities can be retired only when the implementation's evidence and ownership conditions are satisfied.

## Relations and delivery

Relations are built from final nodes before packaging. Nodes retain observed-point centroids and bounding-box centers; edge distance and direction use centroids. Sampled surface distances are upper bounds on the observed minimum surface gap. Placement relations require accepted visual evidence. See [Relations](SCENE_RELATIONS.md).

Products contain final data, masks, features, calibrated inputs, and portable visualization instructions. Intermediate work and paid-request evidence are retained separately according to the delivery policy. See [Product format](PRODUCT_FORMAT.md) and [Viewer controls](INTERACTIVE_VIEWER.md).

## Checkpoints and configuration

Each run freezes inputs and settings. Completed stages are reused only after the required input, model, configuration, and output checks. Reuse preserves the old result; it does not apply a newer algorithm to that result. Algorithm changes to unfinished fine processing require an explicit restart from the affected stage using `realsg/script/prepare_fine_restart.py`. Existing paid responses are reusable only for the same task, prompt, images, and model.

This document describes the implementation; it does not select thresholds or authorize a run. Executable configuration, prompts, and the frozen run policy control execution. See [README](../README.md) for commands, credentials, stopping, and recovery, and [Setup](REALSG_SETUP.md) for local dependencies.
