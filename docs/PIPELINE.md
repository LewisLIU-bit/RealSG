# Construction pipeline

The public build entry point is `run_realsg.sh`, which invokes `realsg/script/run_scene.py`. Queues use `run_realsg_queue.py`. Both accept raw scan directories and manage internal manifests and execution policies.

## Measured geometry and coarse objects

1. Validate calibrated RGB-D frames and camera poses; freeze frame selection and execution settings.
2. Detect mirror candidates and remove only depth supported by the configured multiview mirror checks. Fuse measured depth into source voxels, apply depth reliability, outlier filtering, and the configured scene boundary handling, and retain measurement-to-source mappings.
3. Compute normals, superpoints, SAM2 AMG masks, and MV3DIS geometry segmentation. Preprocessing can be cached independently of GPT processing.
4. Remove undersized region IDs from a separate ownership array, retaining all measured points. Select shared keyframes for batches of up to eight regions, aiming for two or three camera groups per region. Each region has one stable number per batch. GPT supplies only a short category name or null. Missing, repeated or unexpected labels fail validation. DINOv3 runs independently alongside naming.
5. `coarse_review` uses spatial, category, host and visual candidates for local grouping, boundary review, completeness and interleaving checks. The old text-similarity growth algorithm is removed. SBERT is still used for text features. Final visual pooling can reuse exact unchanged projections. The historical `semantic_growth/` checkpoint path is retained.

### Shared AMG decomposition

New builds run `frontends/mv3dis_generate_masks.py` with `frontends/amg_surface.py`. There is one output `amg/mask_manifest.json` for MV3DIS, the coarse candidate pages and the fine inventory. No second, fine-only mask set is created. Downstream consumers can still filter different rows. The procedure uses no class labels, GPT responses or downstream geometry owners. Only unrefined grid observations can guide another view; a new split never votes for a later split.

- Split 8-connected components of at least 24 pixels, retaining smaller specks with the largest part. Keep separate input candidates even when they are small. For components of at least 128 pixels, subtract smaller proposals that are at least 98% inside and at most 92% of the component area. Retain the child and the residual, not their broad union.
- For up to three broad regions per frame (5–60% of the image), prefer disconnected proposals. Ask SAM2 to separate automatic opposite interior points using at most four point pairs per region and one extra image embedding per frame. Require the proper prompt signs, predicted IoU ≥ 0.92, stability ≥ 0.93, containment ≥ 98%, and at least 12% and 24 pixels on each side. Rejecting a split preserves the unsplit candidate. The residual need not be an object.
- Remove duplicate and strictly nested outputs by retaining the inner mask and splitting off the complement. Pixel union is preserved; partial overlaps may remain. Additional fragments are budgeted at 48 per frame, respecting MV3DIS's 255-label limit for added rows. Each frame's `shared_parts.outputs` maps archive rows to the original AMG proposal index. Prompt coordinates use model-input pixels before inverse rotation; output mask arrays use original RGB pixels. Scores on geometric pieces are inherited quality hints, not calibrated fragment scores.
- `amg/base/` holds resumable grid and single-frame checkpoints, not extra inputs to MV3DIS. Use calibrated axial depth, RGB/depth intrinsics and camera-to-world poses. For each target, rank overlapping views, use at most one per 20 cm camera cell (up to 32), exclude its cell and baselines of 12 cm or less, and check measured depth before projection. Vote on a grid capped at 512 pixels on the long side. At least two distinct cells must support a subregion; the rest of the mask need not have a separate match.
- Probe up to 16 regions per frame, at most five per input mask, sharing one extra image embedding. The decoder uses positive/negative points and a dense prior, with and without an automatically projected box. No user boxes or text prompts are supplied. Split only within a current leaf; never cut a mask smaller than 240 native pixels. Keep the complement, reject strict nesting and respect the previous frame budget. `surface_refinement.lineage` maps output rows to single-frame leaves. Each sibling set is disjoint and reconstructs that leaf pixel-for-pixel; different original observations may overlap. Scores and stability are inherited from the base leaf; the refinement decision records the decoder evidence separately.
- Direct cross-view pool reuse checks the ordered RGB/depth/pose content, camera calibration, model and generation policy. RGB equality alone is not sufficient. The frozen policy includes the decomposition and worker fingerprints. Legacy frozen runs use their recorded behavior; incompatible mask pools are not silently upgraded. Start with a new output path to recompute AMG and both downstream levels. New masks can change both parent boundaries and child identities. A generated mask index is not an object ID.

### Building finishes

Coarse naming, grouping and fine review distinguish a thick continuous beam from a thin corner finish. Crown molding belongs to one wall or ceiling, skirting to one wall or floor, and other finishing strips to the host they finish. One strip cannot join two surfaces. These are visual instructions, not geometric cutoffs, forced merges, or changes to the frozen coarse boundary.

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

For new joint runs (`joint_metric_veto_review_v3`), seed pages include mutual 3-D surface hints (at least 16 rows, 65% bidirectional coverage within 1.5 cm). They do not require an ID or exclude small targets. A non-seed mask proposal more than 30 cm from exclusive anchors, or more than 6 cm and four times farther than a rival within 2 cm, cannot vote. Distances are medians of nearest-surface distances, not centroid distances. Missing anchor support abstains. `spatial_rejections` records proposals, not final point owners; `withheld_point_masks` is the vote exclusion list. Protected seeds are not relabeled.

Joint seed sheets and supplemental mask review include the other coarse parent IDs and names observed in each task frame. For each shared `(frame_id, mask_uid)` the request lists unique measured RGB pixel counts separately by parent. Amber `P…` on a seed tile denotes the largest other contribution, not the target owner. A recognizable sliver of an object already represented in another parent should be assigned to the adjacent local body, not duplicated or moved across the frozen boundary. Neither small size nor shared support alone disqualifies independent contents. These are instructions and measured evidence, not a forced ID count. The `object_contact_sheets_surface_evidence` protocol is bound to new requests. Existing exports retain their recorded protocol.

For visible siblings in one frame and one parent, `sibling_votes` lists the two displayed target numbers (mask UIDs in supplemental review), then counts of other camera cells seeing them together, apart or ambiguously. Votes concern the original contours before parent clipping. GPT uses these as hints, never a forced union or separation. The seed and review evidence does not add a second downstream pass or change the review budget.

A drawer pull or cabinet handle shares the identity of its own movable panel, not the fixed cabinet body. A combined panel mask stays intact. For separately segmented targets, `inside_hint` lists same-frame pairs in small-to-large order when at least 95% of the smaller raw support overlaps a target at least twice as large. Check the mounting panel visually across views. This is not `must_agree`: a larger mask can cover multiple panels or independent contents.

A distant supplemental answer cannot validate itself. A bounded exception for a planar part requires two same-ID reviewed targets, one independently anchored, a third camera group with a common surface, and two reciprocal official SegMASt3R Sinkhorn matches (each at least 0.5, dustbin included). The bridge is nonrecursive and logged under `reviewed_bridges`; it does not bypass conflicting seed locks. Extra frame pairs are evaluated locally only for these candidates. Standard association still uses the configured descriptor scorer. The review frame budget is unchanged.

Point growth applies separate per-point exclusions where a non-exterior seed surface is within 5 cm. These prevent incompatible votes, path traversal, point-review choices and disconnected fallback; original seed rows remain protected. Unobserved islands still require an owner, not a zero or deletion: use the nearest permitted same-parent measured lock and flag fallback over 30 cm for bounded point review. Review eligibility does not imply a paid review. If completion cannot satisfy the constraints, validation fails instead of exporting holes. Outdoor exclusion remains a separate explicit policy. Run in a new output location rather than resuming an incompatible frozen stage.

New joint `fine_seeds` requests use `--seed-max-mib` (default 24 MiB per request including Base64 and prompt overhead). Send native RGB and numbered sheets together. Group original masks by physical object across views and explicitly defer ambiguous targets to matching. Try the original images first, then full-size 4:4:4 JPEG at 95, 90, 85 and 80. If necessary, remove the least useful non-anchor view and retry from originals. Omitted views are still available to matching. Stop before dispatch if the anchor alone cannot fit. Corrections use the same evidence; existing seed stages retain their frozen budget and protocol.

The retained fine point domain matches the nonstructural coarse point domain, with exclusive ownership and one coarse parent per fine identity. Occlusion may produce disconnected visible masks. GPT-confirmed outdoor evidence is removed consistently from the affected source, coarse, fine, RGB, measurement mappings, and final masks. Reviewed empty identities can be retired only when the implementation's evidence and ownership conditions are satisfied.

## Relations and delivery

Relations are built from final nodes before packaging. Nodes retain observed-point centroids and bounding-box centers; edge distance and direction use centroids. Sampled surface distances are upper bounds on the observed minimum surface gap. Placement relations require accepted visual evidence. See [Relations](SCENE_RELATIONS.md).

Products contain final data, masks, features, calibrated inputs, and portable visualization instructions. Intermediate work and paid-request evidence are retained separately according to the delivery policy. See [Product format](PRODUCT_FORMAT.md) and [Viewer controls](INTERACTIVE_VIEWER.md).

## Checkpoints and configuration

Each run freezes inputs and settings. Completed stages are reused only after the required input, model, configuration, and output checks. Reuse preserves the old result; it does not apply a newer algorithm to that result. Algorithm changes to unfinished fine processing require an explicit restart from the affected stage using `realsg/script/prepare_fine_restart.py`. Existing paid responses are reusable only for the same task, prompt, images, and model.

This document describes the implementation; it does not select thresholds or authorize a run. Executable configuration, prompts, and the frozen run policy control execution. See [README](../README.md) for commands, credentials, stopping, and recovery, and [Setup](REALSG_SETUP.md) for local dependencies.

## Adaptive execution

New scans default to `REALSG_EXECUTION=auto`. Set `REALSG_EXECUTION=fixed` before a new run for the prior execution sizes. The mode is stored in the scene policy; a pre-existing policy without that field uses fixed sizes. Serial versus overlap scheduling, model accuracy settings, the frame cap and API budgets are independent. Do not switch branches during an active build.

From the repository root, run `PYTHONPATH=realsg/script python -B -m realsg.execution_tuning` in the main environment to inspect the current process's CPU affinity, cgroup v2 limits, available memory and CUDA headroom. The printed batch numbers are ceilings, not achieved performance. Stage preflight records show thread limits. Large spatial queries receive more workers than small ones. The cross-view worker uses lazy byte-bounded depth and mask caches; full point-by-frame matrices remain disk-backed.

For fresh scans of at least 12 frames with sufficient headroom, AMG tests larger prompt batches against 16 on the first, middle and last selected images. Only a faster batch with matching mask order, pixels and float32 confidence values on the probes can win. A CUDA OOM on an enlarged probe stops the search. Inspect `amg/prompt_calibration.json` when calibration runs and `amg/frozen_mask_policy.json` for the chosen batch. Sample parity is not a proof of full-scan equality; actual production OOM still stops the stage. Neither resume nor explicit pool reuse retunes the grid batch. MV3DIS projection chunks and SegMASt3R mask pooling use headroom-based estimates rather than throughput calibration. Review reuses the match stage's recorded pooling size.

For joint `fine_match`, auto mode probes real seed/target pairs before writing the match binding. It tests a byte-limited host LRU of **pre-cross-attention** image tokens, then larger decoder/head batches (2, 4 or 8 pairs within the hardware ceiling). It retains an optimization only with identical sampled float32 descriptors, including missing rows, on both cold and warm probes and at least a 5% warm-time improvement over the previous choice. Enlarged-batch probe OOM stops the search. These are sample checks, not a guarantee of full-scene equality or speedup. If a production batch of multiple pairs cannot fit, the worker logs the downgrade and retries at the scalar reference. A scalar failure stops with checkpoints retained.

Cross-attention, mask pooling, disk receipts and same-parent scoring remain pair-specific. Cache hits, reversed requests and tails preserve input order; a partial batch of misses uses scalar inference. Resume and review read `hierarchy/match_binding.json` rather than recalibrating. See `fine_match_calibration` in the stage log and `segmast3r` in `hierarchy/matching_audit.json` for per-run cache counters and model timing (excluding probes).


Joint matching groups all seed requests by canonical frame pair in a bounded SQLite work queue. One descriptor lookup serves every affected parent and both request directions. Parent-local LGv2 is directional: the two orders cannot be transposed or pooled across parents. Per-target identity maxima are computed together. Committed scores survive a restart under the same binding. The stage pools one target frame at a time, writes the parent appearances and releases model and token memory before geometric assignment. Review reads the appearances, not the score queue.

The host cache is byte-limited, has run-local SSD backing when space permits, and trims under RAM pressure. Before large allocations the worker checks Linux and cgroup headroom, with a 1 GiB host reserve. These are safeguards, not an OS reservation against concurrent processes. The match audit records unique frame pairs, directed scores, cache evictions, disk restores and fallbacks.

To upgrade a stopped original scalar joint match, first run `python -B realsg/script/prepare_fine_restart.py --build BUILD --from-stage match --retain-scalar-match` with the original build mounted. Inspect the plan and repeat with `--apply` to retain the original binding as `match_restart.json`. This operation is not for completed runs or changed algorithms. It does not edit old receipts. Resume checks data, model, masks, seed identities and parent digests; the original pooling and scalar decoder shape are retained. Other incompatible unfinished stages still require a normal explicit restart.
