# RealSG

Build measured object point clouds and native ScanNet-SG products from calibrated RGB-D scans with camera poses. The pipeline uses UnSAMv2+ adaptive AMG, MV3DIS geometry segmentation, SpatialLM boundaries, GPT multiview naming, and DINOv3/SBERT features. It exports coarse and fine levels plus a coarse level without building-envelope structures. At the fine level, GPT establishes identities from up to 24 complementary seed views; SegMASt3R and spatial evidence associate the original AMG masks across frames, followed by point completion within each coarse parent. The pipeline does not run full-scene SAM3/GroundingDINO redetection. The public entry point includes fine association and outdoor-point removal. Offline checks do not establish segmentation quality across scenes.

## Installation

After cloning, run the resumable installer from the repository root. It initializes the required submodules.

    bash install_realsg.sh

It prepares isolated environments, verified model assets, AQ3D, RoPE2D and local model paths. Setup also checks MV3DIS, compiles the C++ reader with Eigen, tests vision client initialization offline and prepares the interactive viewer. Repeat the command after interruption. Run `bash install_realsg.sh --check` to validate an installation without downloads. Add `--no-viewer` to both commands for compute-only hosts. See [Installation](docs/INSTALLATION.md) for Linux/CUDA prerequisites, private-release authentication, model licenses, and existing-environment reuse. Requirements are listed in requirements.txt and the two realsg/requirements-*.txt overlays. No GPT API key is needed during installation.

Already installed? Run `bash install_realsg.sh --unsam-only` after pulling this change. This installs only the pinned frontend and checkpoint. Use a fresh scene output to apply it.

## Build a scene

Run in Linux or WSL2 from the repository root. Supply a supported RGB-D input directory and a new output directory:

```bash
bash run_realsg.sh --input /absolute/path/to/scan --output /absolute/path/to/new_product
```

### Frame selection

**New scenes use adaptive coverage sampling with a default minimum of 600 frames and a maximum of 1,000.** No sampling flags are required. Scans with 600 or fewer valid frames keep every frame by default. For longer scans, RealSG adds views according to scene coverage, up to the available frame count or the cap, whichever is smaller.

**`--max-frames N` overrides the per-scene cap, not the target count.** Both entry points accept integers of 2 or more. A lower cap takes precedence over the 600-frame minimum. For example, `--max-frames 800` allows 600 to 800 frames when at least 800 are available, while `--max-frames 450` selects at most 450.

1. When selection is needed, start with 500 evenly spaced valid frames across the full trajectory, including both endpoints. If the cap is 500 or lower, the uniform seed pass alone fills the available budget.
2. When there is room to add views, probe each depth image on a 32 x 24 grid at depths between 0.2 and 6 m. Project samples with the calibrated camera poses into 10 cm voxels. Only voxels seen from at least two different 25 cm camera position cells count toward coverage.
3. Add the frame with the greatest gain: two points for a first observation, one for a second from another camera cell. After reaching the minimum, stop when at least 98% of those voxels have one observation and 95% have two. Always stop at the cap. If no further gain is possible, fill any shortfall to the minimum uniformly from unused frames. If there is no multi-view support, select the minimum uniformly across the scan. Pass the selected frames to the build in chronological order.

These thresholds measure sampled geometry, not object recall. A tight cap can stop selection below either threshold. The sampling policy records the frame IDs, stop reason and, when measurable, coverage ratios.

```bash
bash run_realsg.sh --input /data/scan --output /data/product --max-frames 800
python -B run_realsg_queue.py --max-frames 800 --scene /data/scan_a /data/product_a --scene /data/scan_b /data/product_b
```

Selection happens before source fusion, AMG and MV3DIS. Native input preparation spans the full scan. Princeton ReScan uses tracked frames as candidates. **Resuming reuses the frozen frame IDs** in `sampling_policy.json` even if you change or omit the option. Use a fresh output directory to resample. Source voxels are 1 cm. See [Setup and usage](docs/REALSG_SETUP.md) for supported layouts and calibration.

UnSAMv2+ shares a single encoding across all prompts for a frame. Automatic execution can replay two high-resolution frames to compare single and paired inference before selecting a decoder mode. A 32 × 32 grid, gap probes and small-detail probes share that encoding. Depth-checked observations from other cameras can split a mask directly when both sides have independent support. MV3DIS, coarse review and fine matching consume **one final mask pool**. A split preserves both sides and does not assign object identities. Start without an old preprocessing cache to recompute both levels. See [the pipeline](docs/PIPELINE.md) for evidence and cache rules.

Object-region recognition with GPT, name calibration, DINOv3 visual embeddings, and text embeddings are part of the main pipeline. Configuration is read from the private `.gpt-vision.local.json` file. New scans incur GPT API charges. A valid model abstention is recorded separately from a failed request; failures cannot be presented as completed products.

New builds default to an MV3DIS region-growing threshold of `0.6` (`--region-growth-threshold` on the single-scene entry point). This value follows the coarse-level visual acceptance choice and may create more initial fragments; quality across scenes still requires validation. The execution policy records the actual threshold, and existing runs retain their frozen policy.

## Dataset-native inputs and automatic adaptation

The same scene and queue entry points accept native ARKitScenes, ScanNet, MultiScan, and Princeton ReScan sensor data. Pass one scan at a time. RealSG detects the layout, prepares a calibrated RGB-D cache, and then runs the shared graph-building pipeline. Existing calibrated flat, organized, exported ScanNet, and 3RScan sequence inputs still pass through directly; file-manager sorting does not matter.

| Dataset | Accepted native scene input | Adaptation |
| --- | --- | --- |
| ARKitScenes | Scene folder containing `lowres_wide.traj` and `lowres_wide`, `lowres_depth`, `lowres_wide_intrinsics` as extracted folders or their official ZIP files; `confidence` folder/ZIP is optional | Synchronize timestamps within 5 ms, convert official world-to-camera poses to camera-to-world, and rectify per-frame intrinsics to the first eligible frame |
| ScanNet | A version-4 `.sens` file, or a scene folder containing exactly one `.sens` file | Stream-decode RGB, uint16 depth, poses, camera intrinsics, and depth scale |
| MultiScan | Scene folder containing matching `SCENE.json`, `SCENE.jsonl`, `SCENE.mp4`, and `SCENE.depth.zlib` | Decode video and raw-deflate depth, validate frame counts, rectify per-frame intrinsics, and convert camera/world axes |
| Princeton ReScan | `scene_x/color/scene_x_n.h264` with matching `scene_x/depth/scene_x_n.depth` | Synchronize Occipital depth and video, estimate RGB registration and a metric, scan-local trajectory, then check cross-view depth and loop consistency |

Download these assets from the dataset publishers first; graph construction does not automatically download datasets or accept license terms. A mesh or annotations alone cannot supply the required RGB-D trajectory. Labels, meshes, and cross-scan alignment files are not used by the native adapters. An outer scene ZIP/TAR must be extracted first; ARKitScenes' individual sensor ZIPs can remain compressed.

Choose a persistent cache outside the repository. It holds decoded sensor frames, source bindings, recovery records, and temporary extraction/depth data. Native sources remain unchanged. For example:

```bash
bash run_realsg.sh --input /data/lewisliu/RealSG/inputs/arkitscenes/41048190 --input-cache-root /data/lewisliu/RealSG/cache/decoded --output /data/lewisliu/RealSG/cache/runs/41048190

bash run_realsg.sh --input /data/lewisliu/RealSG/inputs/scannet/sceneXXXX_XX/sceneXXXX_XX.sens --input-cache-root /data/lewisliu/RealSG/cache/decoded --output /data/lewisliu/RealSG/cache/runs/sceneXXXX_XX

bash run_realsg.sh --input /data/lewisliu/RealSG/inputs/multiscan/scene_XXXXX_XX --input-cache-root /data/lewisliu/RealSG/cache/decoded --output /data/lewisliu/RealSG/cache/runs/scene_XXXXX_XX
```

### Princeton ReScan

The direct sensor release lacks poses and per-device calibration. The adapter requires g++ and the unmodified ScanNet ScannerApp `ScannerApp/depth2pgm/uplinksimple_shift2depth.h` from commit `3830fce7f8b2e48ef047ef7fd76ea5f62903f51c`. Copy that file and the upstream license to `~/datasets/realsg_rescan/` or point `REALSG_RESCAN_SHIFT_TABLE` to the header. The decoder verifies its SHA-256 before use.

```bash
bash run_realsg.sh --input /data/rescan/scene_d/color/scene_d_0.h264 --input-cache-root /data/cache/decoded --output /data/runs/scene_d_0 --max-frames 1000
```

The adapter pairs frames by index within the shared timestamp range (5 ms maximum skew). It fits depth edges to RGB edges, using a 1170 px RGB focal prior estimated from D0. It rectifies color to a virtual pinhole and keeps the nearest measured depth at collisions. Every third synchronized frame is tracked using metric RGB-D odometry and bidirectional feature flow. Geometric matches constrain a pose graph, and observed planes estimate the vertical axis. A failed consistency check, fewer than five retained long-range matches, or a camera height range above 1.5 m triggers a second pass with visual word retrieval. Both passes enforce the final loop and depth residual limits. The single-room height guard may reject a genuine multi-level capture. Original frame IDs survive adaptive selection. The source manifest records `estimated_rgbd_geometry` with calibration and internal consistency metrics. These estimates can drift, particularly in low-texture areas or near windows. They provide no absolute pose accuracy guarantee or cross-scan alignment. Keep official annotations and meshes outside construction.

### Queue and cache usage

Queues accept the same raw scene paths and share one decoded-input cache:

```bash
realsg/.runtime/main/bin/python run_realsg_queue.py --input-cache-root /data/lewisliu/RealSG/cache/decoded --scene /path/to/native_scene /path/to/run_output
```

Without `--input-cache-root`, the adapter uses `REALSG_INPUT_CACHE_ROOT` or `~/datasets/realsg_input_cache`. Keep the cache path stable for resume. Repeat the original scene command with `--resume`, or repeat the queue command: complete decoded inputs are checked and reused, while interrupted conversion is recovered before construction. Changed sources or damaged completed caches are rejected; do not delete provenance or change hashes to bypass the check.

To prepare/validate input only, add `--prepare-inputs-only` to the scene command. It stops before GPT configuration, model inference, or paid requests and does not create a graph product. Ordinary pipeline frame sampling runs after adaptation; Princeton ReScan supplies pose-validated candidates from across the sequence. Budget space for decoded RGB/depth frames in addition to the original archives/video; this can substantially exceed the download size. Progress is reported under `input_adaptation`.

Supported native encodings include ScanNet SENS v4 JPEG/PNG/raw RGB and zlib/raw uint16 depth, MultiScan H.264 with float16-meter or uint16-millimeter raw-deflate depth, and ReScan H.264 with Occipital shift depth. Unsupported compression, non-identity sensor extrinsics needing registration, or inconsistent calibration fail explicitly. All prepared inputs require pinhole intrinsics, registered RGB/depth, uint16 optical-axis depth, an explicit scale, and rigid camera-to-world poses. RGB rectification uses bilinear sampling; depth uses nearest-neighbor sampling without synthesized depth values. Confidence does not replace depth or poses.

See [Setup and usage](docs/REALSG_SETUP.md) for the input contract and [Pipeline](docs/PIPELINE.md) for subsequent construction.

## Configure the vision API once

Create `.gpt-vision.local.json` in the repository root. Set the service URL, model, and path to a separate private file containing only the API key. RealSG reads this configuration automatically for ordinary scene and queue commands; no key prompt or API-key command-line option is needed.

Example `.gpt-vision.local.json`:

```json
{
  "base_url": "https://api.kakouai.com/v1",
  "model": "gpt-6.1-sol",
  "protocol": "responses",
  "stream": true,
  "response_format": "prompt_json",
  "image_detail": "high",
  "max_output_tokens": 4096,
  "timeout_seconds": 180,
  "api_key_file": ".local-secrets/kakou_api_key.txt"
}
```

Create `.local-secrets/kakou_api_key.txt` with the API key on one line. Keep both files private: `.gpt-vision.local.json` and `.local-secrets/` are ignored by Git. Never paste a real key into README, a command line, or a tracked file.

## Reuse AMG and geometry segmentation for experiments

Use `realsg/script/run_cached_experiment.py` in Ubuntu-D. Compute preprocessing once and retain the cache. This command stops after segmentation and does not call GPT:

```bash
cd /home/lewisliu/RealSG
PY=/home/lewisliu/miniconda3/envs/scannet-sg/bin/python
SCAN=/absolute/path/to/scan
CACHE=/home/lewisliu/datasets/realsg_preprocessing_cache/scan_name
$PY realsg/script/run_cached_experiment.py prepare --input "$SCAN" --cache "$CACHE"
```

For each experiment, choose a new output directory to reuse the source, normals, superpoints, AMG masks, and MV3DIS segmentation:

```bash
$PY realsg/script/run_cached_experiment.py run --input "$SCAN" --cache "$CACHE" --output /absolute/path/to/experiment_01
```

Repeat an interrupted `prepare` command to resume automatically. For an interrupted experiment, add `--resume` to `run`. The tool supports `--stop-after` and experiment options from the public entry point. `--dry-run` prints the command without executing it; `verify --cache "$CACHE"` only validates the cache. Execution always uses the official `run_realsg.sh` entry point.

The terminal uses the queue's fixed multiline panel to display the stage/substep, percentage, completed/total counts, and resource waits. Cache validation, linking, and sealing also report measured counts. A value of 100% means only that the current substep is complete. Redirected output contains lifecycle events; experiment-import and computation progress is saved in `construction/build/execution/*.stdout.progress.jsonl`. `verify` prints a compact result by default; add `--json` for the full inventory.

An existing run root or build directory can also be supplied as `--cache` if the complete `construction/build` tree and raw inputs are retained. A packaged product whose build directory has been removed cannot restore the full raw/AMG cache. After a dedicated cache writes `preprocessing_cache.json`, it cannot be used as a product output directory. Experiments use read-only links, and packaging cleanup does not delete the cache. Keep the cache and original inputs at their existing paths.

Reuse validates frame order, calibration, RGB/depth/poses, source/raw row mappings, models, third-party source, SOR/depth/boundary/mirror policies, and the growth threshold. Changed data or policies are rejected. This repository's Python source SHA records the generating version; routine code edits no longer require a manually maintained list of old hashes. Reusing completed caches preserves their original results. Applying a new algorithm requires an explicit rebuild of affected stages. For the fine level, preview with `realsg/script/prepare_fine_restart.py --build BUILD --from-stage match`; add `--apply` to archive downstream derivatives while retaining seeds and pair caches. This does not launch a scene. The preprocessing cache contains geometry segmentation before GPT; naming, merging, and fine processing still run for the current experiment.

## Products and visualization

The top level of `OUTPUT/` contains shared natural-color `source_rgb.ply`, `instance_cloud_coarse.ply`/`topology_map_coarse.json`, `instance_cloud_fine.ply`/`topology_map_fine.json`, `hierarchy.json`, visualization configuration/instructions, and a product index. The full coarse level, coarse objects without building-envelope structures, and fine level are retained. Fine objects inherit the complete coarse-object point domain; walls, floors, ceilings and beams are excluded using the existing name rules. `construction/` retains final source/ownership/masks, semantics and features for both levels, calibrated RGB-D data, and concise method descriptions. GPT requests/responses, review images, historical mask fragments, and build configuration are archived separately under research_records. File verification has a single inventory; required stable entry points retain their own filenames. See [Product format](docs/PRODUCT_FORMAT.md).

New runs drop independent IDs below `--minimum-object-points` (default 300) before naming, preserving the points as residuals. `targets` requests short category names for up to eight numbered regions together. A shared keyframe anchors each batch; additional views aim for two or three different camera groups per region. Single-view regions are recorded explicitly. Fine object discovery starts at `fine_seeds`. There is no SBERT growth pass: the initial names, geometry, and DINO evidence guide multiview review. SBERT vectors remain part of the product. Unchanged DINO vectors can be reused when measured pixels, camera groups, RGB inputs, runtime, model and code agree. The `semantic_growth/` directory name is retained for compatibility with archived data.

Before coarse parents freeze, `coarse_review` checks for extensive 3D interleaving. A pair needs at least 48 shared 4 cm cells with at least three samples per node in each, at least 15% coverage of the smaller occupied cell set, and spatial spread beyond a narrow seam. These are scheduling criteria, not merge decisions. Up to eight disjoint pairs per scan are reviewed. A positive vote requires confirmation from different camera groups (at most 16 additional model judgments, excluding transport retries). The prompt explicitly keeps wall decorations and floor attachments separate from the supporting surface, even when flush. No name blacklist decides these cases. Uncertain or conflicting reviews preserve both nodes. An accepted pair forms one whole coarse parent without moving individual points; the fine pass then uses that parent. The candidate plan and review decisions are recorded under `semantic_growth/recognition/` in the active build. Completed coarse checkpoints are reused on resume.

New joint `fine_seeds` requests use **3 to 24 distinct frames per coarse parent**. Start with a well-framed overview and favor two complementary close views. The overview rewards visible surface area in 5 cm cells and penalizes support clipped by the image border. Close views favor sharpness on the parent, a larger measured pixel footprint and a shorter camera distance to visible points. Small masks with at least 24 supported rows occupying at most 64 cells receive extra weight for detail that earlier close views missed. Overlapping contours only contribute once per cell. Even if the anchor covers 80%, complete the initial three. Coverage is the fraction of occupied 5 cm cells in all candidate masks for that parent. After the first three views, selection adapts to the remaining evidence.

- Below 50% coverage, favor new cells. A view must add at least 0.5 percentage points.
- From 50% to 75%, require 3 new percentage points. Views with distinct mask regions can qualify with 1 new point or an independent second look at 8% of the cells.
- From 75% to 80%, require 4 new points, or 2 for views with distinct regions. Stop at 80%, at the view limit or when no useful view remains.

Compare distances within each parent. The reference distance is the lower quartile among views with at least half the reference pixel count (the larger of the 90th percentile and half the peak). Treat views beyond 1.75 times that distance or below a quarter of the reference pixel count as context. Outside the minimum-frame fallback, add at most two such views after the first three, each contributing at least 2.5 percentage points of new coverage and meeting the usual gain threshold. Reject very distant or poorly supported fragments.

After the anchor, prefer views with quality of at least 0.70. Nearby poses (less than 10 cm apart and direction cosine above 0.98) must expose at least 5% new cells. If those filters leave too few views for the first three, use the best remaining distinct frames and record `minimum_views_fallback` in the trace. A parent with only one or two supported frames stops before dispatch. Parents without any mask support retain their coarse identity locally. Overlapping duplicate contours do not count as distinct regions. All retained views go to the model together. `view_selection.json` records both the initial `coverage` and the final `sent_coverage` after size limits.

**`--seed-max-mib N` sets the total request budget for new joint seeds.** The default and ceiling are 48 MiB including Base64, prompt and JSON reserves. Smaller limits are respected. The budget is independent of `--max-frames`. For example, if the relay allows only 8 MiB:

```bash
bash run_realsg.sh --input /data/scan --output /data/product --seed-max-mib 8
python -B run_realsg_queue.py --queue-mode serial --seed-max-mib 8 --scene /data/scan_a /data/product_a --scene /data/scan_b /data/product_b
```

Add **`--seed-workers 2`** to the queue or single-scan command to overlap independent GPT seed requests in automatic mode. The default is 1 and the maximum is 3. Each parent keeps its own evidence, request size limit and ordered corrections. Use 1 for a serial relay. This is a scheduling option and can be changed on resume. See [seed scheduling](docs/PIPELINE.md) for memory and replay behavior.

Each retained view sends the native-resolution RGB frame and numbered sheets showing parent support, locations and enlarged individual targets. Overlapping masks have separate tiles. GPT groups fragments across views by physical object. Each target must appear exactly once, either on a supported object or explicitly deferred to `fine_match`. Small masks are not automatically discarded.

After the initial grouping, `fine_seeds` uses at most two incremental corrections per parent. Each correction keeps the same images and asks only for missing, repeated or conflicting targets. A partial correction can shrink the next request; locked assignments and explicit deferrals cannot be overwritten. If the initial reply cannot be trusted (for example, a mismatched request hash), all targets remain pending. Every merged result must still pass full coverage, identity and measured-support checks. Existing paid full corrections are replayed on resume, not regenerated.

RealSG tries the originals first, then full-size JPEG at quality 95, 90, 85 and **80** with 4:4:4 color, keeping smaller original files. If quality 80 still exceeds the budget, it protects the first three views and drops the remaining view with the lowest quality-weighted contribution to unique and repeated cell coverage, then tries originals again. Removed frames remain available to matching. If three frames still exceed the budget, stop before dispatch. The same minimum applies after HTTP 413. `view_selection.json` distinguishes selected `frames` from `sent_frames` and records the transport choices. Resume preserves a started seed stage's budget; use an explicit restart from `seeds` to change it or apply this format to an old run.

Fine processing runs within each final coarse parent: `fine_seeds` establishes K identities jointly from GPT seed views and groups supported masks → `fine_match` reuses SegMASt3R frame pairs with camera-group similarity and relative 3D distance → `fine_review` prioritizes scene-wide review, adds anchors, and reassociates masks → `fine_point_grow` completes points by shortest paths on the same-parent surface graph with fixed identities → `fine_point_review` records and reviews geometry completion → `fine_export`. New policies freeze `association_mode=joint_camera_metric`; existing frozen runs retain their original branch. Occlusion may make an instance disconnected. Association and growth do not cross parents, invent identities, or merge instances. Unreviewed weak evidence is assigned using same-parent spatial inference and recorded explicitly. Seed-view selection and review budgets are governed by the frozen run policy; seed frames are tracked separately from additional review frames. Conflicts in exact raw measurements cannot pass silently. GPT-confirmed outdoor identities, masks, or valid point evidence are removed consistently from source/coarse/fine/RGB/raw data and final masks. Indoor points retain complete, exclusive ownership. Legacy modes retain their own strict mask and point-evidence review rules.

In joint fine matching, substantial overlap with exclusively anchored source points takes precedence over the descriptor score. Masks with substantial support for multiple seed identities are flagged for review and cannot lock points as a single identity. Ordinary masks also cannot cast point votes against an exclusive original seed claim. The original masks and proposed labels are retained for auditing; same-parent point completion handles any still-unassigned points. The gate uses measured depth support and does not depend on an object's name.

New joint runs use the [MuViSeg LGv2](https://github.com/muviseg/muviseg-codeRelease) matching head when its verified `segmast3r/muviseg_lgv2.pth` is installed. The installer downloads the 3.3 MB checkpoint alongside SegMASt3R. Existing installations can run `bash install_realsg.sh --models-only` with the same asset root. Set `REALSG_MATCH_HEAD=lgv2` to require it, or `REALSG_MATCH_HEAD=cosine` for the baseline. The default `auto` uses cosine if the file is absent. Resume uses the frozen choice; older runs without a head setting keep cosine.

RealSG feeds existing 24D SegMASt3R descriptors to LGv2 separately for each coarse parent. Reciprocal best matches receive a soft matchability-weighted bonus of at most 0.05 before identity pooling. This hybrid retains the RealSG image preprocessing and does not reproduce the standalone MuViSeg evaluation. Missing descriptors remain missing. The head does not split masks or add backbone passes. See `matching_audit.json` for the head and evaluation counts.

Within each coarse parent, `fine_match` first treats same-frame near-duplicates as one observation. Alongside the strict raw equality rule, masks can qualify with at least 80% shared raw measurements, 90% shared 3D points and 24 common points, provided their fixed evidence agrees. Across frames, matching requires at least 24 shared points. With normals available, a pair sharing at least 12% of its measured points can also use reciprocal surface coverage (within 1.5 cm, with compatible normals and at most 9 mm normal displacement). This additional signal requires 60% coverage. A two-frame group requires 70% coverage; larger groups require every pair to qualify with at least 40% exact overlap or qualifying surface evidence. Proximity alone cannot join disjoint surfaces.

When a group is ambiguous, matching checks original seed support on points visible in a majority of its frames. A single contradictory review view keeps its recorded identity, but strong contrary seed evidence on that common surface can prevent it from locking points and propagating its label to the group. Such conflicts are prioritized within the existing review budget. A rejected non-seed vote cannot reopen an exclusive seed point at the boundary check. If candidate IDs still disagree without a conflicting anchor, `fine_match` checks the surface shared by a strict majority of at least two camera groups. Repeated frames in one camera group count once. The shared core must cover at least 25% of the median view support. A candidate needs at least 24 exclusive seed points, 15% core coverage and 85% of identified core points. Otherwise, unresolved contradictory predictions remain visible for review but cannot lock points. This check reuses existing supports without adding model passes or raising the review budget. Grouping does not merge object IDs. Only explicit multiview review can authorize an identity merge.

Structural names use wall/floor/ceiling/beam, optionally followed by with / made of, to remain compatible with the existing name filter. Mirror detection uses a separate DAM integration: detection and multiview geometry validation remove only verified behind-mirror depth before graph construction. Unverified depth is retained, with no extra GPT requests. The depth consistency tolerance is `max(0.12 m, 0.05 × projected depth)`; foreground occlusion does not vote by default. SOR uses 50 neighbors and a 2.0 standard-deviation ratio. Mirror performance still requires real-scene validation.

```bash
RESULT=/absolute/path/to/product
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true /home/lewisliu/miniconda3/envs/scannet-sg/bin/python /home/lewisliu/RealSG/script/visualize_map.py --map_ply_path "$RESULT/instance_cloud_coarse.ply" --topology_map_path "$RESULT/topology_map_coarse.json" --show_bboxes --show_rgb
```

To view fine objects, replace `coarse` with `fine` in both filenames, or use the generated commands in the product's `VISUALIZE.md`. `--show_rgb` adds a synchronized full-source RGB view. The opt-in picking route requires `--enable_picking` explicitly.

## Results and code organization

Keep test files only in the sibling `../tmp/` directory outside RealSG. Keep experiments and validation logs outside the repository as well. The implementation repository contains production code and usage documentation.

Existing frozen products retain their original algorithms and frame selection; code edits do not rewrite them automatically. CPU synthetic-contract, packaging, and native-reader checks establish engineering consistency, not segmentation quality. Multiple scans are organized by environment/scan; cross-scan matches are added only after matching has been performed.

- `realsg/script/run_scene.py`: the single graph-construction CLI; stages are in `realsg/script/realsg/stages/` and configuration in `realsg/script/realsg/config/`.
- `script/visualize_map.py`: native visualization.
- `realsg/script/thirdparty/`: third-party source trees. UnSAMv2 source and the `unsam/unsam_plus.pt` checkpoint are installed locally, not committed.
- `realsg/script/run_cached_experiment.py`: reusable preprocessing caches.
- `realsg/script/prepare_fine_restart.py`: explicit fine-stage restarts.
- [Pipeline](docs/PIPELINE.md): construction stages, identity constraints, relations, and checkpoint behavior.

## Queue scheduling

Choose one mode for the whole ordered list, including SSD workspaces:

```bash
python -B run_realsg_queue.py --queue-mode serial --scene /data/a /products/a --scene /data/b /products/b
python -B run_realsg_queue.py --queue-mode overlap --scene /data/a /products/a --scene /data/b /products/b
```

- `serial` (default): finish a scene and its configured archive before starting the next.
- In `overlap` mode, one successor can start during `targets`, `fine_seeds`, or a live GPT call in `coarse_review` or `fine_review`. Resource checks still apply. If both scenes cannot fit, the running stage finishes and the older scene gets priority at the next stage boundary. Look for `resource_admitted` and `overlap_with` in the queue output. See [queue scheduling](docs/PIPELINE.md) for details.

Both modes allow same-scene DINO extraction and initial GPT naming to run concurrently after `plan`. The queue reports failures and retains failed checkpoints. Repeat the same command to resume. A single scene can also run with `bash run_realsg.sh`.

Monitor an existing queue with `python run_realsg_queue.py --watch`. It discovers the running queue and refreshes a fixed display every 5 seconds. With multiple queues, select one using `--watch-pid PID`; `--once` prints a single snapshot. Ctrl+C closes the monitor only and does not signal the build. `Queue elapsed` measures time since the current queue process started (HH:MM:SS), including waits and archiving. Reopening the monitor preserves this timer; relaunching the queue starts a new timer. `Scene elapsed` starts when each scene launches, excludes time queued and includes workspace setup and archiving. `Stage elapsed` is independent for each active stage and includes waits recorded from preflight. While preflight data is unavailable, the monitor uses the worker's age. A monitor opened mid-run recovers live timers; it only retains the last observed queue and scene durations for processes it saw before they exited. The display also includes process-tree RAM and the latest measurable substep. A substep at 100% does not mean the stage is complete. Waiting stages remain visible through preflight records even before a worker exists. Slow output-disk reads retain the last snapshot while other scenes continue refreshing. Monitoring creates no log/PID files and does not rehash large products.

## Stopping, force termination, and checkpoint recovery

Recovery continues from the last saved checkpoint that passes validation, not from the exact interrupted instruction. Completed caches can be reused; unsaved work may need to be repeated. **Automatic recovery after force termination is not guaranteed. Even a normal stop may interrupt a GPT request before its response is saved.**

| Stop method | Current behavior and risks |
| --- | --- |
| Press `Ctrl+C` once in the terminal running the queue, or send `SIGTERM` to a verified queue process | Recommended. The queue stops launching further scenes and asks the pipeline and stage processes to exit. Processes that exceed the shutdown timeout are forcibly terminated. Wait for the command to exit before resuming. |
| `kill -9`, Task Manager force termination, `wsl --shutdown`, or power loss | Normal shutdown handling is bypassed and incomplete files may remain. Killing only the outer queue may leave child processes computing or writing files. Do not treat this as a safe pause. |

`--watch` / `--watch-pid` are read-only monitors. Pressing `Ctrl+C` in a monitor window closes only the monitor, not graph construction. Closing a window is not a substitute for the normal stop procedure above.

To resume:

1. **Confirm the old task has stopped.** After force termination, check the relevant queue, pipeline, and stage child processes before reopening the same output directory. Do not terminate all Python processes indiscriminately.
2. **Retain raw inputs, outputs, checkpoints, and workspaces.** For a queue that computes in WSL and archives to E:, retain the original `--local-work-root` and `--archive-root` paths and confirm the archive drive is accessible. Do not clean or move an unfinished workspace.
3. **Repeat the original launch command.** The queue automatically resumes frozen runs; `--resume` can also be specified explicitly. Retain every scene and other option from the original queue command. The queue loads the saved private API configuration automatically. For a scene launched directly with `run_realsg.sh`, add `--resume`.

For example, resume a single-scene queue from PowerShell as follows. Replace the input/output placeholders with the original paths. For a multiscene queue, retain all original `--scene INPUT OUTPUT` pairs and any workspace/archive options:

```powershell
wsl -d Ubuntu-D -- /home/lewisliu/miniconda3/envs/scannet-sg/bin/python /home/lewisliu/RealSG/run_realsg_queue.py --resume --scene /absolute/path/to/scan /absolute/path/to/output
```

Resolve the cause of these errors before continuing; do not delete records or bypass validation:

- `Another pipeline owns this output`: a process still holds the output lock. Inspect the old process tree; if the original job is only suspended, continue that job. The kernel releases the lock when the owning processes exit and the associated file descriptors close. A leftover `.pipeline.lock` file alone does not mean a job is running; deleting it cannot safely release a live lock.
- `Previous paid dispatch has no response receipt; refusing duplicate payment`: a request was recorded as dispatched, but no verifiable response receipt is available. The service may already have charged for it, so execution stops to avoid an uninformed duplicate payment. Inspect response caches or service records before deciding how to retry; `--resume` alone does not necessarily resolve this state.
- Missing/corrupt caches or mismatched inputs/configuration: locate the affected stage from the error and preserve the original evidence before repair. Do not delete completion markers, alter SHAs, or fabricate success to continue. Rebuilding experiments after algorithm changes uses `prepare_fine_restart.py` as described above; that is separate from ordinary checkpoint recovery.

## ARKitScenes inputs and saved batches

Run from the repository root. Set D to a mounted data directory and P to the existing product directory. The first command reads the Apple metadata and reports counts. The second downloads RGB, low-resolution depth, camera intrinsics, trajectory and confidence for the eligible Training and Validation scans. It skips existing input directories with the required files. Neither command starts a build. Plan several TiB of space. Downloads stop before starting a new scene when less than 64 GiB remains. Repeating the command reuses completed files in the staging directory.

```bash
python3 run_realsg_queue.py --arkit-all --data-root "$D" --plan-only
python3 run_realsg_queue.py --arkit-all --data-root "$D" --download-only
```

For smaller jobs, the queue creates the manifest automatically under DATA_ROOT/cache/batches. A batch name fixes the same selection and output locations across runs. Use a new name for the next batch. Group selection uses three training recordings per visit and filters trajectories. Planning can download metadata and small pose files. The final command starts production and may incur API charges. A running native queue is visible through --watch after input preparation.

```bash
python3 run_realsg_queue.py --data-root "$D" --batch batch02 --archive-root "$P" --arkit-groups 10 --plan-only
python3 run_realsg_queue.py --data-root "$D" --batch batch02 --download-only
python3 run_realsg_queue.py --data-root "$D" --batch batch02
```

## SSD workspaces and automatic product archiving

Give the queue both `--local-work-root` (SSD checkpoints) and `--archive-root` (final products). Each `--scene INPUT OUTPUT` uses the final archive scene path as OUTPUT. The queue packages on the SSD, copies each complete product to the archive, then releases its SSD data. Raw inputs and decoded caches remain reusable. Use `--queue-mode overlap` to allow two SSD workspaces; leave enough free disk for both. Repeat the same command to resume unfinished scenes. An interrupted archive copy resumes publication without rebuilding the graph. Different existing products are never overwritten.

On native Ubuntu, writable mounted SSDs including NTFS are supported without sudo, bind mounts, or tmux. For example:

```bash
python -B run_realsg_queue.py \
  --input-cache-root "/data/lewisliu/RealSG/cache/decoded" \
  --local-work-root "/data/lewisliu/RealSG/cache/runs" \
  --archive-root "/data/lewisliu/RealSG/products" \
  --scene "/data/lewisliu/RealSG/inputs/arkitscenes/41048190" \
          "/data/lewisliu/RealSG/products/41048190"
```

Replace these machine-specific paths with your own mounted disks. Keep work, archive, raw inputs, and the repository separate. A second terminal can use python -B run_realsg_queue.py --watch --interval 10; it finds the active SSD workspace automatically.

On WSL, the same options retain the existing ext4 bind-mount workflow: for example --local-work-root /home/lewisliu/datasets/scannet-sg-processed/active and --archive-root /mnt/e/RealSG/scannet-sg-processed. Existing frozen tasks preserve absolute paths through the bind mount. WSL disk admission estimates frame/point needs and retains a 20 GiB reserve. Native Ubuntu checks a 20 GiB work-disk reserve; this is not a guarantee of peak usage for unseen scenes.

Publication validates the completed local product and uses successful copying as the archive receipt, without another full hash pass over the mechanical disk.
