# RealSG

Build measured object point clouds and native ScanNet-SG products from calibrated RGB-D scans with camera poses. The pipeline uses SAM2 AMG, MV3DIS geometry segmentation, SpatialLM boundaries, GPT multiview naming, and DINOv3/SBERT features. It exports coarse and fine levels plus a coarse level without building-envelope structures. At the fine level, GPT establishes identities from up to six complementary seed views; SegMASt3R and spatial evidence associate the original AMG masks across frames, followed by point completion within each coarse parent. The pipeline does not run full-scene SAM3/GroundingDINO redetection. The public entry point includes fine association and outdoor-point removal. Offline checks do not establish segmentation quality across scenes.

## Installation

After cloning, run the resumable installer from the repository root. It initializes the required submodules.

    bash install_realsg.sh

It prepares isolated environments, verified model assets, AQ3D, RoPE2D and local model paths. Setup also checks MV3DIS, compiles the C++ reader with Eigen, tests vision client initialization offline and prepares the interactive viewer. Repeat the command after interruption. Run `bash install_realsg.sh --check` to validate an installation without downloads. Add `--no-viewer` to both commands for compute-only hosts. See [Installation](docs/INSTALLATION.md) for Linux/CUDA prerequisites, private-release authentication, model licenses, and existing-environment reuse. Requirements are listed in requirements.txt and the two realsg/requirements-*.txt overlays. No GPT API key is needed during installation.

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

Selection happens before source fusion, AMG and MV3DIS. Native input decoding still processes the full scan. **Resuming reuses the frozen frame IDs** in `sampling_policy.json` even if you change or omit the option. Use a fresh output directory to resample. Source voxels are 1 cm. See [Setup and usage](docs/REALSG_SETUP.md) for supported layouts and calibration.

Object-region recognition with GPT, name calibration, DINOv3 visual embeddings, and text embeddings are part of the main pipeline. Configuration is read from the private `.gpt-vision.local.json` file. New scans incur GPT API charges. A valid model abstention is recorded separately from a failed request; failures cannot be presented as completed products.

New builds use a fixed MV3DIS region-growing threshold of `0.6`, with no command-line override. This value follows the coarse-level visual acceptance choice and may create more initial fragments; quality across scenes still requires validation. The execution policy records the actual threshold, and existing runs retain their frozen policy.

## Dataset-native inputs and automatic adaptation

The same scene and queue entry points accept native ARKitScenes, ScanNet, and MultiScan sensor data. Pass one scene, not the dataset root. RealSG detects the layout, prepares a calibrated RGB-D cache, and then runs the shared graph-building pipeline. Existing calibrated flat, organized, exported ScanNet, and 3RScan sequence inputs still pass through directly; file-manager sorting does not matter.

| Dataset | Accepted native scene input | Adaptation |
| --- | --- | --- |
| ARKitScenes | Scene folder containing `lowres_wide.traj` and `lowres_wide`, `lowres_depth`, `lowres_wide_intrinsics` as extracted folders or their official ZIP files; `confidence` folder/ZIP is optional | Synchronize timestamps within 5 ms, convert official world-to-camera poses to camera-to-world, and rectify per-frame intrinsics to the first eligible frame |
| ScanNet | A version-4 `.sens` file, or a scene folder containing exactly one `.sens` file | Stream-decode RGB, uint16 depth, poses, camera intrinsics, and depth scale |
| MultiScan | Scene folder containing matching `SCENE.json`, `SCENE.jsonl`, `SCENE.mp4`, and `SCENE.depth.zlib` | Decode video and raw-deflate depth, validate frame counts, rectify per-frame intrinsics, and convert camera/world axes |

Download these assets from the dataset publishers first; graph construction does not automatically download datasets or accept license terms. A mesh or annotations alone cannot supply the required RGB-D trajectory. Labels, meshes, and cross-scan alignment files are not used by the native adapters. An outer scene ZIP/TAR must be extracted first; ARKitScenes' individual sensor ZIPs can remain compressed.

Choose a persistent cache outside the repository. It holds decoded sensor frames, source bindings, recovery records, and temporary extraction/depth data. Native sources remain unchanged. For example:

```bash
bash run_realsg.sh --input /data/lewisliu/RealSG/inputs/arkitscenes/41048190 --input-cache-root /data/lewisliu/RealSG/cache/decoded --output /data/lewisliu/RealSG/cache/runs/41048190

bash run_realsg.sh --input /data/lewisliu/RealSG/inputs/scannet/sceneXXXX_XX/sceneXXXX_XX.sens --input-cache-root /data/lewisliu/RealSG/cache/decoded --output /data/lewisliu/RealSG/cache/runs/sceneXXXX_XX

bash run_realsg.sh --input /data/lewisliu/RealSG/inputs/multiscan/scene_XXXXX_XX --input-cache-root /data/lewisliu/RealSG/cache/decoded --output /data/lewisliu/RealSG/cache/runs/scene_XXXXX_XX
```

Queues accept the same raw scene paths and share one decoded-input cache:

```bash
realsg/.runtime/main/bin/python run_realsg_queue.py --input-cache-root /data/lewisliu/RealSG/cache/decoded --scene /path/to/native_scene /path/to/run_output
```

Without `--input-cache-root`, the adapter uses `REALSG_INPUT_CACHE_ROOT` or `~/datasets/realsg_input_cache`. Keep the cache path stable for resume. Repeat the original scene command with `--resume`, or repeat the queue command: complete decoded inputs are checked and reused, while interrupted conversion is recovered before construction. Changed sources or damaged completed caches are rejected; do not delete provenance or change hashes to bypass the check.

To prepare/validate input only, add `--prepare-inputs-only` to the scene command. It stops before GPT configuration, model inference, or paid requests and does not create a graph product. Ordinary pipeline frame sampling runs after adaptation; adapters decode all valid native samples. Budget space for decoded RGB/depth frames in addition to the original archives/video; this can substantially exceed the download size. Progress is reported under `input_adaptation`.

Supported native encodings are ScanNet SENS v4 JPEG/PNG/raw RGB and zlib/raw uint16 depth, and MultiScan H.264 with float16-meter or uint16-millimeter raw-deflate depth. Unsupported compression, non-identity sensor extrinsics needing registration, or inconsistent calibration fail explicitly. All prepared inputs require pinhole intrinsics, registered RGB/depth, uint16 optical-axis depth, an explicit scale, and rigid camera-to-world poses. RGB rectification uses bilinear sampling; depth uses nearest-neighbor sampling without synthesized depth values. Confidence does not replace depth or poses.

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

The top level of `OUTPUT/` contains shared natural-color `source_rgb.ply`, `instance_cloud_coarse.ply`/`topology_map_coarse.json`, `instance_cloud_fine.ply`/`topology_map_fine.json`, `hierarchy.json`, visualization configuration/instructions, and a product index. The full coarse level, coarse objects without building-envelope structures, and fine level are retained. Fine objects inherit the complete coarse-object point domain; walls, floors, and ceilings are excluded using the existing name rules. `construction/` retains final source/ownership/masks, semantics and features for both levels, calibrated RGB-D data, and concise method descriptions. GPT requests/responses, review images, historical mask fragments, and build configuration are archived separately under research_records. File verification has a single inventory; required stable entry points retain their own filenames. See [Product format](docs/PRODUCT_FORMAT.md).

Before coarse parents freeze, `semantic_growth` checks for extensive 3D interleaving. A pair needs at least 48 shared 4 cm cells with at least three samples per node in each, at least 15% coverage of the smaller occupied cell set, and spatial spread beyond a narrow seam. These are scheduling criteria, not merge decisions. Up to eight disjoint pairs per scan are reviewed. A positive vote requires confirmation from different camera groups (at most 16 additional model judgments, excluding transport retries). The prompt explicitly keeps wall decorations and floor attachments separate from the supporting surface, even when flush. No name blacklist decides these cases. Uncertain or conflicting reviews preserve both nodes. An accepted pair forms one whole coarse parent without moving individual points; the fine pass then uses that parent. The candidate plan and review decisions are recorded under `semantic_growth/recognition/` in the active build. Completed coarse checkpoints are reused on resume.

Fine processing runs within each final coarse parent: `fine_seeds` establishes K identities jointly from GPT seed views and assigns all minimal masks → `fine_match` reuses SegMASt3R frame pairs with camera-group similarity and relative 3D distance → `fine_review` prioritizes scene-wide review, adds anchors, and reassociates masks → `fine_point_grow` completes points by shortest paths on the same-parent surface graph with fixed identities → `fine_point_review` records and reviews geometry completion → `fine_export`. New policies freeze `association_mode=joint_camera_metric`; existing frozen runs retain their original branch. Occlusion may make an instance disconnected. Association and growth do not cross parents, invent identities, or merge instances. Unreviewed weak evidence is assigned using same-parent spatial inference and recorded explicitly. Seed-view selection and review budgets are governed by the frozen run policy; seed frames are tracked separately from additional review frames. Conflicts in exact raw measurements cannot pass silently. GPT-confirmed outdoor identities, masks, or valid point evidence are removed consistently from source/coarse/fine/RGB/raw data and final masks. Indoor points retain complete, exclusive ownership. Legacy modes retain their own strict mask and point-evidence review rules.

Structural names use wall/floor/ceiling, optionally followed by with / made of, to remain compatible with the existing name filter. Mirror detection uses a separate DAM integration: detection and multiview geometry validation remove only verified behind-mirror depth before graph construction. Unverified depth is retained, with no extra GPT requests. The depth consistency tolerance is `max(0.12 m, 0.05 × projected depth)`; foreground occlusion does not vote by default. SOR uses 50 neighbors and a 2.0 standard-deviation ratio. Mirror performance still requires real-scene validation.

```bash
RESULT=/absolute/path/to/product
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true /home/lewisliu/miniconda3/envs/scannet-sg/bin/python /home/lewisliu/RealSG/script/visualize_map.py --map_ply_path "$RESULT/instance_cloud_coarse.ply" --topology_map_path "$RESULT/topology_map_coarse.json" --show_bboxes --show_rgb
```

To view fine objects, replace `coarse` with `fine` in both filenames, or use the generated commands in the product's `VISUALIZE.md`. `--show_rgb` adds a synchronized full-source RGB view. The opt-in picking route requires `--enable_picking` explicitly.

## Results and code organization

Keep all project tests, experimental scripts, temporary validation files, and logs outside this repository under datasets/research_records. The implementation repository contains production code and usage documentation.

Existing frozen products retain their original algorithms and frame selection; code edits do not rewrite them automatically. CPU synthetic-contract, packaging, and native-reader checks establish engineering consistency, not segmentation quality. Multiple scans are organized by environment/scan; cross-scan matches are added only after matching has been performed.

- `realsg/script/run_scene.py`: the single graph-construction CLI; stages are in `realsg/script/realsg/stages/` and configuration in `realsg/script/realsg/config/`.
- `script/visualize_map.py`: native visualization.
- `realsg/script/thirdparty/`: third-party source trees. The local SAM2 weight is stored in the existing `sam2/` directory and excluded from version control.
- `realsg/script/run_cached_experiment.py`: reusable preprocessing caches.
- `realsg/script/prepare_fine_restart.py`: explicit fine-stage restarts.
- [Pipeline](docs/PIPELINE.md): construction stages, identity constraints, relations, and checkpoint behavior.

The `run_realsg_queue.py` queue coordinates RAM/VRAM using stage budgets. A scene no longer has to reach targets before the next launcher can start. Launchers validate inputs; once an earlier scene first registers with the resource broker, the next launcher may start. Actual computation requires a resource lease, preventing later scenes from bypassing earlier input validation to take the initial resources. Active targets recognition may overlap the first heavy computation while retaining memory budget for API work. Other heavy computation remains subject to admission, with priority for earlier scenes. An exclusive first-worker attempt that exceeds the estimate does not guarantee freedom from OOM. Scene failures are isolated; interrupting the queue preserves checkpoints. No extra queue log or PID files are created.

Monitor an existing queue with `python run_realsg_queue.py --watch`. It discovers the running queue and refreshes a fixed display every 5 seconds. With multiple queues, select one using `--watch-pid PID`; `--once` prints a single snapshot. Ctrl+C closes the monitor only and does not signal the build. The display includes all scenes, current stages, process-tree RAM, elapsed stage time including waits, and the latest measurable substep. A substep at 100% does not mean the stage is complete. Waiting stages remain visible through preflight records even before a worker exists. Slow output-disk reads retain the last snapshot while other scenes continue refreshing. Monitoring creates no log/PID files and does not rehash large products.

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

## SSD workspaces and automatic product archiving

Give the queue both --local-work-root (SSD checkpoints) and --archive-root (final products). Each --scene INPUT OUTPUT uses the final archive scene path as OUTPUT. The queue runs scenes sequentially, packages on the SSD, automatically copies each completed product to the archive, then releases its SSD scene data. Raw inputs and decoded caches remain reusable. On WSL, a failed scene worker leaves its unmounted checkpoint on the SSD and the queue proceeds to the next scene if there is enough space. The queue still reports a nonzero exit status. Interrupts, unresolved mounts, storage errors and unsafe workspace states stop the queue. Native Ubuntu stops on a scene failure. Repeat the same command to resume unfinished scenes. An interrupted archive copy resumes publication without rebuilding the graph. Different existing products are never overwritten.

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
