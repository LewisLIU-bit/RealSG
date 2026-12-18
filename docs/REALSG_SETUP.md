# Setup and usage

For a new computer, run the resumable installer described in [Installation](INSTALLATION.md). It generates .realsg-local.json and local model configurations; do not hand-edit source paths.

Run construction through `run_realsg.sh` or `run_realsg_queue.py`. The implementation is in `realsg/script/realsg/`; executable configuration and prompts are in `realsg/script/realsg/config/`.

## Environment and dependencies

The current local interpreter is `/home/lewisliu/miniconda3/envs/scannet-sg/bin/python`. Required packages include PyTorch/CUDA, Open3D, NumPy/SciPy, Pillow/OpenCV, Transformers, SentenceTransformers, and the configured API client. The environment name is retained; it is independent of the renamed source directory.

Third-party source remains under `realsg/script/thirdparty/`. New AMG runs use `UnSAMv2/sam2` and `unsam/unsam_plus.pt`. Upgrade an existing setup with `bash install_realsg.sh --unsam-only`. Do not register this fork globally as `sam2`; the worker isolates it from the legacy Meta package. MV3DIS and AQ3D Segmentator remain in their existing third-party directories. Build AQ3D's `csrc/build/libsegmentator.so` against the active PyTorch environment when deploying to another machine.

SegMASt3R uses `realsg/.runtime/segmast3r/bin/python`, source under `realsg/script/thirdparty/segmast3r/`, and the model location recorded in `realsg/script/realsg/config/segmast3r_model.json`. That lock validates source and weight contents. DINOv3, MiniLM, SpatialLM, and mirror-model assets use the local paths declared by their adapters/configuration. Moving this repository does not install those external models or environments.

Do not commit weights, private configuration, credentials, or installed runtimes. The template is `realsg/script/realsg/config/gpt_vision.example.json`; copy it to `.gpt-vision.local.json`, set `base_url` and `model`, and point `api_key_file` to a private key file. Normal scene and queue commands load it automatically without prompting or requiring `--ask-api-key`. Keep both private files ignored by Git. The optional `--ask-api-key` flag is available for a one-run override. See [README](../README.md).

## Supported input layouts

- Flat ScanNet/3RScan frames: `frame-N.color.jpg`, `frame-N.depth.pgm/png`, `frame-N.pose.txt`, and `_info.txt`. A 3RScan root containing `sequence/` is also supported.
- Exported ScanNet: `sceneXXXX_XX.txt` and `exported/{color,depth,pose}/` with matching numeric frame names.
- Calibrated RGB-D: `color/` or `rgb/`, `depth/`, and `pose/`, plus `_info.txt`. `calibration.json` may explicitly supply `scannet_sg_info_text`.

The adapter requires pinhole intrinsics, supported RGB/depth registration, rigid camera-to-world poses, uint16 optical-axis depth, and an explicit depth scale. Unsupported calibration requires an adapter; it must not be guessed. Ground truth is never used for construction. Frame selection and geometry settings are frozen per run; see the [README](../README.md) for current defaults.

## Build and recover

```bash
./run_realsg.sh --input /absolute/path/to/scan --output /absolute/path/to/new_product
```

`--check-inputs` validates and freezes inputs without model inference; it is not a completed build. Use the same paths and `--resume` to continue an existing run. Retain unfinished workspaces. Normal stopping, force termination, and unknown paid-request states are documented in the [README](../README.md#stopping-force-termination-and-checkpoint-recovery).

Completed caches are reused after input/model/configuration/output validation. A source edit does not require manually recording an old source SHA. Reuse preserves the original result; applying a new algorithm requires explicitly restarting affected unfinished stages. Use `python realsg/script/prepare_fine_restart.py --build BUILD --from-stage match` to preview and add `--apply` to archive downstream derivatives. This command does not start construction.

Preprocessing cache preparation and import use `realsg/script/run_cached_experiment.py`; see the complete commands in the README. To preserve source/normals/superpoints/AMG while recomputing segmentation, use `--preprocessing-reuse-mode inputs` with a new output. The default `all` mode reuses all five validated preprocessing stages.

For an accepted coarse product, `--reuse-preprocessing-from CACHE --reuse-coarse-product PRODUCT --coarse-history HISTORY.tar.gz` recovers measured source/AMG and accepted coarse domains before rebuilding fine results. Required historical evidence must be available. Old frozen caches may refer to the former source layout; a directory rename alone is not permission to rewrite or bypass those bindings.

## Verification and products

All project test suites, experiment scripts, temporary files, and validation logs are kept outside this repository under the datasets research_records directory. Do not create a tests directory or temporary validation files inside RealSG. Passing engineering checks does not establish scene segmentation quality. Final products contain data and portable viewer instructions; implementation code, weights, credentials, and build history are not delivered with each scene. See [Pipeline](PIPELINE.md), [Product format](PRODUCT_FORMAT.md), [Relations](SCENE_RELATIONS.md), and [Viewer](INTERACTIVE_VIEWER.md).

## Native ARKitScenes, ScanNet and MultiScan inputs

The official scene and queue entry points automatically detect and adapt one native scene before capture freezing. See the README's dataset-native input table for required files, commands, encoding limits, and cache behavior. No separate conversion script is required.

Use --input-cache-root /absolute/path/to/cache/decoded to store prepared RGB-D outside the repository. The queue inherits this location for all scenes. The default is REALSG_INPUT_CACHE_ROOT or ~/datasets/realsg_input_cache. Pass the original raw input path and retain the same cache location when resuming.

ARKitScenes accepts extracted sensor folders or individual official sensor ZIPs beside lowres_wide.traj. It matches RGB/depth to poses within 5 ms, supports adjacent rounded-millisecond intrinsic filenames as in Apple's loader, inverts official world-to-camera poses, and rectifies to the first eligible intrinsics. Confidence is optional and is not used as a depth filter.

ScanNet accepts a .sens file directly or a scene folder with exactly one .sens file. Version 4 RGB JPEG/PNG/raw and uint16 depth zlib/raw are decoded one frame at a time. Invalid poses are excluded and counted. Non-identity extrinsics and unsupported OCCI compression fail rather than guessing registration.

MultiScan accepts matching JSON metadata, JSONL camera records, MP4 video, and depth.zlib files. It checks frame counts, timestamps, encoding, and units, decodes raw-deflate depth into an external temporary file, rectifies varying intrinsics, and converts OpenGL camera axes to OpenCV. A fixed proper world rotation maps x->x, y->z, z->-y for a z-up world. Cross-scan alignment files are never read.

All adapters keep native sources unchanged. Completion records bind the source files and every decoded output; complete caches are verified before reuse. Incomplete staging can be rebuilt or published after interruption. A completed cache with changed sources or damaged outputs is rejected. Preparation locks prevent concurrent writes to the same cache. Ground-truth labels/meshes are not read. Archive member paths and CRCs are validated during ARKitScenes extraction.

Add --prepare-inputs-only to run_realsg.sh to stop after adaptation and input-cache checks, before model configuration/inference or paid requests. This does not create a product. --check-inputs remains the broader capture/policy preparation mode and is not equivalent to a completed graph.

On native Ubuntu, use --local-work-root for SSD checkpoints and --archive-root for the final product collection; each --scene INPUT OUTPUT names the final archive scene path. The queue computes and packages on the SSD, automatically archives the completed product, then releases SSD scene data. Writable native NTFS SSDs work without sudo or bind mounts. Raw/decoded input caches stay reusable. Repeat the same command after failure or interruption; checkpoints and interrupted archive copies are retained. On WSL, these options retain the existing ext4 bind-mount workflow. See the README for a complete command and read-only monitoring.

Format references: Apple's ARKitScenes download_data.py and tenFpsDataLoader.py, ScanNet's SensReader/python/SensorData.py, and MultiScan's docs/staging_file_format.md and server/scripts/depth_decode.py. Dataset download permissions and original licenses continue to apply.
