# RealSG

Build measured object point clouds and native ScanNet-SG products from calibrated RGB-D scans with camera poses. The pipeline uses SAM2 AMG, MV3DIS geometry segmentation, SpatialLM boundaries, GPT multiview naming, and DINOv3/SBERT features. It exports coarse and fine levels plus a coarse level without building-envelope structures. At the fine level, GPT establishes identities from up to six complementary seed views; SegMASt3R and spatial evidence associate the original AMG masks across frames, followed by point completion within each coarse parent.

## Configure the vision API once

Create `.gpt-vision.local.json` in the repository root. The Kakou API configuration uses this format; replace the model ID only with one enabled for your account:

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

Create `.local-secrets/kakou_api_key.txt` with the API key on one line. Keep `.gpt-vision.local.json` and `.local-secrets/` private; both are ignored by Git. Never paste a real key into README, a command line, or a tracked file. The application reads this configuration automatically for scene and queue commands.

## Install and run

Run in Linux or WSL2 from the repository root. Install with:

```bash
bash install_realsg.sh
```

Build one scene with:

```bash
bash run_realsg.sh --input /absolute/path/to/scan --output /absolute/path/to/new_product
```

RealSG accepts native ARKitScenes, ScanNet `.sens`, and MultiScan scene inputs. Pass a single scene directory or sensor file, not the dataset root. Native adaptation prepares calibrated RGB-D data in a persistent cache outside the repository. See [Setup and usage](docs/REALSG_SETUP.md) for supported layouts and [Installation](docs/INSTALLATION.md) for environment setup.

To run a queue and monitor it from another terminal:

```bash
python -B run_realsg_queue.py --scene /absolute/path/to/scan /absolute/path/to/output
python -B run_realsg_queue.py --watch
```

The queue resumes frozen runs when the original command is repeated. Press Ctrl+C once in the queue terminal for a graceful stop; Ctrl+C in the watcher closes only the monitor. After a forced stop, confirm all child processes have exited before resuming. Preserve the original inputs, workspace, archive and output paths.

## Products and visualization

The product contains coarse and fine maps, topology files, hierarchy data, visualization instructions, and construction metadata. Fine association uses SegMASt3R frame pairs together with camera and spatial evidence within each coarse parent.

```bash
RESULT=/absolute/path/to/product
python script/visualize_map.py --map_ply_path "$RESULT/instance_cloud_coarse.ply" --topology_map_path "$RESULT/topology_map_coarse.json" --show_bboxes --show_rgb
```
