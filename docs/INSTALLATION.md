# Installation

RealSG provides a resumable installer for Linux/WSL2 x86_64 with Python 3.10-3.12 and an NVIDIA CUDA GPU. The current main stack uses PyTorch 2.14.0 with CUDA 13.0; SpatialLM has an isolated PyTorch 2.10.0/CUDA 12.8 environment. Install a driver compatible with those runtimes before setup. The installer checks the actual environment; it does not change the host driver.

## Prepare the machine

On Ubuntu/WSL, install system prerequisites once:

    sudo apt-get update
    sudo apt-get install git build-essential cmake python3-venv python3-dev python3-tk fonts-dejavu-core libgl1 libglib2.0-0

Python 3.10-3.12 and an appropriate CUDA development toolkit are required. Set CUDA_HOME and add its bin directory to PATH when the toolkit is installed outside the standard location. The toolkit is used to build the PyTorch native extension. The installer does not run sudo or modify system packages.

The installer uses system or main-environment Eigen headers when available. Otherwise it downloads Ubuntu’s `libeigen3-dev` with APT and extracts the headers and license under `realsg/.runtime/eigen3`. For an offline installation, install `libeigen3-dev` first or provide `include/eigen3/Eigen/Dense` in the main environment.

The interactive viewer needs Python with Tk support and a scalable font. On Ubuntu, use `fonts-noto-cjk` for Chinese labels. If Conda supplies bitmap-only Tk, setup prepares a private Xft runtime in the user cache. Use `--no-viewer` for compute-only machines during both setup and validation.

## Install

    git clone https://github.com/LewisLIU-bit/RealSG.git
    cd RealSG
    bash install_realsg.sh

The repository is public. Its DAM model copy is a Release asset; if an authenticated download is required, set GH_TOKEN or GITHUB_TOKEN in your shell. The token is consumed in memory and never written into installation configuration or logs. Alternatively, obtain the official DAM latest.pth and pass its location:

    bash install_realsg.sh --dam-checkpoint /absolute/path/to/latest.pth

The installer performs these steps:

1. Initializes pinned third-party sources and clones pinned UnSAMv2, DAM and SpatialLM sources into the existing realsg/script/thirdparty directory. Missing tracked files are restored at the pinned revision; existing modified files are not overwritten. Required source files are verified before environment setup. Unused legacy submodules are not recursively initialized.
2. Creates main, SegMASt3R and SpatialLM Python environments under realsg/.runtime. Before large model downloads, setup imports the MV3DIS entry point, builds the C++ topology reader, initializes a local vision client without sending a request, and prepares the viewer unless disabled.
3. Downloads 27 required model/config/tokenizer assets, approximately 6.59 GB total, and validates their pinned byte sizes and SHA256 values. Existing valid files are reused; partial downloads resume.
4. Builds AQ3D and the SegMASt3R RoPE2D CUDA extension outside the repository. RoPE2D targets detected GPU architectures, uses a compiler matching the PyTorch CUDA version, and is checked against a PyTorch reference for forward and backward operations, including nondefault CUDA streams. If a matching system compiler is unavailable, the main environment receives NVIDIA CUDA 13.0 compiler packages; the host toolkit and driver are unchanged.
5. Generates local model paths and relocated model-lock files without editing source code or historical run receipts.
6. Checks model identities, imports, both compiled extensions and CUDA availability. RoPE2D fallback is treated as an incomplete installation. No scene is started and no GPT request is sent.

Temporary downloads, logs, CMake output and installation state go under ~/datasets/research_records/realsg_installation. Model weights remain in the existing third-party tree by default. Runtime environments and local installation configuration are ignored by Git. Allow additional disk space for Python/CUDA packages and interrupted-download copies; the model download size alone is not a disk-space estimate.

If interrupted or failed, correct the reported issue and repeat exactly the same command. Successful installation steps are checked and reused; completed steps are not blindly trusted. Bad assets are never marked complete.

## Check, preview and reuse

    bash install_realsg.sh --plan
    bash install_realsg.sh --check
    bash install_realsg.sh --models-only

The `--check` command runs these checks without downloading anything. It checks Tk fonts when DISPLAY is available and reports a skipped font check otherwise. On a desktop, run the check again from the graphical session to test font selection.

Use --offline to forbid new downloads, --asset-root /external/models to keep model data elsewhere, --records /external/research_records/setup to choose the external work directory, and --jobs 2 to control compilation memory. Both asset and records paths must remain stable after installation.

Existing compatible environments can be used explicitly:

    bash install_realsg.sh --main-python /path/to/main/bin/python --spatial-python /path/to/spatial/bin/python

The supplied main environment receives import-path registration for RealSG only; it must already have the required packages. Default setup uses isolated environments instead. The current SegMASt3R adapter validates its exact torch/huggingface-hub versions. Other GPU stacks need validation rather than weakening the check.

## Upgrade just the mask frontend

Run `bash install_realsg.sh --unsam-only` from an existing checkout. Add `--main-python /path/to/python` for a custom environment. The installer verifies the pinned UnSAMv2 source, UnSAMv2+ weights and backend imports without reinstalling other models or changing Python packages. Only the mask worker imports the upstream `sam2` namespace. Full installs and upgrades no longer fetch the separate Meta model. An upgrade drops the obsolete checkpoint key and removes only the exact old path registration for this checkout; it never deletes existing model files. If the download is unavailable, place the official checkpoint in `realsg/script/thirdparty/unsam/unsam_plus.pt` and rerun; the size and SHA256 must match the asset manifest. An external model root without an installation config requires `REALSG_UNSAM_CHECKPOINT` pointing to the installed file. `REALSG_UNSAM_SOURCE` can select another clean checkout of the pinned revision.

## Start construction

Setup creates .gpt-vision.local.json from the public template only when absent. Set your service endpoint, model and protocol there; leave API-key storage out of the file. Existing private configuration is never overwritten. Then run:

    realsg/.runtime/main/bin/python run_realsg_queue.py --ask-api-key --scene /absolute/path/to/scan /absolute/path/to/new_output

Enter your API key at the hidden terminal prompt. For a single scene, run_realsg.sh automatically uses the installed main interpreter. If you explicitly reused an external main environment, use that interpreter for the queue and export REALSG_PYTHON for direct scene launches.

## Model provenance and permissions

Original model licenses continue to apply. Main sources are UnSAMv2+ (yujunwei04/UnSAMv2), SegMASt3R SPP (rjayanti/segmast3r revision 769237c4f6e8efc244c7a262db54828398e916da), SpatialLM1.1-Qwen-0.5B (revision b3ae9ad7a8689bc130a242c7f922a8cc290c1b59), DAM (ge-xing/DAM), DINOv3 ViT-S/16 (timm, revision 3bf4720a82ec2066db88137180ff1f83a675cef0), and sentence-transformers/all-MiniLM-L6-v2 (revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41). Original download URLs, hashes and sizes are in realsg/script/realsg/config/install_assets.json. DAM's SHA256 is 57aab9a1a879aa151def349de42d32928e681a3a95cc9dd1cbde59ffe8b48135; its original Apache-2.0 license accompanies the Release asset.

SegMASt3R and its underlying weights/datasets include non-commercial conditions; DINOv3 has its own license. The installer does not accept account-gated licenses on your behalf. If an original publisher requires authorization, complete that authorization and use HF_TOKEN in your shell, or provide the exact verified asset locally and repeat setup.

The retained legacy GroundingDINO rescue route is not part of default new construction. Its optional model and compatibility patch must be installed separately when replaying that historical route.

The package lists record the selected inference environments. The installer validates engineering prerequisites, not segmentation quality across all GPU models/scenes. See REALSG_SETUP.md for supported inputs and the README for stopping/resuming. All project tests and temporary validation artifacts remain outside the implementation repository.

## Proxy and RoPE2D recovery

A desktop proxy setting may not be inherited by terminal Python downloads. Set http_proxy and https_proxy in the terminal to the HTTP or mixed port actually shown by your proxy client, then repeat the installer. Keep API keys and proxy credentials out of tracked files.

When both HTTP_PROXY and HTTPS_PROXY specify HTTP or HTTPS URLs, RealSG omits a redundant `socks://` ALL_PROXY from installer and pipeline subprocesses. Lowercase variants work too. This leaves your shell and NO_PROXY untouched. If SOCKS is the only route, configure a supported HTTP or mixed proxy before running setup. The client check tests configuration only. It does not contact your relay. After correcting the proxy, resume an interrupted queue with the original input and output paths. Regions that failed while parsing the proxy can retry within the existing attempt limit.

For an existing installation, repeat the installer after updating RealSG. Valid environments and model files are reused; missing tracked sources and the SegMASt3R environment overlay are repaired. To build only RoPE2D, use the same external records directory printed by the installer:

    realsg/.runtime/main/bin/python -B realsg/script/build_rope2d.py --records /absolute/path/to/installation_records --jobs 2

The helper registers the compiled extension with the main interpreter; the SegMASt3R overlay inherits that registration. A fresh installer check verifies that MASt3R selects cuRoPE2D. Build artifacts stay under research_records, and pinned third-party source files are unchanged. A compiled extension must be rebuilt after changing PyTorch, Python, GPU architecture, or its external build path.
