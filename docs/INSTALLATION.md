# Installation and model assets

Use Linux or WSL2 with a CUDA-capable NVIDIA GPU. The validated local interpreter is Python 3.10.21. A source checkout does not install model weights or isolated model environments.

## Source and Python packages

    git clone --recurse-submodules https://github.com/LewisLIU-bit/RealSG.git
    cd RealSG
    python -m venv /absolute/path/to/realsg-env
    source /absolute/path/to/realsg-env/bin/activate
    # Install the PyTorch/CUDA build matching the machine first.
    python -m pip install -r requirements.txt
    python -m pip install --no-deps --no-build-isolation -e realsg/script/thirdparty/sam2
    python -m venv --system-site-packages realsg/.runtime/segmast3r
    realsg/.runtime/segmast3r/bin/python -m pip install --no-deps -r realsg/requirements-segmast3r.txt
    export PYTHONDONTWRITEBYTECODE=1
    export REALSG_PYTHON=/absolute/path/to/realsg-env/bin/python

The dependency lists record installed package versions; they are not a cross-platform lock. The current SegMASt3R adapter explicitly validates PyTorch 2.14.0+cu130 and Hugging Face Hub 0.25.2. Other CUDA/PyTorch builds require adapter validation. SpatialLM uses a separate environment and its upstream dependencies; do not install its Transformers requirements over the main environment. Linux system dependencies include CMake, a C++ compiler, CUDA development tools for GPU extensions, Eigen headers for native readback, and Tk/X11 for visualization.

Build AQ3D's extension in realsg/script/thirdparty/aq3d_segmentator/csrc/build against the selected main PyTorch/Python environment, following its upstream README. The pipeline imports libsegmentator from that exact build directory. A precompiled library from another machine is not portable. The retained legacy GroundingDINO branch has local compatibility changes in realsg/script/thirdparty/grounded_sam_compat.patch. Apply the patch inside its upstream checkout when using that branch. New fine construction uses SegMASt3R.

## Models

GitHub normal Git storage rejects individual files larger than 100 MiB. The current SAM2 weight is about 898 MB, GroundingDINO about 694 MB, SpatialLM about 2.41 GB, and SegMASt3R about 3.69 GB. Use the original model downloads rather than duplicating them in Git history. Original model and dataset licenses continue to apply.

| Component | Original source | Configuration/location |
| --- | --- | --- |
| SAM2.1 Hiera Large | https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt | realsg/script/thirdparty/sam2/sam2.1_hiera_large.pt |
| SegMASt3R SPP | https://huggingface.co/rjayanti/segmast3r/tree/769237c4f6e8efc244c7a262db54828398e916da | realsg/script/realsg/config/segmast3r_model.json |
| SpatialLM 1.1 Qwen 0.5B | https://huggingface.co/manycore-research/SpatialLM1.1-Qwen-0.5B/tree/b3ae9ad7a8689bc130a242c7f922a8cc290c1b59 | realsg/script/realsg/config/spatial_boundary.json |
| DAM mirror model | https://github.com/ge-xing/DAM | Official model download linked upstream; mirror_detection.py freezes checkpoint/source identity |
| DINOv3 ViT-S/16 | https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/tree/3bf4720a82ec2066db88137180ff1f83a675cef0 | MODEL_DIR in stages/dinov3_visual_embeddings.py |
| MiniLM | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 | TEXT_DIR in text_features.py |
| GroundingDINO SwinT, legacy rescue only | https://github.com/IDEA-Research/GroundingDINO | realsg/script/thirdparty/Grounded-Segment-Anything/groundingdino_swint_ogc.pth |

For SAM2:

    curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -o realsg/script/thirdparty/sam2/sam2.1_hiera_large.pt

The current configuration retains development-machine model paths. Before construction on another machine, configure the SpatialLM paths, SegMASt3R checkpoint and code-assets paths, DAM MODEL_ROOT, DINOv3 MODEL_DIR, and MiniLM TEXT_DIR. The SegMASt3R lock must resolve to the checked-out source while preserving expected content hashes. SpatialLM requires its recorded model_identity.json, pinned model revision, source checkout, and separate runtime. Do not bypass identity checks for missing or different models. Installing requirements alone does not complete deployment.

SegMASt3R code is non-commercial and its weights inherit underlying model/dataset conditions. DINOv3 has its own model license. RealSG's top-level license does not replace those terms.

## API key and first run

    cp realsg/script/realsg/config/gpt_vision.example.json .gpt-vision.local.json
    # Configure only the service endpoint, model, and protocol in this private file.
    python run_realsg_queue.py --ask-api-key --scene /absolute/path/to/scan /absolute/path/to/new_output

Enter the API key only at the hidden terminal prompt. No private credential file is included in the repository. See REALSG_SETUP.md for inputs and the README for stopping/resuming. Project tests, temporary scripts, validation logs, and publication staging belong outside RealSG under datasets/research_records.
