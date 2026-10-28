# RealSG inference environments inherited from PartAware-v19

The current WSL project is already installed and tested. Use the existing
`scannet-sg` conda environment for the original object frontend and
`.venv-vlpart/bin/python` for the part frontend. This separation preserves the
original timm dependency. Dataset inputs and verified paths are described in the main report. Original baseline model installation follows the
[upstream ScanNet-SG README](https://github.com/tud-amr/ScanNet-SG#environment-installation).

## Fresh installation on the verified machine

These commands assume a working ScanNet-SG environment, CUDA toolkit, compiler,
CLIP package, SciPy, scikit-learn, and OpenCV. They do not install or replace
PyTorch. The verified GPU is an RTX 5070 Laptop with CUDA 13; adjust CUDA paths
and `TORCH_CUDA_ARCH_LIST` for other machines.

```bash
cd /home/lewisliu/RealSG
BASE_PYTHON=/home/lewisliu/miniconda3/envs/scannet-sg/bin/python
"$BASE_PYTHON" -m venv --system-site-packages .venv-vlpart
.venv-vlpart/bin/python -m pip install -r docs/partaware_requirements.txt
.venv-vlpart/bin/python -m pip install --no-deps timm==0.5.4

git clone https://github.com/facebookresearch/VLPart.git scannet/script/thirdparty/VLPart
git -C scannet/script/thirdparty/VLPart checkout e48903ab0cb38e4dd5be7ce7da2e36c855eff53f
git clone https://github.com/facebookresearch/detectron2.git scannet/script/thirdparty/detectron2
git -C scannet/script/thirdparty/detectron2 checkout 1e3e13bbf607b54f62205c4c33922521822fb298

CUDA_HOME=/usr/local/cuda FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 \
  .venv-vlpart/bin/python -m pip install --no-build-isolation --no-deps \
  -e scannet/script/thirdparty/detectron2
```

Run clone commands only when their target directories do not exist. Existing
source trees and weights in this project are intentionally ignored by Git;
`sources.lock.json` records their revisions and `model_checksums.json` records
downloaded files. OP3DSG knowledge is vendored in `scannet/script/realsg/object_part_knowledge.json`
with a source provenance notice. No OP3DSG checkout, training, or LLM service is required by this adapter.

## Official inference weights

```bash
mkdir -p checkpoints/vlpart checkpoints/clip
curl -fL --retry 3 \
  https://github.com/PeizeSun/VLPart/releases/download/v0.1/swinbase_cascade_lvis_paco.pth \
  -o checkpoints/vlpart/swinbase_cascade_lvis_paco.pth
curl -fL --retry 3 \
  https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt \
  -o checkpoints/clip/RN50.pt
sha256sum checkpoints/vlpart/swinbase_cascade_lvis_paco.pth checkpoints/clip/RN50.pt
```

Expected SHA-256 values:

- VLPart: `e524eb802224b0ac9069826122c7423fc612c436b4d28d76fad19dca0fd1d798`.
- RN50: `afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762`.

The optional SAM switch uses the already preserved
`scannet/script/thirdparty/Grounded-Segment-Anything/sam_vit_h_4b8939.pth`.

## Data reader

The retained public-data adapter uses the installed HDF5 reader:

```bash
conda activate scannet-sg
python -m pip install --no-deps h5py==3.11.0
```

No global Python installation is modified. GPU model stages share an environment
lock under `~/.cache/partaware-sg/gpu.lock` so separate scene runs do not load their
large models simultaneously.

```bash
python -m unittest discover \
  -s scannet/script/tests_realsg -v
.venv-vlpart/bin/python scannet/script/run_realsg_parts.py --help
cmake -S scannet -B scannet/build-partaware
cmake --build scannet/build-partaware -j2
```

See the main report for actual retained 3RScan input/output commands. The
small validation runs use `--image-size 480`; the CLI default is 640. Run the
part branch with native VLPart masks first, then evaluate each optional SAM,
DBSCAN, containment, and erosion switch separately. Inference completion alone
does not demonstrate mapping accuracy.

## Baseline compatibility patch

The saved object frontend includes two upstream GroundingDINO compatibility
fixes. A fresh recursive checkout can apply them before compiling GroundingDINO:

```bash
git -C scannet/script/thirdparty/Grounded-Segment-Anything \
  apply --check ../grounded_sam_compat.patch
git -C scannet/script/thirdparty/Grounded-Segment-Anything \
  apply ../grounded_sam_compat.patch
```

Do not apply the patch twice. The current WSL runtime already contains it.
The patch preserves earlier CUDA/inference fixes without publishing modified
third-party repositories. Outputs belong under `datasets/scannet-sg-processed`
with distinct provenance and without overwriting existing v19 products.


Current object frontend is SAM3 in the separate `sg-sam3` environment. See the
active registry and main report. Historical Florence/YOLOE comparison routes
are not the RealSG default. Required original frontend libraries remain for
real DINO features and compatible native input handling.

## First local mobile capture and 8 GB placement

The ARKitScenes RAW adapter is `scannet/script/prepare_arkitscenes.py`. It uses official trajectory inversion, measured millimeter depth and explicit per-frame intrinsic rectification with saved source-pixel mappings. It does not repair poses or synthesize high-resolution depth.

For a new capture without paid recognition, explicitly pass `--local-ram-checkpoint /home/lewisliu/models/ram/ram_plus_swin_large_14m.pth`. This invokes the existing real RAM++ model and records RGB/tag/checkpoint hashes; it is not the cached GPT semantic path. The current native vocabulary also proposes non-entity terms, so this offline graph requires semantic review and is not approved for bulk production.

On the 8 GB RTX 5070, the mobile trial ran out of VRAM with simultaneous VLPart and SAM-H. Resume with `--start-stage parts --part-sam-device cpu`, preserving both weights. A fresh run can select the same placement from the outset. Exact commands and successful original-viewer screenshot are in the single research report. No model training or new API call was performed.
