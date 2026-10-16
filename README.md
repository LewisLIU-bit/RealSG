# EviScene

**Evidence-Grounded 3D Scene Graph Mapping**

EviScene builds object instances and queryable 3D scene graphs from RGB-D
observations and visual-language evidence. Its current work focuses on fine
instance recognition, measured surface ownership, evidence-based shape
verification and rejection of unsupported nodes. Joint text–graph–shape
learning remains a proposed method; training is paused.

The implementation extends [ScanNet-SG](https://github.com/tud-amr/ScanNet-SG).
Upstream interfaces and attribution remain. EviScene was previously named
PartAware-SG; historical paths, result directories and Python module names
are retained for reproducibility.

## Held-out original-flow comparison

Official test scene `ai_003_007` was selected before inspecting images, GT geometry,
object counts or AP. The frozen full v19 profile and original DINO/SAM + C++
profile share 67 RGB-D frames and one GPT recognition cache.
Strict AP25/AP50/AP75: original 0.00%/0.00%/0.00%, v19 37.27%/9.00%/9.00%.
This is one additional untuned scene, not broad generalization or an ablation
attributing all changes to one component. The previous two v19 scenes remain
incremental v18 refinements. Joint training remains paused.
See [validation](docs/v19_holdout_validation.json),
[preregistration](docs/v19_holdout_preregistration.json) and canonical report 26.6.

## Frozen ESAM comparison

The three preregistered ScanNet200 validation scans (`scene0011_00`,
`scene0015_00`, `scene0019_00`) share 125 selected RGB-D frames; original and
full frozen v19 reuse one GPT cache per scene. Independent native class-agnostic
point-mask evaluation pools 82 eligible GT instances over all three scans:

| Method | AP25 | AP50 | Mean AP (.50–.90) |
| --- | --- | --- | --- |
| original | 59.70% | 45.44% | 23.56% |
| v19 | 75.10% | 58.28% | 37.11% |
| ESAM | 86.74% | 61.14% | 37.16% |

These are a fixed three-scan pilot, not the complete 312-scan benchmark.
See [final comparison](docs/esam_scan200_comparison.json) and
[validation](docs/esam_scan200_validation.json), with per-scan scores,
all eligible GT diagnostics and common mesh figures in report 26.8.
Report 26.10 explains ESAM's learned query/merge design, the implemented
v19 differences, and the untrained status of the proposed joint model.

On the previously developed Hypersim kitchen `ai_001_010`, 100 identical
frames and a common observed point domain give AP25/AP50/mean AP:
original 29.58%/11.46%/4.06%,
v19 72.73%/56.41%/35.33%,
frozen ESAM 9.58%/4.71%/2.02%.
This direct ScanNet-weight transfer lacks ScanNet mesh-segment smoothing;
it is not a held-out result or proof of ESAM's best Hypersim performance.
The 104 eligible point instances and historical 109 GT boxes are separate:
the historical strict box target remains unmet. See report 26.9 and
[alignment validation](docs/esam_hypersim_010_alignment.json).

ESAM uses the author's published trained weights. This project prioritises
zero-new-training algorithm cycles, with a small verifier optional; no dataset
training has started. ESAM++ is a distinct Google/Stanford/UC San Diego
paper: Google's public core encoder/config repository has been downloaded
and its CPU encoder forward pass verified. Its published files do not provide
a corresponding checkpoint or the referenced complete online model type.
The original ESAM backbone weights are incompatible. See
[setup audit](docs/esamplusplus_setup_audit.json). Local measurements are ESAM,
not ESAM++; random encoder smoke checks are not AP results.
The unchanged official model and tested external CPU compatibility adapters
are documented in [baseline setup](tools/esam_baseline/README.md).

## Six-scene comparison and paper decision

The fixed cohort is ScanNet scene0011_00/scene0015_00/scene0019_00 plus Hypersim
ai_005_001/ai_008_005/ai_010_003. The latest user rule retains a candidate if its
equal-scene arithmetic mean AP improves over frozen v19. AP25/AP50 and every
scene/domain result remain visible; their improvement is not required. Never
replace the six-scene mean with pooled AP or an available subset. ScanNet uses
point-mask AP (.50-.90), Hypersim uses primary geometry-box AP (.50-.95); report
the protocol differences and domain means alongside this user-defined composite.
The original three ScanNet v19 scene mean AP is 36.70%, distinct from pooled 37.11%.

The 34/67/67 fixed new Hypersim inputs passed the actual uniform numerical
validation with all original bytes preserved. The 168 fullshape-v2 CropFormer
cache frames completed. Frozen v19 GPT provenance/maps/AP remain incomplete
after a relay SQL timeout and subsequent connection failures; 31 successful
responses are retained without resending. New Hypersim v19 AP remains missing.
Old kitchen109/104 GT counts do not apply to the new scenes.

All discussed strong baselines require actual local inference and independent
evaluation. Source downloads, random smoke checks, paper scores and shared-GPT
frontend variants do not count as complete official baselines. Per-method status
and missing evidence are recorded in v20_work/six_scene_status.json.

Only a completed six-scene comparison showing a clear v19 advantage over strong
baselines triggers English and Chinese arXiv-style papers with editable sources
and verified PDFs. Authors are exactly lewei liu / 刘乐为; focus on v19 and exclude
discarded versions. Otherwise attempt at most three additional substantive general
improvements (currently 0/3), then provide a practical training plan if there is
still no clear advantage; do not start training automatically. No target-domain
fine-tuning alone does not prove unseen-class rejection or naming accuracy.

The existing eviscene heartbeat continues local baselines. WSL and GPU access
are restored; old access failures remain historical receipts. See the actual
measurements below and report27.26. No training or new algorithm attempts
have started; the three-attempt counter remains0/3.

## Autonomous research cycle

Formal default remains v19. The latest retained research candidate SAGE-CORE-V
uses frozen official ESAM geometric proposals, shared GPT image identities,
independent positive SAM evidence, observed-core ownership and complete unowned
surface publication. It is not an independent GPT-only method or hidden-shape
generation. Three actual all-scan cycles from cached frontend through final
cloud/graph publication (375 frames total) are independently validated.

| Development scan | AP25 | AP50 | Mean AP (.50–.90) |
| --- | --- | --- | --- |
| scene0011_00 | 97.25% | 79.04% | 43.78% |
| scene0015_00 | 92.14% | 72.58% | 49.80% |
| scene0019_00 | 66.58% | 55.36% | 31.91% |
| Pooled | 88.50% | 71.32% | 43.79% |

Each scan exceeds ESAM AP50/mean, but scene0019 AP25 remains 66.58% against
78.62%. This is not the all-scene goal. Direct SAGE/CORE transfer and cached
image admission regress on ai_001_010; those screens were rejected, the
historical kitchen final is untouched, and no new strict-box result is claimed.
The same algorithm must improve both the ScanNet comparison and kitchen.

Five additional official validation scans were preregistered before images/GT/AP:
scene0025_00, scene0030_00, scene0046_00, scene0050_00, scene0063_00. All
306 selected frames and frozen ESAM predictions/evaluations are complete. The
unmodified original/v19/ESAM maps and same-protocol independent evaluation are
complete for the first three; frozen v19 is below ESAM on all three metrics.

| Scan | Shared GPT cache | v19 AP25/AP50/mean | ESAM AP25/AP50/mean |
| --- | --- | --- | --- |
| scene0025_00 | complete | 66.22/37.18/22.07 | 77.73/55.91/33.58 |
| scene0030_00 | complete | 56.73/47.07/24.05 | 72.14/54.28/32.42 |
| scene0046_00 | complete | 76.14/63.75/36.31 | 81.69/68.69/46.51 |
| scene0050_00 | stopped after final attempt (43/117 cached) | — | — |
| scene0063_00 | not yet cached (0/15) | — | — |

The user subsequently authorized remaining RGB transfer through the existing
relay. One final bounded recovery attempt on 0050_00 saved 43 of 117 frames,
then stopped at an incomplete response; per the user, 0050_00 will not be
retried. The 0063_00 cache has not been collected. Successful cache bytes are
preserved, with failed-request billing unknown. Existing ESAM predictions are
not rerun. The eight-scan goal remains incomplete and formal default stays
v19. See `tools/research/results/partial_scan_comparison.json`.

## Frozen transfer on three additional scans (2026-10-13)

The same SAGE-CORE-V research policy was replayed into final point clouds and
scene graphs on the three scans with complete shared caches, then evaluated
with the unchanged class-agnostic point-mask protocol. AP25/AP50/mean AP
(.50–.90), in percent:

| Scan | v19 | SAGE-CORE-V | ESAM |
| --- | --- | --- | --- |
| scene0025_00 | 66.22/37.18/22.07 | 74.18/49.49/31.03 | 77.73/55.91/33.58 |
| scene0030_00 | 56.73/47.07/24.05 | 77.20/54.46/34.11 | 72.14/54.28/32.42 |
| scene0046_00 | 76.14/63.75/36.31 | 84.74/74.74/45.81 | 81.69/68.69/46.51 |

All three improve on v19. Scene0025_00 remains below ESAM on all three
metrics; scene0046_00 remains below ESAM on mean AP. This is a 3/5 partial
transfer check, not an eight-scan or full ScanNet200 result. The kitchen
ai_001_010 still has no accepted improvement over v19, so the formal default
is unchanged. The replay made no new vision API calls and used no training;
the earlier shared-cache collection is accounted for separately. The compact
[input, code and output receipt](tools/research/results/partial_transfer_3scene.json)
and [full report](RESEARCH_LOG.html) record the fixed comparison.

### Rejected anchor candidate and coherent next bundle

Local evaluation/synchronization is now explicitly approved. The completed
0011 native-anchor/residual replay scored 71.69/49.58/26.96% AP25/AP50/mean,
below v19's 72.90/71.93/41.61%; the candidate is rejected for promotion.
Signed original-track references bind the 19 inherited native scores that
were absent from graph nodes; predictions and AP protocol were unchanged.
The 010 observed-voxel route still awaits actual integrated replay and evaluation.
The user requests a coherent bundle before the next scene evaluation: final
residual identity admission, native measured extension, ownership, semantic
inheritance, and independent frozen entity proposals. Original evidence for
0015/0019 is prepared; the old failed strategy is not being rerun first.
The formal default remains v19. See report27.13 for the measured failure and
the boundary between implementation, interface checks, and completed results.

The integrated next policy is isolated in `v20_work/coherent_identity_bundle`:
final residual identity, repeated frozen entity correspondences, exclusive
measured ownership, final-mask evidence ranking, semantic/part permissions and
a canonical publication guard. Independent entity evidence is associated via
shared measurements in original views; missing detections remain unknown.
No new whole-scene AP is reported for this bundle yet.

The unmodified CropFormer full-model original-frame path actually failed with
OOM. An isolated same-resolution chunked postprocessing adapter then completed
the same frame: exact masks/classes in the actual intermediate check and a
one-ULP float32 score difference within a declared two-ULP bound. This is a
numerical compatibility variant, not bitwise official inference or a paper
reproduction. Allocator peaks exceed dedicated 8 GB VRAM; memory requirements
remain uncharacterized. Its frozen 399-original-frame cache scope is registered
for six completed-cache ScanNet scans and 010, with no image API or training.
The first worker stopped on a numeric guard; other inputs were dispatched
independently. Complete entity caches are 0011 (60), 0019 (15), and 0025 (49);
partial/failed sources are retained. The integrated 52-contract WSL suite and
independent review pass. Actual core-stage control captures reached publication
input and exposed a metadata enumeration defect; three signed recoveries exited
zero without model/GT/AP replay. The fullshape v2 original-frame pilot passed
its exact four-query model-intermediate guard; uniform v2 input preparation follows.
No coherent candidate AP is available yet. Report27.14–27.15 and AGENTS15.21–15.22
record source signatures, actual failures, completed interfaces and next gates.

The receipt-only six-scan audit also finds that improved AP does not establish
uniformly better fine geometry: 0025 loses best-IoU >.50 coverage while AP50
rises, and 0011/0030 lose coverage at finer thresholds. These many-to-one
best-match counts cannot isolate ranking or replace AP. Report 27.12 records
the diagnosis; there is no new scene evaluation or training result.

At least 15 distinct algorithm attempts precede optional small-head training;
the conservative ledger currently groups 15 families, counting parameter/replay
variants once. The expanded eight scans are not the full 312-scan benchmark.

CUE positive identity ownership (14) and relational composite-peer abstention
(15) completed four-domain mask screens and were rejected as global upgrades.
Kitchen remains below v19 and source-merged0019 masks are not recovered. The
quantity prerequisite is met; training has not begun, with expanded comparisons
and independent training/calibration data still pending. These are not new full
reconstructions or strict-box metrics. Separate frozen2D front-end and small
quality-head feasibility work is continuing.

See [detailed handoff](AGENTS.md), [research components](tools/research/README.md),
[actual candidate evaluation](tools/research/results/sage_verified_core_evaluation.json),
[cache/publication validation](tools/research/results/sage_full_replay_validation.json),
[attempt ledger](tools/research/results/algorithm_attempt_ledger.json), and
RESEARCH_LOG.html sections 26.11/27.8. Six-paper semantics/retrieval protocols,
ThinkGraphs/CDIS backend variants and open-vocabulary evidence gaps are explicit.
Class-agnostic AP does not establish naming or relationship correctness.

## Default EviScene pipeline

GPT category recognition supports an OpenAI-compatible relay through
`scannet/script/vision_api.py`. Each scene has one existing GPT cache for
v12 through v19; construction makes no new GPT or Qwen requests. Historical
RAM, Qwen v11 and GPT original baselines remain. See [setup](docs/VISION_API.md).

The latest v19 final adds COVE (Consensus Ownership of Visible Evidence) and
BASE (Bottom Anchors and Support Evidence) to FOVEA -> MICA -> SHAPE -> GRAPH.
COVE admits rare two-view identities only with a shared measured core and
stronger evidence, counts one vote per independent frame, and quarantines
minority points repeatedly contradicted by the same native identity. Occlusion,
missing depth and absent detection remain unknown. Actual dense depth samples
are recovered; hidden back surfaces are not generated by these components.

BASE searches residual measured support surfaces beneath multiple raised
bottom anchors. Connected multiview depth and a parallel face trigger automatic
projected geometric boxes. Existing SAM3 PCS masks independently verify both
candidate coverage and depth purity in at least three camera views. Whole masks
recover existing ownership; uncertain attachments remain residuals. New roots
are labelled `support platform`, a geometric role rather than a recognized tray
category. Genuine SBERT384/DINO256 features are extracted from actual inputs.
The kitchen adds 15 local SAM3 box queries with the existing checkpoint.
Neither component reads GT, scene coordinates, node/category whitelists or a
desired hidden-object count. BASE currently requires declared Hypersim Z-up.

First-scene strict and GAU AP25/AP50/AP75 remain 100%/100%/100%. Kitchen strict
AP is 66.53%/43.55%/19.40%, above v18 at all three thresholds.
The sink cup reaches 76.59% box IoU; the missing tall glass reaches 49.66%,
and the measured support platform reaches 59.40%. GT125 remains below IoU25;
rear transparent objects, full oven, mixed windows and thin cabinet backs remain
unresolved. Roots increase from 133 to 141; strict FP25 increases from 39
to 43, so count accuracy worsens. Conservative weakest-view scores are uncalibrated.
The strict AP25 70% / AP50 55% target remains unmet.

GAU-AP is 80.00%/56.81%/23.90%. GAU uses fixed 2cm, 0.8 purity,
saved prediction-box envelopes and minimum child score for pure fragments of
one annotation. Mixed and unknown predictions retain FP responsibility. This
is GT-assisted accounting, not independent recognition AP or an official
benchmark. Strict AP remains alongside it; 37 comparable retained final
evaluations use the same protocol, including the original baselines.

This round uses explicit incremental refinement of immutable, verified v18
finals, followed by canonical publication, original visualization and independent
evaluation. It does not claim a fresh raw-fusion rerun. All 294 tests, original
TopologyMap reading, real feature dimensions, 199 native cache hashes and every
v18 file pass. See [validation](docs/v19_final_results.json) and the
[uniform final ledger](docs/v19_granularity_comparison.json). All 129 official Hypersim
GT IDs and 12 atlases remain in the [canonical report](RESEARCH_LOG.html), with
GAU members and strict matches. [Markdown source](docs/RESEARCH_REPORT.md).

MATCH-3D remains a proposed joint text / local graph / shape model, with separate
class, existence and geometry heads. Training is paused by the user. No trained
checkpoint, learned completion or cross-dataset generalization result is claimed;
the method and losses appear in report section 27.

Reproduce the measured incremental experiment in a new output directory:

```bash
cd /home/lewisliu/PartAware-SG
OMP_NUM_THREADS=2 /home/lewisliu/miniconda3/envs/scannet-sg/bin/python \
  scannet/script/run_v19_refinement.py \
  --base-scene /home/lewisliu/datasets/scannet-sg-processed/partaware_v18/hypersim/ai_001_010 \
  --processed-scene /home/lewisliu/.cache/partaware-sg/rebuild_v19/hypersim/ai_001_010 \
  --manifest /home/lewisliu/datasets/scannet-sg-input/hypersim/ai_001_010_v3/manifest.json
```

`run_gpt_comparison.py --worker v19` separately retains the full raw-fusion
profile. Its output requires fresh validation before claiming the scores above.
Final results have one version directory at `datasets/scannet-sg-processed/partaware_v19`.
Use the actual `topology_map.json.geometry_provenance.source` for formal viewing;
use `instance_cloud_cleaned.ply` with `topology_map_observed.json` for measurements.
Historical profiles detach the new components; rebuild from input without those
components when removing them. Reports remain at root `RESEARCH_LOG.html` and
`RESEARCH_LOG.tex`; no duplicate rendered files are kept in `docs`.

EviScene preserves ScanNet folders and Hypersim manifests. The retained historical base runner uses its v11 registry and
constructs objects, parts and hierarchy in one canonical `topology_map.json`,
using [OP3DSG](https://github.com/AutoCompSysLab/OP3DSG)-inspired fusion,
visibility-aware one-to-one association and official
[VLPart](https://github.com/facebookresearch/VLPart) inference.
The original object JSON format, 256-dimensional visual features, and
384-dimensional text features are preserved. Basic observations use GroundingDINO proposals, local Florence crop evidence
and SAM masks. V4 augments them with official YOLOE-v8-S segmentation, then applies
multi-view instance consensus, observed-surface refinement and selective official
AdaPoinTr-PCN completion before publishing geometry. V5 inserts observed proposal validation and masked-CLIP
SMS filtering before completion; rejected candidates do not enter the canonical
objects or their cleaned PLY. Logs retain all decisions and original fusion tracks. Generated surfaces never count
as observed evidence. When the YOLOE frontend runs, object features use a consistent 256D projected
DINO backbone ROI space; these differ from the older 256D decoder query features. ScanNet folders and Hypersim manifests keep
their original interfaces; `--grounding_backend dino` restores the original
frontend, or `GROUNDING_BACKEND=dino` selects it in the shell runner. The retained legacy folder frontend keeps its original decoder features; do not
mix them with ROI features inside one capture. Florence
does not replace the 256-dimensional detector features or infer physical instance
identity. `--joint_config` still accepts the existing scene-specific reference
profiles. The portable default scores all input categories with soft evidence
and needs no scene-specific reference images. See setup for the isolated runtime.
The default runner now uses code-registered construction components. The original
`openset_ply_map` binary and its `legacy` default remain available as the fallback
when the fusion component is detached. This is an adapted prior-graph pipeline;
OP3DSG's LLM reasoning stage is not included.

V7 resolves conflicting duplicate identities only with contained observed surfaces
and independent complete-mask evidence. A separate planar-surface validator rejects
sink claims contradicted by held-out background or countertop observations. After
VLPart fusion, measured sink component points require three depth-consistent part
mask views before augmenting object geometry; boxes and spatial edges are then
republished through the same interface. This is not a general specular-material
classifier. No ground truth or new Qwen image call enters construction.
Strict AP25/AP50/AP75 remain unchanged. Additional surface coverage and pure-fragment
diagnostics distinguish geometric completeness from instance ownership; they do
not replace AP or supply unavailable part ground truth. See the current mathematics
and version-specific results in [the research report](docs/RESEARCH_REPORT.md).

V8 adds measured thin-surface recovery with dense cached masks, three-view depth
consensus and automatic projected 3D SAM point/ROI prompts. It uses no new language
prompts or Qwen calls. Independent unrelated point arrays are preserved exactly.
A second component groups uniquely attached axial supports and upper crossbars,
retains every source coordinate as a geometric part, and republishes the same
object boxes, hierarchy and spatial edges. Strict AP and confidence sorting are
unchanged. Detach either component by removing its import/list item from
`MEASURED_REFINEMENT`; rebuild from raw observations in a fresh directory.
No additional model or dependency installation is required. These are adaptations
of SAMPro3D/SAI3D principles, not complete reproductions. Recovery adds only
observed RGB-D points; unsupported hanging rods are not fabricated.

The default path uses joint registered depth/mask evidence and stable measured-core rescue for
semantic-only rejections. Mixed-instance and background vetoes remain active. An
independent geometric cuboid component uses an observed front, side support and a
parallel measured rear structure; all capture views check free space and foreign
objects. Accepted inferred surfaces are stored separately and affect the common
graph boxes. This is not a learned refrigerator/CAD model. Verified crossbar
measurements are densified after attachment, preserving unrelated geometry.
Remove `OBSERVED_VALIDATION`, the `backed_cuboid` geometry entry or the
`assembly_density` measured-refinement entry to detach them independently.
The evaluator adds user-defined MVO = intersection / max(box volumes), with
strict >25% and >50% thresholds, while original IoU AP is unchanged.

Declared meter-scale Hypersim Z-up inputs use supported floor and low-platform
filtering before association. `floor_filter.json` records accepted heights and
multi-view background evidence. Other coordinate conventions keep the original
generic geometry path. Final boxes and spatial edges use the published cleaned
or accepted completed cloud, without filtering it a second time. An independent
`topology_map_observed.json` retains measured-only boxes for completion evaluation.

Only ScanNet and Hypersim are supported by the project-specific adapters.
Run artifacts are stored outside the source tree, under `datasets/scannet-sg-processed/<name>_v1`, `<name>_v2` or `<name>_v3`.
The current WSL copy already contains the required runtime repositories, weights, and
isolated part environment. Use `scannet-sg` for the object frontend and
`.venv-vlpart/bin/python` for parts; YOLOE and completion use
`.venv-yoloe` and `.venv-completion` in the project. See [reproducible setup](docs/PARTAWARE_SETUP.md)
for source revisions, dependencies, and official weight downloads.

```bash
cd /home/lewisliu/PartAware-SG
conda activate scannet-sg
cmake -S scannet -B scannet/build-partaware
cmake --build scannet/build-partaware -j2
# Use a new experiment name; the basic frontend defaults to Florence.
MAX_FRAMES=3 bash run_scannet_sg.sh scene0000_00 scannet_partaware_v3
```

Hypersim's full default pipeline reuses completed same-scene observations and
cached Qwen category descriptions. It does **not call Qwen image recognition**.
Missing category caches use the fixed indoor vocabulary locally. For the existing
two scenes, use a fresh result directory and copy the prior observations:

```bash
python scannet/script/run_pipeline.py \
  --manifest /home/lewisliu/datasets/scannet-sg-input/hypersim/ai_001_010_v3/manifest.json \
  --reuse-scene /home/lewisliu/datasets/scannet-sg-processed/partaware_v5/hypersim/ai_001_010 \
  --processed-scene /home/lewisliu/datasets/scannet-sg-processed/my_hypersim_v10/hypersim/ai_001_010 \
  --start-stage graph
```

For a new scene, omit `--reuse-scene`: local vocabulary, Florence/SAM and YOLOE
produce the frontend without API credentials. Prepare its complete ordered frame
list every third frame, capped at 150 selected frames; 300 frames yield 100 inputs:

```bash
python scannet/script/prepare_hypersim.py \
  --scene ai_001_010 \
  --output /home/lewisliu/datasets/scannet-sg-input/hypersim/ai_001_010_v3 \
  --frame-step 3 --max-frames 150
```

The original ScanNet folder frontend remains in `run_scannet_sg.sh`. Feed its
completed observations to the current construction path with
`run_pipeline.py --image-dir <original_scene> --processed-scene <result_scene>
--start-stage fusion`, preserving original files and IDs. The legacy folder
frontend does not call Qwen.

Official candidate HDF5 files and independent labels stay in `source_hdf5/`.
Only selected RGB-D frames appear in the manifest. No complete ZIP archive or
download helper repository is retained. `--existing-manifest` reuses downloaded
RGB-D without changing it and records dimension-invalid frames explicitly.

Base component attachment is centralized in
`scannet/script/pipeline_components/__init__.py`; research-version adapters are
registered in `run_gpt_comparison.configure_profile`. To detach an algorithm, remove
its import and registry entry: `ASSOCIATION` returns object association and part
ownership to their conservative base rules; `FUSION` returns object fusion to the
original C++ implementation; entries in `GRAPH_COMPONENTS` determine graph
extensions. `FRONTEND`, `INSTANCE_REFINEMENT`,
`GEOMETRY_COMPONENTS`, `GEOMETRY_OUTPUT`, `OBJECT_VALIDATION` and `BACKGROUND_VALIDATION` register the current additions. Detachment uses code editing, not feature flags or backup restoration.
Rebuild into a fresh result folder after editing the registry. Existing result
files do not change automatically. `--start-stage` resumes a completed frontend;
it is not a component-removal switch.

V6 adds one removable pointwise held-out-view background check to the existing validator. Large mixed identities must agree with independent depth-consistent views; source masks cannot validate themselves. The stable v5 segmentation, association, inclusion and confidence rules remain in use. Results are regenerated from cached raw fusion outputs, not edited by hand; no new Qwen calls or input-depth changes occur. Earlier combined SAVPE/partition experiments were withdrawn; only final version outputs are retained.

The standalone `scannet/script/run_partaware.py` entry remains available for
inspecting an existing graph; its ScanNet and Hypersim contracts are documented
in [interfaces](docs/PARTAWARE_INTERFACES.md). `--sam-checkpoint` optionally refines
boxes with the preserved SAM weight. `--dbscan-eps 0.05`, `--subtract-contained`,
and `--erode-pixels 1` are independent, disabled-by-default cleanup experiments.
Containment cleanup requires the same resolved parent instance, and ambiguous
ownership stays unresolved. `--part-overrides` accepts a JSON mapping from object
names to part names; objects absent from the knowledge base get no guessed parts.

Outputs include `partaware_graph.json`, independent per-frame Boolean masks,
observed part point clouds, `run_config.json`, and Chinese `run_zh.jsonl` logs.
The standalone command preserves its supplied `topology_map.json`; the default
full pipeline publishes the returned parts into canonical `topology_map.json` and
its `scene_graph` extension. Parts have their own 1024-dimensional
CLIP RN50 feature space; confirmed, attached tracks create `part_of` edges.
See [interfaces](docs/PARTAWARE_INTERFACES.md).
The [offline LaTeX-rendered HTML report](RESEARCH_LOG.html) includes all equations
as embedded SVG and opens without runtime downloads. Editable
[LaTeX source](RESEARCH_LOG.tex) and editable
[Chinese research source](docs/RESEARCH_REPORT.md) are also provided. General
flow, mathematics and interfaces describe v19; each retained version has its final results in the report.

```bash
python -m unittest discover -s scannet/script/tests_partaware -v
```

Earlier ScanNet and Hypersim object regression runs produced identical graphs with
the saved binary and new default binary. Native VLPart and optional SAM runs
completed on small samples. These runs establish functionality and compatibility;
detector errors, duplicate parts, and uncertain ownership remain. V3 uses independent
official Hypersim instance labels and mesh boxes for adapted object evaluation;
Hypersim does not provide part/hierarchy/functional-relation ground truth.
Object evaluation reports class-agnostic 3D box AP25, AP50 and AP75.
It also reports the predicted/annotated count ratio and symmetric
absolute natural-log count error, `abs(log(N_pred / N_annotated))`. Lower is better;
zero predictions with nonzero annotations have infinite error, represented by a
JSON null plus an explicit status. Counts exclude structural background and parts.
Missed and duplicate objects can cancel, so count error complements localization.
These are not official ScanNet or UniGraph3D benchmark scores. See
[the HTML report](RESEARCH_LOG.html) for results and limitations.

```bash
python scannet/script/evaluate_hypersim.py \
  --manifest /home/lewisliu/datasets/scannet-sg-input/hypersim/ai_001_002_v3/manifest.json \
  --processed-scene /home/lewisliu/datasets/scannet-sg-processed/partaware_v11/hypersim/ai_001_002 \
  --output /home/lewisliu/datasets/scannet-sg-processed/partaware_v11/hypersim/ai_001_002/evaluation.json
```


### Visualize the generated part graph

Object and refined part graphs now use the same `visualize_map_with_nodes`
renderer. Without `--show_parts`, the original object geometry is unchanged.
With it, smaller parent-colored child nodes are appended; dashed `part_of` links require `--show_edges`. These overlays are appended to the original point cloud, bounding boxes, relations, and picking.
Unassigned or provisional parts are hidden by default; part point clouds are
also hidden so the original map remains readable.

```bash
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true \
python script/visualize_map.py \
  --map_ply_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v11/hypersim/ai_001_002/instance_cloud_cleaned.ply \
  --topology_map_path /home/lewisliu/datasets/scannet-sg-processed/partaware_v11/hypersim/ai_001_002/topology_map.json \
  --show_bboxes --show_parts \
  --node_radius 0.07 --part_radius 0.025
```

Remove `--show_parts` for the original object view. Add `--show_part_points`
for diagnostic part clouds, `--include_provisional_parts` for all part tracks,
or `--check_only` to validate the same geometry without a window.
Add `--enable_picking` only when Shift + left click should print a node name. Use tracking-ID PLY files
(`instance_cloud*.ply`), rather than already recolored RGB exports.
The current second-scene experiment is under
`/home/lewisliu/datasets/scannet-sg-processed/partaware_v11/hypersim/ai_001_010`.
Use `instance_cloud_completed.ply` to view its accepted inferred cuboid surfaces;
use the cleaned PLY with `topology_map_observed.json` for measured-only geometry.
Use that directory for both visualization paths. For its dense spatial graph,
omit `--show_edges` when inspecting objects and part ownership.

The second-scene frontend controls are stored separately as
`ai_001_010_ram_original_v1` and `ai_001_010_qwen_dino_v1` under
`datasets/scannet-sg-processed`. Both recompute DINO/SAM and use the original
C++ graph path. The Qwen control reuses cached tags without an API call.
See [control interfaces](docs/PARTAWARE_INTERFACES.md#original-frontend-controls)
and [version chapters of the report](RESEARCH_LOG.html)
for the four-route AP25/AP50/count comparison and common visualization commands.

V10 restores bounded measured cabinet/countertop surfaces from cached identities
and original depth evidence, resolves closed storage identity from cached category votes plus measured facade/side evidence, then recovers measured upper fixture bodies before final canonical publication.
Thin member proposals additionally require shaft continuity; aligned endpoints
are insufficient, and zero full rods pass the current scene verification. No new Qwen image request is made. Geometry-only
parts remain separate from the VLPart RN50 feature space. Detach the two recovery
components through their code registry entries. Optional --view-front,
--view-lookat and --view-zoom affect only the common viewer camera.
See the current mathematics and measured limitations in the research report.

## Environment Installation

Use the existing WSL environments for normal runs. Installation and model setup
are documented once in [reproducible setup](docs/PARTAWARE_SETUP.md).
Original baseline installation is described in the
[upstream ScanNet-SG README](https://github.com/tud-amr/ScanNet-SG#environment-installation).
Build the required C++ tools with the commands in the default pipeline example above.


## Map Interface Usage

### Python version:
The Python class for I/O of the SceneGraph (or TopologyMap) JSON file is defined in `script/include/topology_map.py` as `TopologyMap`.
Check the examples below to learn how to use the interface. (The interface also contains free-space nodes, but we do not use them in the current version.)

- Visualize a scene graph using the following command
```bash
env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET \
XDG_SESSION_TYPE=x11 LIBGL_ALWAYS_SOFTWARE=true \
python script/visualize_map.py --show_bboxes
```
Add `--map_ply_path xxx.ply --topology_map_path xxx.json` to specify the data. Add `--enable_picking` to use interactive mode: the name of a node will be printed when you press `Shift` and left-click the blue sphere of a node.
By default, example data in `sample_data/scans/scene0000_00` will be used. You will see an image like the following:

![image](/sample_data/scans/scene0000_00/scene_0000.png)



### C++ version:

C++ data structure is defined in `include/topology_map.h` 
Check the example in the following to know how to use the C++ version interface.

The C++ map structures remain in `include/topology_map.h` and are used by the
retained `generate_json` target.


## Generate Scene Graphs with Your Own Data
Use the ScanNet and Hypersim commands in the default pipeline section.
Input/output formats are documented in [interfaces](docs/PARTAWARE_INTERFACES.md).
Retired batch alignment, subscan generation, ROS examples, and duplicate viewers
have been removed; the retained entry points and checks are recorded in
[the Chinese cleanup log](docs/CLEANUP_LOG.md).


## Citation
```
@dataset{scannet_sg,
  author    = {Gang Chen and Sebastián Barbas Laina and Javier Alonso-Mora},
  title     = {ScanNet-SG: A Large-Scale Dataset for 3D Scene Graph Alignment},
  year      = {2026},
  doi       = {10.4121/bebe8bd4-cf91-4f86-a28a-87cb870f6cea}, 
  url       = {https://data.4tu.nl/datasets/bebe8bd4-cf91-4f86-a28a-87cb870f6cea}
}
```

## Licence
The code in this repo uses the Apache-2.0 licence.
The dataset uses CC BY-NC 4.0 licence.

### V11 instance granularity and error diagnostics

The default graph stage now resolves unique shared-surface duplicates before structural recovery and completion. It requires contained measured points, semantic compatibility, at least five complete-mask consensus views and no independent separation evidence. Existing coordinates and public graph fields remain intact; `instance_granularity_audit.json` records the decisions. Detached-region transfer is independently gated and no transfer was accepted in the two current scenes. Remove the import and `GEOMETRY_COMPONENTS` entry to detach this adapter.

The evaluator adds `object_error_diagnostic`, with per-GT best IoU, optimal one-to-one matches and the actual AP confidence-ranking assignments. These diagnostics never change AP or GT. The latest two-scene results and direct visualization commands are in [the consolidated report](docs/RESEARCH_REPORT.md).

### GPT cache compatibility and measured ownership refinement

The historical GPT comparison profiles validate visible surface ownership and measured floor boundaries, resolve a unique full-object anchor among contained fragments, and trim contradicted fringes only around a verified observed core. Fine instances and independently visible objects remain protected. This changes construction from cached observations; it does not delete selected final nodes or infer hidden dimensions. Detach it at the `OWNERSHIP_VALIDATION` code registration in `run_gpt_comparison.configure_profile`. Current final metrics are reported for the SAM3-based v12 below; superseded intermediate results have been removed. Mathematical details and actual results are in [the consolidated Chinese report](docs/RESEARCH_REPORT.md).

### V12 GPT cache and SAM3 observation backend

Default recognition sources in the report are RAM for the original baseline, existing Qwen caches for v11, and the existing shared GPT cache for v12. Further GPT v11 tuning is stopped. New construction uses the v12 profile and refuses incomplete recognition caches instead of making a new image API request. Retained GPT original results participate in the final baseline and v12 comparison.

The v12 research registration now uses `pipeline_components.sam3_frontend`: local SAM3 concept masks and adaptive crops feed the retained uint8 mask, 256D DINO and 384D SBERT interfaces. SAM3 weights are downloaded from [ModelScope](https://modelscope.cn/models/facebook/sam3) and checked against its SHA256; inference uses the pinned [Meta source](https://github.com/facebookresearch/sam3) in the managed WSL Conda environment `sg-sam3`. Both real single-frame smoke tests pass. After measured whole-object consensus revisions, the first full scene retains 10 objects, AP25/AP50 stay at 100%, and AP75 reaches 100%; the second full scene improves AP25/AP50/AP75 to 32.21%/18.86%/6.17%, while the strict all-metric gate remains unpassed. SAM3 does not generate unobserved 3D surfaces. Change the v12 `FRONTEND` code registration back to `fovea` to detach this backend. See [the interface and direct commands](docs/VISION_API.md) and report chapters 18–21.

### V12 whole-object surface consensus

`whole_object_consensus.reconcile` reuses existing masked RN50 identity features, measured RGB-D surfaces and complete-mask view evidence after proposal ownership validation. Shared-surface duplicates, differently named complementary bodies and a dominant measured terminal face require mutually unique ownership; independently separated objects remain distinct. Robust planar fitting supports elongated faces with minority edge returns. No hidden points or ground-truth dimensions are generated. Remove the v12 `WHOLE_OBJECT_VALIDATION` import/registration to detach this adapter. The first scene passes strict metric acceptance and publication checks; [the consolidated report](docs/RESEARCH_REPORT.md) records final results only. The full 178-test offline suite passes. Latest metrics and artifact hashes are in [the result receipt](docs/sam3_woc_results.json).
### V12 measured body hierarchy

`native_assembly.reconcile` queries signed original SAM3 masks rather than only
the exclusive public label image. Repeated whole-mask support and measured
contact can associate fragments, while separate small dishes remain protected.
Detach the v12 `SURFACE_ASSEMBLY` import/registration to remove this adapter.

`part_body_assembly.construct` adds BHA (Body Hierarchy Association) after thin
geometry recovery and before axial assembly. A planar measured subinstance
requires a unique volumetric measured anchor, matching identity, an aligned
boundary and at least three common observed frames. The original points remain
queryable as `assembly_<id>_panel` parts with geometry-only provenance; no door
semantics or hidden depth is invented. Delete its v12 `MEASURED_REFINEMENT`
import/registration to detach it. In ai_001_010 it retains 13 measured panels,
reduces standalone objects from 139 to 126, and preserves every other object's
point coordinates. Object AP uses the unchanged GT; part quality has no AP
without part-level annotations. See report sections 2.7/2.8, 6.7 and chapter 18.

The retained v12 results share `scannet-sg-processed/partaware_v12/hypersim/`, with
`ai_001_002` and `ai_001_010` as sibling scenes. Direct viewer commands are in
report section 28;
`--show_parts --show_part_points` optionally displays the retained panel parts.
Edges and picking remain opt-in.

### Uniform v2 consumer and durable local cycle

The isolated `v20_work/coherent_identity_bundle_v2` consumes only complete same-source v2 original indexes. Sixty WSL contracts pass, including actual recovery-chain checks. A real 60-original/4096-measured-point source probe passes; it is an interface result, not full reconstruction or AP. Three existing controls and their original context hashes are reused. The signed local queue (WSL PID 257843) waits for the existing source GPU worker, then runs four missing controls, the unified real cloud/graph candidate, and separate fixed evaluations. No source retries, new API requests, training or baseline inference are introduced. See report27.16, AGENTS15.23 and `queued_cycle/service_status.json`; running queues must not be duplicated. Formal default v19 and the stopped0050/uncached0063 boundaries remain.

### Publication-stage binding recovery

The old v2 candidate queue was stopped after four repeated plane/face publication binding guard failures; no AP was produced. `coherent_identity_bundle_closed` binds the actual final face fitter, authenticates late dependencies through the unchanged complete88-file v19 fingerprint, and uniformly reuses seven actual completed upstream stages. Six sole-producer anchor outputs are reused;010 preparation is complete. The real queue PID 332886 is active. See report27.17/AGENTS15.24 and its queued_cycle/continuation receipts before dispatch. Seventy contracts and fresh source verification are input checks, not accuracy. Formal v19, the fixed separate010 protocols, stopped0050 and unavailable0063 remain.

### Completed coherent negative result and evidence-preserving next batch

All seven closed maps and fixed evaluations completed. The original three development scans and010 regressed;0030 improved but no scan surpassed ESAM in all three metrics. Formal v19 is retained. Independent geometry/ranking diagnosis shows real geometry losses and zero fresh independent admissions. The next uniform `evidence_preserving_local_identity` batch protects complete native measurements, uses local positive duplicate/whole vetoes, and requires stable dual-source native extensions.75 contracts pass; real queue PID 383225 is active, with no new AP/training/API yet. See report27.18 and AGENTS15.25; no duplicate dispatch.

### Native preservation result and branch/canonical geometry batch

The seven-domain evidence-preserving maps and fixed evaluations completed with exit0. Four scans equal v19,0015/0046 slightly regress. Kitchen common-point AP50 gains0.98pp but historical boxes regress; no promotion. Read report27.19/AGENTS15.26. The next uniform batch quarantines independently corroborated merged observers and retains authenticated actual upstream canonical shapes only for exact unchanged native measured identities.82 contracts pass; actual queue PID 452862 is active. No new AP/training/API. Six scans plus010 remain partial requested scope;0050 stopped,0063 unavailable.

### Completed branch maps and evaluation-only recovery

All seven branch-preserving maps completed exit0. The old metadata publisher rejected the new policy before official AP calls; all seven old evaluation entries exited1. Original files and maps remain. Isolated recovery binds the signed policy and passes5 targeted tests; real service PID 518716 is active with3 evaluations completed so far. No construction/model/cache/API/training repeats or protocol changes. No promotion; see report27.20/AGENTS15.27. Formal v19 and16 method families remain.

### Branch results and identity score continuity batch

All seven branch-preserving maps and recovered fixed evaluations completed exit0. Five ScanNet domains equal v19;0015 slightly regressed.010 point AP50 +0.98pp and mean +0.11pp, while strict boxes remain61.70/38.23/16.55 versus v19 66.53/43.55/20.96. Post-hoc source audit found17 changed common point masks,8 native score changes,13 shape changes and3 new nodes. Next uniform native_identity_score_continuity preserves signed confidence for surviving native IDs, while keeping geometric quality separate.88 contracts pass; queue PID 545180 active. No AP yet. See report27.21/AGENTS15.28; default remains v19.

### Native score continuity and measured-envelope batch

Native score continuity completed seven fixed evaluations with exit0. All six ScanNet AP triplets equal v19;010 point AP50 +0.98pp and mean +0.11pp, strict boxes remain below v19. A no-GT audit found stable cores plus additional original measured surfaces in0015/0019 but no fully qualified split. Next measured-envelope policy binds surfaces only to identities proven by repeated cores.92 contracts pass; queue PID 657960 active, AP pending. See report27.22/AGENTS15.29. No upgrade, training or API; formal v19 remains.

## Six-scene baseline measurements

MV3DIS completed its official GroundingDINO+SAM2.1-Hiera-L frontend and native
3D pipeline on the fixed125 ScanNet frames, then independent evaluation.
Per-scene AP:34.46%,44.00%,42.97%; equal-scene mean40.47% versus frozen v19
36.70%. Source and native markers remain unchanged. Signed key-only adaptation
and fresh CLI cwd resolved the two preserved earlier bookkeeping failures.
The official GroundingDINO+SAM2 frontend is complete for all168 fixed new Hypersim RGBs. Native 3D/AP remains missing: the official MV3DIS 3D loader requires a ScanNet-style mesh and per-vertex .segs.json, while these fixed workspaces only contain RGB-D/pose and GT-free observed points. No synthetic mesh or voxel graph was substituted. MV3DIS therefore has only the three ScanNet AP results and no six-scene mean; no complete six-scene ranking is claimed.
The local official frontend service for the168 fixed new Hypersim RGBs is
declared and waits for the shared GPU lock; this is only frontend work, with
native geometry-segmentation input adaptation and3D/AP still pending.

MaskClustering executes the unmodified official graph/postprocessing and native
CUDA BallQuery with existing signed fullshape-v2 CropFormer caches; this is an
explicit frontend/sparse-input adaptation, not full official paper reproduction.
ScanNet mean AP25/AP50/AP is69.18/40.87/15.99%; Hypersim mean is
15.03/9.46/4.94%; six-scene composite is42.10/25.16/10.46%.
State:complete. Two Hypersim float-depth projection failures have a
GT-free diagnosed uniform native20m-domain repair; four identical completed
scenes are reused, original failed receipts retained.

Official frozen ESAM completed all six scenes: ScanNet mean AP35.2163%,
new Hypersim strict-box mean0.5190%, six-scene user composite17.8676%.
CDIS native default gave zero detections on the sparse anchors; its registered
sparse-input/CropFormer sensitivity gave ScanNet mean AP28.65%.
Domain protocols remain distinct, and these adaptations and failure boundaries
are reported. Frozen v19 still lacks new Hypersim maps/AP because its GPT relay
failed; six-scene v19 advantage and paper condition remain pending.
See `v20_work/six_scene_runtime/actual_baseline_measurements_v2.json`, the MV3DIS native 3D contract audit, and report27.27.

## Active resolution of six-scene blockers

The relay resumed real missing-frame responses after the user's explicit request
to resolve pending work. Frozen v19 finished the34-frame ai_005_001 map and
independent strict-box evaluation: AP25/AP50/AP3.53%/2.70%/2.43% (302eligibleGT).
The original31 successful responses remain unchanged. Remaining scene caches
use bounded, cause-specific recovery: explicit upstream-overload errors and
verified4096-token exhaustion; the existing producer records16384-token overrides.
Successful frames are never resent. Remaining maps/evaluations dispatch from
complete caches; the six-scene v19 composite is withheld until all scenes finish.

The missing MV3DIS geometry contract has been resolved by a disclosed input
adapter: measured RGB-D TSDF surfaces, official geometric ScanNet superpoints,
and one500k-triangle resource budget for all three Hypersim scenes. Unmodified
native core predictions and fixed independent evaluations all completed.
The Hypersim mean AP is2.166895%; combined with the original ScanNet results,
the user-defined six-scene mean AP is21.320569%. This is an adapted-domain
comparison with measured-mask boxes, not the official paper benchmark protocol.
The old full-resolution sensitivity scores are retained separately.

Both author-released OpenYOLO3D checkpoints are now acquired and hashed.
Sparse CUDA13 dependency compatibility is being built in an isolated environment;
checkpoint download is not recorded as inference or AP. No training was started.
Current progress/receipts are in v20_work/six_scene_runtime/six_scene_unblocking_progress.json
and report27.28. Formal v19 and the0/3 algorithm-attempt counter remain.
