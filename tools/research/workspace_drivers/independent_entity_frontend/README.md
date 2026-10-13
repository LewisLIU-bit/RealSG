# Independent frozen entity frontend — isolated research adapter

This adapter is prepared for the coherent zero-new-training bundle. One original
frame now passed a complete frozen model CUDA image forward through the explicit
numerical memory compatibility adapter. It has **not built a scene, published a
node, or computed AP**. Eleven synthetic contract tests exercise cache integrity, source/config
changes, original-depth visibility, rigid transforms, pixel duplication and
opaque identity/point permutation. They are not model accuracy tests.

## Existing evidence checked on 2026-10-13

The original preflight receipts show CPU import and strict load of all 956 model
state keys (222,151,746 parameters), actual checkpoint SHA256
`71915b7e9dc63fc662b32c59dff513530a06221c3b22f6de7ff4d6ef82df1128`, and
the isolated two-line Tensor type API compatibility patch. The compatible
deformable-attention binary passed sm120 forward/backward against the authors'
PyTorch reference in float32 and float64. These are **not** complete-model CUDA
inference, memory, throughput, AMP, or scene-quality results.

The unchanged official one-original-frame pilot actually failed at
`inference_whole_views` line629 while allocating 1,004,535,808 bytes for the
float32 output masks. Exit1, 56.70 seconds, zero completed caches; the failed
receipt is retained. The isolated 4-query memory adapter preserves official
bilinear/sigmoid/crop averaging, threshold, score-priority ownership and the
authors' second sigmoid score formula, with the final float32 masks on CPU.
Thirty-two official-reference tensor cases passed with exact masks/classes and
dtype. Scores use the predeclared bound of two float32 ULP and absolute
1.1920928955078125e-7; this is numerical equivalence, **not bitwise score
equivalence or unchanged official postprocessing**.

The actual same-original-frame compatibility pilot exited0 after48.68 seconds
and its complete cache index validated. Original968×1296 RGB, 800/1333 resize,
four crops, ratio.7, actual complete checkpoint and float32/noAMP were unchanged.
The mandatory actual four-query intermediate comparison had exact masks/classes/
dtype and maximum score difference5.960464477539063e-8, oneULP. Torch allocator
peaks were12,696,105,472 bytes allocated and15,994,978,304 reserved; these exceed
the reported8151MiB dedicated GPU capacity and **do not show the method fits
entirely in8GB dedicated VRAM**. Dedicated/shared memory behavior and full-scene
memory stability still need profiling.

The read-only descriptor checks 92 executed CropFormer code/config files against
the retrieved official Entity commit
`6e7e13ac91ef508088e1b848167c01f19b00b512`, hashes the configuration closure,
full checkpoint, attention source/binary/patch, Detectron2 source/binary, and
existing load/build/CUDA receipts. The extra `demo_from_dirs.py` in the CDIS copy
is outside the executed closure. The Windows descriptor records local files;
the WSL run creates its own descriptor with valid WSL paths. No source or
dependency installation changes occur in this adapter.

## Files and evidence contract

`cache_frozen_cropformer.py` provides an explicit `infer` command, isolated from
the default v19 registry and old candidates. It uses the existing
`/home/lewisliu/baselines/cropformer-preflight-env/bin/python`, strictly loads the
actual entire checkpoint on CPU, freezes every learned parameter, then moves
the model to CUDA under the existing nonblocking project GPU lock. The official
`CropFormerPredictor` applies the original 800/1333 resize and four crop views;
the only config overrides are full checkpoint path and device. No lower
resolution or crop-count shortcut is silently substituted after an OOM.

The official `inference_whole_views` output is already a score-priority,
pixel-exclusive original-resolution mask set. All output rows, including empty
rows, are cached without an extra score threshold, NMS, mask change or class
filter. Scores are the actual uncalibrated official `Instances.scores`; the
adapter does not rename them IoU or existence probabilities. The official
output exposes no entity embedding, so `features=null` and a missing-feature
provenance are explicit. No random, DINO, text or synthetic vector substitutes
for a model feature.

`entity_cache.py` binds each output to original RGB bytes, model/source/config/
weight/runtime metadata and output bytes. Its reader fails on a changed input,
wrong model, malformed packed masks, overlapping alleged exclusive output,
missing actual score, incomplete forward provenance, unexpected feature data or
tampered JSON/NPZ. Frame-local IDs are opaque positive row IDs, not temporal
identities. Crop views of one original image are not independent observations.

`source_entity_evidence.py` requires a signed exact-final measured package
(`xyz`, exclusive `native_masks`, exclusive `final_residuals`, `native_keys`,
`source_peer_indices`) plus signed original RGB, depth, camera-to-world pose and
entity-cache receipt per frame. It projects only original-depth-visible measured
points, deduplicates RGB pixels before counting positive support, and records
per-frame dominant opaque entity, positive same/distinct source relations,
camera centers and a .15 m independent-view matrix. Unknown/occluded points and
missing model entities are not negative evidence. The package binds the exact
native/residual mask hashes and must be recomputed after any arbitration or
smoothing. It consumes no names, classes, scores, model embeddings, expected
counts, scene/node rules or GT.

With `--persist-visible-labels`, it also emits signed disk memmaps
`visible_labels.npy` int32 and `pixel_ids.npy` int64. Both are-1 for unknown;
otherwise pixel IDs are original RGB linear indices and labels are0 unassigned
or a positive opaque frozen entity. The nested point-evidence binding matches
the pure coherent bundle's canonical dtype/shape/bytes hashes, computed here in
chunks. These point observations do not render or inspect generated geometry.

Crucially, the independent-source relation is labeled
`postprocessed_exclusive_frozen_model_entities`. It cannot prove absence of a
common **pre-exclusion original SAM whole**. It is a separate evidence channel
for the forthcoming final-residual identity bundle; it does not override that
raw whole or promote a fresh identity on its own.

## Safe commands (prepared, not executed here)

These commands run inside Ubuntu-D and create new isolated outputs. Start with
a generic first-original-frame pilot after checking the shared GPU is free.
Use an existing frozen manifest and its recorded SHA256. A pilot index is marked
`first_original_frames_pilot` and cannot be presented as a full-scene result.

```bash
PY=/home/lewisliu/baselines/cropformer-preflight-env/bin/python
WORK=/mnt/c/Users/22174/Documents/Codex/2026-10-03/nin/v20_work/independent_entity_frontend

$PY "$WORK/cache_frozen_cropformer.py" prepare-capture \
  --manifest /absolute/path/to/existing/manifest.json \
  --manifest-sha256 FROZEN_MANIFEST_SHA256 \
  --frame-limit 1 --output /absolute/path/to/new/pilot_rgb_capture.json

$PY "$WORK/cache_frozen_cropformer.py" infer \
  --capture /absolute/path/to/new/pilot_rgb_capture.json \
  --output /absolute/path/to/new/cropformer_pilot --device cuda \
  --postprocess-mode chunked_numeric \
  > /absolute/path/to/new/cropformer_pilot.log 2>&1
printf '%s\n' "$?" > /absolute/path/to/new/cropformer_pilot.exit

$PY "$WORK/cache_frozen_cropformer.py" validate-index \
  --index /absolute/path/to/new/cropformer_pilot/cache_index.json

$PY "$WORK/source_entity_evidence.py" \
  --capture /absolute/path/to/new/signed_exact_final_rgbd_entity_capture.json \
  --output /absolute/path/to/new/independent_final_evidence
```

Omit `--frame-limit` only when full declared original-frame caching is intended.
`infer` refuses an existing output directory and never resumes a partial run as
complete. A failure leaves `failure.json`; only a completed, input-rechecked
`cache_index.json` passes validation. The prepared command prints no credentials
and requests no image API. Tests can run with the bundled Windows Python or the
isolated WSL interpreter:

```bash
$PY "$WORK/test_independent_entity_frontend.py"
```

## Exact work still missing

1. Dedicated/shared memory profiling and full-scene stability. One real image
   forward now passed with finite, signed original-resolution outputs via the
   compatibility adapter; the unmodified official postprocessing actually OOMed.
   The successful Torch allocator figures exceed dedicated GPU capacity.
2. Complete original-frame caches for all seven declared domains. One pilot
   cache is validated; the399-frame bulk service is running. Prepared captures
   and synthetic fixtures are not completed source caches.
3. Coherent multiview candidate lifting/association, source disagreement policy,
   native track linking and unique measured-point ownership within the new
   final-residual identity bundle. This script deliberately publishes evidence
   rather than assuming output row numbers match SAM/native track identities.
4. Integration into an isolated actual fusion-to-geometry/graph replay callback,
   followed by independent per-scan and 010 strict-box/common-point evaluation.
   No default registration, v19 replacement, graph publication or performance
   claim is made by this subtask.

The initial sandboxed WSL probe returned `Wsl/Service/E_ACCESSDENIED`. Subsequent
explicitly escalated WSL checks and pilots succeeded. Past CPU/custom-op checks
remain distinguished from the actual image-forward pilot above.

`bulk_cache_service.py` prepares the exact authorized six complete-GPT ScanNet
manifests0011/0015/0019/0025/0030/0046 plus010. Scene0063 remains pending without
a complete GPT map;0050 is excluded. The declared-source service loads one model
per scene and reuses it for all original images. Every newly inferred image gets
its own actual-intermediate guard. Complete signed frame bytes can resume;
changed model/RGB, prior failures, or unfinished frame outputs are refused.
Per-scene logs/exits, a service lock/PID/status/exit and a final cache map provide
durable state. A running or prepared service is not a completed cache or AP.

## 2026-10-14 local: score guard failure and unaffected continuation

The original frozen bulk worker completed0011(60/60, exit0), then stopped0015
after14 signed original frames. The next declared original was000560. Its
four-query comparison passed masks and classes, but the score guard rejected it.
The RuntimeError type rules out the separate dtype ValueError; the old exception
omitted `score_check`, so its exact maximumULP/absolute difference and possible
nonfinite score cannot be recovered from the scalar log. This is a runtime
guard failure, not an AP result or a diagnosed scene-quality regression.

`unaffected_dispatch.py` uses the unchanged frozen worker for the remaining
0019/0025/0030/0046/010 sources and preserves each error without stopping other
sources.0019(15/15) and0025(49/49) have completed validated caches;0030 is active
at the recorded handoff.0011 success bytes and0015's14 success frames/failure
remain untouched. No failed0015 frame was automatically retried.

`diagnose_score_guard.py` is a separately signed diagnostic preparation for the
actual failed original. It records tensor finite counts, exact float32 score
bits, per-query absolute/ULP differences, chunk1 versus productionchunk4, and
compact real four-query tensors. It creates no entity cache and refuses model/
GPU execution until the unaffected dispatch has exited. The diagnosis is
prepared, not run; no score bound was changed.

`fullshape_bool_postprocessing.py` is a separate, **not enabled** memory candidate.
It preserves the official full-query interpolation/sigmoid/reduction shapes,
uses bool binary masks, reuses probability buffers in place, and returns final
float32 masks on CPU. Boolean counts below2^24 pixels convert to float32 exactly.
Sixteen CPU cases matched the unmodified official masks, scores, classes and
dtype bitwise. CUDA/reference and actual-frame checks remain pending; CPU
equivalence is not a full model deployment or a scene result.
