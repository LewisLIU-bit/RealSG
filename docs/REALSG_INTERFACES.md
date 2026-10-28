# RealSG active interfaces

The source basis is verified PartAware-v19. Project-owned Python imports now use
`realsg`. Existing native graph keys and filenames retain their schema names.
The novel RGB-D acquisition repair algorithm is a research design, not an
implemented preprocessing module. See [the report](../RESEARCH_LOG.html).

## Inputs and coordinates

`scannet/script/run_pipeline.py --manifest <manifest> --processed-scene <output>`
reads the `scannet_sg_input` manifest. Keep dataset/scan/frame IDs as strings.
RGB/depth/pose paths are resolved relative to the manifest. Depth must be uint16,
metric optical-axis Z after conversion, with `depth_scale` matching `_info.txt`.
Poses are `T_world_from_camera`, in meters. The current projection assumes
registered RGB/depth with identity optical extrinsics; two intrinsics handle
resolution differences. Arbitrary ZED extrinsics and asynchronous captures need
the explicit repair/registration interface designed in the report.

`--image-dir` retains the upstream `_info.txt` and `frame-XXXXXX.color.jpg`,
`.depth.pgm`, `.pose.txt` format. No dataset semantic annotations, official object
correspondences or reference alignments are generation inputs.

## Active registry

`pipeline_components/__init__.py` directly registers the effective v19 stages:
SAM3, multiview association/fusion, real features, object/geometry verification,
VLPart and measured part assembly, canonical graph publication. It no longer
imports a historical comparison profile or runs automatic AP evaluation.
`run_pipeline.py --help` gives actual CLI options. Do not invoke removed
comparison/evaluation drivers.

The graph runner still contains the original C++ fallback for the native binary
ABI. It is not a second default experiment. The retained `scannet/build-partaware`
name is a historical build directory, not an additional project.

## Outputs and provenance

- `topology_map.json`: native `object_nodes.nodes`, `edge_hypotheses` and
  `free_space_nodes`, plus parts, hierarchy, source provenance and unified graph.
- Object node: `id`, `name`, `visual_embedding` (DINO256), `text_embedding`
  (SBERT384), `position`, `shape`. These are not generic CLIP object features.
- `geometry_provenance.source` determines the authoritative PLY. Existing three
  3RScan products use `instance_cloud_cleaned.ply`.
- PLY ID encoding: `r + 255*g + 255**2*b` after channel conversion to uint8.
- `refined_instance/<frame>.png` and `<frame>_updated_instance.json`: local mask
  labels and explicit global instance mappings, not array-index equivalence.
- `object_tracks.json`, `validated_object_tracks.json`: observation frames,
  local IDs, source evidence and uncalibrated model/geometry scores.
- `part_nodes`: provisional or confirmed parts. RN50 embeddings are 1024D;
  geometry-only parts use explicit null embeddings and provenance.
- `part_relations`: only confirmed ownership becomes `part_of`; unknown parents
  remain unknown. Unified `scene_graph` contains the actual hierarchy.
- Generated optional completion points are separate from measurements. They
  cannot increase observation counts or establish a new physical identity.

The standalone `scannet/script/run_realsg_parts.py` writes `partaware_graph.json`
for compatibility; this is a retained schema filename, not a stale import. Its
output must be fresh and cannot replace the input scene. After geometry changes,
canonical publication recomputes boxes, centers and distance/direction edges.
Existing edges mostly express `next to` within two meters; format consistency
is not semantic correctness.

## Semantics and cache boundary

`vision_api.py` stores real image responses and parsed tags. Cache attachment
requires matching RGB hashes, protocol/request fingerprints, selected frames,
raw response hashes and completion. Labels/descriptions cannot supply geometry
GT. See [VISION_API.md](VISION_API.md). No paid requests are authorized by a
cache validation, a `--help` invocation or report build.

## Read-only validation and display

`scannet/script/validate_pipeline.py --processed-scene <scene> --output <receipt>`
reads existing graphs and checks the native Python loader, feature dimensions,
part ownership, source PLY IDs, bounding geometry and spatial edges. Failures
are recorded and return nonzero. It has no generation/comparison CLI.

`script/visualize_map.py --map_ply_path <authoritative PLY> --topology_map_path
<graph> --show_bboxes --show_edges --node_radius 0.02` is the existing renderer.
Do not add a generic renderer or simplified graph for display. Picking stays
off unless explicitly requested. Optional part flags only change display.

New outputs belong under `/home/lewisliu/datasets/scannet-sg-processed/` in a
clearly separated project folder. Preserve original inputs, old v19 products,
real recognition caches and cross-frame provenance. Repair must export an
independent manifest and old/new measurement/object mappings; no in-place raw
measurement overwrite.
