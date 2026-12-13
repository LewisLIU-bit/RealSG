# Product format

Each scene directory directly provides the natural RGB cloud, complete coarse level, coarse objects without building-envelope structures, fine level, hierarchy, relations, and portable visualization entry points.

| Asset | Contents |
| --- | --- |
| `product.json` | Scene summary, counts, and data entry points |
| `source_rgb.ply` | Natural-color source point cloud |
| `instance_cloud_*.ply` / `topology_map_*.json` | Instance clouds, node geometry, descriptions, embeddings, and edges |
| `hierarchy.json` | Fine-to-coarse parent mapping |
| `scene_relations.json` | Coarse/fine and permitted cross-level relations, directions, distances, and evidence frames |
| `VISUALIZE.md` / `visualization_config.json` | Portable viewer instructions and relative assets |
| `construction/methods.json` | Construction methods, models, and parameters |
| `construction/final/` | Final geometry, ownership, row mappings, semantics, embeddings, and feature-space definitions |
| `construction/masks/` | Final per-frame instance masks and source correspondence |
| `construction/raw/` | RGB-D, poses, and calibration |
| `construction/package.json` | Single file-verification inventory |

Run `python script/visualize_map.py --product SCENE --level fine --show_rgb` from the repository root, replacing SCENE with the product directory. Levels are `coarse`, `coarse_objects`, and `fine`. Viewer asset references are relative to the product directory.

Current graph exports contain object nodes and edges; the unused empty `free_space_nodes` field is omitted. Readers still accept legacy graphs that include it.

Coordinates are in meters. The source manifest specifies coordinate conventions, calibration, depth scale, and optical-axis depth. Instance PLY colors encode base255 IDs, not natural appearance. Use each graph's `geometry_provenance.row_mapping`; fine and full RGB clouds need not have the same row count.

Final masks project measured support rather than drawing completed silhouettes. `owner=-1` denotes a conflicting first surface at a pixel, while `owner=0` denotes no instance in that level. Neither creates an object. `source_index` and `source_row_id` refer to final source rows; `raw_row_id` is a historical measurement ID; `axial_z` is camera-axis depth. `assignment_origin` values in hierarchy arrays are 0: no fine identity, 1: mask, 2: source-point vote, 3: same-parent geometry assignment, and 4: review.

Feature-space definitions retain the model, weight digest, preprocessing, and pooling. Equal dimensions do not imply compatible embeddings. Nodes retain observed-point centroids and box centers; edge geometry uses centroids.

Build requests, paid replies, review images, historical mask fragments, timings, and old configuration are archived separately under the configured research-record directory. Products remain usable without those archives. Packaging verifies final assets and point domains before publication. With the WSL archive mode, computation uses ext4 and a successful copier publishes the product without a second full hash pass on the archive disk. Staging directories remain outside the product collection.
