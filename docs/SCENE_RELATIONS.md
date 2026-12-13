# Scene relations

Relations are built after final nodes and before product packaging. Coarse and fine candidates share review work. Edges have no same-parent requirement, and hierarchy relations do not force other predicates to propagate.

Each coarse/fine topology map contains its within-level edges. `scene_relations.json` aggregates edges with `coarse:ID` and `fine:ID` namespaces and retains permitted cross-level references.

Edges retain `source_id`, `target_id`, `distance`, `direction`, and `description`, plus `relations`, `metrics`, and `evidence_frame_ids`. There is no per-edge `method` field. Lengths are in meters. Distance and direction use observed-point centroids; nodes also retain box centers. Sampled minimum surface distance is an upper bound on the observed minimum gap. If gravity estimation fails, gravity-based predicates are disabled; visual placement may still be reviewed.

Local predicates cover surface proximity, centroid height, vertical position, observed extent, and predicted category. Direct placement uses `rests_on` only with accepted visual evidence from frames that were actually supplied. Composition, suspension, and indirect support do not count as direct placement. Unconfirmed predicates are omitted without changing nodes or point ownership.

The default placement-review policy allows at most four dispatches, with three initial calls, up to 40 candidate pairs and two shared views per batch. Its time budget is at most 10% of successful stage time and 900 seconds, excluding packaging. Failed attempts count. Unknown dispatch status is not blindly paid for again. API and local computation are timed separately and included in usage accounting. Actual settings are frozen in each run.

The main pipeline builds relations automatically. A completed build can also receive relations without rebuilding its nodes:

```bash
python realsg/script/realsg/stages/scene_relations.py --build BUILD --gpt-config .gpt-vision.local.json --output RELATIONS --max-calls 3
PYTHONPATH=realsg/script python -m realsg.product_bundle --build BUILD --relations RELATIONS --output NEW_PRODUCT
```

`--plan-only` prepares candidates without dispatch. Repeating an unchanged output reuses frozen responses; changed inputs or incompatible implementation require an explicit new output/restart. Keep paid records. Archives and frozen builds retain their original bindings; relocation does not justify editing old receipts. See [Viewer](INTERACTIVE_VIEWER.md) for relation filters and evidence inspection.
