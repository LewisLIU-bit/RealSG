#!/usr/bin/env bash
set +e
taskroot=/mnt/c/Users/22174/Documents/Codex/2026-10-03/nin/v20_work/coherent_identity_bundle
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python "$taskroot/verify_rendered_registration.py" \
  --manifest /home/lewisliu/datasets/scannet-sg-input/hypersim/ai_001_010_v3/manifest.json \
  --manifest-sha256 475f536ff40ac56a34e85f80d0d27269cc141905c3831609bc4a06a0250f1453 \
  --render-root /home/lewisliu/datasets/scannet-sg-input/hypersim/ai_001_010_v3/source_hdf5 \
  --exporter /home/lewisliu/PartAware-SG/scannet/script/prepare_hypersim.py \
  --exporter-sha256 39ffb58385d6c5d46c0265718f0c4b24fddf08d98840cf717ecb8ef414774b2d \
  --output "$taskroot/rendered_registration_010_v2.json" > "$taskroot/render_registration_010_v2.log" 2>&1
status=$?
printf '%s\n' "$status" > "$taskroot/render_registration_010_v2.exit"
exit "$status"
