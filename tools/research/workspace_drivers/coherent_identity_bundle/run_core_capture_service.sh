#!/usr/bin/env bash
set +e
taskroot=/mnt/c/Users/22174/Documents/Codex/2026-10-03/nin/v20_work/coherent_identity_bundle
runroot="$taskroot/core_capture_declarations"
if test -e "$runroot/service.log" || test -e "$runroot/service.exit"; then
  exit 2
fi
printf '%s\n' "$$" > "$runroot/service.pid"
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python "$taskroot/run_core_capture_plan.py" \
  --plan "$runroot/core_capture_plan.json" \
  --plan-sha256 e7bed2797cd2163eaa2c4526f690945bf7884b14d9c6abc33810f37b8dfd49f0 \
  > "$runroot/service.log" 2>&1
status=$?
printf '%s\n' "$status" > "$runroot/service.exit"
exit "$status"
