#!/usr/bin/env bash
set -u
taskroot=/mnt/c/Users/22174/Documents/Codex/2026-10-03/nin/scan200_expansion_work
scene=${1:?registered scene required}
case "$scene" in
  scene0030_00|scene0046_00|scene0050_00|scene0063_00) ;;
  *) echo "scene is not a pending preregistered construction" >&2; exit 64 ;;
esac
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python "$taskroot/run_scan200.py" --scene "$scene" > "$taskroot/${scene}_construction.log" 2>&1
status=$?
printf '%s\n' "$status" > "$taskroot/${scene}_construction.exit"
exit "$status"
