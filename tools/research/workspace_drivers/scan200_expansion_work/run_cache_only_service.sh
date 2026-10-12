#!/usr/bin/env bash
set -u
taskroot=/mnt/c/Users/22174/Documents/Codex/2026-10-03/nin/scan200_expansion_work
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python "$taskroot/acquire_cache.py" > "$taskroot/cache_only.log" 2>&1
status=$?
printf '%s\n' "$status" > "$taskroot/cache_only.exit"
exit "$status"
