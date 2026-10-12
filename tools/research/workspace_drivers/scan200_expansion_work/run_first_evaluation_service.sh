#!/usr/bin/env bash
set -u
taskroot=/mnt/c/Users/22174/Documents/Codex/2026-10-03/nin/scan200_expansion_work
/home/lewisliu/miniconda3/envs/scannet-sg/bin/python "$taskroot/evaluate_first_completed_scan.py" > "$taskroot/first_evaluation.log" 2>&1
status=$?
printf '%s\n' "$status" > "$taskroot/first_evaluation.exit"
exit "$status"
