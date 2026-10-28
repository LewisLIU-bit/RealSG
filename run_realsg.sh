#!/usr/bin/env bash
# RealSG current construction entry; arguments are the run_pipeline.py CLI.
# Does not select historical benchmark profiles or start a run without arguments.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REALSG_PYTHON="${REALSG_PYTHON:-/home/lewisliu/miniconda3/envs/scannet-sg/bin/python}"
if [ "$#" -eq 0 ]; then
    exec "$REALSG_PYTHON" "$REPO/scannet/script/run_pipeline.py" --help
fi
exec "$REALSG_PYTHON" "$REPO/scannet/script/run_pipeline.py" "$@"
