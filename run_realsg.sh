#!/usr/bin/env bash
# RealSG current construction entry; arguments are the single run_scene.py CLI.
# Does not select historical benchmark profiles or start a run without arguments.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REALSG_PYTHON="${REALSG_PYTHON:-/home/lewisliu/miniconda3/envs/scannet-sg/bin/python}"
if [ "$#" -eq 0 ]; then
    exec "$REALSG_PYTHON" "$REPO/realsg/script/run_scene.py" --help
fi
exec "$REALSG_PYTHON" "$REPO/realsg/script/run_scene.py" "$@"
