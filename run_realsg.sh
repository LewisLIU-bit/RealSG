#!/usr/bin/env bash
# RealSG current construction entry; arguments are the single run_scene.py CLI.
# Does not select historical benchmark profiles or start a run without arguments.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${REALSG_PYTHON:-}" ]; then
    if [ -x "$REPO/realsg/.runtime/main/bin/python" ]; then
        REALSG_PYTHON="$REPO/realsg/.runtime/main/bin/python"
    elif [ -x /home/lewisliu/miniconda3/envs/scannet-sg/bin/python ]; then
        REALSG_PYTHON=/home/lewisliu/miniconda3/envs/scannet-sg/bin/python
    else
        echo "RealSG is not installed. Run: bash install_realsg.sh" >&2
        exit 1
    fi
fi
if [ "$#" -eq 0 ]; then
    exec "$REALSG_PYTHON" "$REPO/realsg/script/run_scene.py" --help
fi
exec "$REALSG_PYTHON" "$REPO/realsg/script/run_scene.py" "$@"
