#!/usr/bin/env bash
# Production installer; working files and logs are kept outside this repository.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${REALSG_BOOTSTRAP_PYTHON:-}" ]; then
    exec "$REALSG_BOOTSTRAP_PYTHON" -B "$REPO/realsg/script/install.py" "$@"
fi
for candidate in python3.10 python3.11 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(not ((3,10) <= sys.version_info[:2] <= (3,12)))'; then
        exec "$candidate" -B "$REPO/realsg/script/install.py" "$@"
    fi
done
echo "Install Python 3.10-3.12 with venv support first, then repeat this command." >&2
exit 1
